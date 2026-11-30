# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "gguf==0.19.0",
#     "numpy>=1.26",
#     "protobuf>=4.25",
#     "pyyaml>=6.0",
#     "sentencepiece>=0.2.1,<0.3",
#     "torch>=2.15",
# ]
# ///
"""Convert a Haas-ja v1.0 .nemo to F32 GGUF on the CPU."""

import argparse
import ast
import hashlib
import math
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Fields
import unicodedata

import torch
import yaml
from sentencepiece import SentencePieceProcessor


REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "crates/speech-cpp/speech.cpp/reference/fastconformer"
)
V10 = "Haas-ja-v1.0"


class Weights(dict):
    """Track which checkpoint tensors the reference converter reads."""

    def __init__(self, state):
        super().__init__(state)
        self.unused = set(state)

    def __getitem__(self, name):
        value = super().__getitem__(name)
        self.unused.discard(name)
        return value.detach().float().numpy()


# Upper bounds well above the Haas-ja .nemo files (6 members, 1.2 GB).
MAX_MEMBERS = 64
MAX_ARCHIVE_BYTES = 16 << 30
MAX_CONFIG_BYTES = 1 << 20
MAX_TOKENIZER_BYTES = 64 << 20
MAX_WEIGHTS_BYTES = 8 << 30


def read_members(archive):
    members, total = {}, 0
    for count, member in enumerate(archive, 1):
        total += member.size
        if count > MAX_MEMBERS or total > MAX_ARCHIVE_BYTES:
            raise ValueError("the .nemo archive is larger than expected")
        if member.isfile():
            members[member.name.removeprefix("./")] = member
    return members


def open_member(archive, members, name, limit):
    if members[name].size > limit:
        raise ValueError(f"{name} in the .nemo archive is larger than {limit} bytes")
    return archive.extractfile(members[name])


def read_checkpoint(source, checkpoint):
    with tarfile.open(source, "r:*") as archive:
        members = read_members(archive)
        with open_member(archive, members, "model_config.yaml", MAX_CONFIG_BYTES) as entry:
            cfg = yaml.safe_load(entry)
        tokenizer_path = cfg["tokenizer"]["model_path"]
        if cfg["tokenizer"]["type"] != "bpe" or not tokenizer_path.startswith("nemo:"):
            raise ValueError("expected an embedded SentencePiece BPE model")
        tokenizer_name = tokenizer_path.removeprefix("nemo:")
        with open_member(archive, members, tokenizer_name, MAX_TOKENIZER_BYTES) as entry:
            tokenizer = SentencePieceProcessor(model_proto=entry.read())
        with open_member(archive, members, "model_weights.ckpt", MAX_WEIGHTS_BYTES) as entry, \
                checkpoint.open("wb") as file:
            shutil.copyfileobj(entry, file, length=1 << 20)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not all(isinstance(tensor, torch.Tensor) for tensor in state.values()):
        raise ValueError("expected a flat tensor state_dict in model_weights.ckpt")
    return cfg, tokenizer, state


def require_fields(config, **expected):
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{key}={config.get(key)!r}, expected {value!r}")


def converter_inputs(cfg, tokenizer, state):
    require_fields(cfg, target="nemo.collections.asr.models.EncDecRNNTBPEModel")
    require_fields(cfg, nemo_version="2.7.3")

    pre = cfg["preprocessor"]
    require_fields(pre, _target_="nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                   normalize="per_feature", log=True, window="hann")
    # NeMo 2.7.3's AudioToMelSpectrogramPreprocessor defaults and features.CONSTANT.
    frontend = {"preemph": 0.97, "log_zero_guard_value": 2**-24, "exact_pad": False,
                "frame_splicing": 1, "mag_power": 2.0, "log_zero_guard_type": "add", "pad_value": 0}
    require_fields(frontend | pre, exact_pad=False, frame_splicing=1, mag_power=2.0,
                   log_zero_guard_type="add", pad_value=0)
    featurizer = Fields(sample_rate=pre["sample_rate"], n_fft=pre["n_fft"], nfilt=pre["features"],
                        hop_length=int(pre["window_stride"] * pre["sample_rate"]),
                        preemph=pre.get("preemph", frontend["preemph"]),
                        log_zero_guard_value=pre.get("log_zero_guard_value", frontend["log_zero_guard_value"]))

    enc = cfg["encoder"]
    require_fields(enc, _target_="nemo.collections.asr.modules.ConformerEncoder",
                   subsampling="dw_striding", causal_downsampling=False, conv_norm_type="batch_norm",
                   conv_context_size=None, self_attention_model="rel_pos", att_context_size=[-1, -1],
                   att_context_style="regular", untie_biases=True, use_bias=False, feat_out=-1)
    # ConformerLayer's LayerNorm, BatchNorm1d and half-step feed-forward defaults.
    unbiased = Fields(use_bias=False)
    layer = Fields(norm_out=Fields(eps=1e-5), fc_factor=0.5, feed_forward1=unbiased,
                   feed_forward2=unbiased, self_attn=unbiased,
                   conv=Fields(use_bias=False, batch_norm=Fields(eps=1e-5)))
    encoder = Fields(layers=[layer] * enc["n_layers"], xscale=math.sqrt(enc["d_model"]) if enc["xscaling"] else 1.0)
    for index in range(enc["n_layers"]):
        key = f"encoder.layers.{index}.conv.batch_norm.num_batches_tracked"
        counter = state.pop(key)
        if counter.ndim != 0 or counter.dtype != torch.int64:
            raise ValueError(f"invalid batch-normalization counter: {key}")

    dec = cfg["decoder"]
    require_fields(dec, _target_="haas_asr.prednet.KDATransducerDecoder", blank_as_pad=True,
                   random_state_sampling=False, normalization_mode=None)
    pred = dec["prednet"]
    require_fields(pred, kda_expand_v=1.0)
    joint = cfg["joint"]
    require_fields(joint, _target_="nemo.collections.asr.modules.RNNTJoint", num_classes=dec["vocab_size"])
    require_fields(joint["jointnet"], activation="relu", encoder_hidden=enc["d_model"], pred_hidden=pred["pred_hidden"])
    decoding = cfg["decoding"]
    durations = decoding["durations"]
    require_fields(decoding, model_type="tdt", strategy="greedy_batch", big_blank_durations=None)
    blank = dec["vocab_size"]
    if (blank != tokenizer.get_piece_size() or len(durations) != joint["num_extra_outputs"]
            or state["joint.joint_net.2.weight"].shape[0] != blank + 1 + len(durations)
            or torch.count_nonzero(state["decoder.prediction.embed.weight"][blank]).item()):
        raise ValueError("tokenizer, blank embedding and TDT joint are inconsistent")

    # NeMo's extract_punctuation_from_vocab excludes tokens with special prefixes or wrappers.
    special = re.compile(r"^\[.*\]$|^<.*>$|^##|^▁|^\s*$")
    pieces = (tokenizer.id_to_piece(index) for index in range(blank))
    punctuation = {char for piece in pieces if not special.match(piece)
                   for char in piece if unicodedata.category(char).startswith("P")}
    model = Fields(encoder=encoder, tokenizer=Fields(tokenizer=tokenizer, legacy=False, vocab_size=blank))
    return dict(
        args=Fields(model=V10), model=model, enc=Fields(**enc),
        featurizer=featurizer, features=Fields(CONSTANT=1e-5), multi_head_attention=Fields(INF_VAL=10000.0),
        attention=enc["self_attention_model"],
        decoder="tdt", prediction="kda", durations=durations, dec=Fields(pred_rnn_layers=pred["pred_rnn_layers"]),
        decoding=Fields(blank_id=blank, supported_punctuation=punctuation,
                        segment_seperators=decoding.get("segment_seperators", [".", "?", "!"]),
                        strip_lang_tags=decoding.get("strip_lang_tags", False),
                        decoding=Fields(max_symbols=decoding["greedy"]["max_symbols"])),
        # These epsilons are the Haas-ASR KDAPredictionNetwork and fla 0.5.2 KimiDeltaAttention defaults.
        first=Fields(num_heads=pred["kda_num_heads"], o_norm=Fields(eps=1e-5)),
        network=Fields(norms=[Fields(eps=1e-5)], final_norm=True if pred["kda_final_norm"] else None),
        sd=Weights(state),
    )


def write_gguf(inputs, output):
    path = REFERENCE / "convert.py"
    source = path.read_bytes()
    # The reference is a CLI with top-level side effects. Review this adapter when the submodule changes its converter.
    if hashlib.sha256(source).hexdigest() != "d89d15bf557a49824a3e792ec7f215d615e6db8aa00c68f97fabde9520f1cf9e":
        raise ValueError(f"unsupported version of {path}")
    tree = ast.parse(source, filename=str(path))
    assignments = {node.targets[0].id: index for index, node in enumerate(tree.body)
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}

    def run(statements):
        exec(compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec", optimize=0), inputs)

    # Load the reference's imports and declarations without importing NeMo or running its argument parser and restore.
    imports = [node for node in tree.body if isinstance(node, ast.Import)
               or isinstance(node, ast.ImportFrom) and node.module in {"gguf", "sentencepiece"}]
    run(imports + tree.body[assignments["ARCH"]:assignments["parser"]])
    pins = ast.parse((REFERENCE / "pins.py").read_bytes())
    models = next(node.value for node in pins.body if isinstance(node, ast.Assign)
                  and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "MODELS")
    inputs["MODELS"] = ast.literal_eval(models)
    inputs["pin"] = inputs["MODELS"][inputs["args"].model]

    # Supply the Haas-ASR boosting and NeMo tree defaults read by the reference's vocabulary block.
    inputs.update(boosting=Fields(CONTEXT_SCORE=1.0, DEPTH_SCALING=1.0, SPEECH_RMS=0.012, SPEECH_FRAME=480),
                  Vocabulary=lambda *, alpha=2.0: None,
                  BoostingTreeModelConfig=lambda: Fields(uniform_weights=False, unk_score=0.0))
    vocabulary_block = tree.body[assignments["vocabulary"] + 2]
    vocabulary_block.body = [node for node in vocabulary_block.body if not isinstance(node, ast.ImportFrom)]
    run(tree.body[assignments["w"]:assignments["sd"]])
    run(tree.body[assignments["sd"] + 1:assignments["path"]])
    if inputs["sd"].unused:
        raise ValueError(f"unmapped checkpoint tensors: {', '.join(sorted(inputs['sd'].unused))}")

    writer = inputs["w"]
    count, *_ = writer.get_total_parameter_count()
    with TemporaryDirectory(prefix=".haas-gguf-", dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        inputs["path"] = str(staged)
        run(tree.body[assignments["path"] + 1:-1])
        staged.replace(output)
    print(f"wrote {output} ({count:,} tensor elements)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different paths")
    try:
        torch.set_num_threads(4)
        with TemporaryDirectory(prefix="haas-nemo-") as tmp:
            cfg, tokenizer, state = read_checkpoint(args.input, Path(tmp) / "model_weights.ckpt")
            inputs = converter_inputs(cfg, tokenizer, state)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_gguf(inputs, args.output)
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError, tarfile.TarError, yaml.YAMLError) as error:
        parser.exit(1, f"{args.input}: {error or 'reference converter rejected this checkpoint'}\n")


if __name__ == "__main__":
    main()
