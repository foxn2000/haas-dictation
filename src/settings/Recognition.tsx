import { useEffect, useState } from "react";
import { RefreshCw, Trash2, Cpu, Check } from "lucide-react";
import {
  commands,
  events,
  type AvailableAccelerators,
  type ModelUnloadTimeout,
} from "../bindings";
import { Group, Row, size, Switch, useSubscription } from "./shared";
import { FocusMode } from "./FocusMode";
import {
  modelDownloadFailure,
  native,
  perform,
  unwrap,
  useSettings,
} from "./store";

export function Recognition() {
  const {
    settings,
    models,
    change,
    refreshModels,
    downloadProgress: progress,
    modelVerifying: verifying,
  } = useSettings();
  const model = models[0];
  const [working, setWorking] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [accelerators, setAccelerators] =
    useState<AvailableAccelerators | null>(null);
  const [loaded, setLoaded] = useState(false);
  const refresh = () =>
    perform(async () => {
      await refreshModels();
      setLoaded(unwrap(await commands.getModelLoadStatus()).is_loaded);
    }, "モデルの状態を読み込めませんでした。");
  useEffect(() => {
    if (!native) return;
    void refresh();
    void perform(
      async () => setAccelerators(await commands.getAvailableAccelerators()),
      "計算デバイスを確認できませんでした。",
    );
  }, []);
  useSubscription(
    () =>
      events.modelStateChanged.listen(() => {
        void refresh();
      }),
    [],
  );
  const downloading = model?.is_downloading || progress !== null;
  const act = async (
    operation: () => ReturnType<typeof commands.downloadModel>,
    failure: Parameters<typeof perform>[1],
  ) => {
    setWorking(true);
    await perform(async () => {
      unwrap(await operation());
      await refreshModels();
    }, failure);
    setWorking(false);
  };
  const redownload = () => {
    if (!model) return;
    void act(async () => {
      unwrap(await commands.deleteModel(model.id, true));
      return commands.downloadModel(model.id, null);
    }, modelDownloadFailure);
  };
  const remaining = progress?.bytes_per_sec
    ? Math.ceil((progress.total - progress.downloaded) / progress.bytes_per_sec)
    : null;
  return (
    <div className="space-y-6">
      <Group label="Haas v1.5">
        <FocusMode />
        <Row
          title="ネイティブフィラー除去"
          description="Haas が「えー」「あの」などを省き、言い直しも整えます。LLM は使いません。オフでは話したとおりに書き起こします。"
        >
          <Switch
            label="ネイティブフィラー除去"
            checked={settings.native_filler_removal_enabled ?? false}
            onChange={(value) =>
              void change(() =>
                commands.changeNativeFillerRemovalSetting(value),
              )
            }
          />
        </Row>
        <Row
          title="ライブ表示"
          description="録音中に Haas の書き起こしを表示します。フォーカスとフィラー除去の設定も反映します。録音後に音声全体を認識し直して確定します。"
        >
          <Switch
            label="ライブ表示"
            checked={settings.live_preview_enabled ?? true}
            onChange={(value) =>
              void change(() => commands.changeLivePreviewSetting(value))
            }
          />
        </Row>
      </Group>
      <Group label="認識モデル">
        <div className="p-5 space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="font-semibold text-base mono">
                {model?.name ?? "音声認識モデル"}
              </h2>
              <p className="description mt-1">
                日本語の音声を、このMacで文字に変換します。
              </p>
            </div>
            <span className="status">
              <span className="status-dot" />
              {verifying
                ? "検証中"
                : downloading
                  ? "取得中"
                  : model?.is_downloaded
                    ? "取得済み"
                    : "未取得"}
            </span>
          </div>
          {model && (
            <div>
              <p className="font-medium">量子化</p>
              <p className="description mt-1">
                ファイルが小さいほど高速でメモリ消費を抑えられますが、認識精度が下がることがあります。
              </p>
              <ul className="mt-2">
                {model.quants.map((file) => {
                  const inUse =
                    file.is_downloaded && file.quant === model.selected_quant;
                  const fetching = file.quant === model.downloading_quant;
                  const action = fetching
                    ? "取得中"
                    : inUse
                      ? "使用中"
                      : file.is_downloaded
                        ? "使用する"
                        : "取得";
                  return (
                    <li
                      key={file.quant}
                      className="flex items-center justify-between gap-3 py-1"
                    >
                      <span>
                        <span className="mono">{file.quant}</span>
                        <span className="description">
                          {" · "}
                          {size(file.size_bytes)}
                          {file.quant === model.default_quant ? "（推奨）" : ""}
                        </span>
                      </span>
                      <button
                        aria-label={`${file.quant} ${action}`}
                        disabled={working || downloading || verifying || inUse}
                        onClick={() => {
                          useSettings.setState({ message: null });
                          if (file.is_downloaded) {
                            void act(
                              () =>
                                commands.setModelQuant(model.id, file.quant),
                              (error) =>
                                error instanceof Error &&
                                [
                                  "先に取得してください。",
                                  "録音や認識が終わってから切り替えてください。",
                                ].includes(error.message)
                                  ? error.message
                                  : "量子化を切り替えられませんでした。",
                            );
                          } else {
                            void act(
                              () =>
                                commands.downloadModel(model.id, file.quant),
                              modelDownloadFailure,
                            );
                          }
                        }}
                      >
                        {action}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
          <p className="description mono">
            {loaded ? "メモリに読み込み済み" : "未読み込み"}
          </p>
          <div className="path">
            <span className="description block mb-1">配置パス</span>
            <span className="mono break-all">
              {model?.path ?? "取得後に表示されます"}
            </span>
          </div>
          {(downloading || verifying) && (
            <div className="space-y-2" role="status">
              <progress
                aria-label="モデルの取得進捗"
                max={100}
                value={verifying ? undefined : progress?.percentage}
              />
              <div className="flex flex-wrap justify-between gap-2 description mono">
                <span>
                  {verifying
                    ? "ファイルを検証しています…"
                    : progress
                      ? `${progress.percentage.toFixed(1)}% · ${size(progress.downloaded)} / ${size(progress.total)}`
                      : "取得を準備しています…"}
                </span>
                {!verifying && (
                  <span>
                    {progress?.bytes_per_sec
                      ? `${size(progress.bytes_per_sec)}/s`
                      : "速度を計測中"}
                    {remaining !== null
                      ? ` · 残り ${remaining >= 60 ? `${Math.ceil(remaining / 60)} 分` : `${remaining} 秒`}`
                      : ""}
                  </span>
                )}
              </div>
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            {(downloading || verifying) && model && (
              <button
                onClick={() =>
                  void perform(async () => {
                    unwrap(await commands.cancelDownload(model.id));
                  }, "取得を中止できませんでした。")
                }
              >
                取得を中止
              </button>
            )}
            {model?.is_downloaded && !downloading && !verifying && (
              <button disabled={working} onClick={redownload}>
                <RefreshCw size={14} />
                再取得
              </button>
            )}
            {model?.quants.some((file) => file.is_downloaded) &&
              !downloading &&
              !verifying && (
                <button
                  className="danger"
                  disabled={working}
                  onClick={() => setConfirmDelete(true)}
                >
                  <Trash2 size={14} />
                  削除
                </button>
              )}
          </div>
          {confirmDelete && model && (
            <div className="confirmation">
              <p>
                取得済みの量子化ファイルをすべて削除します。再取得するまで音声認識を使えません。
              </p>
              <div className="flex gap-2 mt-3">
                <button onClick={() => setConfirmDelete(false)}>戻る</button>
                <button
                  className="danger"
                  onClick={() => {
                    setConfirmDelete(false);
                    void act(
                      () => commands.deleteModel(model.id, null),
                      "モデルを削除できませんでした。",
                    );
                  }}
                >
                  削除する
                </button>
              </div>
            </div>
          )}
        </div>
      </Group>
      <Group label="実行環境">
        <Row
          title="計算デバイス"
          description="自動では、このMacに適したデバイスを使います。"
        >
          <div className="segments" aria-label="計算デバイス">
            {(
              [
                ["auto", "自動"],
                ["gpu", "GPU"],
                ["cpu", "CPU"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                aria-pressed={
                  (settings.transcribe_accelerator ?? "auto") === value
                }
                disabled={
                  value === "gpu" &&
                  accelerators !== null &&
                  !accelerators.transcribe.includes("gpu")
                }
                onClick={() =>
                  void change(() =>
                    commands.changeTranscribeAcceleratorSetting(value),
                  )
                }
              >
                {label}
              </button>
            ))}
          </div>
        </Row>
        <Row
          title="モデルの自動アンロード"
          description="使っていない間のメモリ使用量を抑えます。"
        >
          <select
            aria-label="モデルの自動アンロード時間"
            value={settings.model_unload_timeout ?? "never"}
            onChange={(event) =>
              void change(() =>
                commands.setModelUnloadTimeout(
                  event.target.value as ModelUnloadTimeout,
                ),
              )
            }
          >
            {(
              [
                ["never", "しない"],
                ["immediately", "認識の直後"],
                ["sec_15", "15秒後"],
                ["min_2", "2分後"],
                ["min_5", "5分後"],
                ["min_10", "10分後"],
                ["min_15", "15分後"],
                ["hour_1", "1時間後"],
              ] as const
            ).map(([value, label]) => (
              <option value={value} key={value}>
                {label}
              </option>
            ))}
          </select>
        </Row>
      </Group>
      <p className="description flex items-center gap-2">
        <Cpu size={14} />
        音声認識はローカルで実行されます。
        <Check className="accent" size={14} />
      </p>
    </div>
  );
}
