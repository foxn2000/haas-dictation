import { useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import {
  commands,
  type PostProcessProvider,
  type ReasoningEffort,
  type RewriteMode,
  type RewriteProfile,
  type RewriteProfileKind,
} from "../bindings";
import { Group, Row, Switch } from "./shared";
import { native, unwrap, useSettings } from "./store";

function validProviderUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return (
      !url.username &&
      !url.password &&
      !url.search &&
      !url.hash &&
      (url.protocol === "https:" ||
        (url.protocol === "http:" &&
          ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)))
    );
  } catch {
    return false;
  }
}

const modes: { value: RewriteMode; label: string }[] = [
  { value: "off", label: "なし" },
  { value: "correct", label: "部分校正" },
  { value: "restructure", label: "再構築" },
];

const profileKinds: { value: RewriteProfileKind; label: string }[] = [
  { value: "correct", label: "部分校正" },
  { value: "restructure", label: "再構築" },
];

const efforts: { value: ReasoningEffort; label: string }[] = [
  { value: "low", label: "低" },
  { value: "medium", label: "中" },
  { value: "high", label: "高" },
];

function defaultModel(providerId: string): string {
  if (providerId === "openrouter") return "anthropic/claude-sonnet-5.5";
  if (providerId === "apple_intelligence") return "Apple Intelligence";
  return "";
}

export function LLM() {
  const { settings, change, busy } = useSettings();
  const mode = settings.rewrite_mode ?? "off";
  const [kind, setKind] = useState<RewriteProfileKind>(
    mode === "restructure" ? "restructure" : "correct",
  );
  const profile = settings.rewrite_profiles?.[kind];
  const providers = settings.post_process_providers ?? [];
  const provider = providers.find((item) => item.id === profile?.provider_id);

  return (
    <div className="space-y-6">
      <Group label="書き換えモード">
        <div className="p-3">
          <div className="segments" role="group" aria-label="書き換えモード">
            {modes.map(({ value, label }) => (
              <button
                key={value}
                aria-pressed={value === mode}
                disabled={busy}
                onClick={() =>
                  void change(() => commands.setRewriteMode(value))
                }
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </Group>
      <Group label="プロファイル編集">
        <div className="p-3 space-y-4">
          <div
            className="segments"
            role="group"
            aria-label="編集するプロファイル"
          >
            {profileKinds.map(({ value, label }) => (
              <button
                key={value}
                aria-pressed={value === kind}
                onClick={() => setKind(value)}
              >
                {label}
              </button>
            ))}
          </div>
          {profile && (
            <div className="space-y-2">
              <label htmlFor="llm-provider">プロバイダ</label>
              <select
                id="llm-provider"
                value={profile.provider_id}
                disabled={busy}
                onChange={(event) => {
                  const providerId = event.target.value;
                  void change(() =>
                    commands.updateRewriteProfile(kind, {
                      ...profile,
                      provider_id: providerId,
                      model: defaultModel(providerId),
                    }),
                  );
                }}
              >
                {providers.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </Group>
      {profile && provider && (
        <ProviderFields
          key={`${kind}:${provider.id}`}
          kind={kind}
          profile={profile}
          provider={provider}
        />
      )}
      <p className="description">
        外部プロバイダを選ぶと、確定テキストとプロンプトをその接続先へ送信します。
      </p>
    </div>
  );
}

function ProviderFields({
  kind,
  profile,
  provider,
}: {
  kind: RewriteProfileKind;
  profile: RewriteProfile;
  provider: PostProcessProvider;
}) {
  const { settings, change, busy, report } = useSettings();
  const isAppleIntelligence = provider.id === "apple_intelligence";
  const storedKey = settings.post_process_api_keys?.[provider.id];
  const [appleAvailable, setAppleAvailable] = useState<boolean | null>(null);
  const saveProfile = (fields: Partial<RewriteProfile>) =>
    change(() =>
      commands.updateRewriteProfile(kind, { ...profile, ...fields }),
    );
  const [url, setUrl] = useState(provider.base_url);
  const [model, setModel] = useState(profile.model);
  const [apiKey, setApiKey] = useState("");
  const [keySource, setKeySource] = useState<string | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [fetching, setFetching] = useState(false);
  const [fetchFailed, setFetchFailed] = useState(false);
  const [promptText, setPromptText] = useState(profile.prompt);
  useEffect(() => {
    setUrl(provider.base_url);
  }, [provider.base_url]);
  useEffect(() => {
    setModel(profile.model);
  }, [profile.model]);
  useEffect(() => {
    setPromptText(profile.prompt);
  }, [profile.prompt]);
  useEffect(() => {
    if (!native || isAppleIntelligence) return;
    let live = true;
    void commands
      .getPostProcessKeySource(provider.id)
      .then((source) => {
        if (live) setKeySource(source);
      })
      .catch(() => {
        if (live) setKeySource("unavailable");
      });
    return () => {
      live = false;
    };
  }, [provider.id, provider.base_url, isAppleIntelligence, storedKey]);
  useEffect(() => {
    if (!native || !isAppleIntelligence) return;
    let live = true;
    void commands
      .checkAppleIntelligenceAvailable()
      .then((available) => {
        if (live) setAppleAvailable(available);
      })
      .catch(() => {
        if (live) setAppleAvailable(false);
      });
    return () => {
      live = false;
    };
  }, [isAppleIntelligence]);
  // A failed model-list request must leave the free-text model field usable.
  const fetchModels = async () => {
    if (isAppleIntelligence) return;
    setFetching(true);
    setFetchFailed(false);
    try {
      setModels(unwrap(await commands.fetchPostProcessModels(provider.id)));
    } catch {
      setFetchFailed(true);
    } finally {
      setFetching(false);
    }
  };
  const saveUrl = async () => {
    let keyRemoved = false;
    const saved = await change(async () => {
      keyRemoved = unwrap(
        await commands.changePostProcessBaseUrlSetting(provider.id, url.trim()),
      );
    });
    const currentKey =
      useSettings.getState().settings.post_process_api_keys?.[provider.id];
    if (keyRemoved || (storedKey && !currentKey)) {
      setApiKey("");
      setKeySource("missing");
      if (saved) {
        report(
          "接続先のサーバーが変わったため、APIキーを消去しました。新しい接続先のキーを入力してください。",
          false,
        );
      }
    }
  };
  const saveKey = async () => {
    if (
      await change(() =>
        commands.changePostProcessApiKeySetting(provider.id, apiKey),
      )
    ) {
      setApiKey("");
      try {
        setKeySource(await commands.getPostProcessKeySource(provider.id));
      } catch {
        setKeySource("unavailable");
      }
    }
  };
  return (
    <>
      {isAppleIntelligence ? (
        <Group label="接続設定">
          <Row
            title="モデル"
            description={
              appleAvailable === null
                ? "利用可否を確認中…"
                : appleAvailable
                  ? "この Mac で利用できます。"
                  : "この Mac では利用できません。Apple Intelligence の設定を確認してください。"
            }
          >
            <span role="status">{defaultModel(provider.id)}</span>
          </Row>
        </Group>
      ) : (
        <Group label="接続設定">
          <div className="p-4 space-y-5">
            <p className="description">
              APIキーとベースURLは、同じプロバイダを選んだプロファイルで共有します。
            </p>
            <div className="space-y-2">
              <label htmlFor="llm-url">ベースURL</label>
              <div className="flex gap-2">
                <input
                  className="mono flex-1 min-w-0"
                  id="llm-url"
                  type="url"
                  value={url}
                  readOnly={provider.id !== "custom"}
                  placeholder={
                    provider.id === "custom" ? "https://example.com/v1" : ""
                  }
                  onChange={(event) => setUrl(event.target.value)}
                />
                {provider.id === "custom" && (
                  <button
                    disabled={
                      busy ||
                      url === provider.base_url ||
                      !validProviderUrl(url)
                    }
                    onClick={() => void saveUrl()}
                  >
                    保存
                  </button>
                )}
              </div>
            </div>
            <div className="space-y-2">
              <div className="flex justify-between items-center gap-2">
                <label htmlFor="llm-model">モデル</label>
                <button disabled={fetching} onClick={() => void fetchModels()}>
                  <RefreshCw size={13} className={fetching ? "spin" : ""} />
                  {fetching ? "取得中…" : "一覧を取得"}
                </button>
              </div>
              <div className="flex gap-2">
                <input
                  id="llm-model"
                  className="mono flex-1 min-w-0"
                  list="llm-models"
                  value={model}
                  placeholder="モデルIDを入力"
                  onChange={(event) => setModel(event.target.value)}
                />
                <datalist id="llm-models">
                  {models.map((item) => (
                    <option key={item} value={item} />
                  ))}
                </datalist>
                <button
                  disabled={
                    busy || !model.trim() || model.trim() === profile.model
                  }
                  onClick={() => void saveProfile({ model: model.trim() })}
                >
                  保存
                </button>
              </div>
              <p
                className="description"
                role={fetchFailed ? "status" : undefined}
              >
                {fetchFailed
                  ? "一覧を取得できませんでした。モデルIDを直接入力できます。"
                  : models.length
                    ? `${models.length}件から選択するか、モデルIDを直接入力できます。`
                    : "一覧から選択するか、モデルIDを直接入力できます。"}
              </p>
            </div>
            <div className="space-y-2">
              <label htmlFor="llm-key">APIキー</label>
              <p className="description" role="status">
                {keySource === "environment" ? (
                  <>
                    環境変数 <span className="mono">OPENROUTER_API_KEY</span>{" "}
                    を使用中
                  </>
                ) : keySource === "stored" ? (
                  "保存済み"
                ) : keySource === "unavailable" ? (
                  "キーの状態を確認できませんでした"
                ) : keySource === null ? (
                  "確認中…"
                ) : (
                  "未設定"
                )}
              </p>
              <form
                className="flex gap-2"
                onSubmit={(event) => {
                  event.preventDefault();
                  void saveKey();
                }}
              >
                <input
                  id="llm-key"
                  type="password"
                  className="mono flex-1 min-w-0"
                  autoComplete="off"
                  spellCheck={false}
                  value={apiKey}
                  placeholder="新しいキーを入力"
                  onChange={(event) => setApiKey(event.target.value)}
                />
                <button type="submit" disabled={busy || !apiKey.trim()}>
                  保存
                </button>
                {keySource === "stored" && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={async () => {
                      if (
                        await change(() =>
                          commands.changePostProcessApiKeySetting(
                            provider.id,
                            "",
                          ),
                        )
                      ) {
                        setApiKey("");
                        try {
                          setKeySource(
                            await commands.getPostProcessKeySource(provider.id),
                          );
                        } catch {
                          setKeySource("unavailable");
                        }
                      }
                    }}
                  >
                    削除
                  </button>
                )}
              </form>
            </div>
          </div>
        </Group>
      )}
      {!isAppleIntelligence && (
        <Group label="推論">
          <Row title="推論を使う">
            <Switch
              label="推論を使う"
              checked={profile.reasoning_enabled}
              disabled={busy}
              onChange={(enabled) =>
                void saveProfile({ reasoning_enabled: enabled })
              }
            />
          </Row>
          <Row title="推論の強さ">
            <div
              className="segments compact"
              role="group"
              aria-label="推論の強さ"
            >
              {efforts.map(({ value, label }) => (
                <button
                  key={value}
                  aria-pressed={value === profile.reasoning_effort}
                  disabled={busy || !profile.reasoning_enabled}
                  onClick={() => void saveProfile({ reasoning_effort: value })}
                >
                  {label}
                </button>
              ))}
            </div>
          </Row>
        </Group>
      )}
      <Group label="書き換えプロンプト">
        <div className="p-4 space-y-3">
          <label className="sr-only" htmlFor="llm-prompt">
            書き換えプロンプト
          </label>
          <textarea
            id="llm-prompt"
            value={promptText}
            rows={7}
            onChange={(event) => setPromptText(event.target.value)}
          />
          <p className="description">
            <span className="mono">{"${output}"}</span> は認識結果に、
            <span className="mono">{"${vocabulary}"}</span>{" "}
            はカスタム語彙に置き換わります。
          </p>
          <div className="flex justify-end">
            <button
              disabled={
                busy || !promptText.trim() || promptText === profile.prompt
              }
              onClick={() => void saveProfile({ prompt: promptText })}
            >
              プロンプトを保存
            </button>
          </div>
        </div>
      </Group>
    </>
  );
}
