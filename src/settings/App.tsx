import { useEffect, useRef } from "react";
import {
  AudioLines,
  BookOpen,
  ChevronRight,
  FileAudio,
  History as HistoryIcon,
  Keyboard,
  Lightbulb,
  Mic,
  Settings2,
  Sparkles,
  X,
} from "lucide-react";
import { motion, MotionConfig, useReducedMotion } from "motion/react";
import { events } from "../bindings";
import {
  MODEL_DOWNLOAD_FAILURE,
  native,
  perform,
  useSettings,
  type Page,
} from "./store";
import { useSubscription } from "./shared";
import { Recognition } from "./Recognition";
import { FileInput } from "./FileInput";
import { Microphone } from "./Microphone";
import { Shortcuts } from "./Shortcuts";
import { Vocabulary } from "./Vocabulary";
import { VocabularySuggestions } from "./VocabularySuggestions";
import { LLM } from "./LLM";
import { History } from "./History";
import { General } from "./General";
import { Setup } from "./Setup";

const pages = [
  {
    id: "recognition",
    title: "音声認識",
    icon: AudioLines,
    subtitle: "日本語の音声を、このMacで。",
  },
  {
    id: "file",
    title: "ファイルから入力",
    icon: FileAudio,
    subtitle: "録音済みの音声ファイルを文字起こしします。",
  },
  {
    id: "microphone",
    title: "マイク",
    icon: Mic,
    subtitle: "入力デバイスと録音時の動作を設定します。",
  },
  {
    id: "shortcuts",
    title: "ショートカット",
    icon: Keyboard,
    subtitle: "話し始める、止める、取り消す。",
  },
  {
    id: "vocabulary",
    title: "カスタム語彙",
    icon: BookOpen,
    subtitle: "よく使う言葉を、正しい表記で。",
  },
  {
    id: "learn",
    title: "語彙の提案",
    icon: Lightbulb,
    subtitle: "履歴から、認識を誤りやすい言葉を見つけます。",
  },
  {
    id: "llm",
    title: "LLM 書き換え",
    icon: Sparkles,
    subtitle: "確定テキストを、好みの文章に整えます。",
  },
  {
    id: "history",
    title: "履歴",
    icon: HistoryIcon,
    subtitle: "これまでの音声と確定テキスト。",
  },
  {
    id: "general",
    title: "一般",
    icon: Settings2,
    subtitle: "権限、起動、テキスト入力の設定。",
  },
] as const;
const content: Record<Page, () => React.JSX.Element> = {
  recognition: Recognition,
  file: FileInput,
  microphone: Microphone,
  shortcuts: Shortcuts,
  vocabulary: Vocabulary,
  learn: VocabularySuggestions,
  llm: LLM,
  history: History,
  general: General,
};

export function App() {
  const {
    page,
    setPage,
    ready,
    busy,
    message,
    initialize,
    models,
    setupVisible,
  } = useSettings();
  const model = models[0];
  const initialized = useRef(false);
  const scroll = useRef<HTMLElement>(null);
  const reduced = useReducedMotion();
  useEffect(() => {
    if (!initialized.current) {
      initialized.current = true;
      void initialize();
    }
    const focus = () => {
      if (native)
        void perform(async () => {
          const state = useSettings.getState();
          await Promise.all([
            state.refresh(),
            ...(state.setupVisible ? [] : [state.checkPermissions()]),
            state.refreshModels(),
          ]);
        }, "設定の状態を更新できませんでした。再読み込みしてください。");
    };
    window.addEventListener("focus", focus);
    return () => window.removeEventListener("focus", focus);
  }, [initialize]);
  useEffect(() => {
    scroll.current?.scrollTo({ top: 0 });
  }, [page]);
  useSubscription(
    () =>
      events.settingsChanged.listen(() => {
        void perform(
          () => useSettings.getState().refresh(),
          "設定を再読み込みできませんでした。",
        );
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelsUpdated.listen(() => {
        void perform(
          () => useSettings.getState().refreshModels(),
          "モデル一覧を更新できませんでした。",
        );
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelDownloadComplete.listen(() => {
        useSettings.setState({ downloadProgress: null, modelVerifying: false });
        void perform(
          () => useSettings.getState().refreshModels(),
          "モデル一覧を更新できませんでした。",
        );
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelDeleted.listen(() => {
        useSettings.setState({ downloadProgress: null, modelVerifying: false });
        void perform(
          () => useSettings.getState().refreshModels(),
          "モデル一覧を更新できませんでした。",
        );
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelDownloadProgress.listen(({ payload }) => {
        if (
          payload.model_id ===
          (useSettings.getState().models[0]?.id ?? payload.model_id)
        )
          useSettings.setState({ downloadProgress: payload });
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelVerificationStarted.listen(({ payload }) => {
        if (payload === (useSettings.getState().models[0]?.id ?? payload))
          useSettings.setState({ modelVerifying: true });
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelVerificationCompleted.listen(({ payload }) => {
        if (payload === (useSettings.getState().models[0]?.id ?? payload))
          useSettings.setState({ modelVerifying: false });
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelDownloadCancelled.listen(() => {
        useSettings.setState({ downloadProgress: null, modelVerifying: false });
        void perform(
          () => useSettings.getState().refreshModels(),
          "モデル一覧を更新できませんでした。",
        );
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelDownloadFailed.listen(() => {
        useSettings.setState({ downloadProgress: null, modelVerifying: false });
        useSettings.getState().report(MODEL_DOWNLOAD_FAILURE);
        void perform(
          () => useSettings.getState().refreshModels(),
          "モデル一覧を更新できませんでした。",
        );
      }),
    [],
  );
  useSubscription(
    () =>
      events.modelStateChanged.listen(({ payload }) => {
        if (payload.error)
          useSettings
            .getState()
            .report("モデルの読み込みに失敗しました。再取得をお試しください。");
      }),
    [],
  );
  if (!ready || setupVisible) {
    return (
      <MotionConfig reducedMotion="user">
        <div className="setup-shell">
          <div
            className="window-drag"
            data-tauri-drag-region
            aria-hidden="true"
          />
          {ready ? (
            <Setup />
          ) : (
            <main className="setup-panel empty" role="status">
              設定を読み込んでいます…
            </main>
          )}
        </div>
      </MotionConfig>
    );
  }
  const current = pages.find((item) => item.id === page) ?? pages[0];
  const Content = content[page];
  return (
    <MotionConfig reducedMotion="user">
      <div className="app-shell">
        <div
          className="window-drag"
          data-tauri-drag-region
          aria-hidden="true"
        />
        <aside className="sidebar">
          <div className="brand">
            <div className="flex items-center gap-2.5">
              <AudioLines className="accent" size={22} strokeWidth={1.6} />
              <span className="font-semibold tracking-tight text-[17px]">
                Haas Dictation
              </span>
            </div>
            <p className="description mt-2">日本語音声入力</p>
          </div>
          <nav aria-label="設定項目" className="px-3 space-y-1">
            {pages.map(({ id, title, icon: Icon }) => (
              <button
                key={id}
                className={`nav-item ${page === id ? "selected" : ""}`}
                aria-current={page === id ? "page" : undefined}
                onClick={() => setPage(id)}
              >
                <Icon size={17} strokeWidth={1.7} />
                <span>{title}</span>
                {page === id && <ChevronRight size={12} className="ml-auto" />}
              </button>
            ))}
          </nav>
          <div className="sidebar-footer">
            <span className="description block mb-2">認識モデル</span>
            <span className="mono text-xs">
              {[model?.name, model?.selected_quant].filter(Boolean).join(" · ")}
            </span>
            <div className="description flex items-center gap-1.5 mt-2">
              <span
                className={`status-dot ${model?.is_downloaded ? "" : "inactive"}`}
              />
              {model?.is_downloaded ? "このMacで実行" : "モデル未取得"}
            </div>
          </div>
        </aside>
        <main ref={scroll} className="main-panel" id="main-content">
          <div className="content-width">
            <header className="page-heading">
              <p className="eyebrow">設定 / {current.title}</p>
              <h1>{current.title}</h1>
              <p className="description mt-2">{current.subtitle}</p>
            </header>
            {!native && (
              <div className="browser-notice" role="status">
                ブラウザ表示です。設定の変更と履歴の読み込みは、アプリ内で利用できます。
              </div>
            )}
            {message && (
              <div
                className={`message ${message.error ? "message-error" : ""}`}
                role={message.error ? "alert" : "status"}
              >
                <span className="flex-1">{message.text}</span>
                <button
                  className="icon-button"
                  aria-label="メッセージを閉じる"
                  onClick={() => useSettings.setState({ message: null })}
                >
                  <X size={14} />
                </button>
              </div>
            )}
            {!ready ? (
              <div className="empty" role="status">
                設定を読み込んでいます…
              </div>
            ) : (
              <motion.div
                key={page}
                initial={{ opacity: 0, y: reduced ? 0 : 5 }}
                animate={{ opacity: 1, y: 0 }}
                transition={
                  reduced
                    ? { duration: 0.15 }
                    : { type: "spring", bounce: 0, duration: 0.38 }
                }
              >
                <fieldset
                  disabled={!native || busy}
                  className="page-fields"
                  aria-busy={busy}
                >
                  <legend className="sr-only">{current.title}</legend>
                  <Content />
                </fieldset>
              </motion.div>
            )}
            {native && message?.error && (
              <button
                className="mt-4"
                onClick={() =>
                  void perform(async () => {
                    const state = useSettings.getState();
                    await Promise.all([
                      state.refresh(),
                      state.refreshModels(),
                      state.checkPermissions(),
                    ]);
                    useSettings.setState({ message: null });
                  }, "再読み込みできませんでした。")
                }
              >
                設定を再読み込み
              </button>
            )}
          </div>
        </main>
      </div>
    </MotionConfig>
  );
}
