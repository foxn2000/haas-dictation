import { useEffect, useState } from "react";
import { AudioLines, Check, Keyboard, Mic } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { commands } from "../bindings";
import { Group, size } from "./shared";
import {
  modelDownloadFailure,
  native,
  perform,
  unwrap,
  useSettings,
} from "./store";

export function Setup() {
  const {
    permissions,
    models,
    downloadProgress: progress,
    modelVerifying: verifying,
    checkPermissions,
    refreshModels,
    finishSetup,
    message,
  } = useSettings();
  const reduced = useReducedMotion();
  const [requesting, setRequesting] = useState(false);
  const [activeDownload, setActiveDownload] = useState(false);
  const model = models[0];
  const downloading =
    activeDownload || model?.is_downloading || progress !== null;
  const microphoneReady = permissions.microphone === "granted";
  const accessibilityReady = permissions.accessibility === true;
  const modelReady = Boolean(
    model?.is_downloaded && !downloading && !verifying,
  );
  const complete = microphoneReady && accessibilityReady && modelReady;

  useEffect(() => {
    let checking = false;
    const check = () => {
      if (checking || document.visibilityState === "hidden") return;
      checking = true;
      void perform(
        checkPermissions,
        "権限の状態を確認できませんでした。",
      ).finally(() => {
        checking = false;
      });
    };
    const timer = window.setInterval(check, 1000);
    window.addEventListener("focus", check);
    document.addEventListener("visibilitychange", check);
    check();
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", check);
      document.removeEventListener("visibilitychange", check);
    };
  }, [checkPermissions]);

  const request = async (
    operation: () => ReturnType<typeof commands.requestMicrophoneAccess>,
  ) => {
    setRequesting(true);
    await perform(async () => {
      unwrap(await operation());
      await checkPermissions();
    }, "権限を設定できませんでした。システム設定を確認してください。");
    setRequesting(false);
  };
  const download = async () => {
    if (!model || downloading || verifying) return;
    setActiveDownload(true);
    await perform(async () => {
      unwrap(await commands.downloadModel(model.id, null));
      await refreshModels();
    }, modelDownloadFailure);
    setActiveDownload(false);
  };
  const steps = [
    {
      title: "マイク",
      reason: "録音に使います",
      icon: Mic,
      done: microphoneReady,
    },
    {
      title: "アクセシビリティ",
      reason: "ショートカットと自動入力に使います",
      icon: Keyboard,
      done: accessibilityReady,
    },
    {
      title: model ? `音声モデル（${model.name}）` : "音声モデル",
      reason: "日本語の音声を、このMacで文字に変換します",
      icon: AudioLines,
      done: modelReady,
    },
  ];
  return (
    <main className="setup-panel">
      <div className="setup-content">
        <header className="page-heading">
          <p className="eyebrow">はじめての設定</p>
          <h1>音声入力の準備</h1>
          <p className="description mt-2">
            3つの準備ができたら、すぐに話し始められます。
          </p>
        </header>
        {message && (
          <div
            className={`message ${message.error ? "message-error" : ""}`}
            role={message.error ? "alert" : "status"}
          >
            <span className="flex-1">{message.text}</span>
            {message.error && (
              <button
                className="text-button"
                onClick={() =>
                  void perform(async () => {
                    const state = useSettings.getState();
                    await Promise.all([
                      state.refresh(),
                      state.refreshModels(),
                      state.checkPermissions(),
                    ]);
                    useSettings.setState({ message: null });
                  }, "設定を再読み込みできませんでした。")
                }
              >
                再読み込み
              </button>
            )}
            <button
              className="text-button"
              onClick={() => useSettings.setState({ message: null })}
            >
              閉じる
            </button>
          </div>
        )}
        <Group>
          {steps.map(({ title, reason, icon: Icon, done }, index) => (
            <section className="setup-step" key={title} aria-label={title}>
              <div className={`setup-icon ${done ? "accent" : ""}`}>
                <motion.span
                  key={String(done)}
                  className="flex"
                  initial={{ opacity: 0, scale: reduced ? 1 : 0.85 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={
                    reduced
                      ? { duration: 0.15 }
                      : { type: "spring", bounce: 0, duration: 0.35 }
                  }
                >
                  {done ? (
                    <Check size={21} aria-hidden="true" />
                  ) : (
                    <Icon size={21} strokeWidth={1.6} aria-hidden="true" />
                  )}
                </motion.span>
              </div>
              <div className="min-w-0">
                <h2 className="font-medium">{title}</h2>
                <p className="description mt-1">{reason}</p>
              </div>
              <span
                className={`setup-status ${done ? "accent" : "description"}`}
                role="status"
              >
                {done
                  ? "準備完了"
                  : index === 2
                    ? verifying
                      ? "検証中"
                      : downloading
                        ? "取得中"
                        : "未取得"
                    : index === 0 && permissions.microphone === "restricted"
                      ? "制限あり"
                      : "未許可"}
              </span>
              <div className="setup-action">
                {index === 0 && !done && (
                  <button
                    className="primary"
                    disabled={!native || requesting}
                    onClick={() =>
                      void request(commands.requestMicrophoneAccess)
                    }
                  >
                    {permissions.microphone === "denied" ||
                    permissions.microphone === "restricted"
                      ? "システム設定を開く"
                      : "許可する"}
                  </button>
                )}
                {index === 1 && !done && (
                  <button
                    className="primary"
                    disabled={!native || requesting}
                    onClick={() =>
                      void request(commands.requestAccessibilityAccess)
                    }
                  >
                    システム設定を開く
                  </button>
                )}
                {index === 2 &&
                  model &&
                  !done &&
                  !downloading &&
                  !verifying && (
                    <button
                      className="primary"
                      disabled={!native}
                      onClick={() => void download()}
                    >
                      モデルを取得
                    </button>
                  )}
              </div>
              {index === 1 && (
                <div className="setup-detail">
                  <button
                    className="text-button"
                    disabled={!native || requesting}
                    onClick={() => void request(commands.revealAppInFinder)}
                  >
                    Finder でアプリを表示
                  </button>
                  <p className="description mt-1">
                    一覧にない場合は Finder
                    からドラッグして追加します。オンなのに反映されないときは、一覧から一度削除して追加し直してください。
                  </p>
                </div>
              )}
              {index === 2 && (downloading || verifying) && (
                <div className="setup-detail space-y-2" role="status">
                  <progress
                    aria-label="モデルの取得進捗"
                    max={100}
                    value={verifying ? undefined : progress?.percentage}
                  />
                  <p className="description mono">
                    {verifying
                      ? "ファイルを検証しています…"
                      : progress
                        ? `${progress.percentage.toFixed(1)}% · ${size(progress.downloaded)} / ${size(progress.total)}${progress.bytes_per_sec ? ` · ${size(progress.bytes_per_sec)}/s` : ""}`
                        : "取得を準備しています…"}
                  </p>
                </div>
              )}
            </section>
          ))}
        </Group>
        <footer className="setup-footer">
          <button className="text-button" onClick={() => finishSetup(true)}>
            あとで設定する
          </button>
          <button
            className="primary"
            disabled={!complete}
            onClick={() => finishSetup()}
          >
            はじめる
          </button>
        </footer>
      </div>
    </main>
  );
}
