import { create } from "zustand";
import { isTauri } from "@tauri-apps/api/core";
import {
  commands,
  type AppSettings,
  type ModelInfo,
  type ModelDownloadProgress,
  type Result,
  type PermissionStatus,
} from "../bindings";

export type Page =
  | "recognition"
  | "file"
  | "microphone"
  | "shortcuts"
  | "vocabulary"
  | "learn"
  | "llm"
  | "history"
  | "general";
export const native = isTauri();
export function unwrap<T>(result: Result<T, string>): T {
  if (result.status === "error") throw new Error(result.error);
  return result.data;
}

export const MODEL_DOWNLOAD_FAILURE =
  "モデルを取得できませんでした。接続を確認して再取得してください。";

export function modelDownloadFailure(): string {
  return MODEL_DOWNLOAD_FAILURE;
}

interface SettingsState {
  settings: AppSettings;
  models: ModelInfo[];
  downloadProgress: ModelDownloadProgress | null;
  modelVerifying: boolean;
  permissions: {
    microphone: PermissionStatus["microphone"] | null;
    accessibility: boolean | null;
  };
  setupVisible: boolean;
  page: Page;
  ready: boolean;
  busy: boolean;
  message: { text: string; error: boolean } | null;
  setPage: (page: Page) => void;
  report: (text: string, error?: boolean) => void;
  refresh: () => Promise<void>;
  refreshModels: () => Promise<void>;
  checkPermissions: () => Promise<void>;
  initialize: () => Promise<void>;
  finishSetup: (skipped?: boolean) => void;
  change: (
    operation: () => Promise<Result<null, string> | void>,
  ) => Promise<boolean>;
}

let settingsRequest = 0;
let modelsRequest = 0;
let inputReady = false;
let initializingInput: Promise<void> | null = null;

export const useSettings = create<SettingsState>((set, get) => ({
  settings: {},
  models: [],
  downloadProgress: null,
  modelVerifying: false,
  permissions: { microphone: null, accessibility: null },
  setupVisible: false,
  page: "recognition",
  ready: !native,
  busy: false,
  message: null,
  setPage: (page) => set({ page }),
  report: (text, error = true) => set({ message: { text, error } }),
  refresh: async () => {
    if (!native) return;
    const request = ++settingsRequest;
    const settings = unwrap(await commands.getAppSettings());
    if (request === settingsRequest) set({ settings });
  },
  refreshModels: async () => {
    if (!native) return;
    const request = ++modelsRequest;
    const models = unwrap(await commands.getAvailableModels());
    if (request === modelsRequest) set({ models });
  },
  checkPermissions: async () => {
    if (!native) return;
    const { microphone, accessibility } = await commands.getPermissionStatus();
    set({ permissions: { microphone, accessibility } });
    if (!accessibility) inputReady = false;
    if (accessibility && !inputReady) {
      if (!initializingInput) {
        initializingInput = (async () => {
          unwrap(await commands.initializeEnigo());
          unwrap(await commands.initializeShortcuts());
          inputReady = true;
        })().finally(() => {
          initializingInput = null;
        });
      }
      await initializingInput;
    }
  },
  initialize: async () => {
    if (!native) return;
    const results = await Promise.allSettled([
      get().refresh(),
      get().refreshModels(),
      get().checkPermissions(),
    ]);
    if (results.some((result) => result.status === "rejected"))
      get().report(
        "設定の一部を読み込めませんでした。再読み込みしてください。",
      );
    const { permissions, models } = get();
    set({
      ready: true,
      setupVisible:
        permissions.microphone !== "granted" ||
        permissions.accessibility !== true ||
        !models[0]?.is_downloaded,
      page: "history",
    });
  },
  finishSetup: (skipped = false) => {
    const { settings, permissions, models } = get();
    if (
      !skipped &&
      (permissions.microphone !== "granted" ||
        permissions.accessibility !== true ||
        !models[0]?.is_downloaded)
    )
      return;
    set({
      setupVisible: false,
      page: "history",
      message: skipped
        ? null
        : {
            text: `押している間だけ録音: ${settings.bindings?.push_to_talk?.current_binding ?? "fn"} · ハンズフリー: ${settings.bindings?.hands_free?.current_binding ?? "fn+space"}${(settings.ptt_double_tap_hands_free ?? true) ? "（Push-to-Talk キーの 2 回押しでも開始）" : ""}`,
            error: false,
          },
    });
  },
  change: async (operation) => {
    if (!native || get().busy) return false;
    set({ busy: true, message: null });
    try {
      const result = await operation();
      if (result) unwrap(result);
      await get().refresh();
      return true;
    } catch {
      get().report(
        "変更を保存できませんでした。設定を確認して、もう一度お試しください。",
      );
      // A command can persist its setting before a subsequent operation fails.
      await get()
        .refresh()
        .catch(() => undefined);
      return false;
    } finally {
      set({ busy: false });
    }
  },
}));

export async function perform(
  operation: () => Promise<unknown>,
  failure: string | ((error: unknown) => string),
): Promise<boolean> {
  if (!native) return false;
  try {
    await operation();
    return true;
  } catch (error) {
    useSettings
      .getState()
      .report(typeof failure === "string" ? failure : failure(error));
    return false;
  }
}
