import { useEffect, useRef, useState } from "react";
import { convertFileSrc } from "@tauri-apps/api/core";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";
import {
  ChevronRight,
  Copy,
  Pause,
  Play,
  RefreshCw,
  Search,
  Star,
  Trash2,
} from "lucide-react";
import {
  commands,
  events,
  type HistoryEntry,
  type HistoryUpdatePayload,
  type TranscriptionJobStatus,
} from "../bindings";
import { Empty, Group, Row, useSubscription } from "./shared";
import { native, perform, unwrap, useSettings } from "./store";

function applyUpdate(
  entries: HistoryEntry[],
  update: HistoryUpdatePayload,
): HistoryEntry[] {
  if (update.action === "deleted")
    return entries.filter((entry) => entry.id !== update.id);
  if (update.action === "toggled")
    return entries.map((entry) =>
      entry.id === update.id ? { ...entry, saved: !entry.saved } : entry,
    );
  return [
    ...entries.filter((entry) => entry.id !== update.entry.id),
    update.entry,
  ].sort((a, b) => b.id - a.id);
}
const retentionValues: Record<string, string> = {
  never: "never",
  preserve_limit: "preserve_limit",
  days_3: "days3",
  weeks_2: "weeks2",
  months_3: "months3",
};

export function History() {
  const { settings, change, setPage } = useSettings();
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(native);
  const [failed, setFailed] = useState(false);
  const [playing, setPlaying] = useState<number | null>(null);
  const [jobs, setJobs] = useState<Record<number, TranscriptionJobStatus>>({});
  const [limit, setLimit] = useState(String(settings.history_limit ?? 100));
  const updates = useRef(0);
  const request = useRef(0);
  const alive = useRef(true);
  const searchMode = query.trim().length > 0;
  const load = async (cursor: number | null = null) => {
    if (!native) return;
    const token = ++request.current;
    const revision = updates.current;
    setLoading(true);
    setFailed(false);
    try {
      const page = unwrap(
        await commands.getHistoryEntries(cursor, searchMode ? null : 30),
      );
      if (token !== request.current || !alive.current) return;
      // A toggle event has no authoritative saved value. If it overlaps a
      // read, read again rather than toggling an already-updated snapshot.
      if (revision !== updates.current) {
        void load(cursor);
        return;
      }
      setEntries((previous) =>
        cursor === null
          ? page.entries
          : [
              ...previous,
              ...page.entries.filter(
                (entry) => !previous.some((item) => item.id === entry.id),
              ),
            ],
      );
      setHasMore(page.has_more);
    } catch {
      if (token === request.current && alive.current) setFailed(true);
    } finally {
      if (token === request.current) {
        if (alive.current) setLoading(false);
      }
    }
  };
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      ++request.current;
    };
  }, []);
  useEffect(() => {
    void load();
  }, [searchMode]);
  useEffect(
    () => setLimit(String(settings.history_limit ?? 100)),
    [settings.history_limit],
  );
  useEffect(() => {
    const receive = (event: Event) => {
      const { detail } = event as CustomEvent<HistoryUpdatePayload>;
      ++updates.current;
      setEntries((previous) => applyUpdate(previous, detail));
    };
    window.addEventListener("history-update-payload", receive);
    return () => window.removeEventListener("history-update-payload", receive);
  }, []);
  useSubscription(
    () =>
      events.transcriptionJob.listen(({ payload }) => {
        setJobs((previous) => ({
          ...previous,
          [payload.entry_id]: payload.status,
        }));
      }),
    [],
  );
  const normalized = query.trim().toLocaleLowerCase("ja");
  const visible = entries.filter((entry) =>
    `${entry.transcription_text}\n${entry.post_processed_text ?? ""}\n${entry.source_name ?? ""}`
      .toLocaleLowerCase("ja")
      .includes(normalized),
  );
  const groups = new Map<string, HistoryEntry[]>();
  for (const entry of visible) {
    const day = new Date(entry.timestamp * 1000).toLocaleDateString("ja-JP", {
      year: "numeric",
      month: "long",
      day: "numeric",
      weekday: "short",
    });
    groups.set(day, [...(groups.get(day) ?? []), entry]);
  }
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-3 description">
          <span>フォーカス {settings.focus_enabled ? "オン" : "オフ"}</span>
          <span>
            フィラー除去{" "}
            {settings.native_filler_removal_enabled ? "オン" : "オフ"}
          </span>
        </div>
        <button onClick={() => setPage("recognition")}>
          音声認識の設定
          <ChevronRight size={13} />
        </button>
      </div>
      <div className="search-field">
        <Search size={16} />
        <input
          aria-label="履歴を検索"
          type="search"
          placeholder="履歴を検索"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </div>
      <Group label="保存と保持">
        <Row
          title="履歴の保存件数"
          description="星を付けた履歴は自動削除されません。"
        >
          <form
            className="flex items-center gap-2"
            onSubmit={(event) => {
              event.preventDefault();
              if (
                /^\d+$/.test(limit) &&
                Number(limit) > 0 &&
                Number.isSafeInteger(Number(limit))
              )
                void change(() =>
                  commands.updateHistoryLimit(Number(limit)),
                ).then((success) => {
                  if (success) void load();
                });
            }}
          >
            <input
              className="mono count-input"
              aria-label="履歴の保存件数"
              type="number"
              min={1}
              step={1}
              required
              value={limit}
              onChange={(event) => setLimit(event.target.value)}
            />
            <span className="description">件</span>
            <button
              type="submit"
              disabled={Number(limit) === settings.history_limit}
            >
              保存
            </button>
          </form>
        </Row>
        <Row
          title="録音の保持期間"
          description="ファイルから入力した履歴は保存件数に含まれず、期間を指定すると録音の履歴と同じように自動削除されます。"
        >
          <select
            aria-label="録音の保持期間"
            value={
              retentionValues[
                settings.recording_retention_period ?? "preserve_limit"
              ]
            }
            onChange={(event) =>
              void change(() =>
                commands.updateRecordingRetentionPeriod(event.target.value),
              ).then((success) => {
                if (success) void load();
              })
            }
          >
            <option value="never">録音と文字起こしを保持しない</option>
            <option value="preserve_limit">履歴と同じ期間</option>
            <option value="days3">3日間</option>
            <option value="weeks2">2週間</option>
            <option value="months3">3か月間</option>
          </select>
        </Row>
      </Group>
      {failed && (
        <div className="confirmation" role="alert">
          <p>履歴を読み込めませんでした。</p>
          <button className="mt-3" onClick={() => void load()}>
            再読み込み
          </button>
        </div>
      )}
      {!failed && visible.length === 0 && (
        <Group>
          <Empty
            title={
              loading
                ? "履歴を読み込んでいます…"
                : query
                  ? "一致する履歴はありません。"
                  : "まだ履歴がありません。"
            }
          >
            {!query &&
              !loading &&
              "録音が完了すると、ここに確定テキストが表示されます。"}
          </Empty>
        </Group>
      )}
      {[...groups].map(([day, items]) => (
        <Group key={day} label={day}>
          {items.map((entry) => (
            <HistoryItem
              key={entry.id}
              entry={entry}
              playing={playing === entry.id}
              setPlaying={(value) => setPlaying(value ? entry.id : null)}
              job={jobs[entry.id]}
            />
          ))}
        </Group>
      ))}
      {hasMore && !searchMode && (
        <div className="flex justify-center">
          <button
            disabled={loading}
            onClick={() => void load(entries[entries.length - 1]?.id ?? null)}
          >
            {loading ? "読み込み中…" : "さらに読み込む"}
          </button>
        </div>
      )}
      {loading && visible.length > 0 && (
        <p className="description" role="status">
          履歴を読み込んでいます…
        </p>
      )}
    </div>
  );
}

function HistoryItem({
  entry,
  playing,
  setPlaying,
  job,
}: {
  entry: HistoryEntry;
  playing: boolean;
  setPlaying: (value: boolean) => void;
  job?: TranscriptionJobStatus;
}) {
  const [original, setOriginal] = useState(false);
  const [source, setSource] = useState<string>();
  const [duration, setDuration] = useState<number | null>(null);
  const [missingAudio, setMissingAudio] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [busy, setBusy] = useState(false);
  const audio = useRef<HTMLAudioElement>(null);
  const element = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!native || !element.current) return;
    let cancelled = false;
    const observer = new IntersectionObserver(
      (records) => {
        if (!records.some((record) => record.isIntersecting)) return;
        observer.disconnect();
        void commands
          .getAudioFilePath(entry.file_name)
          .then(unwrap)
          .then((path) => {
            if (!cancelled) setSource(convertFileSrc(path));
          })
          .catch(() => {
            if (!cancelled) setMissingAudio(true);
          });
      },
      { rootMargin: "100px" },
    );
    observer.observe(element.current);
    return () => {
      cancelled = true;
      observer.disconnect();
    };
  }, [entry.file_name]);
  useEffect(() => {
    if (!playing) audio.current?.pause();
    else if (audio.current)
      void audio.current.play().catch(() => {
        setPlaying(false);
        useSettings
          .getState()
          .report(
            "音声を再生できませんでした。録音が保持されているか確認してください。",
          );
      });
  }, [playing]);
  const text = original
    ? entry.transcription_text
    : (entry.post_processed_text ?? entry.transcription_text);
  const act = async (operation: () => Promise<unknown>, failure: string) => {
    setBusy(true);
    await perform(operation, failure);
    setBusy(false);
  };
  const jobActive = job?.state === "queued" || job?.state === "running";
  return (
    <article className="history-item" ref={element}>
      <div className="flex items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2 description">
          <time
            className="mono"
            dateTime={new Date(entry.timestamp * 1000).toISOString()}
          >
            {new Date(entry.timestamp * 1000).toLocaleTimeString("ja-JP", {
              hour: "2-digit",
              minute: "2-digit",
              hour12: false,
            })}
          </time>
          <span>·</span>
          <span className="mono" title="録音長">
            {duration !== null
              ? `${duration.toFixed(1)} 秒`
              : missingAudio
                ? "録音なし"
                : "— 秒"}
          </span>
          {entry.source_name && (
            <span className="truncate max-w-36" title={entry.source_name}>
              {entry.source_name}
            </span>
          )}
        </div>
        {entry.post_processed_text !== null && (
          <div className="segments compact" aria-label="履歴のテキスト表示">
            <button aria-pressed={!original} onClick={() => setOriginal(false)}>
              書き換え後
            </button>
            <button aria-pressed={original} onClick={() => setOriginal(true)}>
              元のテキスト
            </button>
          </div>
        )}
      </div>
      <p className="history-text">{text || "（テキストなし）"}</p>
      {source && (
        <audio
          ref={audio}
          preload="metadata"
          src={source}
          onLoadedMetadata={() => {
            const value = audio.current?.duration;
            if (value && Number.isFinite(value)) setDuration(value);
          }}
          onError={() => {
            setMissingAudio(true);
            setDuration(null);
            if (playing) setPlaying(false);
          }}
          onEnded={() => setPlaying(false)}
        />
      )}
      <div className="flex justify-between gap-2 mt-4 items-center">
        <div className="flex gap-1">
          <button
            className="icon-button"
            aria-label="テキストをコピー"
            title="コピー"
            onClick={() =>
              void perform(async () => {
                await writeText(text);
                useSettings.getState().report("コピーしました。", false);
              }, "テキストをコピーできませんでした。テキストを選択してコピーしてください。")
            }
          >
            <Copy size={15} />
          </button>
          <button
            className="icon-button"
            aria-label={playing ? "再生を一時停止" : "録音を再生"}
            title={playing ? "一時停止" : "再生"}
            disabled={!source || missingAudio}
            onClick={() => setPlaying(!playing)}
          >
            {playing ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button
            className="icon-button"
            aria-label="再認識"
            title="再認識"
            disabled={busy || missingAudio || jobActive}
            onClick={() =>
              void act(
                () => commands.retryHistoryEntryTranscription(entry.id),
                "再認識を開始できませんでした。",
              )
            }
          >
            <RefreshCw size={15} className={jobActive ? "spin" : ""} />
          </button>
        </div>
        <div className="flex gap-1">
          <button
            className={`icon-button ${entry.saved ? "accent" : ""}`}
            aria-label={entry.saved ? "保存を解除" : "履歴を保存"}
            title={entry.saved ? "保存を解除" : "保存"}
            aria-pressed={entry.saved}
            disabled={busy}
            onClick={() =>
              void act(
                async () =>
                  unwrap(await commands.toggleHistoryEntrySaved(entry.id)),
                "履歴の保存状態を変更できませんでした。",
              )
            }
          >
            <Star size={15} fill={entry.saved ? "currentColor" : "none"} />
          </button>
          <button
            className="icon-button danger"
            aria-label="履歴を削除"
            title="削除"
            disabled={busy}
            onClick={() => setConfirmDelete(true)}
          >
            <Trash2 size={15} />
          </button>
        </div>
      </div>
      {job && job.state !== "finished" && (
        <p
          className={`description mt-2 ${job.state === "failed" ? "error-text" : ""}`}
          role="status"
        >
          {job.state === "queued" ? (
            "再認識を待っています…"
          ) : job.state === "running" ? (
            <>
              再認識中 <span className="mono">{job.percent.toFixed(0)}%</span>
            </>
          ) : (
            "再認識に失敗しました。録音とモデルの状態を確認してください。"
          )}
        </p>
      )}
      {confirmDelete && (
        <div className="confirmation mt-3">
          <p>この履歴と録音を削除しますか？</p>
          <div className="flex gap-2 justify-end mt-3">
            <button onClick={() => setConfirmDelete(false)}>戻る</button>
            <button
              className="danger"
              disabled={busy}
              onClick={() =>
                void act(
                  async () =>
                    unwrap(await commands.deleteHistoryEntry(entry.id)),
                  "履歴を削除できませんでした。",
                )
              }
            >
              削除する
            </button>
          </div>
        </div>
      )}
    </article>
  );
}
