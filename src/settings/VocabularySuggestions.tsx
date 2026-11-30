import { useEffect, useState } from "react";
import {
  commands,
  type VocabularyEntry,
  type VocabularySuggestion,
} from "../bindings";
import { Empty, Group } from "./shared";
import { native, perform, unwrap, useSettings } from "./store";

interface DraftSuggestion extends Omit<VocabularySuggestion, "readings"> {
  id: number;
  readings: string;
  selected: boolean;
}

function customProviderHost(baseUrl: string) {
  try {
    return new URL(baseUrl).hostname || "接続先未設定";
  } catch {
    return "接続先未設定";
  }
}

function cleanVocabularyField(value: string) {
  return value.replace(/[=,\r\n]/g, "").trim();
}

export function mergeVocabularySuggestions(
  current: VocabularyEntry[],
  suggestions: Pick<DraftSuggestion, "written" | "readings" | "replaces">[],
): VocabularyEntry[] {
  const entries = [...current];
  const replaced = new Set<number>();

  for (const suggestion of suggestions) {
    const written = cleanVocabularyField(suggestion.written);
    if (!written) throw new Error("選んだ候補の表記を入力してください。");

    const readings = [
      ...new Set(
        suggestion.readings
          .split(/[,、]/)
          .map(cleanVocabularyField)
          .filter(Boolean),
      ),
    ];
    const target = suggestion.replaces;
    const index =
      target === null
        ? -1
        : current.findIndex((entry) => entry.written === target);
    if (target !== null && (index === -1 || replaced.has(index)))
      throw new Error("修正する語彙が変わりました。履歴を再分析してください。");
    if (
      entries.some(
        (entry, i) =>
          i !== index && cleanVocabularyField(entry.written) === written,
      )
    )
      throw new Error(
        "同じ表記があります。選んだ候補の表記を確認してください。",
      );

    const entry = { written, readings };
    if (index === -1) {
      entries.push(entry);
    } else {
      entries[index] = entry;
      replaced.add(index);
    }
  }
  return entries;
}

export function VocabularySuggestions() {
  const { settings, busy, change, report } = useSettings();
  const profile = settings.rewrite_profiles?.correct;
  const provider = settings.post_process_providers?.find(
    (item) => item.id === profile?.provider_id,
  );
  const destination =
    provider?.id === "custom"
      ? customProviderHost(provider.base_url)
      : (provider?.label ?? "プロバイダ未設定");
  const [limit, setLimit] = useState(50);
  const [started, setStarted] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [rows, setRows] = useState<DraftSuggestion[] | null>(null);
  const selected = rows?.filter((row) => row.selected) ?? [];
  const invalid = selected.some((row) => !cleanVocabularyField(row.written));

  useEffect(() => {
    if (started === null) return;
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [started]);

  const analyze = async () => {
    if (started !== null) return;
    useSettings.setState({ message: null });
    setStarted(Date.now());
    setElapsed(0);
    try {
      await perform(async () => {
        const result = await commands.suggestVocabulary(limit);
        if (result.status === "error") {
          report(result.error);
          return;
        }
        setRows(
          result.data.map((suggestion, id) => ({
            ...suggestion,
            id,
            readings: suggestion.readings.join(", "),
            selected: true,
          })),
        );
      }, "履歴を分析できませんでした。もう一度お試しください。");
    } finally {
      setStarted(null);
    }
  };

  const edit = (
    id: number,
    patch: Partial<Pick<DraftSuggestion, "written" | "readings" | "selected">>,
  ) => {
    setRows(
      (items) =>
        items?.map((row) => (row.id === id ? { ...row, ...patch } : row)) ??
        null,
    );
  };

  const save = async () => {
    if (!selected.length || invalid) return;
    let mergeError: string | undefined;
    const saved = await change(async () => {
      const current = unwrap(await commands.getAppSettings());
      let entries: VocabularyEntry[];
      try {
        entries = mergeVocabularySuggestions(
          current.custom_vocabulary ?? [],
          selected,
        );
      } catch (error) {
        if (error instanceof Error) mergeError = error.message;
        throw error;
      }
      return commands.updateCustomVocabulary(entries);
    });
    if (mergeError) report(mergeError);
    if (saved) {
      setRows((items) => {
        const remaining = items?.filter((row) => !row.selected);
        return remaining?.length ? remaining : null;
      });
      report(
        `${selected.length}件の語彙を保存しました。「カスタム語彙」で確認できます。`,
        false,
      );
    }
  };

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <p>
          音声認識と書き換え後の文章を比べて、誤認識された固有名詞や技術用語を探します。候補の表記と読みを確認してから保存してください。
        </p>
        <p className="description break-words">
          履歴の抜粋と登録済みのカスタム語彙（表記と読み）を、部分校正プロファイルの
          {provider?.id === "apple_intelligence" ? (
            <> {destination} で分析します。</>
          ) : (
            <>
              接続先（{destination}／{profile?.model.trim() || "モデル未設定"}
              ）へ送信します。
            </>
          )}
        </p>
      </div>
      <Group>
        <div className="setting-row flex-wrap">
          <div className="flex items-center gap-2">
            <label htmlFor="vocabulary-history-limit">対象件数</label>
            <select
              id="vocabulary-history-limit"
              disabled={started !== null}
              value={limit}
              onChange={(event) => setLimit(Number(event.target.value))}
            >
              {[20, 50, 100].map((count) => (
                <option key={count} value={count}>
                  直近 {count} 件
                </option>
              ))}
            </select>
          </div>
          <div className="flex items-center gap-3">
            {started !== null && (
              <span className="description" role="timer">
                分析中（{elapsed}秒）
              </span>
            )}
            <button
              className="primary"
              disabled={!native || busy || started !== null}
              onClick={() => void analyze()}
            >
              履歴から分析
            </button>
          </div>
        </div>
      </Group>
      {rows?.length === 0 && (
        <Empty title="語彙の候補は見つかりませんでした。" />
      )}
      {!!rows?.length && (
        <Group label="語彙の候補">
          {rows.map((row, index) => (
            <div key={row.id} className="space-y-3 p-4">
              <div className="flex flex-wrap items-center gap-2">
                <label className="flex items-center gap-2 break-all">
                  <input
                    type="checkbox"
                    checked={row.selected}
                    onChange={(event) =>
                      edit(row.id, { selected: event.target.checked })
                    }
                  />
                  {row.written || `${index + 1}件目の候補`}
                </label>
                {row.replaces !== null && (
                  <span className="chip">既存を修正</span>
                )}
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <label className="grid min-w-0 gap-1">
                  <span className="description">表記</span>
                  <input
                    className="min-w-0"
                    aria-invalid={
                      row.selected && !cleanVocabularyField(row.written)
                    }
                    value={row.written}
                    onChange={(event) =>
                      edit(row.id, { written: event.target.value })
                    }
                  />
                </label>
                <label className="grid min-w-0 gap-1">
                  <span className="description">読み（カンマ区切り）</span>
                  <input
                    className="min-w-0"
                    value={row.readings}
                    onChange={(event) =>
                      edit(row.id, { readings: event.target.value })
                    }
                  />
                </label>
              </div>
              <div className="description space-y-1 break-words">
                <p>
                  {row.heard.join("、")} <span className="accent">→</span>{" "}
                  {row.written}
                </p>
                <p>{row.reason}</p>
              </div>
            </div>
          ))}
          <div className="setting-row">
            <span className="description">{selected.length}件を選択中</span>
            <button
              className="primary"
              disabled={!selected.length || invalid || busy || started !== null}
              onClick={() => void save()}
            >
              選んだ語彙を追加
            </button>
          </div>
        </Group>
      )}
    </div>
  );
}
