import { useEffect, useRef, useState } from "react";
import { Plus, Trash2 } from "lucide-react";
import { commands, type VocabularyEntry } from "../bindings";
import { Empty, Group } from "./shared";
import { useSettings } from "./store";

interface DraftEntry {
  id: number;
  written: string;
  readings: string;
}
function readings(value: string) {
  return [
    ...new Set(
      value
        .split(/[,、]/)
        .map((reading) => reading.trim())
        .filter(Boolean),
    ),
  ];
}
export function Vocabulary() {
  const { settings, change } = useSettings();
  const nextId = useRef(0);
  const [rows, setRows] = useState<DraftEntry[]>([]);
  const [dirty, setDirty] = useState(false);
  const [strength, setStrength] = useState(settings.vocabulary_strength ?? 2);
  useEffect(() => {
    if (!dirty)
      setRows(
        (settings.custom_vocabulary ?? []).map((entry) => ({
          id: nextId.current++,
          written: entry.written,
          readings: entry.readings.join(", "),
        })),
      );
  }, [settings.custom_vocabulary, dirty]);
  useEffect(
    () => setStrength(settings.vocabulary_strength ?? 2),
    [settings.vocabulary_strength],
  );
  const edit = (id: number, field: "written" | "readings", value: string) => {
    setDirty(true);
    setRows((items) =>
      items.map((item) =>
        item.id === id ? { ...item, [field]: value } : item,
      ),
    );
  };
  const invalid = rows.some((row) => !row.written.trim());
  const save = async () => {
    if (invalid) return;
    const entries: VocabularyEntry[] = rows.map((row) => ({
      written: row.written.trim(),
      readings: readings(row.readings),
    }));
    if (await change(() => commands.updateCustomVocabulary(entries)))
      setDirty(false);
  };
  const saveStrength = () => {
    if (strength !== (settings.vocabulary_strength ?? 2))
      void change(() => commands.changeVocabularyStrengthSetting(strength));
  };
  return (
    <div className="space-y-6">
      <Group label="表記と読み">
        {rows.length ? (
          <div className="overflow-x-auto">
            <table className="vocabulary-table">
              <thead>
                <tr>
                  <th scope="col">表記</th>
                  <th scope="col">読み</th>
                  <th scope="col">
                    <span className="sr-only">削除</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row, index) => (
                  <tr key={row.id}>
                    <td>
                      <input
                        aria-label={`${index + 1}行目の表記`}
                        aria-invalid={!row.written.trim()}
                        placeholder="Anthropic"
                        value={row.written}
                        onChange={(event) =>
                          edit(row.id, "written", event.target.value)
                        }
                      />
                      {!row.written.trim() && (
                        <p className="error-text mt-1">
                          表記を入力してください。
                        </p>
                      )}
                    </td>
                    <td>
                      <input
                        aria-label={`${index + 1}行目の読み（カンマ区切り）`}
                        placeholder="アンソロピック"
                        value={row.readings}
                        onChange={(event) =>
                          edit(row.id, "readings", event.target.value)
                        }
                      />
                      <div className="flex gap-1 flex-wrap mt-2">
                        {readings(row.readings).map((reading) => (
                          <span className="chip" key={reading}>
                            {reading}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td>
                      <button
                        className="icon-button danger"
                        aria-label={`${row.written || `${index + 1}行目`}を削除`}
                        onClick={() => {
                          setDirty(true);
                          setRows((items) =>
                            items.filter((item) => item.id !== row.id),
                          );
                        }}
                      >
                        <Trash2 size={14} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty title="よく使う言葉を登録しましょう。">
            <p>固有名詞や専門用語の認識を補助します。</p>
            <p className="mt-3">
              Anthropic <span className="accent">←</span> アンソロピック
            </p>
          </Empty>
        )}
        <div className="setting-row">
          <button
            onClick={() => {
              setDirty(true);
              setRows((items) => [
                ...items,
                { id: nextId.current++, written: "", readings: "" },
              ]);
            }}
          >
            <Plus size={14} />
            追加
          </button>
          <button
            className="primary"
            disabled={!dirty || invalid}
            onClick={() => void save()}
          >
            語彙を保存{dirty && <span aria-label="未保存"> •</span>}
          </button>
        </div>
      </Group>
      <p className="description">
        読みが複数ある場合は、カンマで区切って入力してください。
      </p>
      <Group label="認識への影響">
        <div className="p-4 space-y-4">
          <div className="flex justify-between items-center">
            <label htmlFor="vocabulary-strength">語彙の強さ</label>
            <output htmlFor="vocabulary-strength" className="mono accent">
              {strength.toFixed(1)}
            </output>
          </div>
          <input
            id="vocabulary-strength"
            type="range"
            min={0.5}
            max={5}
            step={0.1}
            value={strength}
            onChange={(event) => setStrength(Number(event.target.value))}
            onPointerUp={saveStrength}
            onKeyUp={saveStrength}
            onBlur={saveStrength}
          />
          <div className="description flex justify-between">
            <span>
              控えめ <span className="mono">0.5</span>
            </span>
            <span>
              強め <span className="mono">5.0</span>
            </span>
          </div>
          <p className="description">
            既定値は<span className="mono">2.0</span>
            です。強くしすぎると、登録した言葉へ誤って置き換わることがあります。
          </p>
        </div>
      </Group>
      {dirty && (
        <p className="description" role="status">
          変更はまだ保存されていません。「語彙を保存」で反映します。
        </p>
      )}
    </div>
  );
}
