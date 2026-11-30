import { Check } from "lucide-react";
import { useEffect, useState } from "react";
import { commands, type AudioDevice } from "../bindings";

export function MicrophoneMenu({ onClose }: { onClose: () => void }) {
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let disposed = false;
    void Promise.allSettled([
      commands.getAvailableMicrophones(),
      commands.getSelectedMicrophone(),
    ]).then(([available, current]) => {
      if (disposed) return;
      if (available.status === "fulfilled" && available.value.status === "ok") {
        setDevices(
          available.value.data.filter((device) => device.index !== "default"),
        );
      } else {
        setError("マイクの一覧を取得できませんでした");
      }
      if (current.status === "fulfilled" && current.value.status === "ok") {
        setSelected(current.value.data);
      } else {
        setError("選択中のマイクを取得できませんでした");
      }
      setLoading(false);
    });
    return () => {
      disposed = true;
    };
  }, []);

  const select = async (value: string) => {
    if (saving) return;
    setSaving(true);
    setError("");
    try {
      const result = await commands.setSelectedMicrophone(value);
      if (result.status === "error") {
        setError("マイクを切り替えられませんでした");
      } else {
        setSelected(value);
        onClose();
      }
    } catch {
      setError("マイクを切り替えられませんでした");
    } finally {
      setSaving(false);
    }
  };

  const options = [
    { key: "default", name: "システムのデフォルト", value: "default" },
    ...devices.map((device) => ({
      key: device.index,
      name: device.name,
      // The command persists device names, not the enumeration IDs.
      value: device.name,
    })),
  ];

  return (
    <div aria-busy={loading || saving}>
      {options.map((option) => (
        <button
          type="button"
          role="menuitemradio"
          aria-checked={selected === option.value}
          key={option.key}
          tabIndex={-1}
          disabled={saving}
          onClick={() => void select(option.value)}
        >
          <span className="overlay-menu-item-label">{option.name}</span>
          {selected === option.value && <Check size={14} aria-hidden="true" />}
        </button>
      ))}
      {loading && <p className="overlay-menu-message">読み込み中…</p>}
      {error && (
        <p className="overlay-menu-message" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
