import { Check, Sparkles, SpellCheck, Type } from "lucide-react";
import { useState } from "react";
import { commands, type RewriteMode } from "../bindings";

const MODES = ["off", "correct", "restructure"] as const;

export const REWRITE_MODES = {
  off: { label: "書き換えなし", icon: Type, description: "" },
  correct: {
    label: "部分校正",
    icon: SpellCheck,
    description: "誤認識だけを直す",
  },
  restructure: {
    label: "再構築",
    icon: Sparkles,
    description: "プロンプトに整える",
  },
};

interface RewriteMenuProps {
  selected: RewriteMode;
  onClose: () => void;
}

export function RewriteMenu({ selected, onClose }: RewriteMenuProps) {
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  const select = async (mode: RewriteMode) => {
    if (saving) return;
    setSaving(true);
    setError("");
    try {
      const result = await commands.setRewriteMode(mode);
      if (result.status === "error") {
        setError("書き換えモードを切り替えられませんでした");
      } else {
        onClose();
      }
    } catch {
      setError("書き換えモードを切り替えられませんでした");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div aria-busy={saving}>
      {MODES.map((mode) => {
        const { label, description } = REWRITE_MODES[mode];
        return (
          <button
            key={mode}
            type="button"
            role="menuitemradio"
            aria-checked={selected === mode}
            aria-disabled={saving}
            tabIndex={-1}
            onClick={() => void select(mode)}
          >
            <span className="overlay-menu-item-label">
              {label}
              {description && (
                <span className="overlay-menu-item-description">
                  {description}
                </span>
              )}
            </span>
            {selected === mode && <Check size={14} aria-hidden="true" />}
          </button>
        );
      })}
      {error && (
        <p className="overlay-menu-message" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
