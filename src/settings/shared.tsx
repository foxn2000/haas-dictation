import { useEffect, type ReactNode } from "react";
import type { UnlistenFn } from "@tauri-apps/api/event";
import { native, useSettings } from "./store";

export function Group({
  children,
  label,
}: {
  children: ReactNode;
  label?: string;
}) {
  return (
    <section className="space-y-2">
      {label && <h2 className="group-label">{label}</h2>}
      <div className="group">{children}</div>
    </section>
  );
}
export function Row({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children: ReactNode;
}) {
  return (
    <div className="setting-row">
      <div className="min-w-0 flex-1">
        <div>{title}</div>
        {description && <p className="description mt-1">{description}</p>}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}
export function Switch({
  checked,
  onChange,
  label,
  disabled = false,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      className="switch"
      role="switch"
      aria-label={label}
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onChange(!checked)}
    >
      <span />
    </button>
  );
}
export function Empty({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <p>{title}</p>
      {children && <div className="description mt-2">{children}</div>}
    </div>
  );
}
export function useSubscription(
  subscribe: () => Promise<UnlistenFn>,
  dependencies: React.DependencyList,
) {
  useEffect(() => {
    if (!native) return;
    let disposed = false;
    let stop: UnlistenFn | undefined;
    void subscribe()
      .then((unlisten) => {
        if (disposed) unlisten();
        else stop = unlisten;
      })
      .catch(() => {
        if (!disposed)
          useSettings
            .getState()
            .report(
              "状態の更新を受信できません。画面を再読み込みしてください。",
            );
      });
    return () => {
      disposed = true;
      stop?.();
    };
    // The caller supplies the subscription's dependencies.
  }, dependencies);
}
export function size(bytes: number) {
  return bytes >= 1_000_000_000
    ? `${(bytes / 1_000_000_000).toFixed(2)} GB`
    : `${(bytes / 1_000_000).toFixed(1)} MB`;
}
export function Keycaps({ combination }: { combination: string }) {
  const labels: Record<string, string> = {
    option: "⌥",
    alt: "⌥",
    command: "⌘",
    cmd: "⌘",
    super: "⌘",
    ctrl: "⌃",
    control: "⌃",
    shift: "⇧",
    escape: "esc",
    space: "space",
    fn: "fn",
  };
  return (
    <span className="inline-flex flex-wrap gap-1">
      {combination
        .split("+")
        .filter(Boolean)
        .map((key, index) => (
          <kbd key={`${key}-${index}`}>{labels[key.toLowerCase()] ?? key}</kbd>
        ))}
    </span>
  );
}
