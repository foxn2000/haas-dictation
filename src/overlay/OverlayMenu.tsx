import { motion, useIsPresent, useReducedMotion } from "motion/react";
import {
  useLayoutEffect,
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
} from "react";

interface OverlayMenuProps {
  id: string;
  label: string;
  side: "left" | "right";
  panelRef: RefObject<HTMLDivElement>;
  cardHeight: number;
  onGeometryChange: () => void;
  children: ReactNode;
}

export function OverlayMenu({
  id,
  label,
  side,
  panelRef,
  cardHeight,
  onGeometryChange,
  children,
}: OverlayMenuProps) {
  const present = useIsPresent();
  const reducedMotion = useReducedMotion();

  useLayoutEffect(() => {
    if (!present) return;
    const panel = panelRef.current;
    const item =
      panel?.querySelector<HTMLButtonElement>('[aria-checked="true"]') ??
      panel?.querySelector<HTMLButtonElement>("button");
    item?.focus({ preventScroll: true });
  }, [id, panelRef, present]);

  const navigate = (event: KeyboardEvent<HTMLDivElement>) => {
    const { key } = event;
    if (!present || !["ArrowDown", "ArrowUp", "Home", "End"].includes(key)) {
      return;
    }
    event.preventDefault();
    const items = Array.from(
      event.currentTarget.querySelectorAll<HTMLButtonElement>(
        '[role="menuitemradio"]:not(:disabled)',
      ),
    );
    if (!items.length) return;
    const current = items.indexOf(document.activeElement as HTMLButtonElement);
    const next =
      key === "Home" || (current < 0 && key === "ArrowDown")
        ? 0
        : key === "End" || current < 0
          ? items.length - 1
          : (current + (key === "ArrowDown" ? 1 : -1) + items.length) %
            items.length;
    items[next]?.focus();
  };

  return (
    <motion.div
      id={id}
      ref={panelRef}
      className="overlay-menu"
      data-side={side}
      role="menu"
      aria-label={label}
      aria-hidden={!present}
      initial={{ opacity: 0, scaleY: reducedMotion ? 1 : 0.96 }}
      animate={{ opacity: 1, scaleY: 1 }}
      exit={{ opacity: 0, scaleY: reducedMotion ? 1 : 0.96 }}
      transition={
        reducedMotion
          ? { duration: 0.15 }
          : { type: "spring", bounce: 0, duration: 0.38 }
      }
      style={{
        maxHeight: `calc(100vh - ${cardHeight}px - 16px)`,
        transformOrigin:
          side === "left" ? "20px bottom" : "calc(100% - 20px) bottom",
        pointerEvents: present ? undefined : "none",
      }}
      onUpdate={onGeometryChange}
      onAnimationComplete={onGeometryChange}
      onKeyDown={navigate}
    >
      {children}
    </motion.div>
  );
}
