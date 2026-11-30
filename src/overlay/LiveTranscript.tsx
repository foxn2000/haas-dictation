import { motion, useReducedMotion } from "motion/react";
import { useLayoutEffect, useRef, useState } from "react";
import type { StreamTextEvent } from "../bindings";

const LINE_HEIGHT = 19.5;
const MAX_HEIGHT = LINE_HEIGHT * 3;

export function LiveTranscript({
  committed,
  tentative,
  onHeightChange,
}: StreamTextEvent & { onHeightChange: (height: number) => void }) {
  const copy = useRef<HTMLDivElement>(null);
  const [height, setHeight] = useState(LINE_HEIGHT);
  const reducedMotion = useReducedMotion();

  useLayoutEffect(() => {
    const element = copy.current;
    if (!element) return;
    const measure = () => {
      const measured = element.getBoundingClientRect().height;
      setHeight(measured);
      onHeightChange(Math.max(LINE_HEIGHT, Math.min(MAX_HEIGHT, measured)));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [onHeightChange]);

  return (
    <div className="transcript-viewport" data-overflow={height > MAX_HEIGHT}>
      <motion.div
        ref={copy}
        className="transcript-copy"
        animate={{ y: -Math.max(0, height - MAX_HEIGHT) }}
        transition={
          reducedMotion
            ? { duration: 0 }
            : { type: "spring", bounce: 0, duration: 0.38 }
        }
      >
        {committed || tentative ? (
          <>
            <span className="transcript-committed">{committed}</span>
            <span className="transcript-tentative">{tentative}</span>
          </>
        ) : (
          <span className="transcript-placeholder">話してください…</span>
        )}
      </motion.div>
    </div>
  );
}
