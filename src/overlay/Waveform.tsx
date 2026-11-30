import { isTauri } from "@tauri-apps/api/core";
import { useEffect, useRef } from "react";
import { events, type MicLevel } from "../bindings";

const BAR_COUNT = 23;
const MAX_HEIGHT = 24;
const MIN_HEIGHT = 4;

export function Waveform({ recording }: { recording: boolean }) {
  const bars = useRef<(HTMLSpanElement | null)[]>([]);

  useEffect(() => {
    if (!recording) return;
    let disposed = false;
    let levels: MicLevel = [];
    let unlisten: (() => void) | undefined;
    let receivedAt = 0;
    const heights = Array<number>(BAR_COUNT).fill(MIN_HEIGHT);
    let previousTime = performance.now();
    let frame = 0;

    if (isTauri()) {
      void events.micLevel
        .listen(({ payload }) => {
          if (disposed) return;
          levels = payload;
          receivedAt = performance.now();
        })
        .then(
          (stop) => {
            if (disposed) stop();
            else unlisten = stop;
          },
          (error: unknown) =>
            console.error("音声レベルを取得できませんでした", error),
        );
    }

    const draw = (time: number) => {
      const elapsed = Math.min(time - previousTime, 64);
      previousTime = time;
      for (let index = 0; index < BAR_COUNT; index += 1) {
        // Resample the 16 buckets over a mirrored half-wave: both sides match.
        const position =
          (1 - Math.abs(index - 11) / 11) * Math.max(0, levels.length - 1);
        const lower = Math.floor(position);
        const fraction = position - lower;
        const sample =
          (levels[lower] ?? 0) * (1 - fraction) +
          (levels[Math.min(lower + 1, levels.length - 1)] ?? 0) * fraction;
        const level =
          time - receivedAt < 250 && Number.isFinite(sample)
            ? Math.min(1, Math.max(0, sample))
            : 0;
        const target = MIN_HEIGHT + level * (MAX_HEIGHT - MIN_HEIGHT);
        const response = target > heights[index] ? 60 : 180;
        heights[index] +=
          (target - heights[index]) * (1 - Math.exp(-elapsed / response));
        const bar = bars.current[index];
        if (bar) bar.style.transform = `scaleY(${heights[index] / MAX_HEIGHT})`;
      }
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);

    return () => {
      disposed = true;
      unlisten?.();
      cancelAnimationFrame(frame);
      for (const bar of bars.current) {
        if (bar) bar.style.transform = `scaleY(${MIN_HEIGHT / MAX_HEIGHT})`;
      }
    };
  }, [recording]);

  return (
    <div className="waveform" aria-hidden="true">
      {Array.from({ length: BAR_COUNT }, (_, index) => (
        <span
          className="waveform-bar"
          key={index}
          ref={(element) => {
            bars.current[index] = element;
          }}
        />
      ))}
    </div>
  );
}
