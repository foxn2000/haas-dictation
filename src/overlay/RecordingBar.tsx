import { isTauri } from "@tauri-apps/api/core";
import { Mic } from "lucide-react";
import {
  AnimatePresence,
  motion,
  useAnimationControls,
  useMotionValue,
  useReducedMotion,
} from "motion/react";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { commands, type OverlayPhase } from "../bindings";
import { LiveTranscript } from "./LiveTranscript";
import { MicrophoneMenu } from "./MicrophoneMenu";
import { OverlayMenu } from "./OverlayMenu";
import { connectOverlay, useOverlayState } from "./overlayState";
import { REWRITE_MODES, RewriteMenu } from "./RewriteMenu";
import { Waveform } from "./Waveform";

type MenuId = "rewrite-menu" | "microphone-menu";
type MenuSession = { id: MenuId };

const SPRING = { type: "spring", bounce: 0, duration: 0.38 } as const;
const STATUS_LABELS: Record<OverlayPhase, string> = {
  idle: "録音を開始",
  recording: "録音中",
  transcribing: "文字起こし中",
  processing: "文章を書き換え中",
  error: "認識に失敗しました",
};

export function RecordingBar() {
  const { overlay, transcript, rewriteMode } = useOverlayState();
  const phase = overlay.state;
  const recording = phase === "recording";
  const { icon: RewriteIcon, label: rewriteLabel } = REWRITE_MODES[rewriteMode];
  const [hovered, setHovered] = useState(false);
  const [openMenu, setOpenMenu] = useState<MenuSession | null>(null);
  const activeMenu = recording ? openMenu : null;
  const activeMenuRef = useRef(activeMenu);
  const [textHeight, setTextHeight] = useState(19.5);
  const [errorWidth, setErrorWidth] = useState(146);
  const shapeRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const rewriteRef = useRef<HTMLButtonElement>(null);
  const micRef = useRef<HTMLButtonElement>(null);
  const errorMeasure = useRef<HTMLSpanElement>(null);
  const pendingStart = useRef(false);
  const lastHitRect = useRef("");
  const shape = useAnimationControls();
  const contentOpacity = useMotionValue(0);
  const reducedMotion = useReducedMotion();
  const message = overlay.message || "認識に失敗しました";
  // 14 px top/bottom text padding, 1 px divider, 48 px controls, 2 px border.
  const cardHeight = textHeight + 79;
  const width = recording
    ? 440
    : phase === "idle"
      ? hovered
        ? 88
        : 72
      : phase === "error"
        ? errorWidth
        : 120;
  const height = recording
    ? cardHeight
    : phase === "idle"
      ? hovered
        ? 8
        : 6
      : phase === "error"
        ? 28
        : 8;
  const radius = recording ? 20 : phase === "error" ? 14 : height / 2;
  const background =
    phase === "idle" ? "rgba(0, 0, 0, 0.78)" : "rgba(10, 10, 11, 0.96)";
  const border =
    phase === "idle"
      ? "rgba(255, 255, 255, 0.16)"
      : "rgba(255, 255, 255, 0.08)";
  const shadow = recording
    ? "0px 12px 40px rgba(0, 0, 0, 0.35)"
    : "0px 0px 0px rgba(0, 0, 0, 0)";

  useEffect(connectOverlay, []);

  const reportHitRect = useCallback(() => {
    const element = shapeRef.current;
    if (!element || !isTauri()) return;
    const rect = element.getBoundingClientRect();
    const slack = useOverlayState.getState().overlay.state === "idle" ? 6 : 0;
    let left = rect.left - slack;
    let top = rect.top - slack;
    let right = rect.right + slack;
    let bottom = rect.bottom + slack;
    const panel = menuRef.current;
    const menu =
      panel?.getAttribute("aria-hidden") === "false"
        ? panel.getBoundingClientRect()
        : undefined;
    if (menu) {
      left = Math.min(left, menu.left);
      top = Math.min(top, menu.top);
      right = Math.max(right, menu.right);
      bottom = Math.max(bottom, menu.bottom);
    }
    left = Math.max(0, left);
    top = Math.max(0, top);
    right = Math.min(window.innerWidth, right);
    bottom = Math.min(window.innerHeight, bottom);
    // DOM rects are already window-relative logical px; never multiply by DPR.
    const values = [
      left,
      top,
      Math.max(0, right - left),
      Math.max(0, bottom - top),
    ] as const;
    const key = values.map((value) => value.toFixed(2)).join(",");
    if (key === lastHitRect.current) return;
    lastHitRect.current = key;
    void commands
      .overlaySetHitRect(...values)
      .then((result) => {
        if (result.status === "error") lastHitRect.current = "";
      })
      .catch(() => {
        lastHitRect.current = "";
      });
  }, []);

  useLayoutEffect(() => {
    const observer = new ResizeObserver(reportHitRect);
    if (shapeRef.current) observer.observe(shapeRef.current);
    if (menuRef.current) observer.observe(menuRef.current);
    reportHitRect();
    window.addEventListener("resize", reportHitRect);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", reportHitRect);
    };
  }, [activeMenu, phase, reportHitRect]);

  useLayoutEffect(() => {
    const measure = () => {
      if (errorMeasure.current) {
        setErrorWidth(
          Math.min(
            480,
            Math.ceil(errorMeasure.current.getBoundingClientRect().width) + 26,
          ),
        );
      }
    };
    measure();
    const observer = new ResizeObserver(measure);
    if (errorMeasure.current) observer.observe(errorMeasure.current);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    let cancelled = false;
    const target = {
      width,
      height,
      borderRadius: radius,
      backgroundColor: background,
      borderColor: border,
      boxShadow: shadow,
    };
    if (reducedMotion) {
      // Resize only while invisible: a 150 ms crossfade without spatial motion.
      void (async () => {
        await shape.start({ opacity: 0, transition: { duration: 0.075 } });
        if (cancelled) return;
        shape.set(target);
        await shape.start({ opacity: 1, transition: { duration: 0.075 } });
        if (!cancelled) reportHitRect();
      })();
    } else {
      void shape.start({
        ...target,
        opacity: 1,
        transition: {
          ...SPRING,
          delay: !recording && contentOpacity.get() > 0 ? 0.1 : 0,
        },
      });
    }
    return () => {
      cancelled = true;
      shape.stop();
    };
  }, [
    width,
    height,
    radius,
    background,
    border,
    shadow,
    recording,
    reducedMotion,
    shape,
    contentOpacity,
    reportHitRect,
  ]);

  const closeMenu = useCallback((menu: MenuSession, restoreFocus: boolean) => {
    setOpenMenu((current) => (current === menu ? null : current));
    if (restoreFocus && activeMenuRef.current === menu) {
      const trigger = menu.id === "rewrite-menu" ? rewriteRef : micRef;
      trigger.current?.focus({ preventScroll: true });
    }
  }, []);

  const toggleMenu = (id: MenuId) => {
    if (activeMenu?.id === id) closeMenu(activeMenu, true);
    else setOpenMenu({ id });
  };

  useLayoutEffect(() => {
    activeMenuRef.current = activeMenu;
  }, [activeMenu]);

  useEffect(() => {
    if (!recording) {
      setOpenMenu(null);
      setHovered(false);
    }
  }, [recording]);

  useEffect(() => {
    if (!activeMenu) return;
    const trigger = activeMenu.id === "rewrite-menu" ? rewriteRef : micRef;
    const outside = (event: PointerEvent) => {
      const target = event.target;
      if (
        target instanceof Node &&
        !menuRef.current?.contains(target) &&
        !trigger.current?.contains(target)
      ) {
        closeMenu(activeMenu, false);
      }
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeMenu(activeMenu, true);
      }
    };
    const blur = () => closeMenu(activeMenu, false);
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("keydown", escape);
    window.addEventListener("blur", blur);
    return () => {
      document.removeEventListener("pointerdown", outside, true);
      document.removeEventListener("keydown", escape);
      window.removeEventListener("blur", blur);
    };
  }, [activeMenu, closeMenu]);

  const start = async () => {
    if (phase !== "idle" || pendingStart.current) return;
    pendingStart.current = true;
    try {
      await commands.startHandsFreeRecording();
    } catch (error) {
      console.error("録音を開始できませんでした", error);
    } finally {
      pendingStart.current = false;
    }
  };

  return (
    <div className="overlay-anchor">
      <span ref={errorMeasure} className="error-measure" aria-hidden="true">
        {message}
      </span>
      <motion.div
        ref={shapeRef}
        className="recording-shape"
        initial={{ width: 72, height: 6, borderRadius: 3 }}
        animate={shape}
        onUpdate={reportHitRect}
        onAnimationComplete={reportHitRect}
      >
        <motion.div
          className="recording-content"
          style={{
            opacity: contentOpacity,
            pointerEvents: recording ? "auto" : "none",
          }}
          animate={{ opacity: recording ? 1 : 0 }}
          transition={
            reducedMotion
              ? { duration: 0.15 }
              : {
                  duration: recording ? 0.16 : 0.1,
                  delay: recording ? 0.06 : 0,
                }
          }
          aria-hidden={!recording}
        >
          <LiveTranscript {...transcript} onHeightChange={setTextHeight} />
          <div className="recording-divider" />
          <div className="recording-controls">
            <button
              ref={rewriteRef}
              className="overlay-control-button rewrite-button"
              type="button"
              aria-label={`書き換えモード: ${rewriteLabel}`}
              aria-haspopup="menu"
              aria-expanded={activeMenu?.id === "rewrite-menu"}
              aria-controls={
                activeMenu?.id === "rewrite-menu" ? activeMenu.id : undefined
              }
              data-rewrite-enabled={rewriteMode !== "off"}
              disabled={!recording}
              onClick={() => toggleMenu("rewrite-menu")}
            >
              <RewriteIcon size={18} strokeWidth={1.8} aria-hidden="true" />
            </button>
            <Waveform recording={recording} />
            <button
              ref={micRef}
              className="overlay-control-button microphone-button"
              type="button"
              aria-label="マイクを選択"
              aria-haspopup="menu"
              aria-expanded={activeMenu?.id === "microphone-menu"}
              aria-controls={
                activeMenu?.id === "microphone-menu" ? activeMenu.id : undefined
              }
              disabled={!recording}
              onClick={() => toggleMenu("microphone-menu")}
            >
              <Mic size={18} strokeWidth={1.8} aria-hidden="true" />
            </button>
          </div>
        </motion.div>
        <motion.div
          className="working-shimmer"
          initial={{ opacity: 0 }}
          data-processing={phase === "processing"}
          animate={{
            opacity: phase === "transcribing" || phase === "processing" ? 1 : 0,
          }}
          transition={{
            duration: reducedMotion ? 0.15 : 0.16,
            delay: recording ? 0 : 0.1,
          }}
          aria-hidden="true"
        />
        <motion.div
          className="error-message"
          initial={{ opacity: 0 }}
          animate={{ opacity: phase === "error" ? 1 : 0 }}
          transition={{
            duration: reducedMotion ? 0.15 : 0.16,
            delay: phase === "error" && !reducedMotion ? 0.06 : 0,
          }}
          aria-hidden={phase !== "error"}
        >
          {message}
        </motion.div>
      </motion.div>
      {phase === "idle" && (
        <button
          className="idle-hit-target"
          type="button"
          aria-label="録音を開始"
          onPointerEnter={() => setHovered(true)}
          onPointerLeave={() => setHovered(false)}
          onFocus={() => setHovered(true)}
          onBlur={() => setHovered(false)}
          onClick={() => void start()}
          onContextMenu={(event) => {
            event.preventDefault();
            void commands
              .showMainWindowCommand()
              .catch((error: unknown) =>
                console.error("設定を開けませんでした", error),
              );
          }}
        />
      )}
      <AnimatePresence onExitComplete={reportHitRect}>
        {activeMenu && (
          <OverlayMenu
            id={activeMenu.id}
            label={
              activeMenu.id === "rewrite-menu"
                ? "書き換えモード"
                : "マイクを選択"
            }
            side={activeMenu.id === "rewrite-menu" ? "left" : "right"}
            panelRef={menuRef}
            cardHeight={cardHeight}
            onGeometryChange={reportHitRect}
          >
            {activeMenu.id === "rewrite-menu" ? (
              <RewriteMenu
                selected={rewriteMode}
                onClose={() => closeMenu(activeMenu, true)}
              />
            ) : (
              <MicrophoneMenu onClose={() => closeMenu(activeMenu, true)} />
            )}
          </OverlayMenu>
        )}
      </AnimatePresence>
      <span className="visually-hidden" role="status" aria-live="polite">
        {phase === "error" ? message : STATUS_LABELS[phase]}
      </span>
    </div>
  );
}
