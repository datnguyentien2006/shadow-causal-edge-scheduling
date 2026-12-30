import { useEffect, useRef, useState, type MouseEvent as ReactMouseEvent } from 'react';
import type {
  DemoMode,
  ObserverView,
  StageNodeView,
  StageSnapshot,
} from '../hooks/useSimulationController';
import { useLocale } from '../i18n/LocaleContext';
import type { TranslationKey } from '../i18n/translations';

export interface ArbitrationStageProps {
  snapshot: StageSnapshot;
  observerView: ObserverView;
  mode: DemoMode;
  onToggleNodeOutage?: (nodeIndex: number) => void;
  playing: boolean;
  parityDiff: number | null;
}

interface Particle {
  kind: 'fresh' | 'back';
  t: number;
  speed: number;
  lane: number;
  nodeIdx: number;
  size: number;
}

interface Spark {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
}

interface HitRect {
  nodeId: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

interface NodeCenter {
  x: number;
  y: number;
}

interface HoverInfo {
  nodeId: number;
  x: number;
  y: number;
}

interface ViewState {
  snapshot: StageSnapshot;
  observerView: ObserverView;
  playing: boolean;
  t: (key: TranslationKey, params?: Record<string, string | number>) => string;
  td: (text: string, params?: Record<string, string | number>) => string;
  reducedMotion: boolean;
}

interface Palette {
  fresh: string;
  back: string;
  trust: string;
  rpq: string;
  danger: string;
  text: string;
  sub: string;
  panel: string;
  border: string;
  grid: string;
}

const DARK_PALETTE: Palette = {
  fresh: '#38BDF8',
  back: '#FBBF24',
  trust: '#34D399',
  rpq: '#818CF8',
  danger: '#FB7185',
  text: '#E2E8F0',
  sub: '#94A3B8',
  panel: 'rgba(17,24,39,0.72)',
  border: '#1E293B',
  grid: 'rgba(148,163,184,0.09)',
};

const LIGHT_PALETTE: Palette = {
  fresh: '#0284C7',
  back: '#D97706',
  trust: '#059669',
  rpq: '#6366F1',
  danger: '#E11D48',
  text: '#0F172A',
  sub: '#64748B',
  panel: 'rgba(255,255,255,0.80)',
  border: '#CBD5E1',
  grid: 'rgba(100,116,139,0.10)',
};

function clamp(value: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, value));
}

function hexToRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function withAlpha(hex: string, alpha: number): string {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${alpha})`;
}

function mixRgba(a: string, b: string, t: number, alpha: number): string {
  const ca = hexToRgb(a);
  const cb = hexToRgb(b);
  const r = Math.round(ca[0] + (cb[0] - ca[0]) * t);
  const g = Math.round(ca[1] + (cb[1] - ca[1]) * t);
  const bl = Math.round(ca[2] + (cb[2] - ca[2]) * t);
  return `rgba(${r},${g},${bl},${alpha})`;
}

function traceRoundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const rr = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.arcTo(x + w, y, x + w, y + rr, rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.arcTo(x + w, y + h, x + w - rr, y + h, rr);
  ctx.lineTo(x + rr, y + h);
  ctx.arcTo(x, y + h, x, y + h - rr, rr);
  ctx.lineTo(x, y + rr);
  ctx.arcTo(x, y, x + rr, y, rr);
  ctx.closePath();
}

/**
 * Per-node peak queue (D-04): the b_cap tank fill is driven by the fullest
 * single node, not the sum over all nodes. Tie-break: lowest index.
 */
function peakQueue(snap: StageSnapshot): { peakQ: number; peakIdx: number; freshShare: number } {
  let peakQ = 0;
  let peakIdx = 0;
  let peakFresh = 0;
  snap.right.nodes.forEach((node, idx) => {
    const tot = node.qFresh + node.qBack;
    if (tot > peakQ) {
      peakQ = tot;
      peakIdx = idx;
      peakFresh = node.qFresh;
    }
  });
  return { peakQ, peakIdx, freshShare: peakQ > 0 ? peakFresh / peakQ : 1 };
}

/**
 * Queues/ages to display for a node under the active observer view (D-09):
 * believed view prefers the recorded believed fields and falls back to the
 * true values when they are absent (replay).
 */
function displayQueues(
  node: StageNodeView,
  believed: boolean,
): { fresh: number; back: number; ageFresh: number | null; ageBack: number | null } {
  if (believed) {
    return {
      fresh: node.believedQFresh ?? node.qFresh,
      back: node.believedQBack ?? node.qBack,
      ageFresh: node.believedAgeFresh ?? node.ageFresh,
      ageBack: node.believedAgeBack ?? node.ageBack,
    };
  }
  return { fresh: node.qFresh, back: node.qBack, ageFresh: node.ageFresh, ageBack: node.ageBack };
}

function fmtAge(value: number | null | undefined): string {
  return value === null || value === undefined ? '—' : value.toFixed(1);
}

interface StageLayout {
  W: number;
  H: number;
  pad: number;
  zoneY0: number;
  zoneY1: number;
  zoneH: number;
  leftX: number;
  leftW: number;
  gateX: number;
  gateW: number;
  gateCX: number;
  rightX: number;
  rightW: number;
  freshY: number;
  backY: number;
  colW: number;
  colH: number;
  colY: number;
  gridX0: number;
  gridY0: number;
  gridX1: number;
  gridY1: number;
  rightCX: number;
  rightCY: number;
}

function computeLayout(W: number, H: number): StageLayout {
  const pad = 14;
  const topPad = 38;
  const bottomPad = 38;
  const zoneY0 = topPad;
  const zoneY1 = Math.max(topPad + 90, H - bottomPad);
  const zoneH = zoneY1 - zoneY0;
  const totalW = Math.max(220, W - pad * 2);
  const gap = 14;
  const leftW = totalW * 0.26;
  const gateW = totalW * 0.17;
  const rightW = Math.max(130, totalW - leftW - gateW - gap * 2);
  const leftX = pad;
  const gateX = leftX + leftW + gap;
  const rightX = gateX + gateW + gap;
  const colW = 54;
  return {
    W,
    H,
    pad,
    zoneY0,
    zoneY1,
    zoneH,
    leftX,
    leftW,
    gateX,
    gateW,
    gateCX: gateX + gateW / 2,
    rightX,
    rightW,
    freshY: zoneY0 + zoneH * 0.37,
    backY: zoneY0 + zoneH * 0.75,
    colW,
    colH: zoneH * 0.56,
    colY: zoneY0 + zoneH * 0.22,
    gridX0: rightX + 10,
    gridY0: zoneY0 + 30,
    gridX1: rightX + rightW - 10,
    gridY1: zoneY1 - 10,
    rightCX: rightX + rightW / 2,
    rightCY: (zoneY0 + zoneY1) / 2,
  };
}

interface TankRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

function tankGeometry(layout: StageLayout): TankRect {
  const w = 56;
  const h = layout.zoneH * 0.58;
  return {
    x: layout.leftX + layout.leftW - w - 12,
    y: layout.zoneY0 + layout.zoneH * 0.21,
    w,
    h,
  };
}

const FONT_MONO = 'ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace';
const FONT_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

export function ArbitrationStage(props: ArbitrationStageProps) {
  const { snapshot, observerView, mode, onToggleNodeOutage, playing, parityDiff } = props;
  const { t, td, locale } = useLocale();
  const [reducedMotion, setReducedMotion] = useState<boolean>(
    () =>
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  );

  useEffect(() => {
    if (typeof window === 'undefined') {
      return;
    }
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (event: MediaQueryListEvent): void => {
      setReducedMotion(event.matches);
    };
    setReducedMotion(query.matches);
    query.addEventListener('change', onChange);
    return () => {
      query.removeEventListener('change', onChange);
    };
  }, []);

  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const currentViewRef = useRef<ViewState>({
    snapshot,
    observerView,
    playing,
    t,
    td,
    reducedMotion,
  });
  currentViewRef.current = { snapshot, observerView, playing, t, td, reducedMotion };

  const particlesRef = useRef<Particle[]>([]);
  const sparksRef = useRef<Spark[]>([]);
  const spawnAccRef = useRef<{ fresh: number; back: number }>({ fresh: 0, back: 0 });
  const sparkAccRef = useRef(0);
  const smoothRbRef = useRef(clamp(snapshot.right.rbEff, 0, 0.45));
  const pulseRef = useRef<{ id: number; start: number }>({ id: -1, start: -100000 });
  const hitRectsRef = useRef<HitRect[]>([]);
  const nodeCentersRef = useRef<NodeCenter[]>([]);
  const sizeRef = useRef<{ w: number; h: number; dpr: number }>({ w: 0, h: 0, dpr: 1 });
  const hoverRef = useRef<HoverInfo | null>(null);

  const [hover, setHover] = useState<HoverInfo | null>(null);

  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (wrap === null || canvas === null) {
      return;
    }
    const ctx = canvas.getContext('2d');
    if (ctx === null) {
      return;
    }

    const applySize = (): void => {
      const rect = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(0, rect.width);
      const h = Math.max(0, rect.height);
      sizeRef.current = { w, h, dpr };
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    };

    const stepSimulation = (dt: number, now: number): void => {
      const view = currentViewRef.current;
      const snap = view.snapshot;
      const { w: W, h: H } = sizeRef.current;
      if (W <= 0 || H <= 0) {
        return;
      }
      if (view.reducedMotion) {
        smoothRbRef.current = clamp(snap.right.rbEff, 0, 0.45);
        particlesRef.current.length = 0;
        sparksRef.current.length = 0;
        spawnAccRef.current = { fresh: 0, back: 0 };
        sparkAccRef.current = 0;
      } else {
        smoothRbRef.current +=
          (clamp(snap.right.rbEff, 0, 0.45) - smoothRbRef.current) * Math.min(1, dt * 14 + 0.001);
      }
      if (snap.decisionPulse !== pulseRef.current.id) {
        pulseRef.current = { id: snap.decisionPulse, start: now };
      }

      const layout = computeLayout(W, H);
      const count = snap.right.nodes.length;
      const flowScale = view.reducedMotion ? 0 : view.playing ? 1 : 0.22;
      const acc = spawnAccRef.current;
      acc.fresh += Math.max(0.15, snap.freshArrival) * 9 * flowScale * dt;
      acc.back += Math.max(0.15, snap.backfillArrival) * 9 * flowScale * dt;
      const spawnOne = (kind: 'fresh' | 'back'): void => {
        if (view.reducedMotion || particlesRef.current.length >= 300 || count <= 0) {
          return;
        }
        particlesRef.current.push({
          kind,
          t: 0,
          speed: 0.26 + Math.random() * 0.2,
          lane: Math.random() * 2 - 1,
          nodeIdx: Math.floor(Math.random() * count),
          size: 1.7 + Math.random() * 1.5,
        });
      };
      while (acc.fresh >= 1) {
        acc.fresh -= 1;
        spawnOne('fresh');
      }
      while (acc.back >= 1) {
        acc.back -= 1;
        spawnOne('back');
      }

      if (!view.reducedMotion && snap.bCap > 0 && peakQueue(snap).peakQ > snap.bCap + 1e-9) {
        const tank = tankGeometry(layout);
        sparkAccRef.current += (view.playing ? 26 : 8) * dt;
        while (sparkAccRef.current >= 1) {
          sparkAccRef.current -= 1;
          sparksRef.current.push({
            x: tank.x + 4 + Math.random() * (tank.w - 8),
            y: tank.y + 2,
            vx: (Math.random() - 0.5) * 36,
            vy: -(24 + Math.random() * 46),
            life: 0,
            maxLife: 0.45 + Math.random() * 0.4,
          });
        }
      } else {
        sparkAccRef.current = 0;
      }

      const timeScale = view.playing ? 1 : 0.35;
      const parts = particlesRef.current;
      let writeIdx = 0;
      for (let i = 0; i < parts.length; i++) {
        const p = parts[i];
        p.t += dt * p.speed * timeScale;
        if (p.t < 1) {
          parts[writeIdx] = p;
          writeIdx += 1;
        }
      }
      parts.length = writeIdx;

      const sparks = sparksRef.current;
      let sparkWrite = 0;
      for (let i = 0; i < sparks.length; i++) {
        const s = sparks[i];
        s.life += dt;
        s.x += s.vx * dt;
        s.y += s.vy * dt;
        s.vy -= 60 * dt;
        if (s.life < s.maxLife) {
          sparks[sparkWrite] = s;
          sparkWrite += 1;
        }
      }
      sparks.length = sparkWrite;
    };

    const drawFrame = (now: number): void => {
      const view = currentViewRef.current;
      const snap = view.snapshot;
      const { w: W, h: H, dpr } = sizeRef.current;
      if (W <= 0 || H <= 0) {
        return;
      }
      const dark = document.documentElement.classList.contains('dark');
      const pal = dark ? DARK_PALETTE : LIGHT_PALETTE;
      const layout = computeLayout(W, H);
      const colX = layout.gateCX - layout.colW / 2;
      const smoothRb = smoothRbRef.current;
      // True absolute shares of full column capacity (D-03): rb is a share
      // of [0,1] capacity, so backH = colH * rb (labels use the same value).
      const backH = layout.colH * clamp(smoothRb, 0, 1);
      const freshH = layout.colH - backH;
      const hoverId = hoverRef.current !== null ? hoverRef.current.nodeId : -1;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const drawText = (
        text: string,
        x: number,
        y: number,
        font: string,
        color: string,
        align: CanvasTextAlign = 'left',
      ): void => {
        ctx.font = font;
        ctx.fillStyle = color;
        ctx.textAlign = align;
        ctx.textBaseline = 'alphabetic';
        ctx.fillText(text, x, y);
      };

      const drawPanel = (x: number, y: number, w: number, h: number): void => {
        traceRoundRect(ctx, x, y, w, h, 10);
        ctx.fillStyle = pal.panel;
        ctx.fill();
        ctx.strokeStyle = pal.border;
        ctx.lineWidth = 1;
        ctx.stroke();
      };

      /* background grid */
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let gx = layout.pad; gx <= W - layout.pad; gx += 30) {
        ctx.moveTo(gx, layout.zoneY0);
        ctx.lineTo(gx, layout.zoneY1);
      }
      for (let gy = layout.zoneY0; gy <= layout.zoneY1; gy += 30) {
        ctx.moveTo(layout.leftX, gy);
        ctx.lineTo(layout.rightX + layout.rightW, gy);
      }
      ctx.stroke();

      drawPanel(layout.leftX, layout.zoneY0, layout.leftW, layout.zoneH);
      drawPanel(layout.gateX, layout.zoneY0, layout.gateW, layout.zoneH);
      drawPanel(layout.rightX, layout.zoneY0, layout.rightW, layout.zoneH);

      const tank = tankGeometry(layout);

      /* stream beds */
      const drawStreamBed = (y: number, color: string): void => {
        ctx.beginPath();
        ctx.moveTo(layout.leftX + 12, y);
        ctx.lineTo(colX - 4, y);
        ctx.strokeStyle = withAlpha(color === pal.fresh ? '#0EA5E9' : '#F59E0B', 0.13);
        ctx.lineWidth = 16;
        ctx.lineCap = 'round';
        ctx.stroke();
      };
      drawStreamBed(layout.freshY, pal.fresh);
      drawStreamBed(layout.backY, pal.back);

      /* left header + condition badge */
      drawText(
        view.t('INCOMING STREAMS'),
        layout.leftX + 10,
        layout.zoneY0 + 18,
        `600 10px ${FONT_SANS}`,
        pal.sub,
      );
      if (snap.bCap <= 0) {
        const badgeText = view.t('b_cap = ∞ (unbounded)');
        ctx.font = `600 9.5px ${FONT_MONO}`;
        const textW = ctx.measureText(badgeText).width;
        const chipW = textW + 14;
        const chipX = layout.leftX + layout.leftW - chipW - 8;
        traceRoundRect(ctx, chipX, layout.zoneY0 + 6, chipW, 17, 8);
        ctx.fillStyle = withAlpha(pal.danger, 0.14);
        ctx.fill();
        ctx.strokeStyle = withAlpha(pal.danger, 0.6);
        ctx.lineWidth = 1;
        ctx.stroke();
        drawText(badgeText, chipX + 7, layout.zoneY0 + 18, `600 9.5px ${FONT_MONO}`, pal.danger);
      }

      /* stream labels with live arrival rates */
      drawText(
        view.t('FRESH / NEW DATA'),
        layout.leftX + 10,
        layout.freshY - 22,
        `700 11px ${FONT_SANS}`,
        pal.fresh,
      );
      drawText(
        view.t('{rate} arrivals / tick', { rate: snap.freshArrival.toFixed(2) }),
        layout.leftX + 10,
        layout.freshY - 10,
        `10px ${FONT_MONO}`,
        pal.sub,
      );
      drawText(
        view.t('BACKLOG / BACKFILL'),
        layout.leftX + 10,
        layout.backY - 22,
        `700 11px ${FONT_SANS}`,
        pal.back,
      );
      drawText(
        view.t('{rate} arrivals / tick', { rate: snap.backfillArrival.toFixed(2) }),
        layout.leftX + 10,
        layout.backY - 10,
        `10px ${FONT_MONO}`,
        pal.sub,
      );

      /* buffer tank (finite buffer only) — fill driven by per-node peak */
      const peak = peakQueue(snap);
      const plrTotal = snap.right.cumPillars.plrOff + snap.right.cumPillars.plrOn;
      if (snap.bCap > 0) {
        const fillFrac = clamp(peak.peakQ / snap.bCap, 0, 1);
        const overflow = peak.peakQ > snap.bCap + 1e-9;
        const freshShare = peak.freshShare;
        traceRoundRect(ctx, tank.x, tank.y, tank.w, tank.h, 7);
        ctx.fillStyle = dark ? 'rgba(15,23,42,0.9)' : 'rgba(248,250,252,0.95)';
        ctx.fill();
        ctx.save();
        traceRoundRect(ctx, tank.x + 3, tank.y + 3, tank.w - 6, tank.h - 6, 5);
        ctx.clip();
        const fillH = (tank.h - 6) * fillFrac;
        if (fillH > 0) {
          ctx.fillStyle = mixRgba('#0EA5E9', '#F59E0B', 1 - freshShare, 0.85);
          ctx.fillRect(tank.x + 3, tank.y + tank.h - 3 - fillH, tank.w - 6, fillH);
        }
        if (overflow) {
          ctx.fillStyle = withAlpha('#F43F5E', 0.85);
          ctx.fillRect(tank.x + 3, tank.y + 3, tank.w - 6, 6);
        }
        ctx.restore();
        traceRoundRect(ctx, tank.x, tank.y, tank.w, tank.h, 7);
        ctx.strokeStyle = overflow ? pal.danger : pal.border;
        ctx.lineWidth = overflow ? 1.6 : 1.2;
        ctx.stroke();
        drawText(
          view.t('b_cap = {cap}', { cap: snap.bCap }),
          tank.x + tank.w / 2,
          tank.y - 8,
          `600 10px ${FONT_MONO}`,
          pal.text,
          'center',
        );
        drawText(
          view.t('{pct}% full · peak node n{node}', {
            pct: Math.round(fillFrac * 100),
            node: peak.peakIdx,
          }),
          tank.x + tank.w / 2,
          tank.y + tank.h + 15,
          `10px ${FONT_MONO}`,
          overflow ? pal.danger : pal.sub,
          'center',
        );
        if (overflow) {
          drawText(
            view.t('OVERFLOW'),
            tank.x + tank.w / 2,
            tank.y + tank.h + 28,
            `700 9.5px ${FONT_SANS}`,
            pal.danger,
            'center',
          );
        }
        if (plrTotal > 0.001) {
          drawText(
            view.t('plr drops {value}', { value: plrTotal.toFixed(2) }),
            tank.x + tank.w / 2,
            tank.y + tank.h + (overflow ? 41 : 28),
            `9.5px ${FONT_MONO}`,
            pal.danger,
            'center',
          );
        }
      }

      /* gate header + readouts */
      drawText(
        view.t('ARBITRATION GATE'),
        layout.gateX + 10,
        layout.zoneY0 + 18,
        `600 10px ${FONT_SANS}`,
        pal.sub,
      );
      drawText(
        view.td(snap.right.label),
        layout.gateX + 10,
        layout.zoneY0 + 36,
        `700 11.5px ${FONT_SANS}`,
        pal.text,
      );
      drawText(
        view.t('rb_eff = {value}', { value: snap.right.rbEff.toFixed(3) }),
        layout.gateX + 10,
        layout.zoneY0 + 52,
        `600 11px ${FONT_MONO}`,
        pal.trust,
      );

      const trustText = snap.brain.trustRegionOn ? view.t('TRUST ON') : view.t('TRUST OFF');
      ctx.font = `700 9px ${FONT_SANS}`;
      const trustTextW = ctx.measureText(trustText).width;
      const trustChipW = trustTextW + 14;
      const trustChipX = layout.gateX + layout.gateW - trustChipW - 8;
      traceRoundRect(ctx, trustChipX, layout.zoneY0 + 6, trustChipW, 17, 8);
      ctx.fillStyle = snap.brain.trustRegionOn ? pal.trust : pal.danger;
      ctx.fill();
      drawText(trustText, trustChipX + 7, layout.zoneY0 + 18, `700 9px ${FONT_SANS}`, '#FFFFFF');

      if (snap.brain.wasClampedLow || snap.brain.wasClampedHigh) {
        const clampText = snap.brain.wasClampedLow
          ? view.t('CLAMPED LOW')
          : view.t('CLAMPED HIGH');
        ctx.font = `700 9px ${FONT_SANS}`;
        const clampW = ctx.measureText(clampText).width + 12;
        traceRoundRect(ctx, layout.gateX + 10, layout.zoneY0 + 58, clampW, 16, 7);
        ctx.fillStyle = withAlpha('#F59E0B', 0.9);
        ctx.fill();
        drawText(
          clampText,
          layout.gateX + 16,
          layout.zoneY0 + 70,
          `700 9px ${FONT_SANS}`,
          '#FFFFFF',
        );
      }

      /* split connectors */
      const freshGateY = layout.colY + freshH / 2;
      const backGateY = layout.colY + freshH + backH / 2;
      const drawConnector = (x0: number, y0: number, x1: number, y1: number, color: string): void => {
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.strokeStyle = withAlpha(color === pal.fresh ? '#0EA5E9' : '#F59E0B', 0.45);
        ctx.lineWidth = 2.5;
        ctx.lineCap = 'round';
        ctx.stroke();
      };
      drawConnector(layout.leftX + layout.leftW + 2, layout.freshY, colX, freshGateY, pal.fresh);
      drawConnector(layout.leftX + layout.leftW + 2, layout.backY, colX, backGateY, pal.back);
      drawConnector(colX + layout.colW, freshGateY, layout.rightX + 2, (layout.zoneY0 + layout.zoneY1) / 2 - 14, pal.fresh);
      drawConnector(colX + layout.colW, backGateY, layout.rightX + 2, (layout.zoneY0 + layout.zoneY1) / 2 + 14, pal.back);

      /* gate column */
      ctx.save();
      traceRoundRect(ctx, colX, layout.colY, layout.colW, layout.colH, 8);
      ctx.clip();
      ctx.fillStyle = withAlpha('#0EA5E9', 0.92);
      ctx.fillRect(colX, layout.colY, layout.colW, freshH);
      ctx.fillStyle = withAlpha('#F59E0B', 0.92);
      ctx.fillRect(colX, layout.colY + freshH, layout.colW, backH);
      ctx.restore();
      traceRoundRect(ctx, colX, layout.colY, layout.colW, layout.colH, 8);
      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(colX + 3, layout.colY + freshH);
      ctx.lineTo(colX + layout.colW - 3, layout.colY + freshH);
      ctx.strokeStyle = withAlpha(pal.text, 0.55);
      ctx.lineWidth = 1;
      ctx.stroke();

      /* 45% max-backfill ceiling marker (D-03) */
      const ceilY = layout.colY + layout.colH * (1 - 0.45);
      ctx.beginPath();
      ctx.moveTo(colX - 6, ceilY);
      ctx.lineTo(colX + layout.colW + 6, ceilY);
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = withAlpha(pal.text, 0.65);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
      drawText(
        view.t('45% max'),
        colX + layout.colW + 9,
        ceilY + 3,
        `600 8.5px ${FONT_MONO}`,
        pal.sub,
      );

      /* RPQ anchor diamond on the column edge (absolute share scale, D-03) */
      const rpqY = layout.colY + layout.colH * (1 - clamp(snap.right.rbBase, 0, 1));
      const rpqX = colX - 9;
      ctx.beginPath();
      ctx.moveTo(rpqX, rpqY - 5);
      ctx.lineTo(rpqX + 5, rpqY);
      ctx.lineTo(rpqX, rpqY + 5);
      ctx.lineTo(rpqX - 5, rpqY);
      ctx.closePath();
      ctx.fillStyle = pal.rpq;
      ctx.fill();

      /* split percentage labels — same smoothed value as the heights */
      drawText(
        view.t('Fresh {pct}%', { pct: ((1 - smoothRb) * 100).toFixed(1) }),
        layout.gateX + 10,
        layout.colY - 10,
        `600 10.5px ${FONT_MONO}`,
        pal.fresh,
      );
      drawText(
        view.t('Backlog {pct}%', { pct: (smoothRb * 100).toFixed(1) }),
        layout.gateX + 10,
        layout.colY + layout.colH + 17,
        `600 10.5px ${FONT_MONO}`,
        pal.back,
      );

      /* particles along bezier paths through the gate */
      const centers = nodeCentersRef.current;
      const pointOnPath = (p: Particle): NodeCenter => {
        const c = centers[p.nodeIdx] ?? { x: layout.rightCX, y: layout.rightCY };
        const startY = (p.kind === 'fresh' ? layout.freshY : layout.backY) + p.lane * 9;
        const gateY = (p.kind === 'fresh' ? freshGateY : backGateY) + p.lane * 5;
        const endX = c.x + p.lane * 4;
        const endY = c.y + p.lane * 5;
        const t = p.t;
        const u = 1 - t;
        return {
          x: u * u * (layout.leftX + 8) + 2 * u * t * layout.gateCX + t * t * endX,
          y: u * u * startY + 2 * u * t * gateY + t * t * endY,
        };
      };
      for (const p of view.reducedMotion ? [] : particlesRef.current) {
        const pos = pointOnPath(p);
        const base = p.kind === 'fresh' ? '#38BDF8' : '#FBBF24';
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, p.size * 2.1, 0, Math.PI * 2);
        ctx.fillStyle = withAlpha(base, 0.18);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, p.size, 0, Math.PI * 2);
        ctx.fillStyle = withAlpha(base, 0.9);
        ctx.fill();
      }

      /* overflow sparks */
      for (const s of view.reducedMotion ? [] : sparksRef.current) {
        const fade = 1 - s.life / s.maxLife;
        ctx.beginPath();
        ctx.arc(s.x, s.y, 1.8, 0, Math.PI * 2);
        ctx.fillStyle = withAlpha('#F43F5E', clamp(fade, 0, 1));
        ctx.fill();
      }

      /* right zone header */
      drawText(
        view.t('ADAPTIVE EDGE NODES'),
        layout.rightX + 10,
        layout.zoneY0 + 18,
        `600 10px ${FONT_SANS}`,
        pal.sub,
      );
      drawText(
        view.t('{count} nodes', { count: snap.right.nodes.length }),
        layout.rightX + layout.rightW - 10,
        layout.zoneY0 + 18,
        `10px ${FONT_MONO}`,
        pal.sub,
        'right',
      );

      const nodes = snap.right.nodes;
      const count = nodes.length;
      const believed = view.observerView === 'believed';
      let maxQ = 1;
      for (const node of nodes) {
        const dq = displayQueues(node, believed);
        maxQ = Math.max(maxQ, dq.fresh + dq.back);
      }
      const newCenters: NodeCenter[] = [];
      const newHits: HitRect[] = [];
      const gridW = layout.gridX1 - layout.gridX0;
      const gridH = layout.gridY1 - layout.gridY0;

      if (count > 0 && count <= 8) {
        const cols = 3;
        const rows = Math.ceil(count / cols);
        const cellW = gridW / cols;
        const cellH = gridH / rows;
        nodes.forEach((node, index) => {
          const col = index % cols;
          const row = Math.floor(index / cols);
          const cardX = layout.gridX0 + col * cellW + 5;
          const cardY = layout.gridY0 + row * cellH + 5;
          const cardW = Math.max(30, cellW - 10);
          const cardH = Math.max(30, cellH - 10);
          newCenters.push({ x: cardX + cardW / 2, y: cardY + cardH / 2 });
          newHits.push({ nodeId: node.id, x: cardX, y: cardY, w: cardW, h: cardH });

          const shownOutage = believed ? node.believedOutage : node.trueOutage;
          const mismatched = node.believedOutage !== node.trueOutage;

          traceRoundRect(ctx, cardX, cardY, cardW, cardH, 8);
          ctx.fillStyle = dark ? 'rgba(15,23,42,0.92)' : 'rgba(255,255,255,0.95)';
          ctx.fill();
          ctx.lineWidth = shownOutage ? 1.8 : 1.2;
          ctx.strokeStyle = shownOutage
            ? pal.danger
            : hoverId === node.id
              ? pal.fresh
              : pal.border;
          if (believed && mismatched) {
            ctx.setLineDash([5, 4]);
            ctx.strokeStyle = '#F59E0B';
          }
          ctx.stroke();
          ctx.setLineDash([]);

          if (believed && mismatched) {
            traceRoundRect(ctx, cardX, cardY, cardW, cardH, 8);
            ctx.fillStyle = 'rgba(168,85,247,0.10)';
            ctx.fill();
          }

          drawText(`n${node.id}`, cardX + 10, cardY + 19, `700 13px ${FONT_SANS}`, pal.text);
          if (believed && mismatched) {
            drawText(
              view.t('STALE BELIEF'),
              cardX + 52,
              cardY + 19,
              `700 8.5px ${FONT_SANS}`,
              '#F59E0B',
            );
          }
          if (shownOutage) {
            const badgeLabel = view.t('OUTAGE');
            ctx.font = `700 9px ${FONT_SANS}`;
            const badgeW = ctx.measureText(badgeLabel).width + 12;
            traceRoundRect(ctx, cardX + cardW - badgeW - 8, cardY + 7, badgeW, 16, 7);
            ctx.fillStyle = pal.danger;
            ctx.fill();
            drawText(
              badgeLabel,
              cardX + cardW - badgeW - 2,
              cardY + 19,
              `700 9px ${FONT_SANS}`,
              '#FFFFFF',
            );
          }

          const dq = displayQueues(node, believed);
          drawText(
            view.t('qF {fresh} · qB {back}', {
              fresh: Math.round(dq.fresh),
              back: Math.round(dq.back),
            }),
            cardX + 10,
            cardY + 34,
            `10px ${FONT_MONO}`,
            pal.sub,
          );

          const barX = cardX + 10;
          const barW = Math.max(10, cardW - 20);
          const drawQueueBar = (y: number, value: number, color: string): void => {
            traceRoundRect(ctx, barX, y, barW, 7, 3);
            ctx.fillStyle = withAlpha(pal.border, 0.55);
            ctx.fill();
            const frac = clamp(value / maxQ, 0, 1);
            if (frac > 0.003) {
              traceRoundRect(ctx, barX, y, Math.max(4, barW * frac), 7, 3);
              ctx.fillStyle = color;
              ctx.fill();
            }
          };
          drawQueueBar(cardY + 41, dq.fresh, pal.fresh);
          drawQueueBar(cardY + 53, dq.back, pal.back);

          const deltaMidX = cardX + cardW / 2;
          const deltaHalf = Math.max(8, cardW / 2 - 16);
          const drawDeltaBar = (y: number, value: number, color: string, label: string): void => {
            ctx.beginPath();
            ctx.moveTo(deltaMidX, y);
            ctx.lineTo(deltaMidX, y + 5);
            ctx.strokeStyle = pal.border;
            ctx.lineWidth = 1;
            ctx.stroke();
            const len = deltaHalf * clamp(Math.abs(value) / 2, 0, 1);
            if (len > 1) {
              const startX = value >= 0 ? deltaMidX : deltaMidX - len;
              ctx.fillStyle = withAlpha(color === pal.fresh ? '#0EA5E9' : '#F59E0B', 0.9);
              ctx.fillRect(startX, y, len, 5);
            }
            drawText(label, cardX + 10, y + 5, `8.5px ${FONT_MONO}`, pal.sub);
          };
          drawDeltaBar(cardY + 68, node.deltaN, pal.fresh, 'ΔN');
          drawDeltaBar(cardY + 78, node.deltaB, pal.back, 'ΔB');

          drawText(
            view.t('C={cap}%', { cap: (node.capRatio * 100).toFixed(0) }),
            cardX + 10,
            cardY + cardH - 8,
            `600 9.5px ${FONT_MONO}`,
            pal.text,
          );
          drawText(
            view.t('age {fresh}/{back}s', {
              fresh: fmtAge(dq.ageFresh),
              back: fmtAge(dq.ageBack),
            }),
            cardX + cardW - 10,
            cardY + cardH - 8,
            `8.5px ${FONT_MONO}`,
            pal.sub,
            'right',
          );
        });
      } else if (count > 8) {
        const cols = count <= 16 ? 4 : 8;
        const rows = Math.ceil(count / cols);
        const gap = count > 32 ? 2 : 3;
        const cellW = (gridW - (cols - 1) * gap) / cols;
        const cellH = (gridH - (rows - 1) * gap) / rows;
        const tile = Math.max(6, Math.min(cellW, cellH));
        const totalTW = cols * tile + (cols - 1) * gap;
        const totalTH = rows * tile + (rows - 1) * gap;
        const originX = layout.gridX0 + (gridW - totalTW) / 2;
        const originY = layout.gridY0 + (gridH - totalTH) / 2;

        nodes.forEach((node, index) => {
          const col = index % cols;
          const row = Math.floor(index / cols);
          const tx = originX + col * (tile + gap);
          const ty = originY + row * (tile + gap);
          newCenters.push({ x: tx + tile / 2, y: ty + tile / 2 });
          newHits.push({ nodeId: node.id, x: tx, y: ty, w: tile, h: tile });

          const shownOutage = believed ? node.believedOutage : node.trueOutage;
          const mismatched = node.believedOutage !== node.trueOutage;
          const dqTile = displayQueues(node, believed);
          const pressure = clamp((dqTile.fresh + dqTile.back) / maxQ, 0, 1);

          traceRoundRect(ctx, tx, ty, tile, tile, 3);
          ctx.fillStyle = shownOutage
            ? withAlpha('#F43F5E', 0.72)
            : mixRgba('#0EA5E9', '#F59E0B', pressure, 0.45 + pressure * 0.5);
          ctx.fill();

          if (shownOutage) {
            ctx.save();
            traceRoundRect(ctx, tx, ty, tile, tile, 3);
            ctx.clip();
            ctx.strokeStyle = 'rgba(255,255,255,0.55)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            for (let hx = tx - tile; hx < tx + tile; hx += 6) {
              ctx.moveTo(hx, ty + tile);
              ctx.lineTo(hx + tile, ty);
            }
            ctx.stroke();
            ctx.restore();
          }

          if (node.deltaN > 0.25) {
            ctx.beginPath();
            ctx.arc(tx + tile / 2, ty + tile / 2, Math.max(2, tile * 0.16), 0, Math.PI * 2);
            ctx.fillStyle = withAlpha('#10B981', clamp(node.deltaN / 2, 0, 1) * 0.9);
            ctx.fill();
          } else if (node.deltaN < -0.25) {
            ctx.beginPath();
            ctx.arc(tx + tile / 2, ty + tile / 2, Math.max(2, tile * 0.13), 0, Math.PI * 2);
            ctx.fillStyle = withAlpha('#6366F1', clamp(Math.abs(node.deltaN) / 2, 0, 1) * 0.8);
            ctx.fill();
          }

          ctx.lineWidth = shownOutage ? 2 : 1;
          ctx.strokeStyle = shownOutage ? pal.danger : withAlpha(pal.border, 0.8);
          traceRoundRect(ctx, tx, ty, tile, tile, 3);
          ctx.stroke();

          if (believed && mismatched) {
            ctx.setLineDash([4, 3]);
            ctx.strokeStyle = '#F59E0B';
            ctx.lineWidth = 1.6;
            traceRoundRect(ctx, tx + 1.5, ty + 1.5, tile - 3, tile - 3, 3);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.arc(tx + tile - 4, ty + 4, 2.4, 0, Math.PI * 2);
            ctx.fillStyle = '#F59E0B';
            ctx.fill();
          }

          if (hoverId === node.id) {
            ctx.strokeStyle = pal.fresh;
            ctx.lineWidth = 2;
            traceRoundRect(ctx, tx - 1, ty - 1, tile + 2, tile + 2, 4);
            ctx.stroke();
          }

          if (tile >= 24) {
            drawText(
              `n${node.id}`,
              tx + tile / 2,
              ty + tile / 2 + 3,
              `600 8.5px ${FONT_MONO}`,
              pressure > 0.45 || shownOutage ? 'rgba(255,255,255,0.95)' : pal.text,
              'center',
            );
          }
        });
      }

      nodeCentersRef.current = newCenters;
      hitRectsRef.current = newHits;

      /* decision pulse rings + flash label */
      const pulseAge = now - pulseRef.current.start;
      if (!view.reducedMotion && pulseAge >= 0 && pulseAge < 750) {
        const p = pulseAge / 750;
        const centerY = layout.colY + layout.colH / 2;
        for (let ring = 0; ring < 2; ring++) {
          const ringDelay = ring * 130;
          if (pulseAge < ringDelay) {
            continue;
          }
          const rp = (pulseAge - ringDelay) / 750;
          ctx.beginPath();
          ctx.arc(layout.gateCX, centerY, 12 + rp * 86, 0, Math.PI * 2);
          ctx.strokeStyle = withAlpha('#10B981', (1 - rp) * (ring === 0 ? 0.85 : 0.5));
          ctx.lineWidth = 2.5;
          ctx.stroke();
        }
        ctx.globalAlpha = clamp(1 - p * 0.55, 0, 1);
        drawText(
          view.t('M={m} DECISION · ShadowNet-V2.2c', { m: snap.brain.mRb }),
          layout.gateCX,
          layout.colY + layout.colH + 38,
          `700 11px ${FONT_SANS}`,
          pal.trust,
          'center',
        );
        ctx.globalAlpha = 1;
      }
    };

    applySize();
    const observer = new ResizeObserver(() => {
      applySize();
    });
    observer.observe(wrap);
    window.addEventListener('resize', applySize);

    let rafId = 0;
    let lastNow = performance.now();
    const frame = (now: number): void => {
      const dt = clamp((now - lastNow) / 1000, 0, 0.05);
      lastNow = now;
      stepSimulation(dt, now);
      drawFrame(now);
      rafId = requestAnimationFrame(frame);
    };
    rafId = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(rafId);
      observer.disconnect();
      window.removeEventListener('resize', applySize);
    };
  }, [locale]);

  const findNodeAt = (x: number, y: number): number => {
    for (const rect of hitRectsRef.current) {
      if (x >= rect.x && x <= rect.x + rect.w && y >= rect.y && y <= rect.y + rect.h) {
        return rect.nodeId;
      }
    }
    return -1;
  };

  const handleMouseMove = (event: ReactMouseEvent<HTMLCanvasElement>): void => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const id = findNodeAt(x, y);
    if (id < 0) {
      if (hoverRef.current !== null) {
        hoverRef.current = null;
        setHover(null);
      }
      return;
    }
    const prev = hoverRef.current;
    if (
      prev === null ||
      prev.nodeId !== id ||
      Math.abs(prev.x - x) > 3 ||
      Math.abs(prev.y - y) > 3
    ) {
      const info: HoverInfo = { nodeId: id, x, y };
      hoverRef.current = info;
      setHover(info);
    }
  };

  const handleMouseLeave = (): void => {
    hoverRef.current = null;
    setHover(null);
  };

  const handleClick = (event: ReactMouseEvent<HTMLCanvasElement>): void => {
    if (mode !== 'sandbox' || onToggleNodeOutage === undefined) {
      return;
    }
    const rect = event.currentTarget.getBoundingClientRect();
    const id = findNodeAt(event.clientX - rect.left, event.clientY - rect.top);
    if (id >= 0) {
      onToggleNodeOutage(id);
    }
  };

  const hoverNode: StageNodeView | null =
    hover !== null
      ? (snapshot.right.nodes.find((node) => node.id === hover.nodeId) ?? null)
      : null;
  const hoverQueues = hoverNode !== null ? displayQueues(hoverNode, observerView === 'believed') : null;

  const tipWidth = 178;
  const tipLeft =
    hover !== null && hover.x > sizeRef.current.w - tipWidth - 28
      ? hover.x - tipWidth - 12
      : (hover?.x ?? 0) + 14;
  const tipTop = (hover?.y ?? 0) + 14;

  const parityOk =
    parityDiff !== null && Number.isFinite(parityDiff) && parityDiff <= 1e-15;

  const chipClass =
    'rounded-md border border-slate-300/80 bg-white/85 px-2 py-1 text-[11px] shadow-sm backdrop-blur dark:border-slate-700/80 dark:bg-slate-900/85';

  const legendItems: Array<{ label: string; color: string }> = [
    { label: t('Fresh'), color: '#0EA5E9' },
    { label: t('Backlog'), color: '#F59E0B' },
    { label: t('Safe Trust-Region'), color: '#10B981' },
    { label: t('RPQ Anchor'), color: '#818CF8' },
    { label: t('Outage'), color: '#F43F5E' },
  ];

  return (
    <div
      ref={wrapRef}
      className="relative h-full min-h-[300px] w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-50 dark:border-slate-800 dark:bg-slate-950"
    >
      <canvas
        ref={canvasRef}
        className={`block h-full w-full ${hover !== null ? 'cursor-pointer' : 'cursor-default'}`}
        role="img"
        aria-label={t(
          'Arbitration stage: {label}, tick {tick}, {n} edge nodes, condition {cond}',
          {
            label: td(snapshot.right.label),
            tick: snapshot.tick,
            n: snapshot.N,
            cond: snapshot.cond,
          },
        )}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        onClick={handleClick}
      />

      <div className="pointer-events-none absolute left-3 top-2 flex items-center gap-1.5">
        <span className={`${chipClass} font-semibold text-slate-800 dark:text-slate-100`}>
          {td(snapshot.phaseLabel)}
        </span>
        <span className={`${chipClass} mono-num text-slate-600 dark:text-slate-300`}>
          {t('t={tick} · env {envTick}', {
            tick: Math.round(snapshot.tick),
            envTick: Math.round(snapshot.envTick),
          })}
        </span>
      </div>

      <div className="pointer-events-none absolute right-3 top-2 flex items-center gap-1.5">
        <span className={`${chipClass} mono-num text-slate-600 dark:text-slate-300`}>
          {t('N={n} · Cond {cond}', { n: snapshot.N, cond: snapshot.cond })}
        </span>
        <span
          className={
            observerView === 'believed'
              ? `${chipClass} font-semibold text-amber-700 dark:text-amber-300`
              : `${chipClass} font-semibold text-sky-700 dark:text-sky-300`
          }
        >
          {observerView === 'believed'
            ? t('Observer: AI BELIEF (g14)')
            : t('Observer: TRUE STATE')}
        </span>
      </div>

      {mode === 'replay' && observerView === 'believed' && (
        <div className="pointer-events-none absolute left-3 top-12 max-w-[min(92%,520px)]">
          <span
            className={`${chipClass} font-semibold text-amber-700 dark:text-amber-300`}
          >
            {t(
              'Replay: believed queues/ages not recorded — true queues shown with believed outage flags',
            )}
          </span>
        </div>
      )}

      <div className="pointer-events-none absolute bottom-2 left-3 flex flex-wrap items-center gap-x-3 gap-y-1">
        {legendItems.map((item) => (
          <span
            key={item.label}
            className="flex items-center gap-1 text-[10px] font-medium text-slate-600 dark:text-slate-300"
          >
            <span
              className="inline-block h-2.5 w-2.5 rounded-sm"
              style={{ backgroundColor: item.color }}
              aria-hidden="true"
            />
            {item.label}
          </span>
        ))}
      </div>

      <div className="pointer-events-none absolute bottom-2 right-3 flex items-center gap-1.5">
        {parityDiff !== null && (
          <span
            className={`${chipClass} mono-num font-semibold ${
              parityOk
                ? 'text-emerald-600 dark:text-emerald-400'
                : 'text-amber-600 dark:text-amber-400'
            }`}
          >
            {t('parity {diff}', { diff: parityDiff.toExponential(2) })}
          </span>
        )}
        <span className={`${chipClass} text-slate-500 dark:text-slate-400`}>
          {mode === 'sandbox'
            ? t('Click any edge node to toggle outage')
            : t('Replay · click nodes disabled')}
        </span>
      </div>

      {mode === 'sandbox' && onToggleNodeOutage !== undefined && (
        <div className="sr-only focus-within:not-sr-only absolute bottom-10 left-3 z-20 max-h-40 w-auto max-w-[min(92%,430px)] overflow-y-auto rounded-md border border-slate-300 bg-white/95 p-1.5 shadow-md dark:border-slate-700 dark:bg-slate-900/95">
          <p className="px-1 pb-1 text-[11px] font-medium text-slate-700 dark:text-slate-200">
            {t('Click any edge node to toggle outage')}
          </p>
          <div className="flex flex-wrap gap-1">
            {snapshot.right.nodes.map((node) => (
              <button
                key={node.id}
                type="button"
                aria-pressed={node.trueOutage}
                aria-label={t('Toggle outage for node {id}', { id: node.id })}
                title={t('Toggle outage for node {id}', { id: node.id })}
                onClick={() => onToggleNodeOutage(node.id)}
                className="rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-200"
              >
                {`n${node.id}`}
              </button>
            ))}
          </div>
        </div>
      )}

      {hover !== null && hoverNode !== null && (
        <div
          className="pointer-events-none absolute z-10 rounded-md border border-slate-300 bg-white/95 px-2.5 py-2 shadow-md dark:border-slate-700 dark:bg-slate-900/95"
          style={{ left: tipLeft, top: tipTop, width: tipWidth }}
        >
          <p className="text-[11px] font-bold text-slate-800 dark:text-slate-100">
            {`n${hoverNode.id}`}
          </p>
          <dl className="mono-num mt-1 space-y-0.5 text-[10px] text-slate-600 dark:text-slate-300">
            <div className="flex justify-between">
              <dt>{t('qFresh')}</dt>
              <dd>{(hoverQueues?.fresh ?? hoverNode.qFresh).toFixed(1)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>{t('qBack')}</dt>
              <dd>{(hoverQueues?.back ?? hoverNode.qBack).toFixed(1)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>
                {t('age {fresh}/{back}s', {
                  fresh: fmtAge(hoverQueues?.ageFresh),
                  back: fmtAge(hoverQueues?.ageBack),
                })}
              </dt>
              <dd />
            </div>
            <div className="flex justify-between">
              <dt>{t('capacity')}</dt>
              <dd>{`${(hoverNode.capRatio * 100).toFixed(0)}%`}</dd>
            </div>
            <div className="flex justify-between">
              <dt>{t('deltaN')}</dt>
              <dd>{hoverNode.deltaN.toFixed(2)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>{t('deltaB')}</dt>
              <dd>{hoverNode.deltaB.toFixed(2)}</dd>
            </div>
            <div className="flex justify-between">
              <dt>{t('true')}</dt>
              <dd className={hoverNode.trueOutage ? 'font-bold text-rose-500' : undefined}>
                {hoverNode.trueOutage ? t('DOWN') : t('UP')}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt>{t('believed')}</dt>
              <dd className={hoverNode.believedOutage ? 'font-bold text-rose-500' : undefined}>
                {hoverNode.believedOutage ? t('DOWN') : t('UP')}
              </dd>
            </div>
          </dl>
        </div>
      )}
    </div>
  );
}
