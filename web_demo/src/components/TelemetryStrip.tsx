import type { JSX } from 'react';
import type { SimulationController, TelemetryPoint } from '../hooks/useSimulationController';
import { useLocale } from '../i18n/LocaleContext';

export interface TelemetryStripProps {
  controller: SimulationController;
}

const PILLAR_KEYS = ['fresh', 'back', 'plrOff', 'plrOn', 'undel'] as const;
type PillarKey = (typeof PILLAR_KEYS)[number];

const PILLAR_COLORS: Record<PillarKey, string> = {
  fresh: '#0EA5E9',
  back: '#F59E0B',
  plrOff: '#FB7185',
  plrOn: '#E11D48',
  undel: '#8B5CF6',
};

const VIEW_W = 960;
const VIEW_H = 120;
const PAD_L = 10;
const PAD_R = 10;
const PAD_T = 12;
const PAD_B = 20;

function cumThrough(point: TelemetryPoint, side: 'right', upto: PillarKey): number {
  let total = 0;
  for (const key of PILLAR_KEYS) {
    total += point[side].cumPillars[key];
    if (key === upto) break;
  }
  return total;
}

export function TelemetryStrip({ controller }: TelemetryStripProps): JSX.Element {
  const { t } = useLocale();
  const pillarLabel = (key: PillarKey): string => {
    switch (key) {
      case 'fresh':
        return t('Fresh');
      case 'back':
        return t('Backlog');
      case 'plrOff':
        return t('PLR off');
      case 'plrOn':
        return t('PLR on');
      case 'undel':
        return t('Undelivered');
    }
  };
  const fmtSigned = (value: number): string => {
    const abs = Math.abs(value).toFixed(2);
    if (value > 0) return t('+{value} pts', { value: abs });
    if (value < 0) return t('-{value} pts', { value: abs });
    return t('0.00 pts');
  };
  const snap = controller.snapshot;
  const telemetry = controller.telemetry;
  const points = telemetry.points;
  const cursorIndex = telemetry.cursorIndex;

  const visible: TelemetryPoint[] =
    controller.mode === 'replay' && cursorIndex !== null
      ? points.slice(0, cursorIndex + 1)
      : snap
        ? points.filter((p) => p.tick <= snap.tick + 1e-9)
        : points;

  const plotW = VIEW_W - PAD_L - PAD_R;
  const plotH = VIEW_H - PAD_T - PAD_B;
  let maxTotal = 1e-9;
  for (const point of visible) {
    if (point.right.cumSla > maxTotal) maxTotal = point.right.cumSla;
    if (point.left.cumSla > maxTotal) maxTotal = point.left.cumSla;
  }
  const yMax = maxTotal * 1.08;

  const tickMin = visible.length > 0 ? visible[0].tick : 0;
  const tickMax = visible.length > 0 ? visible[visible.length - 1].tick : tickMin;
  // X axis by tick VALUE (D-15), not array index: sparse replay keyframes
  // are spaced by their real tick gaps.
  const xAtTick = (tickValue: number): number => {
    if (visible.length <= 1 || tickMax <= tickMin) return PAD_L + plotW / 2;
    return PAD_L + ((tickValue - tickMin) / Math.max(1, tickMax - tickMin)) * plotW;
  };
  const xAt = (idx: number): number => xAtTick(visible[idx]?.tick ?? tickMin);
  const yAt = (value: number): number =>
    PAD_T + plotH - (value / yMax) * plotH;

  const bandPath = (pillar: PillarKey): string => {
    if (visible.length === 0) return '';
    const pillarIdx = PILLAR_KEYS.indexOf(pillar);
    const prevKey = pillarIdx > 0 ? PILLAR_KEYS[pillarIdx - 1] : null;
    const parts: string[] = [];
    for (let i = 0; i < visible.length; i += 1) {
      const top = cumThrough(visible[i], 'right', pillar);
      parts.push(`${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(2)},${yAt(top).toFixed(2)}`);
    }
    for (let i = visible.length - 1; i >= 0; i -= 1) {
      const bottom = prevKey ? cumThrough(visible[i], 'right', prevKey) : 0;
      parts.push(`L${xAt(i).toFixed(2)},${yAt(bottom).toFixed(2)}`);
    }
    parts.push('Z');
    return parts.join(' ');
  };

  const leftLinePath = (): string => {
    if (visible.length === 0) return '';
    const parts: string[] = [];
    for (let i = 0; i < visible.length; i += 1) {
      parts.push(
        `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(2)},${yAt(visible[i].left.cumSla).toFixed(2)}`,
      );
    }
    return parts.join(' ');
  };

  const rightCumSla = snap ? snap.right.cumSla : 0;
  const leftCumSla = snap ? snap.left.cumSla : 0;
  const deltaSla = rightCumSla - leftCumSla;
  const pillars = snap ? snap.right.cumPillars : { fresh: 0, back: 0, plrOff: 0, plrOn: 0, undel: 0 };
  const pillarSum = pillars.fresh + pillars.back + pillars.plrOff + pillars.plrOn + pillars.undel;
  const sumCheckErr = Math.abs(pillarSum - rightCumSla);
  const sumCheckOk = sumCheckErr < 1e-5;

  let meanRbEff = snap ? snap.right.rbEff : 0;
  if (visible.length === 1) {
    meanRbEff = visible[0].right.rbEff;
  } else if (visible.length > 1) {
    // Time-weighted (trapezoidal over tick gaps) mean (D-15). Consecutive
    // sandbox macros have dt=1, so this reduces to the arithmetic mean.
    let acc = 0;
    for (let i = 0; i < visible.length - 1; i += 1) {
      const gap = visible[i + 1].tick - visible[i].tick;
      if (gap > 0) {
        acc += 0.5 * (visible[i].right.rbEff + visible[i + 1].right.rbEff) * gap;
      }
    }
    const span = visible[visible.length - 1].tick - visible[0].tick;
    if (span > 0) {
      meanRbEff = acc / span;
    } else {
      let sum = 0;
      for (const point of visible) sum += point.right.rbEff;
      meanRbEff = sum / visible.length;
    }
  }

  const pillarTotal = pillarSum;
  const cursorX = visible.length > 0 ? xAt(visible.length - 1) : PAD_L;
  const firstTick = visible.length > 0 ? visible[0].tick : 0;
  const lastTick = visible.length > 0 ? visible[visible.length - 1].tick : 0;
  const midTick =
    visible.length > 0 ? visible[Math.floor(visible.length / 2)].tick : 0;

  const tileClass =
    'rounded-lg border border-slate-200 bg-slate-50 px-2 py-1.5 dark:border-slate-700 dark:bg-slate-800/60';
  const tileLabel =
    'block text-[10px] uppercase tracking-wide text-slate-500 dark:text-slate-400';
  const tileValue = 'block text-sm font-semibold tabular-nums';

  return (
    <section
      aria-label={t('Telemetry strip')}
      className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm dark:border-slate-700 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold">
          {t('Snapshot SLA_v3 composition — Right policy stacked vs Left dashed')}
        </h2>
        <span className="text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
          {t('y-max {ymax} pts · {count} pts', {
            ymax: yMax.toFixed(2),
            count: visible.length,
          })}
          {controller.mode === 'replay'
            ? ` ${t('· interpolated between sparse keyframes')}`
            : ''}
        </span>
      </div>

      <div className="mt-2 h-[110px] w-full">
        {visible.length < 2 ? (
          <div className="flex h-full items-center justify-center rounded-lg border border-dashed border-slate-300 text-xs text-slate-500 dark:border-slate-600 dark:text-slate-400">
            {t('Collecting ticks…')}
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
            preserveAspectRatio="none"
            className="h-full w-full"
            role="img"
            aria-label={t('Stacked SLA pillars for the right policy with left total dashed')}
          >
            {PILLAR_KEYS.map((key) => (
              <path
                key={key}
                d={bandPath(key)}
                fill={PILLAR_COLORS[key]}
                fillOpacity={0.88}
                stroke="none"
              />
            ))}
            <path
              d={leftLinePath()}
              fill="none"
              stroke="#818CF8"
              strokeWidth={2}
              strokeDasharray="6 4"
              vectorEffect="non-scaling-stroke"
            />
            <line
              x1={cursorX}
              y1={PAD_T}
              x2={cursorX}
              y2={PAD_T + plotH}
              stroke="currentColor"
              strokeWidth={1.5}
              strokeOpacity={0.55}
              vectorEffect="non-scaling-stroke"
            />
            <text x={PAD_L} y={10} fontSize={11} fill="currentColor" opacity={0.65} fontFamily="ui-monospace, monospace">
              {yMax.toFixed(1)}
            </text>
            <text x={PAD_L} y={VIEW_H - 4} fontSize={11} fill="currentColor" opacity={0.65} fontFamily="ui-monospace, monospace">
              t={firstTick}
            </text>
            <text
              x={VIEW_W / 2}
              y={VIEW_H - 4}
              fontSize={11}
              fill="currentColor"
              opacity={0.65}
              fontFamily="ui-monospace, monospace"
              textAnchor="middle"
            >
              t={midTick}
            </text>
            <text
              x={VIEW_W - PAD_R}
              y={VIEW_H - 4}
              fontSize={11}
              fill="currentColor"
              opacity={0.65}
              fontFamily="ui-monospace, monospace"
              textAnchor="end"
            >
              t={lastTick}
            </text>
          </svg>
        )}
      </div>

      <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-600 dark:text-slate-300">
        {PILLAR_KEYS.map((key) => (
          <span key={key} className="inline-flex items-center gap-1 tabular-nums">
            <span
              className="inline-block h-2.5 w-2.5 rounded-sm"
              style={{ backgroundColor: PILLAR_COLORS[key] }}
            />
            {pillarLabel(key)} {pillars[key].toFixed(2)}
          </span>
        ))}
        <span className="inline-flex items-center gap-1 tabular-nums">
          <span className="inline-block h-0.5 w-4 bg-[#818CF8]" />
          {t('Left total {value}', { value: leftCumSla.toFixed(2) })}
        </span>
      </div>

      <div className="mt-2 flex h-3.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
        {PILLAR_KEYS.map((key) => {
          const share = pillarTotal > 1e-12 ? (pillars[key] / pillarTotal) * 100 : 0;
          return (
            <div
              key={key}
              title={`${pillarLabel(key)} ${pillars[key].toFixed(2)}`}
              style={{ width: `${share}%`, backgroundColor: PILLAR_COLORS[key] }}
              className="h-full"
            />
          );
        })}
      </div>

      <div className="mt-2 grid grid-cols-3 gap-1.5 xl:grid-cols-6">
        <div className={tileClass}>
          <span className={tileLabel}>{t('Snapshot SLA_v3')}</span>
          <span className={tileValue}>{rightCumSla.toFixed(2)}</span>
        </div>
        <div className={tileClass}>
          <span className={tileLabel}>{t('Δ vs Left')}</span>
          <span
            className={`${tileValue} ${
              deltaSla < -1e-12
                ? 'text-emerald-700 dark:text-emerald-300'
                : deltaSla > 1e-12
                  ? 'text-rose-700 dark:text-rose-300'
                  : ''
            }`}
          >
            {fmtSigned(deltaSla)}
          </span>
        </div>
        <div className={tileClass}>
          <span className={tileLabel}>{t('Worst Node Age')}</span>
          <span className={tileValue}>{snap ? snap.right.worstAge.toFixed(2) : '0.00'}s</span>
        </div>
        <div className={tileClass}>
          <span className={tileLabel}>{t('Mean Node Age')}</span>
          <span className={tileValue}>{snap ? snap.right.meanAge.toFixed(2) : '0.00'}s</span>
        </div>
        <div className={tileClass}>
          <span className={tileLabel}>{t('Mean rb_eff')}</span>
          <span className={tileValue}>{meanRbEff.toFixed(3)}</span>
        </div>
        <div className={tileClass}>
          <span className={tileLabel}>{t('5-Pillar Sum Check')}</span>
          <span
            className={`${tileValue} ${
              sumCheckOk ? 'text-emerald-700 dark:text-emerald-300' : 'text-rose-700 dark:text-rose-300'
            }`}
          >
            Δ={sumCheckErr.toExponential(2)} {sumCheckOk ? '✓' : '✗'}
          </span>
        </div>
      </div>
    </section>
  );
}
