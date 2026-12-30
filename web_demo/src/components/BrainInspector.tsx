import type { DemoMode, ObserverView, StageSnapshot } from '../hooks/useSimulationController';
import { useLocale } from '../i18n/LocaleContext';

export interface BrainInspectorProps {
  snapshot: StageSnapshot;
  observerView: ObserverView;
  onObserverViewChange: (v: ObserverView) => void;
  mode: DemoMode;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function fmtSigned(value: number, digits = 3): string {
  const sign = value >= 0 ? '+' : '-';
  return `${sign}${Math.abs(value).toFixed(digits)}`;
}

const CARD_CLASS =
  'sce-fade rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900';
const CARD_TITLE_CLASS =
  'text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400';
const LABEL_CLASS = 'text-[11px] text-slate-500 dark:text-slate-400';

export function BrainInspector(props: BrainInspectorProps) {
  const { t } = useLocale();
  const { snapshot, observerView, onObserverViewChange, mode } = props;
  const brain = snapshot.brain;
  const right = snapshot.right;

  /* ---- Card A: trust-region valve gauge geometry (0.00 .. 0.45) ---- */
  const gaugeX0 = 26;
  const gaugeX1 = 284;
  const gaugeW = gaugeX1 - gaugeX0;
  const trackY = 60;
  const xOf = (value: number): number =>
    gaugeX0 + (Math.min(0.45, Math.max(0, value)) / 0.45) * gaugeW;

  const rbBase = right.rbBase;
  const trustLow = right.trustLow;
  const trustHigh = Math.max(trustLow, right.trustHigh);
  const bandX0 = xOf(trustLow);
  const bandX1 = xOf(trustHigh);
  const bandMidX = (bandX0 + bandX1) / 2;
  const baseX = xOf(rbBase);
  // Arrow endpoint reflects the raw GRU mu proposal (rbBase + muRb clipped
  // to [0,0.45]); deltaRbRaw already includes the -0.20 centering and must
  // not be added to rbBase again (D-05).
  const arrowEndX = xOf(Math.min(0.45, Math.max(0, rbBase + brain.muRb)));
  const arrowDir = brain.muRb >= 0 ? 1 : -1;
  const thumbX = xOf(brain.rbEff);
  const clamped = brain.wasClampedLow || brain.wasClampedHigh;
  const thumbColor = clamped ? '#F59E0B' : '#10B981';
  const effLabelX = Math.min(238, Math.max(56, thumbX));
  const effAnchor = thumbX > 212 ? 'end' : thumbX < 88 ? 'start' : 'middle';
  const effTextX = effAnchor === 'end' ? gaugeX1 : effAnchor === 'start' ? gaugeX0 : effLabelX;
  const rpqLabelX = Math.min(246, Math.max(52, baseX));
  const arrowLabelX = Math.min(200, Math.max(54, (baseX + arrowEndX) / 2));
  // Bonus overlap fix: when the thumb is far right, rb_eff and mu labels
  // would collide at y=15 — drop the mu readout to y=28.
  const muY = thumbX > 200 ? 28 : 15;
  // Normalised decision countdown (D-21): 0 at a decision tick, in macros.
  const countdownN =
    brain.mRb > 0
      ? (((brain.ticksUntilNextRbDecision % brain.mRb) + brain.mRb) % brain.mRb)
      : 0;

  const valveCaption =
    snapshot.bCap <= 0
      ? t('Full [0, 0.45] (unbounded buffer)')
      : brain.trustRegionOn
        ? t('[0.65·rb_base, min(0.45, rb_base+0.10)] (finite buffer)')
        : t('Trust OFF · [0, 0.45] unconstrained');

  /* ---- Card B: heartbeat ring geometry ---- */
  const ringR = 36;
  const ringC = 2 * Math.PI * ringR;
  const ringProgress = clamp01(brain.heartProgress);
  const hFrac = clamp01(brain.hL2Norm / 4.0);
  const decisionActive = brain.isDecisionTickRb;
  const topBoostText =
    brain.topDeltaNIdx >= 0
      ? `n${brain.topDeltaNIdx} (${fmtSigned(brain.topDeltaNVal, 2)})`
      : '—';
  const suppressedText =
    brain.suppressedNodeIdx >= 0
      ? `n${brain.suppressedNodeIdx} (${fmtSigned(brain.suppressedDeltaNVal, 2)})`
      : '—';

  /* ---- Card C: shadow observer ---- */
  const dotSizeClass = snapshot.N > 32 ? 'h-1.5 w-1.5' : 'h-2 w-2';
  const segBase =
    'h-7 flex-1 rounded px-2 text-[11px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500';

  return (
    <section aria-label={t('Brain inspector')} className="tabular-nums grid grid-cols-1 gap-2 md:grid-cols-3">
      {/* Card A — Safe Trust-Region Valve */}
      <div className={CARD_CLASS}>
        <div className="flex items-baseline justify-between gap-2">
          <h3 className={CARD_TITLE_CLASS}>{t('Safe Trust-Region Valve')}</h3>
          <span className="mono-num text-[10px] text-slate-400 dark:text-slate-500">0.00–0.45</span>
        </div>

        <svg
          viewBox="0 0 300 100"
          className="mt-1 h-auto w-full"
          role="img"
          aria-label={t('Trust region valve: rb base {base}, effective {eff}', {
            base: rbBase.toFixed(3),
            eff: brain.rbEff.toFixed(3),
          })}
        >
          {/* effective readout */}
          <text
            x={effTextX}
            y={15}
            textAnchor={effAnchor}
            fontSize="13"
            fontWeight={700}
            fill={thumbColor}
          >
            {`rb_eff ${brain.rbEff.toFixed(3)}`}
          </text>
          <text
            x={gaugeX1}
            y={muY}
            textAnchor="end"
            fontSize="9.5"
            fill="#94A3B8"
            className="mono-num"
          >
            {`mu ${brain.muRb.toFixed(3)}`}
          </text>

          {/* GRU delta arrow */}
          <line
            x1={baseX}
            y1={32}
            x2={arrowEndX}
            y2={32}
            stroke="#818CF8"
            strokeWidth="2"
            strokeLinecap="round"
            className="sce-flowline"
          />
          <polygon
            points={
              arrowDir > 0
                ? `${arrowEndX},32 ${arrowEndX - 7},28.5 ${arrowEndX - 7},35.5`
                : `${arrowEndX},32 ${arrowEndX + 7},28.5 ${arrowEndX + 7},35.5`
            }
            fill="#818CF8"
          />
          <text
            x={arrowLabelX}
            y={24}
            textAnchor="middle"
            fontSize="9.5"
            fill="#818CF8"
            className="mono-num"
          >
            {t('GRU mu {value}', { value: fmtSigned(brain.muRb) })}
          </text>

          {/* RPQ anchor label */}
          <text
            x={rpqLabelX}
            y={46}
            textAnchor="middle"
            fontSize="9.5"
            fill="#818CF8"
            className="mono-num"
          >
            {t('RPQ rb_base {base}', { base: rbBase.toFixed(3) })}
          </text>

          {/* base track */}
          <rect
            x={gaugeX0}
            y={trackY - 6}
            width={gaugeW}
            height={12}
            rx={3}
            className="fill-slate-200 dark:fill-slate-700"
            opacity={0.55}
          />

          {/* safe band or disabled band */}
          {brain.trustRegionOn ? (
            <rect
              x={bandX0}
              y={trackY - 6}
              width={Math.max(2, bandX1 - bandX0)}
              height={12}
              rx={3}
              fill="#10B981"
              opacity={0.38}
            />
          ) : (
            <rect
              x={gaugeX0}
              y={trackY - 6}
              width={gaugeW}
              height={12}
              rx={3}
              fill="#F43F5E"
              opacity={0.14}
              stroke="#F43F5E"
              strokeWidth="1.2"
              strokeDasharray="5 4"
            />
          )}

          {/* RPQ diamond */}
          <polygon
            points={`${baseX},${trackY - 11} ${baseX + 6},${trackY} ${baseX},${trackY + 11} ${baseX - 6},${trackY}`}
            fill="#818CF8"
            stroke="#E0E7FF"
            strokeWidth="1"
          />

          {/* effective thumb */}
          {clamped && <circle cx={thumbX} cy={trackY} r={12} fill={thumbColor} opacity={0.22} />}
          <circle cx={thumbX} cy={trackY} r={7.5} fill={thumbColor} stroke="#FFFFFF" strokeWidth="1.6" />

          {/* band caption */}
          {brain.trustRegionOn ? (
            <text
              x={bandMidX}
              y={trackY + 18}
              textAnchor="middle"
              fontSize="9.5"
              fill="#10B981"
              className="mono-num"
            >
              {t('Safe [{low}, {high}]', {
                low: trustLow.toFixed(2),
                high: trustHigh.toFixed(2),
              })}
            </text>
          ) : (
            <text
              x={(gaugeX0 + gaugeX1) / 2}
              y={trackY + 18}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight={700}
              fill="#F43F5E"
            >
              {t('TRUST REGION DISABLED')}
            </text>
          )}

          {/* axis ticks */}
          {[0, 0.15, 0.3, 0.45].map((tickValue) => (
            <g key={tickValue}>
              <line
                x1={xOf(tickValue)}
                y1={trackY + 22}
                x2={xOf(tickValue)}
                y2={trackY + 26}
                stroke="#94A3B8"
                strokeWidth="1"
              />
              <text
                x={xOf(tickValue)}
                y={trackY + 36}
                textAnchor="middle"
                fontSize="9"
                className="fill-slate-500 dark:fill-slate-400"
              >
                {tickValue.toFixed(2)}
              </text>
            </g>
          ))}
        </svg>

        <div className="mt-1 flex flex-wrap items-center gap-1.5">
          {brain.wasClampedLow ? (
            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-800 dark:bg-amber-950 dark:text-amber-300">
              {t('CLAMPED LOW')}
            </span>
          ) : brain.wasClampedHigh ? (
            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-800 dark:bg-amber-950 dark:text-amber-300">
              {t('CLAMPED HIGH')}
            </span>
          ) : (
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-bold text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              {t('UNCLAMPED')}
            </span>
          )}
          <span className="mono-num text-[11px] text-slate-600 dark:text-slate-300">
            {t('Δrb applied {value}', { value: fmtSigned(brain.deltaRbApplied) })}
          </span>
          {mode === 'replay' && !brain.usedLiveTsEngine && (
            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold text-amber-800 dark:bg-amber-950 dark:text-amber-300">
              {t('Interpolated snapshot · brain values at decision frames only')}
            </span>
          )}
        </div>
        <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">{valveCaption}</p>
        {!brain.active && (
          <p className="mt-0.5 text-[11px] italic text-slate-400 dark:text-slate-500">
            {t('Right policy is non-neural — gauge shows recorded / rule values.')}
          </p>
        )}
      </div>

      {/* Card B — Two-Timescale Heartbeat */}
      <div className={CARD_CLASS}>
        <div className="flex items-center justify-between gap-2">
          <h3 className={CARD_TITLE_CLASS}>
            {t('Two-Timescale Heartbeat · M={m}', { m: brain.mRb })}
          </h3>
          <span
            className={
              decisionActive
                ? 'rounded bg-emerald-500 px-1.5 py-0.5 text-[10px] font-bold text-white'
                : 'rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-bold text-slate-600 dark:bg-slate-800 dark:text-slate-300'
            }
          >
            {decisionActive ? t('DECISION') : t('HOLD')}
          </span>
        </div>

        <div className="mt-1 flex items-center gap-3">
          <svg
            width="92"
            height="92"
            viewBox="0 0 96 96"
            className="shrink-0"
            role="img"
            aria-label={t('Heartbeat ring, M {m}, progress {pct} percent', {
              m: brain.mRb,
              pct: Math.round(ringProgress * 100),
            })}
            style={
              decisionActive
                ? { filter: 'drop-shadow(0 0 6px rgba(16,185,129,0.85))' }
                : undefined
            }
          >
            <circle
              cx={48}
              cy={48}
              r={ringR}
              fill="none"
              strokeWidth="7"
              className="stroke-slate-200 dark:stroke-slate-700"
            />
            <circle
              cx={48}
              cy={48}
              r={ringR}
              fill="none"
              stroke={decisionActive ? '#10B981' : '#38BDF8'}
              strokeWidth="7"
              strokeLinecap="round"
              strokeDasharray={ringC}
              strokeDashoffset={ringC * (1 - ringProgress)}
              transform="rotate(-90 48 48)"
            />
            <text
              x={48}
              y={45}
              textAnchor="middle"
              fontSize="12"
              fontWeight={700}
              className="fill-slate-800 dark:fill-slate-100"
            >
              {brain.mRb === 1 ? t('M=1') : t('t % {m}', { m: brain.mRb })}
            </text>
            <text
              x={48}
              y={59}
              textAnchor="middle"
              fontSize="9"
              className="fill-slate-500 dark:fill-slate-400"
            >
              {brain.mRb === 1
                ? t('(every tick)')
                : t('{inCycle} / {m}', {
                    inCycle: brain.tickInCycle.toFixed(1),
                    m: brain.mRb,
                  })}
            </text>
          </svg>

          <div className="min-w-0 flex-1 space-y-1.5 text-[11px]">
            <p
              className={
                decisionActive
                  ? 'font-semibold text-emerald-600 dark:text-emerald-400'
                  : 'text-slate-500 dark:text-slate-400'
              }
            >
              {!brain.active
                ? t('NON-NEURAL · recorded values')
                : decisionActive
                  ? t('AI ACTIVE · DECISION · 6,023 params')
                  : t('HOLD · offset held (forward every macro)')}
            </p>
            <p className="mono-num text-slate-700 dark:text-slate-200">
              {t('inference {ms} ms', { ms: brain.inferenceMs.toFixed(3) })}
            </p>
            <div>
              <div className="flex items-baseline justify-between">
                <span className={LABEL_CLASS}>{t('GRU(32) ‖h‖₂')}</span>
                <span className="mono-num text-slate-700 dark:text-slate-200">
                  {brain.hL2Norm.toFixed(3)}
                </span>
              </div>
              <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full rounded bg-sky-500 transition-[width] duration-150"
                  style={{ width: `${Math.round(hFrac * 100)}%` }}
                />
              </div>
            </div>
            <p className="text-slate-600 dark:text-slate-300">
              {t('next AI decision in {n} macros', { n: countdownN })}
            </p>
            <p className="mono-num text-slate-600 dark:text-slate-300">
              {t('M_node={m} · node tick {state}', {
                m: brain.mNode,
                state: brain.isDecisionTickNode ? t('ACTIVE') : t('HELD'),
              })}
            </p>
          </div>
        </div>

        <p className="mono-num mt-2 border-t border-slate-200 pt-1.5 text-[11px] text-slate-600 dark:border-slate-800 dark:text-slate-300">
          {t('Top boost {top} · suppressed {suppressed}', {
            top: topBoostText,
            suppressed: suppressedText,
          })}
        </p>
      </div>

      {/* Card C — Shadow Observer */}
      <div className={CARD_CLASS}>
        <div className="flex items-center justify-between gap-2">
          <h3 className={CARD_TITLE_CLASS}>{t('Shadow Observer (g14)')}</h3>
          {brain.usedLiveTsEngine ? (
            <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-[9px] font-bold tracking-wide text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300">
              {t('LIVE TS ENGINE')}
            </span>
          ) : (
            <span className="text-[10px] italic text-slate-400 dark:text-slate-500">
              {t('recorded / interpolated')}
            </span>
          )}
        </div>

        <div
          role="group"
          aria-label={t('Observer view')}
          className="mt-2 flex items-center gap-0.5 rounded-md border border-slate-300 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-800"
        >
          <button
            type="button"
            aria-pressed={observerView === 'true'}
            onClick={() => onObserverViewChange('true')}
            className={
              observerView === 'true'
                ? `${segBase} bg-sky-500 text-white shadow-sm`
                : `${segBase} text-slate-600 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-700`
            }
          >
            {t('True Environment')}
          </button>
          <button
            type="button"
            aria-pressed={observerView === 'believed'}
            onClick={() => onObserverViewChange('believed')}
            className={
              observerView === 'believed'
                ? `${segBase} bg-amber-500 text-white shadow-sm`
                : `${segBase} text-slate-600 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-700`
            }
          >
            {t('AI Believed State (g14)')}
          </button>
        </div>

        <div className="mt-2.5">
          <div className="flex items-baseline justify-between text-[11px]">
            <span className={LABEL_CLASS}>{t('g14 telemetry-stale EMA')}</span>
            <span className="mono-num font-semibold text-slate-700 dark:text-slate-200">
              {brain.g14Rate.toFixed(4)}
            </span>
          </div>
          <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded bg-slate-200 dark:bg-slate-800">
            <div
              className="h-full rounded bg-amber-500 transition-[width] duration-150"
              style={{ width: `${Math.round(clamp01(brain.g14Rate) * 100)}%` }}
            />
          </div>
        </div>

        <p
          className={`mt-2.5 text-[11px] font-medium ${
            brain.mismatchCount > 0
              ? 'text-rose-600 dark:text-rose-400'
              : 'text-emerald-600 dark:text-emerald-400'
          }`}
        >
          {t('Belief-vs-Truth mismatched nodes: {count} / {total}', {
            count: brain.mismatchCount,
            total: snapshot.N,
          })}
        </p>
        <div className="mt-1 flex flex-wrap items-center gap-1" aria-hidden="true">
          {right.nodes.map((node) => {
            const mismatched = node.believedOutage !== node.trueOutage;
            return (
              <span
                key={node.id}
                title={`n${node.id} ${mismatched ? t('mismatched') : t('ok')}`}
                className={`${dotSizeClass} rounded-full ${
                  mismatched ? 'bg-rose-500' : 'bg-emerald-500'
                }`}
              />
            );
          })}
        </div>

        <p className="mt-2 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
          {t(
            'Shadow-Causal: the AI observes only delayed/noisy telemetry — mismatch is where true outages differ from believed state.',
          )}
        </p>
        <p className="mt-1 text-[10px] italic text-slate-400 dark:text-slate-500">
          {mode === 'replay'
            ? t('Replay: belief from recorded telemetry frames.')
            : t('Sandbox: belief from live causal telemetry.')}
        </p>
      </div>
    </section>
  );
}
