import { useMemo, useState, type JSX } from 'react';
import type { SimulationController } from '../hooks/useSimulationController';
import { buildScenarioInputPreview } from '../engine/stochasticLab';
import type { StochasticTier, TrialComparator } from '../engine/stochasticLab';
import { useLocale } from '../i18n/LocaleContext';

export interface StochasticLabPanelProps {
  controller: SimulationController;
}

const TIERS: { value: StochasticTier; labelKey: 'Best (Calm)' | 'Average (Dynamic)' | 'Worst (Storm)' }[] = [
  { value: 'calm', labelKey: 'Best (Calm)' },
  { value: 'dynamic', labelKey: 'Average (Dynamic)' },
  { value: 'storm', labelKey: 'Worst (Storm)' },
];

const COMPARATORS: { value: TrialComparator; labelKey: 'vs Fixed-C2' | 'vs RPQ' | 'vs Trust-OFF' | 'vs Scrambled Weights (6,023)' | 'vs M=1' }[] = [
  { value: 'fixed_c2', labelKey: 'vs Fixed-C2' },
  { value: 'rpq', labelKey: 'vs RPQ' },
  { value: 'v22c_trust_off', labelKey: 'vs Trust-OFF' },
  { value: 'scrambled_v22c', labelKey: 'vs Scrambled Weights (6,023)' },
  { value: 'v22c_m1', labelKey: 'vs M=1' },
];

const segmentedBase =
  'inline-flex h-9 items-center rounded-md border px-2.5 text-xs font-medium tabular-nums transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600';
const segmentedOn =
  'border-slate-900 bg-slate-900 text-white dark:border-slate-100 dark:bg-slate-100 dark:text-slate-900';
const segmentedOff =
  'border-slate-300 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700';

function fingerprintHex(fingerprint: string): string {
  const tagged = /fp=([0-9a-fA-F]{8})/.exec(fingerprint);
  if (tagged) {
    return tagged[1].toLowerCase();
  }
  const tail = /([0-9a-fA-F]{8})$/.exec(fingerprint);
  if (tail) {
    return tail[1].toLowerCase();
  }
  return fingerprint.replace(/[^0-9a-fA-F]/g, '').slice(-8).toLowerCase();
}

function signedValue(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}`;
}

function clamp01(value: number): number {
  return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
}

const PLOT_X0 = 8;
const PLOT_X1 = 472;
const PLOT_Y0 = 8;
const PLOT_Y1 = 64;

export function StochasticLabPanel({ controller }: StochasticLabPanelProps): JSX.Element {
  const { t } = useLocale();
  const lab = controller.lab;
  const scenario = lab.scenario;
  const [dismissed, setDismissed] = useState(false);
  const preview = useMemo(() => buildScenarioInputPreview(lab.scenario), [lab.scenario]);

  const activeTier = TIERS.find((tierItem) => tierItem.value === lab.tier) ?? TIERS[1];
  const trial = lab.trial;
  const showTrial = trial !== null && !dismissed;
  const progressPct =
    lab.count > 0 ? Math.min(100, Math.max(0, (lab.trialDone / lab.count) * 100)) : 0;

  const fpTail = preview.fingerprintTail || fingerprintHex(scenario.fingerprint);
  const plotW = PLOT_X1 - PLOT_X0;
  const plotH = PLOT_Y1 - PLOT_Y0;
  const xForIndex = (index: number, count: number): number =>
    count <= 1 ? PLOT_X0 : PLOT_X0 + (index / (count - 1)) * plotW;
  const yForPoint = (value: number): number => PLOT_Y1 - clamp01(value) * plotH;
  const profilePath =
    preview.points.length > 0
      ? preview.points
          .map((value, index) => {
            const x = xForIndex(index, preview.points.length).toFixed(2);
            const y = yForPoint(value).toFixed(2);
            return `${index === 0 ? 'M' : 'L'}${x},${y}`;
          })
          .join(' ')
      : `M${PLOT_X0},${PLOT_Y1}`;
  const areaPath =
    preview.points.length > 0
      ? `${profilePath} L${xForIndex(preview.points.length - 1, preview.points.length).toFixed(2)},${PLOT_Y1} L${PLOT_X0},${PLOT_Y1} Z`
      : '';

  return (
    <section
      aria-label={t('Unseen Random Lab')}
      className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-700 dark:bg-slate-900"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold tracking-wide">{t('Unseen Random Lab')}</h3>
          <p className="mt-0.5 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
            {t('Stochastic trial vs V2.2c (M=64) · same exogenous stream both arms')}
          </p>
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          id="lab-new-seed"
          data-testid="btn-generate-random"
          aria-label={t('Generate Random Data')}
          onClick={() => lab.newRandomSeed()}
          className="h-9 rounded-md bg-slate-900 px-3 text-xs font-semibold text-white transition-colors hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:bg-white dark:text-slate-900 dark:hover:bg-slate-200"
        >
          {t('Generate Random Data')}
        </button>

        <div
          className="flex items-center gap-0.5 rounded-md border border-slate-200 bg-slate-50 p-0.5 dark:border-slate-700 dark:bg-slate-800/60"
          role="group"
          aria-label={t('Unseen Random Lab')}
        >
          {TIERS.map((tierItem) => {
            const selected = lab.tier === tierItem.value;
            return (
              <button
                key={tierItem.value}
                type="button"
                data-tier={tierItem.value}
                data-testid={`lab-tier-${tierItem.value}`}
                aria-pressed={selected}
                onClick={() => lab.setTier(tierItem.value)}
                className={`${segmentedBase} ${selected ? segmentedOn : segmentedOff}`}
              >
                {t(tierItem.labelKey)}
              </button>
            );
          })}
        </div>

        <input
          type="text"
          data-testid="lab-seed-input"
          aria-label={t('Seed')}
          inputMode="numeric"
          value={lab.seedInput}
          onChange={(event) => lab.setSeedInput(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter') {
              lab.applySeedInput();
            }
          }}
          className="h-9 w-28 rounded-md border border-slate-200 bg-white px-2 text-xs tabular-nums text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
        />
        <button
          type="button"
          data-testid="lab-apply-seed"
          aria-label={t('Apply seed')}
          onClick={() => lab.applySeedInput()}
          className={`${segmentedBase} ${segmentedOff}`}
        >
          {t('Apply')}
        </button>

        <select
          data-testid="lab-comparator"
          aria-label={t('Comparator')}
          value={lab.comparator}
          onChange={(event) => lab.setComparator(event.target.value as TrialComparator)}
          className="h-9 rounded-md border border-slate-200 bg-white px-1.5 text-xs text-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
        >
          {COMPARATORS.map((option) => (
            <option key={option.value} value={option.value}>
              {t(option.labelKey)}
            </option>
          ))}
        </select>

        <button
          type="button"
          id="lab-run-btn"
          data-testid="btn-run-10-seeds"
          disabled={lab.trialRunning}
          onClick={() => {
            setDismissed(false);
            void lab.runTrial();
          }}
          className="h-9 rounded-md border border-slate-300 bg-white px-3 text-xs font-semibold text-slate-900 transition-colors hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 disabled:cursor-not-allowed disabled:opacity-60 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700"
        >
          {lab.trialRunning
            ? t('Running…')
            : t('Run {count} Random Tests', { count: lab.count })}
        </button>
      </div>

      <div className="mt-3 rounded-lg border border-slate-200 bg-[#F8FAFC] p-3 dark:border-slate-700 dark:bg-slate-800/60">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h4 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
            {t('Live generated input')}
          </h4>
          <span className="text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
            {preview.scheduleSummary}
          </span>
        </div>

        <div className="mt-2 grid gap-3 lg:grid-cols-5">
          <div className="min-w-0 lg:col-span-2">
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              {t('Generated parameters')}
            </p>
            <p className="mono-num mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs tabular-nums text-slate-800 dark:text-slate-100">
              <span>{`Seed #${scenario.seed}`}</span>
              <span>{`fp:${fpTail}`}</span>
              <span>{`N=${scenario.N}`}</span>
              <span>{`Cond ${scenario.cond}`}</span>
              <span>{`b_cap=${scenario.bCap === 0 ? '∞' : scenario.bCap}`}</span>
              <span>{`ρ=${scenario.baseRho.toFixed(3)}`}</span>
              <span>{`p_loss=${scenario.pLoss.toFixed(3)}`}</span>
            </p>
            <p className="mt-1 text-[11px] leading-snug tabular-nums text-slate-500 dark:text-slate-400">
              {`${preview.outageCount} ${t('Outage')} · ${preview.burstCount} ${t('Burst')} · ${preview.deratingCount} ${t('Schedule')} · peak ${preview.peakSimultaneousDownNodes}`}
            </p>
          </div>

          <div className="min-w-0 lg:col-span-3">
            <svg
              data-testid="random-input-sparkline"
              data-points={preview.points.map((value) => value.toFixed(4)).join(',')}
              viewBox="0 0 480 84"
              preserveAspectRatio="none"
              className="h-[72px] w-full shrink-0"
              role="img"
              aria-label={`${t('Live generated input')} · Seed ${scenario.seed} · ${preview.scheduleSummary}`}
            >
              {preview.outageSpans.map(([start, end], index) => (
                <rect
                  key={`outage-${index}`}
                  x={PLOT_X0 + start * plotW}
                  y={PLOT_Y0}
                  width={Math.max(0, (end - start) * plotW)}
                  height={plotH}
                  fill="#DC2626"
                  fillOpacity={0.12}
                />
              ))}
              {preview.burstSpans.map(([start, end], index) => (
                <rect
                  key={`burst-${index}`}
                  x={PLOT_X0 + start * plotW}
                  y={PLOT_Y0}
                  width={Math.max(0, (end - start) * plotW)}
                  height={plotH}
                  fill="#D97706"
                  fillOpacity={0.1}
                />
              ))}
              <rect
                x={PLOT_X0}
                y={PLOT_Y0}
                width={plotW}
                height={plotH}
                fill="none"
                stroke="#E2E8F0"
                strokeWidth={1}
              />
              {areaPath !== '' && (
                <path d={areaPath} fill="#2563EB" fillOpacity={0.06} stroke="none" />
              )}
              <path
                data-testid="random-input-profile"
                d={profilePath}
                fill="none"
                stroke="#2563EB"
                strokeWidth={1.8}
                strokeLinejoin="round"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
              />
              <text x={PLOT_X0} y={78} fontSize={9} fill="#64748B">
                t=0
              </text>
              <text x={PLOT_X1} y={78} fontSize={9} fill="#64748B" textAnchor="end">
                {`t=${preview.horizonTicks}`}
              </text>
            </svg>
            <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-600 dark:text-slate-300">
              <span className="inline-flex items-center gap-1">
                <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: '#2563EB' }} aria-hidden="true" />
                {t('Fresh')}
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: '#DC2626' }} aria-hidden="true" />
                {t('Outage')}
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: '#D97706' }} aria-hidden="true" />
                {t('Burst')}
              </span>
            </div>
          </div>
        </div>

        <p data-testid="lab-fingerprint" className="mono-num mt-2 break-words text-[11px] leading-snug text-slate-500 dark:text-slate-400">
          {t(
            'Seed #{seed} · {tier} · N={N} · Cond {cond} · b_cap={bCap} · p_loss={p} · {o} outage waves · {b} burst waves · {d} derating waves · fp:{fp}',
            {
              seed: scenario.seed,
              tier: t(activeTier.labelKey),
              N: scenario.N,
              cond: scenario.cond,
              bCap: scenario.bCap === 0 ? '∞' : scenario.bCap,
              p: scenario.pLoss.toFixed(2),
              o: scenario.schedule.outageWaves.length,
              b: scenario.schedule.backlogBurstWaves.length,
              d: scenario.schedule.deratingWaves.length,
              fp: fingerprintHex(scenario.fingerprint),
            },
          )}
        </p>
      </div>

      {lab.trialRunning && (
        <div className="mt-2">
          <div
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={lab.count}
            aria-valuenow={lab.trialDone}
            aria-label={t('{done}/{count} seeds', { done: lab.trialDone, count: lab.count })}
            className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"
          >
            <div
              className="h-full bg-slate-900 transition-[width] duration-150 dark:bg-slate-100"
              style={{ width: `${progressPct}%` }}
            />
          </div>
          <p className="mt-1 text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
            {t('{done}/{count} seeds', { done: lab.trialDone, count: lab.count })}
          </p>
        </div>
      )}

      {showTrial && trial !== null && (
        <div className="mt-3 rounded-lg border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <div className="flex items-start justify-between gap-2">
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] tabular-nums text-slate-600 dark:text-slate-300">
              <span>
                <span className="font-medium text-slate-500 dark:text-slate-400">{t('Win Rate')}</span>{' '}
                <span className="font-semibold">
                  {trial.aggregate.wins} / {trial.aggregate.count} · {(trial.aggregate.winRate * 100).toFixed(1)}%
                </span>
              </span>
              <span>
                <span className="font-medium text-slate-500 dark:text-slate-400">{t('Mean ΔSLA')}</span>{' '}
                <span className="font-semibold">{signedValue(trial.aggregate.meanDeltaSla)}</span>
              </span>
              <span>
                <span className="font-medium text-slate-500 dark:text-slate-400">{t('Median ΔSLA')}</span>{' '}
                <span className="font-semibold">{signedValue(trial.aggregate.medianDeltaSla)}</span>
              </span>
              <span>
                <span className="font-medium text-slate-500 dark:text-slate-400">{t('Best seed')}</span>{' '}
                <span className="font-semibold">{trial.aggregate.bestSeed}</span>
              </span>
              <span>
                <span className="font-medium text-slate-500 dark:text-slate-400">{t('Worst seed')}</span>{' '}
                <span className="font-semibold">{trial.aggregate.worstSeed}</span>
              </span>
              <span className="font-medium text-slate-500 dark:text-slate-400">
                {t('Invariant Violations: {n}', { n: trial.aggregate.totalViolations })}
              </span>
            </div>
            <button
              type="button"
              aria-label={t('Dismiss trial panel')}
              onClick={() => setDismissed(true)}
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded border border-slate-200 text-xs text-slate-500 transition-colors hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-700 dark:text-slate-400 dark:hover:bg-slate-800"
            >
              ×
            </button>
          </div>

          <p className="mt-1.5 text-[11px] text-slate-500 dark:text-slate-400">
            {t('Click a row to load that exact seed')}
          </p>

          <div className="mt-1 overflow-x-auto">
            <table className="w-full text-left text-[11px] tabular-nums">
              <thead>
                <tr className="text-slate-500 dark:text-slate-400">
                  <th className="py-1 pr-2 font-medium">{t('Seed')}</th>
                  <th className="py-1 pr-2 font-medium">{t('World Spec')}</th>
                  <th className="py-1 pr-2 font-medium">{t('Baseline SLA')}</th>
                  <th className="py-1 pr-2 font-medium">{t('ShadowNet SLA')}</th>
                  <th className="py-1 pr-2 font-medium">{t('ΔSLA')}</th>
                  <th className="py-1 font-medium">{t('Result')}</th>
                </tr>
              </thead>
              <tbody>
                {trial.rows.map((row) => {
                  const winnerText =
                    row.winner === 'right' ? t('Right wins') : row.winner === 'left' ? t('Left wins') : t('Tie');
                  const winnerClass =
                    row.winner === 'right'
                      ? 'font-semibold text-emerald-600'
                      : row.winner === 'left'
                        ? 'font-semibold text-rose-600'
                        : 'text-slate-500 dark:text-slate-400';
                  return (
                    <tr key={row.seed} className="border-t border-slate-200 text-slate-700 dark:border-slate-700 dark:text-slate-200">
                      <td className="py-1 pr-2">
                        <button
                          type="button"
                          data-testid="lab-trial-row"
                          aria-label={t('Load seed {seed}', { seed: row.seed })}
                          onClick={() => lab.loadSeed(row.seed)}
                          className="rounded px-1 py-0.5 font-semibold text-slate-800 underline-offset-2 transition-colors hover:bg-slate-100 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-slate-100 dark:hover:bg-slate-800"
                        >
                          {row.seed}
                        </button>
                      </td>
                      <td className="py-1 pr-2">
                        {`N=${row.N} · Cond ${row.cond} · b_cap=${row.bCap === 0 ? '∞' : row.bCap} · p_loss=${row.pLoss.toFixed(2)}`}
                      </td>
                      <td className="py-1 pr-2">{row.leftSla.toFixed(2)}</td>
                      <td className="py-1 pr-2">{row.rightSla.toFixed(2)}</td>
                      <td className="py-1 pr-2">{signedValue(row.deltaSla)}</td>
                      <td className={`py-1 ${winnerClass}`}>{winnerText}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
