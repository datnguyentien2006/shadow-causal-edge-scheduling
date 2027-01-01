import type { JSX } from 'react';
import type { SimulationController } from '../hooks/useSimulationController';
import { replayArmLabel } from '../hooks/useSimulationController';
import type { KnockoutMode } from '../engine';
import { useLocale } from '../i18n/LocaleContext';
import { PlaybackBar } from './PlaybackBar';

export interface PolicyRacePanelProps {
  controller: SimulationController;
}

const segBase =
  'px-2 py-1 rounded-md text-xs font-medium border transition-colors tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600';
const segOn =
  'bg-slate-900 text-white border-slate-900 dark:bg-slate-100 dark:text-slate-900 dark:border-slate-100';
const segOff =
  'bg-white text-slate-700 border-slate-300 hover:bg-slate-100 dark:bg-slate-800 dark:text-slate-200 dark:border-slate-600 dark:hover:bg-slate-700';

const SHORT_SCENARIO_LABELS: Record<
  string,
  '1. Outage Rescue' | '2. Trust Shield' | '3. Cadence M=64' | '4. Trade-off Shift'
> = {
  replay_01_condA_outage_rescue: '1. Outage Rescue',
  replay_02_condB_safe_trust_region: '2. Trust Shield',
  replay_03_condB_cadence_m64_vs_m1: '3. Cadence M=64',
  replay_04_moduleD_4phase_shift: '4. Trade-off Shift',
};

export function PolicyRacePanel({ controller }: PolicyRacePanelProps): JSX.Element {
  const { t, td } = useLocale();
  const snap = controller.snapshot;
  const replay = controller.replay;
  const sandbox = controller.sandbox;
  const bundle = replay.bundle;
  const activeScenarioEntry = replay.bundlesMeta.find((entry) => entry.id === replay.bundleId);
  const activeScenarioMeta = activeScenarioEntry
    ? replay.scenarioMeta[activeScenarioEntry.id]
    : undefined;
  const activeScenarioCaption =
    activeScenarioEntry !== undefined
      ? `${t('N={n} · Cond {cond} · {frames} frames', {
          n: activeScenarioEntry.N,
          cond: activeScenarioEntry.cond,
          frames: activeScenarioEntry.frameCount,
        })}${activeScenarioMeta ? ` · ${td(activeScenarioMeta.badge)}` : ''}${replay.loadingBundle ? ` ${t('· loading…')}` : ''}`
      : null;

  const leftSla = snap ? snap.left.cumSla : 0;
  const rightSla = snap ? snap.right.cumSla : 0;
  const deltaSla = rightSla - leftSla;
  const leftWorst = snap ? snap.left.worstAge : 0;
  const rightWorst = snap ? snap.right.worstAge : 0;
  const deltaWorst = rightWorst - leftWorst;
  const deltaTextClass =
    deltaSla < -1e-12
      ? 'text-emerald-600'
      : deltaSla > 1e-12
        ? 'text-rose-600'
        : 'text-slate-500';

  const leftLabel = td(snap ? snap.left.label : sandbox.leftLabel);
  const rightLabel = td(snap ? snap.right.label : sandbox.rightLabel);
  const provenance =
    controller.mode === 'replay'
      ? snap && snap.brain.usedLiveTsEngine
        ? t('Live TS float64 engine · interpolated between sparse keyframes')
        : t('Exact frozen replay · interpolated between sparse keyframes')
      : `${t('Live TS float64 engine · in-browser sandbox')} · ${t('V1-Aligned 60-FPS Fluid Sandbox (Live 6,023-param ShadowNet-V2.2c)')}`;

  // Winner-aware right-card theming (D-18): emerald only when right wins.
  const rightCardClass =
    deltaSla < -1e-12
      ? 'border-emerald-300 bg-white dark:border-emerald-700/60 dark:bg-slate-900'
      : deltaSla > 1e-12
        ? 'border-rose-300 bg-white dark:border-rose-700/60 dark:bg-slate-900'
        : 'border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900';
  const rightLabelClass =
    deltaSla < -1e-12
      ? 'text-emerald-800 dark:text-emerald-200'
      : deltaSla > 1e-12
        ? 'text-rose-800 dark:text-rose-200'
        : 'text-slate-600 dark:text-slate-300';
  const rightSubClass =
    deltaSla < -1e-12
      ? 'text-emerald-700 dark:text-emerald-300'
      : deltaSla > 1e-12
        ? 'text-rose-700 dark:text-rose-300'
        : 'text-slate-500 dark:text-slate-400';
  const rightValueClass =
    deltaSla < -1e-12
      ? 'text-emerald-900 dark:text-emerald-100'
      : deltaSla > 1e-12
        ? 'text-rose-900 dark:text-rose-100'
        : 'text-slate-900 dark:text-slate-100';
  const winnerText =
    deltaSla < -1e-12 ? t('Right wins') : deltaSla > 1e-12 ? t('Left wins') : t('Tie');

  const deltaText =
    deltaSla > 0
      ? t('+{value} pts', { value: Math.abs(deltaSla).toFixed(2) })
      : deltaSla < 0
        ? t('-{value} pts', { value: Math.abs(deltaSla).toFixed(2) })
        : t('0.00 pts');
  const pctText = ((): string => {
    if (!Number.isFinite(deltaSla) || !Number.isFinite(leftSla) || Math.abs(leftSla) < 1e-12) {
      return '—';
    }
    const pct = (deltaSla / leftSla) * 100;
    const sign = pct > 0 ? '+' : pct < 0 ? '-' : '';
    return t('{pct}% vs Left', { pct: `${sign}${Math.abs(pct).toFixed(1)}` });
  })();

  const knockoutOptions: { value: KnockoutMode; label: string }[] = [
    { value: 'full', label: t('Full') },
    { value: 'rb_only', label: t('RB only') },
    { value: 'node_only', label: t('Node only') },
  ];

  return (
    <div className="flex flex-col gap-3 p-3">
      <section
        aria-label={t('Shadow Race Scoreboard')}
        className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900"
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold tracking-wide">{t('Shadow Race Scoreboard')}</h2>
          <span className="text-[11px] text-slate-500 dark:text-slate-400">
            {controller.mode === 'replay' ? t('Frozen replay') : t('Live sandbox')}
          </span>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-2">
          <div className="rounded-lg border border-slate-200 bg-white p-2 dark:border-slate-700 dark:bg-slate-900">
            <div className="truncate text-xs font-medium text-slate-600 dark:text-slate-300">
              {leftLabel}
            </div>
            <div className="mt-1 text-[11px] uppercase tracking-wide text-slate-500 dark:text-slate-400">
              {t('Snapshot SLA_v3')}
            </div>
            <div className="text-2xl font-semibold tabular-nums">{leftSla.toFixed(2)}</div>
            <div className="mt-1 space-y-0.5 text-[11px] tabular-nums text-slate-600 dark:text-slate-300">
              <div>{t('rb_eff {value}', { value: snap ? snap.left.rbEff.toFixed(3) : '0.000' })}</div>
              <div>{t('Worst Age {value}s', { value: leftWorst.toFixed(2) })}</div>
            </div>
          </div>
          <div className={`rounded-lg border p-2 ${rightCardClass}`}>
            <div className={`truncate text-xs font-medium ${rightLabelClass}`}>
              {rightLabel}
            </div>
            <div className={`mt-1 text-[11px] uppercase tracking-wide ${rightSubClass}`}>
              {t('Snapshot SLA_v3')}
            </div>
            <div className={`text-2xl font-semibold tabular-nums ${rightValueClass}`}>
              {rightSla.toFixed(2)}
            </div>
            <div className={`mt-1 space-y-0.5 text-[11px] tabular-nums ${rightValueClass}`}>
              <div>{t('rb_eff {value}', { value: snap ? snap.right.rbEff.toFixed(3) : '0.000' })}</div>
              <div>{t('Worst Age {value}s', { value: rightWorst.toFixed(2) })}</div>
            </div>
          </div>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center text-sm font-semibold tabular-nums ${deltaTextClass}`}
          >
            {t('ΔSLA (Right − Left) {delta}', { delta: deltaText })}
          </span>
          <span className="text-xs tabular-nums text-slate-600 dark:text-slate-300">{pctText}</span>
          <span
            className={`inline-flex items-center rounded-full border border-slate-200 bg-white px-1.5 py-0.5 text-[11px] font-semibold dark:border-slate-700 dark:bg-slate-900 ${deltaTextClass}`}
          >
            {winnerText}
          </span>
        </div>
        <p className="mt-2 text-xs tabular-nums text-slate-600 dark:text-slate-300">
          {t('Worst Node Age: L {left}s vs R {right}s (Δ {delta}s)', {
            left: leftWorst.toFixed(2),
            right: rightWorst.toFixed(2),
            delta: `${deltaWorst >= 0 ? '+' : '-'}${Math.abs(deltaWorst).toFixed(2)}`,
          })}
        </p>
        <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">{provenance}</p>
      </section>

      {controller.mode === 'replay' ? (
        <>
          <section
            aria-label={t('Replay scenarios')}
            className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900"
          >
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              {t('Paper replay scenarios')}
            </h3>
            {replay.bundlesMeta.length === 0 && (
              <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                {t('Loading scenario list…')}
              </p>
            )}
            <div className="mt-2 grid grid-cols-2 gap-1.5">
              {replay.bundlesMeta.map((entry) => {
                const active = entry.id === replay.bundleId;
                const shortLabelKey = SHORT_SCENARIO_LABELS[entry.id];
                const fullTitle = td(entry.title);
                return (
                  <button
                    key={entry.id}
                    type="button"
                    aria-label={fullTitle}
                    aria-pressed={active}
                    title={fullTitle}
                    onClick={() => replay.setBundleId(entry.id)}
                    className={`rounded-md border px-2 py-1.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                      active
                        ? 'border-slate-900 bg-slate-900 text-white dark:border-slate-100 dark:bg-slate-100 dark:text-slate-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800'
                    }`}
                  >
                    <span className="block truncate text-xs font-semibold">
                      {shortLabelKey ? t(shortLabelKey) : fullTitle}
                    </span>
                  </button>
                );
              })}
            </div>

            {activeScenarioCaption !== null && (
              <p
                className="mt-2 truncate text-[11px] tabular-nums text-slate-600 dark:text-slate-300"
                title={activeScenarioCaption}
              >
                {activeScenarioCaption}
              </p>
            )}
            {activeScenarioMeta && (
              <p
                className="mt-1 truncate text-[11px] leading-snug text-slate-500 dark:text-slate-400"
                title={td(activeScenarioMeta.honestNote)}
              >
                {td(activeScenarioMeta.honestNote)}
              </p>
            )}

            <div className="mt-3">
              <PlaybackBar controller={controller} />
            </div>

            <details className="mt-3 border-t border-slate-200 pt-2 dark:border-slate-700">
              <summary className="cursor-pointer rounded px-1 py-0.5 text-xs font-medium text-slate-500 outline-none transition-colors hover:text-slate-900 focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-slate-400 dark:hover:text-slate-100">
                {t('Replay arm selectors')} · {t('Key moments')}
              </summary>
              <div className="mt-3 space-y-3">

          <section aria-label={t('Replay arm selectors')} className="grid grid-cols-2 gap-2">
            <label className="block text-xs">
              <span className="font-medium text-slate-600 dark:text-slate-300">{t('Left arm')}</span>
              <select
                value={replay.leftArm}
                disabled={!bundle || replay.loadingBundle}
                onChange={(e) => replay.setLeftArm(e.target.value as typeof replay.leftArm)}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-600 dark:bg-slate-800"
              >
                {(bundle ? bundle.meta.arms : []).map((arm) => (
                  <option key={arm} value={arm}>
                    {td(replayArmLabel(arm))}
                  </option>
                ))}
              </select>
            </label>
            <label className="block text-xs">
              <span className="font-medium text-slate-600 dark:text-slate-300">{t('Right arm')}</span>
              <select
                value={replay.rightArm}
                disabled={!bundle || replay.loadingBundle}
                onChange={(e) => replay.setRightArm(e.target.value as typeof replay.rightArm)}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-600 dark:bg-slate-800"
              >
                {(bundle ? bundle.meta.arms : []).map((arm) => (
                  <option key={arm} value={arm}>
                    {td(replayArmLabel(arm))}
                  </option>
                ))}
              </select>
            </label>
          </section>

          {bundle && (
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              {t('Sparse keyframe replay ({count} frames) · smooth interpolation between frames', {
                count: bundle.frames.length,
              })}
            </p>
          )}

          {bundle && (
            <section aria-label={t('Key moments')}>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                {t('Key moments')}
              </h3>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {bundle.keyMoments.map((moment) => (
                  <button
                    key={`${moment.tick}-${moment.label}`}
                    type="button"
                    title={td(moment.note)}
                    aria-label={t('Key moment at t={tick}', { tick: moment.tick })}
                    onClick={() => replay.jumpToKeyMoment(moment.tick)}
                    className="rounded-full border border-slate-300 bg-white px-2 py-1 text-[11px] hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-600 dark:bg-slate-800 dark:hover:bg-slate-700"
                  >
                    {td(moment.label)} <span className="tabular-nums">t={moment.tick}</span>
                  </button>
                ))}
              </div>
            </section>
          )}
              </div>
            </details>
          </section>
        </>
      ) : (
        <>
          <div className="flex justify-end">
            <button
              type="button"
              data-testid="lab-advanced-toggle"
              aria-expanded={controller.lab.advancedOpen}
              aria-controls="lab-advanced-controls"
              onClick={() => controller.lab.setAdvancedOpen(!controller.lab.advancedOpen)}
              className="rounded px-1 py-0.5 text-xs font-medium text-slate-500 underline-offset-2 transition-colors hover:text-slate-900 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-slate-400 dark:hover:text-slate-100"
            >
              {`${t('Advanced Controls')} ${controller.lab.advancedOpen ? '▴' : '▾'}`}
            </button>
          </div>

          {controller.lab.advancedOpen && (
            <div id="lab-advanced-controls" className="flex flex-col gap-3">
            <>
          <section aria-label={t('Sandbox presets')}>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              {t('Sandbox presets')}
            </h3>
            <div className="mt-2 flex flex-col gap-2">
              {sandbox.presetList.map((preset) => {
                const active = preset.id === sandbox.presetId;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    aria-label={td(preset.label)}
                    onClick={() => sandbox.selectPreset(preset.id)}
                    className={`rounded-lg border p-2 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                      active
                        ? 'border-slate-900 bg-white dark:border-slate-100 dark:bg-slate-800'
                        : 'border-slate-200 bg-white hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:hover:bg-slate-800'
                    }`}
                  >
                    <span className="block text-xs font-semibold">{td(preset.label)}</span>
                    <span className="mt-0.5 block text-[11px] text-slate-600 dark:text-slate-300">
                      {td(preset.blurb)}
                    </span>
                  </button>
                );
              })}
            </div>
            <p className="mt-2 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
              {td(sandbox.activePreset.blurb)}.{' '}
              {t('Controllers: {left} vs {right}.', {
                left: td(sandbox.leftLabel),
                right: td(sandbox.rightLabel),
              })}
            </p>
            <p className="mt-1 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
              {t('Click any edge node in the stage to toggle its outage (or use Outage Storm).')}
            </p>
            <p className="mt-1 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
              {t('Paper claims are proven in Exact Paper Replay mode and frozen paper receipts — not in this fluid sandbox.')}
            </p>
          </section>

          <section
            aria-label={t('Fault injection deck')}
            className="rounded-lg border border-slate-200 bg-white p-2 dark:border-slate-700 dark:bg-slate-900"
          >
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              {t('Fault injection deck')}
            </h3>
            <div className="mt-2 flex flex-wrap gap-1.5">
              <button
                type="button"
                aria-pressed={sandbox.outageStormActive}
                onClick={() => sandbox.setOutageStormActive(!sandbox.outageStormActive)}
                className={`${segBase} ${sandbox.outageStormActive ? segOn : segOff}`}
              >
                {t('Outage Storm {state}', {
                  state: sandbox.outageStormActive ? t('ON') : t('OFF'),
                })}
              </button>
              <button
                type="button"
                aria-pressed={sandbox.backlogBurstActive}
                onClick={() => sandbox.setBacklogBurstActive(!sandbox.backlogBurstActive)}
                className={`${segBase} ${sandbox.backlogBurstActive ? segOn : segOff}`}
              >
                {t('Backlog Burst {state}', {
                  state: sandbox.backlogBurstActive ? t('ON') : t('OFF'),
                })}
              </button>
              <span className="flex flex-col gap-0.5">
                <button
                  type="button"
                  aria-pressed={sandbox.trustRegionOn}
                  onClick={() => sandbox.setTrustRegionOn(!sandbox.trustRegionOn)}
                  className={`${segBase} ${sandbox.trustRegionOn ? segOn : segOff}`}
                >
                  {t('Safe Trust-Region {state}', {
                    state: sandbox.trustRegionOn ? t('ON') : t('OFF'),
                  })}
                </button>
                <span className="text-[10px] leading-snug text-slate-500 dark:text-slate-400">
                  {t('Setting change — restarts the run')}
                </span>
              </span>
            </div>
            <p className="mt-1 text-[11px] leading-snug text-slate-500 dark:text-slate-400">
              {t('Applies live — no reset')}
            </p>

            <div className="mt-3 space-y-2 text-xs tabular-nums">
              <label className="block">
                <span className="flex justify-between">
                  <span>{t('Capacity Derating')}</span>
                  <span>{sandbox.deratingFactor.toFixed(2)}</span>
                </span>
                <input
                  type="range"
                  min={0.55}
                  max={1.0}
                  step={0.01}
                  value={sandbox.deratingFactor}
                  aria-label={t('Capacity Derating')}
                  onChange={(e) => sandbox.setDeratingFactor(Number(e.target.value))}
                  className="mt-1 w-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
                />
                <span className="block text-[10px] leading-snug text-slate-500 dark:text-slate-400">
                  {t('Applies live — no reset')}
                </span>
              </label>
              <label className="block">
                <span className="flex justify-between">
                  <span>{t('Load ρ')}</span>
                  <span>{sandbox.baseRho.toFixed(2)}</span>
                </span>
                <input
                  type="range"
                  min={0.55}
                  max={1.15}
                  step={0.01}
                  value={sandbox.baseRho}
                  aria-label={t('Load ρ')}
                  onChange={(e) => sandbox.setBaseRho(Number(e.target.value))}
                  className="mt-1 w-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
                />
                <span className="block text-[10px] leading-snug text-slate-500 dark:text-slate-400">
                  {t('Setting change — restarts the run')}
                </span>
              </label>
              <label className="block">
                <span className="flex justify-between">
                  <span>{t('Telemetry loss prob. p_loss (input)')}</span>
                  <span>{sandbox.telemetryNoiseG14.toFixed(2)}</span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={0.25}
                  step={0.01}
                  value={sandbox.telemetryNoiseG14}
                  aria-label={t('Telemetry loss prob. p_loss (input)')}
                  onChange={(e) => sandbox.setTelemetryNoiseG14(Number(e.target.value))}
                  className="mt-1 w-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
                />
                <span className="block text-[10px] leading-snug text-slate-500 dark:text-slate-400">
                  {t(
                    'Displayed g14 is the stale>10-tick EMA, not this probability. Cond A ideal forces loss 0.',
                  )}
                </span>
                <span className="block text-[10px] leading-snug text-slate-500 dark:text-slate-400">
                  {t('Setting change — restarts the run')}
                </span>
              </label>
            </div>
          </section>

          <section aria-label={t('Network controls')} className="space-y-2 text-xs">
            <p className="text-[11px] leading-snug text-slate-500 dark:text-slate-400">
              {t('Setting change — restarts the run')}
            </p>
            <div>
              <span className="font-medium text-slate-600 dark:text-slate-300">N</span>
              <div className="mt-1 flex gap-1">
                {([6, 16, 32, 64] as const).map((value) => (
                  <button
                    key={value}
                    type="button"
                    onClick={() => sandbox.setN(value)}
                    className={`${segBase} ${sandbox.N === value ? segOn : segOff}`}
                  >
                    {value}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <span className="font-medium text-slate-600 dark:text-slate-300">{t('Cond')}</span>
              <div className="mt-1 flex gap-1">
                {(['A', 'B'] as const).map((value) => (
                  <button
                    key={value}
                    type="button"
                    aria-label={t('Cond {value}', { value })}
                    onClick={() => sandbox.setCond(value)}
                    className={`${segBase} ${sandbox.cond === value ? segOn : segOff}`}
                  >
                    {t('Cond {value}', { value })}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <span className="font-medium text-slate-600 dark:text-slate-300">{t('Knockout')}</span>
              <div className="mt-1 flex gap-1">
                {knockoutOptions.map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    onClick={() => sandbox.setKnockoutMode(option.value)}
                    className={`${segBase} ${sandbox.knockoutMode === option.value ? segOn : segOff}`}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
            </div>
          </section>

          <section aria-label={t('Trial count')} className="space-y-2 text-xs">
            <p className="text-[11px] leading-snug text-slate-500 dark:text-slate-400">
              {t('Manual scenario overrides — applies on rebuild')}
            </p>
            <label className="block">
              <span className="font-medium text-slate-600 dark:text-slate-300">{t('Trial count')}</span>
              <select
                aria-label={t('Trial count')}
                value={controller.lab.count}
                onChange={(e) => controller.lab.setCount(Number(e.target.value))}
                className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-600 dark:bg-slate-800"
              >
                {[10, 25, 50].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
          </section>
            </>
            </div>
          )}
        </>
      )}
    </div>
  );
}
