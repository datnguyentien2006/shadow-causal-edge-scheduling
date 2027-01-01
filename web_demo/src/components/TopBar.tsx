import type { DemoMode, ThemeMode } from '../hooks/useSimulationController';
import { useLocale } from '../i18n/LocaleContext';

export interface TopBarProps {
  mode: DemoMode;
  onModeChange: (m: DemoMode) => void;
  status: 'loading' | 'ready' | 'error';
  weightsSha256: string | null;
  paramCount: number | null;
  liveParityMaxDiff: number | null;
  liveInferenceMs: number | null;
  theme: ThemeMode;
  onToggleTheme: () => void;
  walkthroughActive: boolean;
  onToggleWalkthrough: () => void;
  onOpenPaperInfo: () => void;
  labActive?: boolean;
  onEnterLab?: () => void;
  onLeaveLab?: () => void;
}

function BrandMark() {
  return (
    <svg
      width="26"
      height="26"
      viewBox="0 0 26 26"
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <line x1="5" y1="13" x2="13" y2="5" stroke="#64748B" strokeWidth="1.6" />
      <line x1="5" y1="13" x2="13" y2="21" stroke="#94A3B8" strokeWidth="1.6" />
      <line x1="13" y1="5" x2="21" y2="13" stroke="#2563EB" strokeWidth="1.6" />
      <line x1="13" y1="21" x2="21" y2="13" stroke="#64748B" strokeWidth="1.6" />
      <circle cx="5" cy="13" r="2.6" fill="#64748B" />
      <circle cx="13" cy="5" r="2.4" fill="#2563EB" />
      <circle cx="13" cy="21" r="2.4" fill="#94A3B8" />
      <circle cx="21" cy="13" r="2.8" fill="#64748B" />
    </svg>
  );
}

function SunIcon() {
  return (
    <svg
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="4" />
      <line x1="12" y1="2" x2="12" y2="4.5" />
      <line x1="12" y1="19.5" x2="12" y2="22" />
      <line x1="2" y1="12" x2="4.5" y2="12" />
      <line x1="19.5" y1="12" x2="22" y2="12" />
      <line x1="4.9" y1="4.9" x2="6.7" y2="6.7" />
      <line x1="17.3" y1="17.3" x2="19.1" y2="19.1" />
      <line x1="4.9" y1="19.1" x2="6.7" y2="17.3" />
      <line x1="17.3" y1="6.7" x2="19.1" y2="4.9" />
    </svg>
  );
}

function MoonIcon() {
  return (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" />
    </svg>
  );
}

export function TopBar(props: TopBarProps) {
  const {
    mode,
    onModeChange,
    status,
    weightsSha256,
    paramCount,
    liveParityMaxDiff,
    liveInferenceMs,
    theme,
    onToggleTheme,
    walkthroughActive,
    onToggleWalkthrough,
    onOpenPaperInfo,
    labActive = false,
    onEnterLab,
    onLeaveLab,
  } = props;
  const { locale, setLocale, t } = useLocale();

  const shortSha = weightsSha256 !== null ? weightsSha256.slice(0, 8) : null;
  const provenanceParts: string[] = [t('Live Weights: v22c_pilot_best.json')];
  if (paramCount !== null) {
    provenanceParts.push(
      t('{count} params', { count: paramCount.toLocaleString('en-US') }),
    );
  }
  provenanceParts.push(
    shortSha !== null ? t('SHA {sha}', { sha: shortSha }) : t('SHA —'),
  );
  provenanceParts.push(t('float64'));

  const parityOk =
    liveParityMaxDiff !== null && Number.isFinite(liveParityMaxDiff) && liveParityMaxDiff <= 1e-15;
  const parityText =
    liveParityMaxDiff === null || !Number.isFinite(liveParityMaxDiff)
      ? '—'
      : liveParityMaxDiff.toExponential(2);
  const parityValueClass =
    liveParityMaxDiff === null
      ? 'text-slate-500 dark:text-slate-400'
      : parityOk
        ? 'text-emerald-600 dark:text-emerald-400'
        : 'text-rose-600 dark:text-rose-400';
  const inferenceSuffix =
    liveInferenceMs !== null && Number.isFinite(liveInferenceMs)
      ? ` · ${t('inference {ms} ms', { ms: liveInferenceMs.toFixed(3) })}`
      : '';

  const replayActive = mode === 'replay';
  const modeButtonBase =
    'h-8 rounded px-2 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600';

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 dark:border-slate-800 dark:bg-slate-950/95">
      <div className="tabular-nums flex h-14 items-center gap-1.5 overflow-x-auto overflow-y-hidden whitespace-nowrap px-3 lg:grid lg:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] lg:items-center lg:overflow-hidden">
        <div className="flex max-w-full min-w-0 shrink-0 items-center gap-1.5 overflow-hidden lg:justify-self-start">
          <div className="flex min-w-0 shrink-0 items-center gap-2">
            <BrandMark />
            <span className="flex min-w-0 flex-col leading-tight">
              <span className="max-w-[150px] truncate text-[13px] font-semibold tracking-tight text-slate-900 dark:text-slate-50">
                {t('Shadow-Causal V2')}
              </span>
              <span className="max-w-[120px] truncate text-[10px] font-medium text-slate-500 dark:text-slate-400">
                {t('iFogSim2 · Safe Trust-Region AI')}
              </span>
            </span>
          </div>

          <span className="h-7 w-px shrink-0 bg-slate-200 dark:bg-slate-800" aria-hidden="true" />

          {status === 'loading' && (
            <span className="flex h-8 min-w-0 shrink-0 items-center gap-2 rounded-md border border-slate-300 bg-slate-50 px-2.5 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300">
              <span className="sce-pulsing inline-block h-2 w-2 shrink-0 rounded-full bg-slate-400" />
              {t('Loading weights…')}
            </span>
          )}

          {status === 'error' && (
            <span className="flex h-8 min-w-0 shrink-0 items-center gap-2 rounded-md border border-rose-300 bg-rose-50 px-2.5 text-xs font-medium text-rose-700 dark:border-rose-800 dark:bg-rose-950/60 dark:text-rose-300">
              <span className="inline-block h-2 w-2 shrink-0 rounded-full bg-rose-500" />
              {t('Weights load error')}
            </span>
          )}

          {status === 'ready' && (
            <span
              title={`${provenanceParts.join(' · ')}${weightsSha256 !== null ? ` · ${weightsSha256}` : ''}`}
              className="flex h-8 min-w-0 items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
            >
              <span className="sce-pulsing inline-block h-2 w-2 shrink-0 rounded-full bg-slate-400" />
              <span className="mono-num min-w-0 truncate">
                {paramCount !== null
                  ? `${paramCount.toLocaleString('en-US')} · ${shortSha ?? '—'}`
                  : (shortSha ?? '—')}
              </span>
            </span>
          )}

          {mode === 'replay' ? (
            <span
              title={`${t('Live Browser Parity vs Python:')} ${parityText}${liveParityMaxDiff !== null && parityOk ? ` ${t('✓ < 1e-15')}` : ''}${liveParityMaxDiff !== null && !parityOk ? ` ${t('≥ 1e-15')}` : ''}${inferenceSuffix}`}
              className="flex h-8 min-w-0 items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
            >
              <span className="shrink-0">{t('Parity')}</span>
              <span className={`mono-num min-w-0 truncate font-semibold ${parityValueClass}`}>
                {parityText}
              </span>
              {liveParityMaxDiff !== null && parityOk && (
                <span className="hidden shrink-0 font-semibold text-emerald-600 dark:text-emerald-400 min-[1400px]:inline">
                  {t('✓ < 1e-15')}
                </span>
              )}
              {liveParityMaxDiff !== null && !parityOk && (
                <span className="hidden shrink-0 font-semibold text-rose-600 dark:text-rose-400 min-[1400px]:inline">
                  {t('≥ 1e-15')}
                </span>
              )}
              {inferenceSuffix !== '' && (
                <span className="mono-num hidden shrink-0 text-slate-500 dark:text-slate-400 min-[1400px]:inline">
                  {inferenceSuffix}
                </span>
              )}
            </span>
          ) : (
            <span
              title={t('Live Browser Inference Latency')}
              className="flex h-8 min-w-0 items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
            >
              <span className="inline-block h-2 w-2 shrink-0 rounded-full bg-slate-400" />
              <span className="mono-num min-w-0 truncate font-semibold text-slate-700 dark:text-slate-200">
                {liveInferenceMs !== null && Number.isFinite(liveInferenceMs)
                  ? t('{ms} ms / tick', { ms: liveInferenceMs.toFixed(3) })
                  : '—'}
              </span>
            </span>
          )}
        </div>

        <div
          role="group"
          aria-label={t('Demo mode')}
          className="flex shrink-0 items-center gap-0.5 rounded-md border border-slate-200 bg-[#F8FAFC] p-0.5 dark:border-slate-700 dark:bg-slate-800 lg:justify-self-center"
        >
          <button
            type="button"
            aria-pressed={replayActive}
            onClick={() => {
              onLeaveLab?.();
              onModeChange('replay');
            }}
            className={
              replayActive
                ? `${modeButtonBase} bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900`
                : `${modeButtonBase} text-slate-600 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-700`
            }
          >
            {t('1 · Paper Replay')}
          </button>
          <button
            type="button"
            data-lab-active={labActive ? 'true' : 'false'}
            aria-pressed={!replayActive}
            onClick={() => {
              onModeChange('sandbox');
              onEnterLab?.();
            }}
            className={
              !replayActive
                ? `${modeButtonBase} bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900`
                : `${modeButtonBase} text-slate-600 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-700`
            }
          >
            {t('2 · Unseen Random Lab')}
          </button>
        </div>

        <div className="flex max-w-full min-w-0 shrink-0 items-center gap-1.5 overflow-hidden lg:justify-self-end">
          <div
            role="group"
            aria-label={t('Switch language')}
            className="flex shrink-0 items-center gap-0.5 rounded-md border border-slate-200 bg-[#F8FAFC] p-0.5 dark:border-slate-700 dark:bg-slate-800"
          >
            <button
              type="button"
              aria-pressed={locale === 'en'}
              aria-label={t('English')}
              title={t('English')}
              onClick={() => setLocale('en')}
              className={`h-7 rounded px-2 text-[11px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                locale === 'en'
                  ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                  : 'text-slate-600 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-700'
              }`}
            >
              {t('EN')}
            </button>
            <button
              type="button"
              aria-pressed={locale === 'vi'}
              aria-label={t('Vietnamese')}
              title={t('Vietnamese')}
              onClick={() => setLocale('vi')}
              className={`h-7 rounded px-2 text-[11px] font-semibold transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                locale === 'vi'
                  ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                  : 'text-slate-600 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-700'
              }`}
            >
              {t('VI')}
            </button>
          </div>

          <button
            type="button"
            aria-pressed={walkthroughActive}
            aria-label={walkthroughActive ? t('Close Guided Tour') : t('Open Guided Tour')}
            title={walkthroughActive ? t('Close Guided Tour') : t('Open Guided Tour')}
            onClick={onToggleWalkthrough}
            className={`flex h-8 shrink-0 items-center rounded-md border px-2 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
              walkthroughActive
                ? 'border-slate-900 bg-slate-900 text-white dark:border-slate-100 dark:bg-slate-100 dark:text-slate-900'
                : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700'
            }`}
          >
            {walkthroughActive ? t('Close Guided Tour') : t('Guided Tour (60s)')}
          </button>

          <button
            type="button"
            aria-label={t('Paper & Parity')}
            title={t('Paper & Parity')}
            onClick={onOpenPaperInfo}
            className="flex h-8 shrink-0 items-center rounded-md border border-slate-200 bg-white px-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {t('Paper & Parity')}
          </button>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={t('Toggle dark/light theme')}
            title={t('Toggle dark/light theme')}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-slate-300 bg-slate-50 text-slate-600 transition-colors hover:bg-slate-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
          </button>
        </div>
      </div>
    </header>
  );
}
