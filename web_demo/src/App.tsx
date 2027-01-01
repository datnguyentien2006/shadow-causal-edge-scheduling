import { useEffect, useRef, useState, type JSX } from 'react';
import { useSimulationController } from './hooks/useSimulationController';
import { useLocale } from './i18n/LocaleContext';
import { TopBar } from './components/TopBar';
import { ArbitrationStage } from './components/ArbitrationStage';
import { BrainInspector } from './components/BrainInspector';
import { PolicyRacePanel } from './components/PolicyRacePanel';
import { TelemetryStrip } from './components/TelemetryStrip';
import { PlaybackBar } from './components/PlaybackBar';
import { WalkthroughBanner } from './components/WalkthroughBanner';
import { PaperInfoDrawer } from './components/PaperInfoDrawer';
import { StochasticLabPanel } from './components/StochasticLabPanel';
import {
  getWalkthroughStepByNumber,
  nextWalkthroughStep,
  prevWalkthroughStep,
  type SpotlightZone,
} from './walkthrough/walkthroughSteps';

export default function App(): JSX.Element {
  const controller = useSimulationController();
  const snapshot = controller.snapshot;
  const { t, td, toggleLocale } = useLocale();
  const [walkthroughStep, setWalkthroughStep] = useState<number | null>(null);
  const [walkthroughActivation, setWalkthroughActivation] = useState(0);
  const [paperOpen, setPaperOpen] = useState(false);
  const appliedActivationRef = useRef(-1);

  const enterWalkthroughStep = (stepNumber: number): void => {
    const step = getWalkthroughStepByNumber(stepNumber);
    if (step === null) {
      return;
    }
    setWalkthroughStep(stepNumber);
    setWalkthroughActivation((value) => value + 1);
    if (step.mode === 'sandbox') {
      controller.lab.setActive(false);
      controller.setMode('sandbox');
      controller.sandbox.selectPreset(step.presetId);
      controller.setSpeed(0.5);
      controller.setPlaying(true);
    } else {
      controller.setMode('replay');
      controller.setPlaying(false);
      controller.replay.setBundleId(step.bundleId);
    }
  };

  const handleToggleWalkthrough = (): void => {
    if (walkthroughStep !== null) {
      setWalkthroughStep(null);
    } else {
      enterWalkthroughStep(1);
    }
  };

  const handlePrevStep = (): void => {
    if (walkthroughStep === null) {
      return;
    }
    const prev = prevWalkthroughStep(walkthroughStep);
    if (prev !== null) {
      enterWalkthroughStep(prev);
    }
  };

  const handleNextStep = (): void => {
    if (walkthroughStep === null) {
      return;
    }
    const next = nextWalkthroughStep(walkthroughStep);
    if (next !== null) {
      enterWalkthroughStep(next);
    } else {
      setWalkthroughStep(null);
    }
  };

  const replayBundle = controller.replay.bundle;
  const replayLoadingBundle = controller.replay.loadingBundle;
  const setLeftArm = controller.replay.setLeftArm;
  const setRightArm = controller.replay.setRightArm;
  const setCursorFloat = controller.replay.setCursorFloat;
  const jumpToKeyMoment = controller.replay.jumpToKeyMoment;
  const setPlaying = controller.setPlaying;
  useEffect(() => {
    if (walkthroughStep === null) {
      return;
    }
    const step = getWalkthroughStepByNumber(walkthroughStep);
    if (step === null || step.mode !== 'replay') {
      return;
    }
    if (appliedActivationRef.current === walkthroughActivation) {
      return;
    }
    if (replayLoadingBundle || replayBundle === null) {
      return;
    }
    if (replayBundle.meta.id !== step.bundleId) {
      return;
    }
    appliedActivationRef.current = walkthroughActivation;
    setLeftArm(step.leftArm);
    setRightArm(step.rightArm);
    if (
      step.keyMomentFrameIndex >= 0 &&
      step.keyMomentFrameIndex < replayBundle.frames.length
    ) {
      setCursorFloat(step.keyMomentFrameIndex);
    } else {
      jumpToKeyMoment(step.keyMomentTick);
    }
    setPlaying(false);
  }, [
    walkthroughStep,
    walkthroughActivation,
    replayBundle,
    replayLoadingBundle,
    setLeftArm,
    setRightArm,
    setCursorFloat,
    jumpToKeyMoment,
    setPlaying,
  ]);

  const controllerRef = useRef(controller);
  controllerRef.current = controller;
  const enterStepRef = useRef(enterWalkthroughStep);
  enterStepRef.current = enterWalkthroughStep;
  const toggleLocaleRef = useRef(toggleLocale);
  toggleLocaleRef.current = toggleLocale;
  const walkthroughUiRef = useRef({ step: walkthroughStep, paperOpen });
  walkthroughUiRef.current = { step: walkthroughStep, paperOpen };

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      const target = event.target;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLSelectElement ||
        target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (target instanceof HTMLElement && target.isContentEditable) {
        return;
      }
      const active = controllerRef.current;
      const { step: currentStep, paperOpen: isPaperOpen } = walkthroughUiRef.current;
      const key = event.key;
      const code = event.code;

      if (code === 'Escape' || key === 'Escape') {
        if (isPaperOpen) {
          event.preventDefault();
          setPaperOpen(false);
        } else if (currentStep !== null) {
          event.preventDefault();
          setWalkthroughStep(null);
        }
        return;
      }

      if (isPaperOpen) {
        if ((code === 'KeyI' || key === 'i' || key === 'I') && !event.repeat) {
          event.preventDefault();
          setPaperOpen(false);
        }
        return;
      }

      if (code === 'Space' || key === ' ') {
        event.preventDefault();
        if (!event.repeat) {
          active.togglePlaying();
        }
        return;
      }

      if (code === 'ArrowRight' || key === 'ArrowRight') {
        event.preventDefault();
        if (event.shiftKey) {
          if (active.mode === 'replay') {
            active.replay.stepNextDecisionFrame();
          } else {
            active.sandbox.jumpToNextDecisionTick();
          }
        } else if (active.mode === 'replay') {
          active.replay.stepNextFrame();
        } else {
          active.sandbox.stepOneTick();
        }
        return;
      }

      const digitMatch = /^Digit([1-4])$/.exec(code) ?? /^Numpad([1-4])$/.exec(code);
      const digitFromKey =
        key.length === 1 && key >= '1' && key <= '4' ? Number(key) : null;
      const digit = digitMatch !== null ? Number(digitMatch[1]) : digitFromKey;
      if (digit !== null) {
        if (!event.repeat) {
          event.preventDefault();
          enterStepRef.current(digit);
        }
        return;
      }

      const lowerKey = key.length === 1 ? key.toLowerCase() : '';
      if (code === 'KeyG' || lowerKey === 'g') {
        if (!event.repeat) {
          event.preventDefault();
          if (currentStep !== null) {
            setWalkthroughStep(null);
          } else {
            enterStepRef.current(1);
          }
        }
        return;
      }
      if (code === 'KeyL' || lowerKey === 'l') {
        if (!event.repeat) {
          event.preventDefault();
          toggleLocaleRef.current();
        }
        return;
      }
      if (code === 'KeyT' || lowerKey === 't') {
        if (!event.repeat) {
          event.preventDefault();
          active.toggleTheme();
        }
        return;
      }
      if (code === 'KeyI' || lowerKey === 'i') {
        if (!event.repeat) {
          event.preventDefault();
          setPaperOpen((open) => !open);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  const activeStep =
    walkthroughStep !== null ? getWalkthroughStepByNumber(walkthroughStep) : null;
  const spotlightZones = new Set<SpotlightZone>(
    activeStep !== null
      ? [activeStep.spotlightZone, ...(activeStep.secondaryZones ?? [])]
      : [],
  );
  const spotlightRing =
    'sce-spotlight ring-2 ring-blue-600/50 ring-offset-2 ring-offset-white dark:ring-offset-slate-950';
  const withSpotlight = (zone: SpotlightZone, baseClass: string): string =>
    spotlightZones.has(zone) ? `${baseClass} ${spotlightRing}` : baseClass;

  return (
    <div className="flex min-h-screen flex-col bg-white text-slate-900 antialiased dark:bg-slate-950 dark:text-slate-100">
      <TopBar
        mode={controller.mode}
        onModeChange={controller.setMode}
        status={controller.status}
        weightsSha256={controller.weightsSha256}
        paramCount={controller.paramCount}
        liveParityMaxDiff={controller.liveParityMaxDiff}
        liveInferenceMs={controller.liveInferenceMs}
        theme={controller.theme}
        onToggleTheme={controller.toggleTheme}
        walkthroughActive={walkthroughStep !== null}
        onToggleWalkthrough={handleToggleWalkthrough}
        onOpenPaperInfo={() => setPaperOpen(true)}
        labActive={controller.lab.active}
        onEnterLab={() => controller.lab.setActive(true)}
        onLeaveLab={() => controller.lab.setActive(false)}
      />

      {controller.status === 'loading' || snapshot === null ? (
        controller.status === 'error' ? (
          <main className="flex flex-1 items-center justify-center p-4">
            <div className="w-full max-w-md rounded-xl border border-rose-300 bg-white p-6 text-center dark:border-rose-700 dark:bg-slate-900">
              <h1 className="text-base font-semibold text-rose-700 dark:text-rose-300">
                {t('Failed to load simulation')}
              </h1>
              <p className="mt-2 break-words text-sm text-slate-600 dark:text-slate-300">
                {controller.errorMessage !== null
                  ? td(controller.errorMessage)
                  : t('Unknown error while loading the checkpoint.')}
              </p>
              <button
                type="button"
                onClick={() => controller.retry()}
                className="mt-4 rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:bg-slate-100 dark:text-slate-900 dark:hover:bg-white"
              >
                {t('Retry')}
              </button>
            </div>
          </main>
        ) : (
          <main className="flex flex-1 items-center justify-center p-4">
            <div className="w-full max-w-md rounded-xl border border-slate-200 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-900">
              <div
                className="mx-auto h-10 w-10 animate-spin rounded-full border-4 border-slate-200 border-t-blue-600 dark:border-slate-700 dark:border-t-blue-500"
                aria-hidden="true"
              />
              <h1 className="mt-4 text-base font-semibold">
                {t('Loading Shadow-Causal Edge demo…')}
              </h1>
              <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
                {t('Verifying the V2.2c checkpoint and loading the first replay bundle.')}
              </p>
              <div className="mt-4 space-y-2" aria-hidden="true">
                <div className="h-3 animate-pulse rounded bg-slate-100 dark:bg-slate-800" />
                <div className="h-3 animate-pulse rounded bg-slate-100 dark:bg-slate-800" />
                <div className="h-3 w-2/3 animate-pulse rounded bg-slate-100 dark:bg-slate-800" />
              </div>
              {controller.errorMessage && (
                <p className="mt-3 text-sm text-rose-600 dark:text-rose-300">
                  {td(controller.errorMessage)}
                </p>
              )}
            </div>
          </main>
        )
      ) : (
        <main className="mx-auto w-full max-w-6xl flex-1 space-y-5 px-4 py-5 sm:px-6">
          {controller.mode === 'sandbox' && controller.lab.active && (
            <StochasticLabPanel controller={controller} />
          )}

          {walkthroughStep !== null && activeStep !== null && (
            <div key={walkthroughStep} className="sce-walkthrough-enter">
              <WalkthroughBanner
                stepNumber={walkthroughStep}
                onSelectStep={enterWalkthroughStep}
                onPrev={handlePrevStep}
                onNext={handleNextStep}
                onClose={() => setWalkthroughStep(null)}
              />
            </div>
          )}

          <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
            <div className="flex min-w-0 flex-col gap-5">
              <section
                aria-label={t('Arbitration stage')}
                className={withSpotlight(
                  'stage',
                  'relative h-[500px] min-h-[500px] overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900 lg:h-[560px] lg:min-h-[560px]',
                )}
              >
                <ArbitrationStage
                  snapshot={snapshot}
                  observerView={controller.observerView}
                  mode={controller.mode}
                  onToggleNodeOutage={
                    controller.mode === 'sandbox'
                      ? controller.sandbox.toggleNodeOutage
                      : undefined
                  }
                  playing={controller.playing}
                  parityDiff={controller.liveParityMaxDiff}
                />
              </section>
              <div className={withSpotlight('brain', 'shrink-0 rounded-xl')}>
                <BrainInspector
                  snapshot={snapshot}
                  observerView={controller.observerView}
                  onObserverViewChange={controller.setObserverView}
                  mode={controller.mode}
                />
              </div>
              {controller.mode !== 'replay' && (
                <div className="shrink-0">
                  <PlaybackBar controller={controller} />
                </div>
              )}
              <div className={withSpotlight('telemetry', 'shrink-0 rounded-xl')}>
                <TelemetryStrip controller={controller} />
              </div>
            </div>
            <aside
              aria-label={t('Policy race controls')}
              className={withSpotlight(
                'race',
                'w-full min-w-0 rounded-xl border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900',
              )}
            >
              <PolicyRacePanel controller={controller} />
            </aside>
          </div>
        </main>
      )}

      <PaperInfoDrawer open={paperOpen} onClose={() => setPaperOpen(false)} />
    </div>
  );
}
