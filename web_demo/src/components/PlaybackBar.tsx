import type { JSX } from 'react';
import type { SimulationController, PlaybackSpeed } from '../hooks/useSimulationController';
import { useLocale } from '../i18n/LocaleContext';

export interface PlaybackBarProps {
  controller: SimulationController;
}

const SPEEDS: PlaybackSpeed[] = [0.5, 1, 4, 16];

function PlayIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor" aria-hidden="true">
      <path d="M8 5v14l11-7z" />
    </svg>
  );
}

function PauseIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor" aria-hidden="true">
      <path d="M6 5h4v14H6zM14 5h4v14h-4z" />
    </svg>
  );
}

function StepIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor" aria-hidden="true">
      <path d="M6 5v14l8-7zM16 5h2v14h-2z" />
    </svg>
  );
}

function JumpIcon(): JSX.Element {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor" aria-hidden="true">
      <path d="M4 5v14l7-7zM11 5v14l7-7zM18 5h2v14h-2z" />
    </svg>
  );
}

function ResetIcon(): JSX.Element {
  return (
    <svg
      viewBox="0 0 24 24"
      className="h-4 w-4"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      aria-hidden="true"
    >
      <path d="M3 12a9 9 0 1 0 3-6.7" strokeLinecap="round" />
      <path d="M3 4v5h5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

const btnClass =
  'inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-1.5 py-1.5 text-xs font-medium hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-600 dark:bg-slate-800 dark:hover:bg-slate-700';

export function PlaybackBar({ controller }: PlaybackBarProps): JSX.Element {
  const { t, td } = useLocale();
  const replay = controller.replay;
  const sandbox = controller.sandbox;
  const snap = controller.snapshot;
  const isReplay = controller.mode === 'replay';
  const frames = replay.bundle ? replay.bundle.frames : [];
  const maxIdx = Math.max(0, frames.length - 1);

  const keyMomentMarks = replay.bundle
    ? replay.bundle.keyMoments.map((moment) => {
        let bestIdx = 0;
        let bestDist = Number.POSITIVE_INFINITY;
        frames.forEach((frame, idx) => {
          const dist = Math.abs(frame.tick - moment.tick);
          if (dist < bestDist) {
            bestDist = dist;
            bestIdx = idx;
          }
        });
        const pct = maxIdx > 0 ? (bestIdx / maxIdx) * 100 : 0;
        return { key: `${moment.tick}-${moment.label}`, pct, label: moment.label, tick: moment.tick };
      })
    : [];

  const sandboxCycleLen = snap ? Math.max(1, snap.brain.mRb) : 64;
  const sandboxCyclePos = snap ? snap.tick % sandboxCycleLen || sandboxCycleLen : sandboxCycleLen;
  const sandboxHeart = snap ? snap.brain.heartProgress : 0;

  const handleStep = (): void => {
    if (isReplay) {
      replay.stepNextFrame();
    } else {
      sandbox.stepOneTick();
    }
  };
  const handleJump = (): void => {
    if (isReplay) {
      replay.stepNextDecisionFrame();
    } else {
      sandbox.jumpToNextDecisionTick();
    }
  };

  return (
    <section
      aria-label={t('Playback controls')}
      className="min-w-0 rounded-lg border border-slate-200 bg-white px-2.5 py-2 dark:border-slate-700 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          onClick={() => controller.togglePlaying()}
          aria-label={controller.playing ? t('Pause') : t('Play')}
          className="inline-flex items-center gap-1 rounded-md bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:bg-slate-100 dark:text-slate-900 dark:hover:bg-white"
        >
          {controller.playing ? <PauseIcon /> : <PlayIcon />}
          {controller.playing ? t('Pause') : t('Play')}
        </button>
        <button type="button" onClick={handleStep} aria-label={t('Step +1')} className={btnClass}>
          <StepIcon />
          {t('Step +1')}
        </button>
        <button
          type="button"
          onClick={handleJump}
          aria-label={t('Jump +64 Decision')}
          className={btnClass}
        >
          <JumpIcon />
          {t('Jump +64 Decision')}
        </button>
        <button type="button" onClick={() => controller.reset()} aria-label={t('Reset')} className={btnClass}>
          <ResetIcon />
          {t('Reset')}
        </button>

        <div className="ml-auto flex items-center gap-1" role="group" aria-label={t('Playback speed')}>
          {SPEEDS.map((value) => {
            const active = controller.speed === value;
            return (
              <button
                key={value}
                type="button"
                aria-label={t('{speed}×', { speed: value })}
                aria-pressed={active}
                onClick={() => controller.setSpeed(value)}
                className={`rounded-full px-2 py-1 text-[11px] font-medium tabular-nums focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                  active
                    ? 'bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900'
                    : 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700'
                }`}
              >
                {t('{speed}×', { speed: value })}
              </button>
            );
          })}
        </div>

        <span className="min-w-0 text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
          {isReplay
            ? snap
              ? t('frame {current}/{total} · tick {tick} · {phase}', {
                  current: Math.min(maxIdx, Math.round(replay.cursorFloat)) + 1,
                  total: frames.length,
                  tick: Math.round(snap.tick),
                  phase: td(snap.phaseLabel),
                })
              : t('Loading replay…')
            : snap
              ? t('tick {tick} · M-cycle {pos}/{len}', {
                  tick: snap.tick,
                  pos: sandboxCyclePos,
                  len: sandboxCycleLen,
                })
              : t('Sandbox ready')}
        </span>
      </div>

      {isReplay ? (
        <div className="mt-2">
          <div className="relative">
            <input
              type="range"
              min={0}
              max={maxIdx}
              step={0.01}
              value={replay.cursorFloat}
              disabled={frames.length < 2}
              onChange={(e) => replay.setCursorFloat(Number(e.target.value))}
              className="w-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
              aria-label={t('Replay timeline scrubber (interpolated between sparse keyframes)')}
            />
            {keyMomentMarks.map((mark) => (
              <span
                key={mark.key}
                title={`${td(mark.label)} (t=${mark.tick})`}
                className="pointer-events-none absolute top-0 h-2 w-2 -translate-x-1/2 rounded-full bg-amber-500"
                style={{ left: `${mark.pct}%` }}
              />
            ))}
          </div>
          <p className="text-[11px] text-slate-500 dark:text-slate-400">
            {t(
              'Interpolated between sparse keyframes · drag to scrub · Space plays/pauses · ArrowRight steps',
            )}{' '}
            · {t('Keyboard shortcuts')}: 1–4 · G · L · T · I
          </p>
        </div>
      ) : (
        <div className="mt-2">
          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
            <div
              className="h-full bg-blue-600 transition-[width] duration-150"
              style={{ width: `${Math.min(100, Math.max(0, sandboxHeart * 100))}%` }}
            />
          </div>
          <p className="mt-1 text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
            {t('Decision heartbeat {pct}% · Space plays/pauses · ArrowRight steps one tick', {
              pct: Math.round(sandboxHeart * 100),
            })}{' '}
            · {t('Keyboard shortcuts')}: 1–4 · G · L · T · I
          </p>
        </div>
      )}
    </section>
  );
}
