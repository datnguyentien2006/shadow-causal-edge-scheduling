import type { JSX } from "react";
import { useLocale } from "../i18n/LocaleContext";
import {
  WALKTHROUGH_STEPS,
  getWalkthroughStepByNumber,
  nextWalkthroughStep,
  prevWalkthroughStep,
} from "../walkthrough/walkthroughSteps";

export interface WalkthroughBannerProps {
  stepNumber: number;
  onSelectStep: (stepNumber: number) => void;
  onPrev: () => void;
  onNext: () => void;
  onClose: () => void;
}

export function WalkthroughBanner(props: WalkthroughBannerProps): JSX.Element {
  const { stepNumber, onSelectStep, onPrev, onNext, onClose } = props;
  const { t } = useLocale();

  const step = getWalkthroughStepByNumber(stepNumber) ?? WALKTHROUGH_STEPS[0];
  const isFirst = prevWalkthroughStep(stepNumber) === null;
  const isLast = nextWalkthroughStep(stepNumber) === null;

  const navButtonClass =
    "inline-flex h-7 shrink-0 items-center rounded-md border border-slate-300 bg-white px-2.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700 motion-reduce:transition-none";

  return (
    <aside
      aria-label={t("Guided walkthrough")}
      className="sce-fade relative z-20 mx-2 mt-2 rounded-xl border border-slate-200/80 bg-white px-3 py-2.5 shadow-none transition-opacity duration-200 motion-reduce:transition-none dark:border-slate-800 dark:bg-slate-900"
    >
      <div className="flex flex-wrap items-start gap-2">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 tabular-nums dark:text-slate-400">
              {t("Step {current} / {total}", { current: step.number, total: 4 })}
            </span>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-slate-700 dark:bg-slate-800 dark:text-slate-300">
              {t(step.metricKey)}
            </span>
          </div>
          <h2 className="mt-1 text-sm font-semibold text-slate-900 dark:text-slate-50">
            {t(step.titleKey)}
          </h2>
          <p className="mt-0.5 text-xs leading-snug text-slate-600 dark:text-slate-300">
            {t(step.bodyKey)}
          </p>
          <p className="mt-1 text-xs leading-snug font-medium text-slate-800 dark:text-slate-100">
            {t(step.takeawayKey)}
          </p>
          {step.tryItKey !== undefined && (
            <p className="mt-1.5 inline-block rounded-md bg-slate-100 px-2 py-1 text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
              {t(step.tryItKey)}{" "}
              <span className="font-normal">{t("Then press Space to pause or resume, and watch the race.")}</span>
            </p>
          )}
          {step.honestNoteKey !== undefined && (
            <p className="mt-1.5 rounded-md border-l-2 border-slate-300 bg-slate-50 px-2 py-1 text-[11px] leading-snug text-slate-600 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-300">
              {t(step.honestNoteKey)}
            </p>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={onClose}
            className="h-7 rounded-md px-2 text-xs font-medium text-slate-500 underline-offset-2 transition-colors hover:text-slate-800 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-slate-400 dark:hover:text-slate-200 motion-reduce:transition-none"
          >
            {t("Skip")}
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label={t("Close Guided Tour")}
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-slate-300 bg-white text-sm leading-none text-slate-600 transition-colors hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 motion-reduce:transition-none"
          >
            {"×"}
          </button>
        </div>
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={onPrev}
          disabled={isFirst}
          aria-label={t("Previous")}
          className={navButtonClass}
        >
          {"← "}
          {t("Previous")}
        </button>
        <div className="flex items-center gap-1" role="group" aria-label={t("Guided walkthrough")}>
          {WALKTHROUGH_STEPS.map((s) => {
            const active = s.number === step.number;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelectStep(s.number)}
                aria-label={t("Go to step {n}", { n: s.number })}
                aria-current={active ? "step" : undefined}
                className={`h-7 w-7 rounded-full text-xs font-semibold tabular-nums transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 motion-reduce:transition-none ${
                  active
                    ? "bg-slate-900 text-white dark:bg-slate-100 dark:text-slate-900"
                    : "border border-slate-300 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
                }`}
              >
                {s.number}
              </button>
            );
          })}
        </div>
        {isLast ? (
          <button
            type="button"
            onClick={onClose}
            className="inline-flex h-7 shrink-0 items-center rounded-md bg-slate-900 px-3 text-xs font-semibold text-white transition-colors hover:bg-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 motion-reduce:transition-none dark:bg-slate-100 dark:text-slate-900 dark:hover:bg-white"
          >
            {t("Finish & Explore")}
          </button>
        ) : (
          <button
            type="button"
            onClick={onNext}
            className={navButtonClass}
          >
            {t("Next")}
            {" →"}
          </button>
        )}
      </div>
    </aside>
  );
}
