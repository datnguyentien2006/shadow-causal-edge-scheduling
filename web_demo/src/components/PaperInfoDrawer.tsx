import { useEffect, useRef, type JSX } from "react";
import { useLocale } from "../i18n/LocaleContext";

export interface PaperInfoDrawerProps {
  open: boolean;
  onClose: () => void;
}

const REPO_URL = "https://github.com/datnguyentien2006/shadow-causal-edge-scheduling";

export function PaperInfoDrawer(props: PaperInfoDrawerProps): JSX.Element | null {
  const { open, onClose } = props;
  const { t } = useLocale();
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) {
      return undefined;
    }
    closeButtonRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open, onClose]);

  if (!open) {
    return null;
  }

  const headingClass =
    "text-sm font-semibold text-slate-900 dark:text-slate-50";
  const bodyClass = "mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300";
  const monoClass = "font-mono tabular-nums";

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button
        type="button"
        aria-label={t("Close paper information")}
        onClick={onClose}
        className="absolute inset-0 bg-black/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-blue-600"
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="paper-info-drawer-title"
        tabIndex={-1}
        className="sce-fade relative flex h-full w-full max-w-md flex-col border-l border-slate-200/80 bg-white shadow-none transition-transform duration-200 motion-reduce:transition-none dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="flex items-start justify-between gap-3 border-b border-slate-200 px-4 py-3 dark:border-slate-700">
          <div className="min-w-0">
            <h2
              id="paper-info-drawer-title"
              className="text-base font-semibold text-slate-900 dark:text-slate-50"
            >
              {t("Paper & Parity")}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              {t("Paper & Parity — evidence, parity, and honest limits")}
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label={t("Close paper information")}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-slate-300 bg-white text-base leading-none text-slate-600 transition-colors hover:bg-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 motion-reduce:transition-none"
          >
            {"×"}
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
          <section aria-label={t("Paper claims are proven in Exact Paper Replay mode and frozen paper receipts — not in this fluid sandbox.")}>
            <h3 className={headingClass}>{t("V1-Aligned 60-FPS Fluid Sandbox (Live 6,023-param ShadowNet-V2.2c)")}</h3>
            <p className={bodyClass}>
              {t("Paper claims are proven in Exact Paper Replay mode and frozen paper receipts — not in this fluid sandbox.")}
            </p>
          </section>

          <section className="mt-5" aria-label={t("Three-language parity triangle")}>
            <h3 className={headingClass}>{t("Three-language parity triangle")}</h3>
            <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              <li className={monoClass}>
                {t("Python ↔ pure Java (JDK 21): max abs diff 3.33e-16 over 497,120 scalars (16 scenarios × 130 ticks).")}
              </li>
              <li className={monoClass}>
                {t("Python ↔ pure TypeScript (V8): max abs diff 3.33e-16 over 650,576 scalars (Phase-1 fixtures).")}
              </li>
              <li className={monoClass}>
                {t("Live TypeScript browser replay vs recorded bundles: max abs diff 1.11e-16 over 71 live frames.")}
              </li>
              <li className={monoClass}>
                {t("0.117 ms (Phase-2 benchmark): mean live inference per macro tick in this browser demo (N=64 desktop rig) — not the Paper Java benchmark.")}
              </li>
              <li className={monoClass}>
                {t("0.665 µs/tick (Paper Java benchmark): the paper actor benchmark; here the actor is forwarded every macro and only the executed offset/deltas are held between M64 decisions.")}
              </li>
            </ul>
            <p className={bodyClass}>
              {t("The triangle closes transitively through shared Python fixtures; no direct Java-versus-TypeScript measurement is claimed.")}
            </p>
            <p className={`${bodyClass} ${monoClass}`}>
              {t("6,023 parameters · 164 KB JSON · float64 · SHA 55c14de8")}
              <br />
              {t("Model JSON: 164 KB (164,059 B), SHA 55c14de8")}
              <br />
              {t("Full SHA-256: 55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a")}
            </p>
          </section>

          <section className="mt-5" aria-label={t("440-slot (Paper locked-test aggregate) — one-shot held-out evaluation")}>
            <h3 className={headingClass}>{t("440-slot (Paper locked-test aggregate) — one-shot held-out evaluation")}</h3>
            <p className={`${bodyClass} tabular-nums`}>
              {t("220 episodes × 2 conditions · 5 splits · 6 frozen policies · 0 NaN.")}
            </p>
            <p className={`${bodyClass} tabular-nums`}>
              {t("V2.2c (M=64) scores 36.3388 vs RPQ 36.4398 (Δ −0.1009, p = 2.70e-8) and vs Fixed-C2 37.8201 (Δ −1.4813, p = 1.20e-12).")}
            </p>
            <ul className="mt-1.5 space-y-1 text-xs leading-relaxed text-slate-600 tabular-nums dark:text-slate-300">
              <li>{t("Cross-node pooled delta: −0.2897 vs RPQ.")}</li>
              <li>{t("Large-scale pooled delta (N=64/100): −0.1663 vs RPQ, p_Holm = 8.08e-7.")}</li>
              <li>{t("V2.1.4b static-frontier breakthrough (Ep4): −12.42 pts (−12.4195 exact); worst node age −45.54%.")}</li>
            </ul>
          </section>

          <section className="mt-5" aria-label={t("Honest limitations — read before citing wins")}>
            <h3 className={headingClass}>{t("Honest limitations — read before citing wins")}</h3>
            <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              <li className="tabular-nums">
                {t("Ghent 4G unseen (Paper unseen-split aggregate): V2.2c is +2.9916 worse than Fixed-C2 on SLA_v3 (25.1661 vs 22.1745).")}
              </li>
              <li className="tabular-nums">
                {t("Fixed-C2 wins SLA there but pays with worse node-age fairness: worst-final 5.5538 / mean 3.3837 vs V2.2c 5.0234 / 3.0867.")}
              </li>
              <li className="tabular-nums">
                {t("replay_04 (Module D trade-off): V2.2c 58.27 vs RPQ 58.13 (+0.14 worse); Fixed-C2 55.72 is lowest.")}
              </li>
              <li>{t("Single training seed 101; all 11/11 V1 SHA-256 freeze checks preserved.")}</li>
              <li>{t("No locked evaluation split file was opened or read by this demo — published summary numbers only.")}</li>
            </ul>
          </section>

          <section className="mt-5" aria-label={t("Keyboard shortcuts")}>
            <h3 className={headingClass}>{t("Keyboard shortcuts")}</h3>
            <dl className="mt-2 space-y-1 text-xs text-slate-600 dark:text-slate-300">
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">Space</dt>
                <dd className="text-right">{t("Space — Play / Pause")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">{"→"}</dt>
                <dd className="text-right">{t("→ — Step +1 tick / frame")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">{"Shift+→"}</dt>
                <dd className="text-right">{t("Shift+→ — Jump +64 to next decision")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">{"1–4"}</dt>
                <dd className="text-right">{t("1–4 — Jump to walkthrough step")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">G</dt>
                <dd className="text-right">{t("G — Toggle Guided Tour")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">L</dt>
                <dd className="text-right">{t("L — Switch language (EN / VI)")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">T</dt>
                <dd className="text-right">{t("T — Toggle dark / light theme")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">I</dt>
                <dd className="text-right">{t("I — Open Paper & Parity")}</dd>
              </div>
              <div className="flex justify-between gap-3">
                <dt className="font-mono font-semibold text-slate-800 dark:text-slate-100">Esc</dt>
                <dd className="text-right">{t("Esc — Close dialog / tour")}</dd>
              </div>
            </dl>
          </section>

          <section className="mt-5 pb-2" aria-label={t("Source code and releases")}>
            <h3 className={headingClass}>{t("Source code and releases")}</h3>
            <ul className="mt-2 space-y-1.5 text-xs">
              <li>
                <a
                  href={REPO_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-medium text-blue-700 underline decoration-blue-300 underline-offset-2 transition-colors hover:text-blue-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-blue-300 dark:hover:text-blue-200 motion-reduce:transition-none"
                >
                  {t("GitHub repository")}
                </a>
              </li>
              <li>
                <a
                  href={`${REPO_URL}/releases/tag/v2-paper-lock-2026`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-medium text-blue-700 underline decoration-blue-300 underline-offset-2 transition-colors hover:text-blue-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-blue-300 dark:hover:text-blue-200 motion-reduce:transition-none"
                >
                  {t("Release tag v2-paper-lock-2026")}
                </a>
              </li>
              <li>
                <a
                  href={`${REPO_URL}/releases/tag/v2-paper-release-2026`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-medium text-blue-700 underline decoration-blue-300 underline-offset-2 transition-colors hover:text-blue-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 dark:text-blue-300 dark:hover:text-blue-200 motion-reduce:transition-none"
                >
                  {t("Release tag v2-paper-release-2026")}
                </a>
              </li>
            </ul>
          </section>
        </div>
      </div>
    </div>
  );
}
