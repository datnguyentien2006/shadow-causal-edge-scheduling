# Shadow-Causal V2 Interactive Web Demo

Live demo: <https://datnguyentien2006.github.io/shadow-causal-edge-scheduling/>

This demo is deployed by `.github/workflows/deploy-web-demo.yml` on GitHub
Pages. Vite is configured with a relative `base: './'`, so the production
build works under the `/shadow-causal-edge-scheduling/` project subpath as
well as in local preview. Always use the canonical trailing-slash URL above.

## Architecture

- Pure TypeScript `float64` engine implementing the frozen
  `ShadowNet-V2.2c` actor: 6,023 parameters, 18 global + 10 per-node local
  causal features, `GRU(32)`, shared `NodeMLP(24)`, `M=64` sample-and-hold,
  and the safe trust-region projection.
- Frozen weights are loaded at runtime from
  `public/models/v22c_pilot_best.json` (164,059 B, SHA-256
  `55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a`).
  They run entirely in the browser; there is no backend.
- Exact Paper Replay loads four bundles from `public/traces/`: Val-160
  `replay_01`–`replay_03` plus the Fixed Module D `replay_04`. No
  locked-test files are shipped or accessed.
- The live interactive sandbox simulates the iFogSim2-style environment in
  the browser (60 FPS), including the Dual-Policy Shadow Race that runs the
  learned policy against the analytic baseline side by side.
- A 60-second, 4-step guided tour, an EN/VI bilingual toggle, and a Paper &
  Parity drawer (paper summary and parity evidence) are built in.

Replay mode plays back recorded decision frames; live mode steps the
TypeScript sandbox with the same frozen weights, so the learned policy —
not fake rules — drives every reservation and node decision.

## Parity summary

- Python ↔ Java: `3.33e-16` maximum absolute difference (pure-Java port).
- Python ↔ TypeScript: `3.33e-16` over 650,576 compared scalars.
- Live TypeScript replay: `1.11e-16` over 71 decision frames.

The parity triangle closes transitively through the shared Python
fixtures: Java and TypeScript are each verified against Python, so no
direct Java-vs-TypeScript comparison is claimed.

## Local development

Requires Node 22 and a committed lockfile (`npm ci` uses
`package-lock.json`):

```bash
cd web_demo && npm ci && npm run dev
npm run typecheck
npm run build && npm run preview
```

`npm run build` writes the static site to `web_demo/dist/` (git-ignored;
CI rebuilds it). `npm run preview` serves that build locally.

## Verification

Run all five scripts from the repository root:

1. TypeScript parity vs Python fixtures (needs `.venv_rl` Python):

   ```bash
   .venv_rl\Scripts\python.exe web_demo/tests/verify_ts_parity.py
   ```

2. Phase 2 replay & sandbox:

   ```bash
   node web_demo/tests/verify_phase2_replay_and_sandbox.mjs
   ```

3. Phase 3 UI controller:

   ```bash
   node web_demo/tests/verify_phase3_ui_controller.mjs
   ```

4. Phase 4 guided walkthrough & i18n:

   ```bash
   node web_demo/tests/verify_phase4_walkthrough_i18n.mjs
   ```

5. Phase 5 deploy readiness (run `npm run build` in `web_demo` first):

   ```bash
   node web_demo/tests/verify_phase5_deploy_readiness.mjs
   ```

Receipts are written under `web_demo/reports/`. The first four scripts
(Phases 1–4) need Node, and the parity script additionally needs the
`.venv_rl` Python environment; the Phase 5 script needs a fresh
production build in `web_demo/dist/`.

## Deployment

Pushing changes under `web_demo/**` (or the workflow itself) to
`v2-adapter-ai`, or running the workflow manually, triggers
`.github/workflows/deploy-web-demo.yml`: it runs `npm ci`, typecheck and
build, verifies the model SHA-256 and trace files in `dist/`, then
publishes `web_demo/dist` to GitHub Pages. No custom domain, CDN, or
secrets are required beyond the workflow's built-in Pages permissions.
