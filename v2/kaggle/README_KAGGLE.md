# Kaggle Workflow (V2)

Turnkey pilot: everything below is automated by `v2/kaggle/kaggle_v2_pilot.ipynb`
(5 self-contained cells, no manual edits needed).

1. **Build the private dataset (local):**
   `python v2/kaggle/prepare_trainval_dataset.py --zip`
   - Reads `V2_DATA_ROOT` (default `C:/MMT_261/data`); includes ONLY V1 train +
     validation splits and asserts zero held-out test files.
   - Writes `v2/kaggle/trainval_manifest.json` and
     `v2/kaggle/dist/edge-sched-v2-trainval.zip` (523 files, 198.1 MB raw ->
     ~27.6 MB compressed, `0` test-split entries re-verified inside the final zip).
   - `v2/kaggle/dist/` is gitignored (see `v2/kaggle/.gitignore`); the archive goes
     to Kaggle, never to GitHub.
2. **Upload** `v2/kaggle/dist/edge-sched-v2-trainval.zip` as a PRIVATE Kaggle
   Dataset named `edge-sched-v2-trainval`.
3. **Create a Kaggle notebook**, attach the dataset, and import
   `v2/kaggle/kaggle_v2_pilot.ipynb`. Run all 5 cells:
   - Cell 1 - clone `datnguyentien2006/shadow-causal-edge-scheduling` branch
     `v2-adapter-ai`, single-thread BLAS env, extract the attached dataset into
     `V2_DATA_ROOT` (re-asserting zero locked test paths).
   - Cell 2 - 60 s preflight: `test_ppo_identity.py`, Gate-2 parity spot check on
     `val_N6_derated/ep000` (Cond B loss=2%), live `env_macro_steps/s` benchmark
     (E=32, 2,000 ticks); aborts on any failure.
   - Cell 3 - Phase-2 pilot PPO (5M steps, `--variant full`, seed 101, E=32,
     T=128, 2,000-tick episodes, eval every 500k, auto-resume from
     `latest_checkpoint.pt`).
   - Cell 4 - optional control ablation: flip `RUN_GLOBAL_GRU_CONTROL = True` for
     `--variant global_gru_only` on the same seed to measure Per-Node value-add.
   - Cell 5 - final `eval_val_v2.py --include-n32` on `best_joint_model.json`,
     saves `learning_curves.png` + `action_adaptivity.png`, prints the explicit
     **V2-PHASE 2 GO / NO-GO GATE VERDICT**, and zips all artifacts into
     `/kaggle/working/v2_pilot_artifacts.zip`.

Go/No-Go definition: PASS iff `Val Cond A < best(FIFO, RL-25, Fixed-C2)` AND
`Val Cond B < min(Fixed-C2, DPP-C2)` AND `collapse_flag == False`
(`eval_val_v2.py` computes all three; `val_last_eval.json` carries the verdict).
