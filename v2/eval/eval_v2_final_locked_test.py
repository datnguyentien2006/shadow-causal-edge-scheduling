"""V2-Final PaperLock locked-test evaluator (one-shot standalone, frozen contract).

Two modes:
  --mode dryrun       : 2 Validation slots ONLY (ep000|v35_val_N6_derated|A and
                        ep001|v35_val_N6_faulty|B; zero locked-test path access).
                        Evaluates all 6 frozen policies, checks both actor
                        backends (PyTorch .pt vs exported NumPy .json), cross-
                        checks Fixed-C2 vs v2/eval/val_baselines_v1_exact.json,
                        RPQ vs v2/reports/v212_audit_m2a_m3.json part1_per_slot,
                        V2.2c arms vs v2/reports/v22c_eval_track{A,B}_best.json,
                        plus step-0 zero-init RPQ equivalence, arm invariants,
                        and bootstrap/Wilcoxon comparison population.
  --mode locked_test  : builds ONLY the primary locked-test slots from
                        v2/reports/v2_paperlock_w1_manifest.json
                        parallel_track_split.track{A,B}.suites (220 slots / 110
                        episodes per track), evaluates all 6 policies through
                        the exact unified kernel (val_selector_v22.run_env_eval
                        + Fixed-C2 step_baseline), aggregates and paired
                        comparisons per split/condition/pooled scope.

Frozen 6-pass policy contract (every slot, both modes):
  Fixed-C2                 : VecEdgeEnv.reset_from_v1_paths + step_baseline("fixed_c2")
  RPQ                      : VS.run_env_eval(env, policy=None, mode="rpq", cadence 1/1)
  V2.2c-u40-cm64           : full,       cadence_rb=64, cadence_node=64, rb_trust_region=True
  V2.2c-u40-m1             : full,       cadence_rb=1,  cadence_node=1,  rb_trust_region=True
  V2.2c-u40-rb_only        : rb_only,    cadence_rb=64, cadence_node=64, rb_trust_region=True
  V2.2c-u40-node_only      : node_only,  cadence_rb=64, cadence_node=64, rb_trust_region=True

The kernel is never forked: RPQ and all V2.2c variants call
val_selector_v22.run_env_eval directly on VecEdgeEnv; Fixed-C2 follows
eval_val_v2.run_group(baseline="fixed_c2").  Strict JSON output
(allow_nan=False); zero validators in val_selector_v22 / eval_val_v2 are
weakened (they remain untouched for Val-only code paths).
"""
import argparse
import ctypes
import gc
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("v2/env", "v2/gen", "v2/models", "v2/eval", "v2/train", "v2/tests", "ml/env"):
    _sp = str(ROOT / _p)
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

import val_selector_v22 as VS  # noqa: E402
import eval_val_v2 as EV  # noqa: E402

TICKS = 6550
TOL_NUM = 1e-6
TOL_PILLAR = 1e-5
TIE_TOL = 1e-6
EXPECTED_ACTOR_PARAMS = 6023

POLICY_KEYS = (
    "Fixed-C2",
    "RPQ",
    "V2.2c-u40-cm64",
    "V2.2c-u40-m1",
    "V2.2c-u40-rb_only",
    "V2.2c-u40-node_only",
)
V22C_VARIANT_ORDER = (
    "V2.2c-u40-cm64",
    "V2.2c-u40-m1",
    "V2.2c-u40-rb_only",
    "V2.2c-u40-node_only",
)
# policy key -> (arm, cadence_rb, cadence_node, rb_trust_region)
V22C_VARIANTS = {
    "V2.2c-u40-cm64": ("full", 64, 64, True),
    "V2.2c-u40-m1": ("full", 1, 1, True),
    "V2.2c-u40-rb_only": ("rb_only", 64, 64, True),
    "V2.2c-u40-node_only": ("node_only", 64, 64, True),
}
# receipt mode/arm mapping for the 4 V2.2c policy keys
RECEIPT_MAP = {
    "V2.2c-u40-cm64": ("cadence_matched", "full"),
    "V2.2c-u40-m1": ("every_step", "full"),
    "V2.2c-u40-rb_only": ("cadence_matched", "rb_only"),
    "V2.2c-u40-node_only": ("cadence_matched", "node_only"),
}
POLICY_RECORD_FIELDS = (
    "slaV3",
    "pillar_fresh",
    "pillar_back",
    "pillar_plr_off",
    "pillar_plr_on",
    "pillar_undel",
    "pillar_plr_total",
    "worst_node_age_final",
    "mean_node_age_final",
    "mean_rb",
    "p_rb_eq0",
    "mean_mu_rb",
    "mean_held_rb_offset",
    "std_dn",
    "mean_abs_dn",
    "decision_rb_steps",
    "decision_node_steps",
    "conservation_err",
    "n_alive_macros",
)
PILLAR_FIELDS = ("pillar_fresh", "pillar_back", "pillar_plr_off",
                 "pillar_plr_on", "pillar_undel", "pillar_plr_total")
AGE_FIELDS = ("worst_node_age_final", "mean_node_age_final")

PAIRS = (
    ("RPQ", "Fixed-C2"),
    ("V2.2c-u40-cm64", "Fixed-C2"),
    ("V2.2c-u40-cm64", "RPQ"),
    ("V2.2c-u40-m1", "Fixed-C2"),
    ("V2.2c-u40-m1", "RPQ"),
    ("V2.2c-u40-rb_only", "V2.2c-u40-cm64"),
    ("V2.2c-u40-node_only", "V2.2c-u40-cm64"),
)
SPLIT_ORDER = ("test", "crossnode", "ghent_unseen", "iot_sensor_test", "test_N32")

# Dryrun-confirmed backend for locked_test.  Dryrun evaluates BOTH backends on
# the 2 Val slots and selects pure-NumPy JSON iff forward parity < 1e-6,
# rollout parity (V2.2c-u40-cm64 SLA/pillars/ages) <= 1e-6 AND JSON receipts
# parity <= 1e-6; otherwise the PT torch actor is used.  Updated after the
# Wave-2A dryrun run; the dryrun evidence is embedded below and copied into
# locked_test receipts.
LOCKED_POLICY_BACKEND = "json_numpy"
DRYRUN_PARITY_EVIDENCE = {
    "source": "Wave-2A dryrun (2 Val slots: ep000|v35_val_N6_derated|A, "
              "ep001|v35_val_N6_faulty|B; zero locked-test access)",
    "dryrun_status": "DRYRUN_OK",
    "chosen_backend": "json_numpy",
    "actor_param_count": 6023,
    "json_self_sha_match": True,
    "json_vs_pt_forward_parity": {
        "max_abs_diff": 7.011217717511897e-08,
        "tolerance": 1e-6,
        "per_key_max_abs_diff": {
            "delta_rb": 2.980232227667301e-09,
            "delta_n": 7.955128500380937e-09,
            "delta_b": 1.2157518332334138e-08,
            "h": 7.011217717511897e-08,
        },
        "ok": True,
    },
    "json_vs_pt_rollout_parity": {
        "variant": "V2.2c-u40-cm64",
        "max_abs_diff": 0.0,
        "max_abs_diff_all_fields": 4.597215219614981e-09,
        "tolerance": 1e-6,
        "by_variant_max_abs_diff": {
            "V2.2c-u40-cm64": 0.0,
            "V2.2c-u40-m1": 0.0,
            "V2.2c-u40-rb_only": 0.0,
            "V2.2c-u40-node_only": 0.0,
        },
        "pass": True,
    },
    "v22c_vs_receipts_max_abs_diff": {
        "json_numpy": 6.2516263554801554e-09,
        "pt_torch": 1.646521419207403e-09,
    },
    "v22c_vs_receipts_sla_pillars_ages_max_abs_diff": {
        "json_numpy": 0.0,
        "pt_torch": 0.0,
    },
    "fixed_c2_vs_cache_max_abs_diff": 0.0,
    "rpq_vs_audit_max_abs_diff": 0.0,
    "note": "Both backends match all receipts on SLA/pillars/ages exactly; "
            "json_numpy chosen per rule (forward<1e-6, self-sha match, "
            "params 6023, rollout<=1e-6, receipts<=1e-6).",
}

DRYRUN_SLOT_SPECS = (
    {"key": "ep000|v35_val_N6_derated|A", "suite": "v35_val_N6_derated",
     "ep": "ep000", "cond": "A", "N": 6, "regime": "derated"},
    {"key": "ep001|v35_val_N6_faulty|B", "suite": "v35_val_N6_faulty",
     "ep": "ep001", "cond": "B", "N": 6, "regime": "faulty"},
)

SCHEMA_NOTE = {
    "objective": "lower SLA_v3 is better",
    "aggregate_fields": {
        "slaV3_mean": "mean over slots in scope (equal slot weight)",
        "slaV3_std": "population std (ddof=0) over slots in scope",
        "pillars_mean": "mean over slots in scope of each pillar field",
        "ages": {
            "worst_age_max": "max over slots of worst_node_age_final",
            "worst_final": "mean over slots of worst_node_age_final",
            "mean_age": "mean over slots of mean_node_age_final",
        },
        "deltas": "mean over slots of (policy - reference) SLA_v3; reference in {Fixed-C2, RPQ}",
    },
    "comparison_semantics": {
        "pair_ordering": "each comparison key is '<a> vs <b>' where (a, b) is the pair as listed in PAIRS; the record also carries explicit fields a and b",
        "ordering": "diff = b - a on SLA_v3 per slot (lower SLA_v3 is better)",
        "mean_diff": "mean over slots of (b - a); negative => b better than a",
        "bootstrap": "paired EPISODE-LEVEL percentile bootstrap (95% CI, 2.5/97.5) over trace clusters (trace_id = suite/ep): resample trace clusters with replacement, preserving all condition slots of a sampled trace within the scope; fixed seed; B draws",
        "wilcoxon": "two-sided paired Wilcoxon signed-rank on slot-level diffs (scipy.stats.wilcoxon, zero_method='wilcox' discards exact zeros); if no nonzero diffs or error/empty -> p=1.0 and n_nonzero recorded",
        "win_tie_loss": "wins_for_b = count(diff < -1e-6); losses_for_b = count(diff > 1e-6); ties = count(|diff| <= 1e-6)",
        "multiplicity": "raw p-values only; no Holm correction here (Wave-3 merge applies Holm across the 5 splits)",
    },
    "pillar_sum_rule": "slaV3 == pillar_fresh + pillar_back + pillar_plr_off + pillar_plr_on + pillar_undel (tolerance 1e-5)",
    "policy_deltas": "aggregates[scope][policy].deltas vs Fixed-C2 and RPQ are mean per-slot SLA_v3 differences (policy - reference)",
}

POLICY_CONTRACT_NOTES = {
    "Fixed-C2": {
        "recipe": "VecEdgeEnv(n_envs=E, n_max=max(64,max N), ticks=6550).reset_from_v1_paths([(ep_dir, eval_val_v2._cond_kw(cond))...]); loop range(ticks//5+5) env.step_baseline('fixed_c2') until env.done_flag.all(); metrics = env._ub.metrics(e); ages = env.sh_hn[e,:n]",
        "config": "none (constant V1 ParamEdgePolicy rb=0.20, beta_occ=0.00, beta_age=0.75)",
        "trust_region": False,
        "derived": "mean_rb=0.20, p_rb_eq0=0.0, mean_mu_rb=0.0, mean_held_rb_offset=0.0, std_dn=0.0, mean_abs_dn=0.0, decision_rb_steps=0, decision_node_steps=0",
    },
    "RPQ": {
        "recipe": "VS.run_env_eval(env, policy=None, mode='rpq', cadence_rb=1, cadence_node=1)",
        "config": "none (V2.1 rule-proactive-queue rb_base_np from causal obs, delta_n=delta_b=0)",
        "trust_region": "irrelevant for rpq (run_env_eval 'if rb_trust_region and not is_rpq'); passed default False",
    },
    "V2.2c-u40-cm64": {"arm": "full", "cadence_rb": 64, "cadence_node": 64, "rb_trust_region": True,
                        "note": "V2.2c cadence_matched (64/64) full"},
    "V2.2c-u40-m1": {"arm": "full", "cadence_rb": 1, "cadence_node": 1, "rb_trust_region": True,
                     "note": "V2.2c every_step (1/1) full"},
    "V2.2c-u40-rb_only": {"arm": "rb_only", "cadence_rb": 64, "cadence_node": 64, "rb_trust_region": True,
                          "note": "V2.2c cadence_matched (64/64) rb_only (dn=db=0)"},
    "V2.2c-u40-node_only": {"arm": "node_only", "cadence_rb": 64, "cadence_node": 64, "rb_trust_region": True,
                            "note": "V2.2c cadence_matched (64/64) node_only (mu_rb forced 0)"},
    "passes_per_slot": 6,
    "kernel": "reuse val_selector_v22.run_env_eval on one VecEdgeEnv per batch, n_max=max(64,max N), ticks=6550; Fixed-C2 via step_baseline('fixed_c2'); no fork of the unified kernel",
}


# ----------------------------------------------------------------- utilities
def _sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _relpath(p):
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def _count_nonfinite(obj, path="root"):
    """Recursively count non-finite floats (and collect their paths)."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_count_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_count_nonfinite(v, f"{path}[{i}]"))
    elif isinstance(obj, (float, np.floating)):
        try:
            if not math.isfinite(float(obj)):
                bad.append(path)
        except Exception:
            bad.append(path)
    return bad


def _peak_rss_mb():
    """Peak working set of this process in MiB via Win32 GetProcessMemoryInfo.

    Returns None if unavailable (non-Windows / API failure).  ctypes restype /
    argtypes are set explicitly (HANDLE is 64-bit on 64-bit Windows).
    """
    try:
        from ctypes import wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetCurrentProcess.argtypes = []
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        h = kernel32.GetCurrentProcess()
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        if not psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return None
        return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        return None


def _update_peak(rss_state):
    v = _peak_rss_mb()
    if v is not None:
        prev = rss_state.get("peak")
        if prev is None or v > prev:
            rss_state["peak"] = v


def _atomic_write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    tmp.replace(p)
    return p


# ------------------------------------------------------------ input hashing
def collect_input_info(args, manifest):
    """SHA-256 every input on disk BEFORE running; verify manifest pre-unlock pins."""
    pinned = {str(it["path"]): it for it in manifest["pre_unlock_immutability"]["pinned_files"]}
    files = [
        ("manifest", args.manifest),
        ("ckpt_pt", args.ckpt_pt),
        ("ckpt_json", args.ckpt_json),
        ("v1_unified_njit.py", str(ROOT / "v2" / "env" / "v1_unified_njit.py")),
        ("val_selector_v22.py", str(ROOT / "v2" / "eval" / "val_selector_v22.py")),
        ("eval_val_v2.py", str(ROOT / "v2" / "eval" / "eval_val_v2.py")),
        ("rb_base.py", str(ROOT / "v2" / "models" / "rb_base.py")),
        ("v1_freeze_guard.json", str(ROOT / "v2" / "v1_freeze_guard.json")),
        ("eval_v22_pilot.py", str(ROOT / "v2" / "eval" / "eval_v22_pilot.py")),
        ("vec_edge_env.py", str(ROOT / "v2" / "env" / "vec_edge_env.py")),
        ("unified_batch.py", str(ROOT / "v2" / "env" / "unified_batch.py")),
        ("shadownet_v2.py", str(ROOT / "v2" / "models" / "shadownet_v2.py")),
        ("json_codec.py", str(ROOT / "v2" / "models" / "json_codec.py")),
        ("backfill_twin.py", str(ROOT / "ml" / "env" / "backfill_twin.py")),
        ("val_baselines_v1_exact.json", str(ROOT / "v2" / "eval" / "val_baselines_v1_exact.json")),
        ("v212_audit_m2a_m3.json", str(ROOT / "v2" / "reports" / "v212_audit_m2a_m3.json")),
        ("v22c_eval_trackA_best.json", str(ROOT / "v2" / "reports" / "v22c_eval_trackA_best.json")),
        ("v22c_eval_trackB_best.json", str(ROOT / "v2" / "reports" / "v22c_eval_trackB_best.json")),
        ("v22c_pilot_receipt.json", str(ROOT / "v2" / "reports" / "v22c_pilot_receipt.json")),
    ]
    out_files = {}
    for name, p in files:
        pp = Path(p)
        assert pp.is_file(), f"input file missing: {pp}"
        b = pp.read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        rel = _relpath(pp)
        rec = {"path": str(pp), "relpath": rel, "bytes": int(len(b)), "sha256": sha}
        if rel in pinned:
            pin = pinned[rel]
            rec["manifest_pinned_sha256"] = str(pin["sha256"])
            rec["manifest_pinned_bytes"] = int(pin["bytes"])
            rec["matches_manifest_pinned"] = bool(
                sha == str(pin["sha256"]) and len(b) == int(pin["bytes"]))
            assert rec["matches_manifest_pinned"], (
                f"input drift vs manifest pre_unlock pin for {rel}: "
                f"bytes={len(b)} sha={sha} expected bytes={pin['bytes']} sha={pin['sha256']}")
        out_files[name] = rec

    guard = json.loads((ROOT / "v2" / "v1_freeze_guard.json").read_text(encoding="utf-8-sig"))
    items = []
    matched = 0
    for fn, h in guard["models"].items():
        fp = ROOT / "models" / fn
        exists = fp.is_file()
        got = hashlib.sha256(fp.read_bytes()).hexdigest() if exists else None
        ok = bool(exists and got is not None and got.upper() == str(h).upper())
        matched += int(ok)
        items.append({"path": f"models/{fn}", "exists": bool(exists),
                      "sha256": got, "expected_sha256": str(h), "match": ok})
    freeze = {
        "guard_file": "v2/v1_freeze_guard.json",
        "entries": int(len(guard["models"])),
        "matched": int(matched),
        "ok": bool(matched == len(guard["models"]) == 11),
        "drift": [it for it in items if not it["match"]],
        "items": items,
    }
    assert freeze["ok"], f"v1 freeze guard not 11/11: drift={freeze['drift']}"

    gd = subprocess.run(["git", "diff"], capture_output=True, cwd=str(ROOT))
    gb = gd.stdout
    gsha = hashlib.sha256(gb).hexdigest()
    pre = manifest["pre_unlock_immutability"]["git_diff_raw"]
    git_diff = {
        "command": "subprocess.run(['git','diff'], capture_output=True, cwd=ROOT).stdout (raw bytes)",
        "bytes": int(len(gb)),
        "sha256": gsha,
        "manifest_bytes": int(pre["bytes"]),
        "manifest_sha256": str(pre["sha256"]),
        "matches_manifest_pre_unlock": bool(
            len(gb) == int(pre["bytes"]) and gsha == str(pre["sha256"])),
    }
    assert git_diff["matches_manifest_pre_unlock"], (
        f"git diff drift vs manifest pre_unlock: got bytes={len(gb)} sha={gsha} "
        f"expected bytes={pre['bytes']} sha={pre['sha256']}")
    return {"files": out_files, "freeze_guard": freeze, "git_diff_raw": git_diff}


def end_git_diff_check(input_sha256):
    gd = subprocess.run(["git", "diff"], capture_output=True, cwd=str(ROOT))
    gb = gd.stdout
    gsha = hashlib.sha256(gb).hexdigest()
    rec = {
        "bytes": int(len(gb)),
        "sha256": gsha,
        "unchanged_vs_start": bool(
            len(gb) == input_sha256["git_diff_raw"]["bytes"]
            and gsha == input_sha256["git_diff_raw"]["sha256"]),
    }
    assert rec["unchanged_vs_start"], f"tracked git diff changed during run: {rec}"
    input_sha256["git_diff_raw_end"] = rec


# --------------------------------------------------------------- slot builders
def _validate_dryrun_slot(spec):
    suite = str(spec["suite"])
    ep = str(spec["ep"])
    cond = str(spec["cond"])
    N = int(spec["N"])
    assert suite.startswith(VS.ALLOWED_SUITE_PREFIX), f"dryrun suite not Val: {suite!r}"
    for tok in VS.FORBIDDEN_TOKENS:
        assert tok not in suite.lower(), f"forbidden token {tok!r} in dryrun suite {suite!r}"
    path = ROOT / "data" / "traces" / suite / ep
    assert path.is_dir(), f"missing dryrun episode dir: {path}"
    EV.assert_no_test_path(path)
    VS._assert_val_path(path)
    meta_p = path / "meta.json"
    assert meta_p.is_file(), f"missing dryrun meta.json: {meta_p}"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta.get("locked") is False, (
        f"dryrun slot must be unlocked Val (meta.locked false): {meta_p} got {meta.get('locked')!r}")
    assert int(meta["num_edges"]) == N, (
        f"dryrun slot num_edges mismatch {meta_p}: {meta.get('num_edges')} != {N}")
    assert spec["key"] == f"{ep}|{suite}|{cond}", f"dryrun key mismatch: {spec['key']}"
    return {
        "key": spec["key"], "episode_id": f"{suite}/{ep}", "trace_id": f"{suite}/{ep}",
        "suite": suite, "ep": ep, "split": str(meta.get("split", "val")),
        "N": N, "cond": cond, "regime": str(spec["regime"]),
        "stratum": f"N{N}_{spec['regime']}_Cond{cond}",
        "ticks": TICKS, "episode_range": "val_dryrun", "path": str(path),
        "meta_locked": False,
    }


def build_dryrun_slots():
    slots = [_validate_dryrun_slot(s) for s in DRYRUN_SLOT_SPECS]
    assert len(slots) == 2
    assert len({s["key"] for s in slots}) == 2
    assert all(s["meta_locked"] is False for s in slots)
    return slots


def _locked_suite_regime(suite):
    if suite == "iot_sensor_test":
        return "iot_sensor"
    if "_derated" in suite:
        return "derated"
    if "_faulty" in suite:
        return "faulty"
    raise ValueError(f"unrecognized locked suite name {suite!r}")


def _parse_episode_range(entry):
    er = str(entry["episode_range"])
    m = re.match(r"^\s*ep(\d{3})\s*-\s*ep(\d{3})", er)
    assert m, f"cannot parse episode_range {er!r}"
    a, b = int(m.group(1)), int(m.group(2))
    assert 0 <= a <= b <= 999
    eps = [f"ep{i:03d}" for i in range(a, b + 1)]
    assert len(eps) == int(entry["episodes"]), (
        f"episode_range {er!r} yields {len(eps)} eps != manifest episodes {entry['episodes']}")
    assert int(entry["slots"]) == 2 * len(eps), (
        f"episode_range {er!r} slots {entry['slots']} != 2*episodes {2 * len(eps)}")
    assert str(entry.get("cond", "A+B")).replace(" ", "") == "A+B", (
        f"suite {entry.get('suite')} cond must be A+B, got {entry.get('cond')!r}")
    return eps


def _manifest_locked_suite_names(manifest):
    names = set()
    for _split_name, sp in manifest["locked_split_inventory"]["splits"].items():
        for su in sp["suites"]:
            names.add(Path(str(su["path"])).name)
    return names


def build_locked_track_slots(manifest, track, allowed_suites):
    """Build slots ONLY from manifest parallel_track_split.track{A,B}.suites."""
    T = manifest["parallel_track_split"]
    entries = T[f"track{track}"]["suites"]
    slots = []
    for entry in entries:
        suite = str(entry["suite"])
        split = str(entry["split"])
        N = int(entry["N"])
        assert suite in allowed_suites, (
            f"suite {suite!r} not in manifest primary locked split inventory")
        assert not suite.startswith("v35_val_"), f"Val suite in locked track: {suite}"
        low = suite.lower()
        assert not (low.startswith("v1_v2_") or low.endswith("_1x") or low.endswith("_10x")), (
            f"auxiliary/legacy suite refused: {suite}")
        regime = _locked_suite_regime(suite)
        eps = _parse_episode_range(entry)
        suite_dir = ROOT / "data" / "traces" / suite
        assert suite_dir.is_dir(), f"missing locked suite dir: {suite_dir}"
        n_before = len(slots)
        for ep in eps:
            ep_dir = suite_dir / ep
            assert ep_dir.is_dir(), f"missing locked episode dir: {ep_dir}"
            meta_p = ep_dir / "meta.json"
            assert meta_p.is_file(), f"missing locked meta.json: {meta_p}"
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            assert meta.get("locked") is True, (
                f"locked suite meta.locked must be True: {meta_p} got {meta.get('locked')!r}")
            assert int(meta["num_edges"]) == N, (
                f"locked meta num_edges mismatch {meta_p}: {meta.get('num_edges')} != {N}")
            if regime in ("derated", "faulty") and "capacity_mode" in meta:
                assert str(meta["capacity_mode"]) == regime, (
                    f"capacity_mode mismatch {meta_p}: {meta['capacity_mode']} != {regime}")
            for cond in ("A", "B"):
                key = f"{ep}|{suite}|{cond}"
                slots.append({
                    "key": key, "episode_id": f"{suite}/{ep}", "trace_id": f"{suite}/{ep}",
                    "suite": suite, "ep": ep, "split": split, "N": N, "cond": cond,
                    "regime": regime, "stratum": f"N{N}_{regime}_Cond{cond}",
                    "ticks": TICKS, "episode_range": str(entry["episode_range"]),
                    "path": str(ep_dir), "meta_locked": True,
                })
        n_added = len(slots) - n_before
        assert n_added == int(entry["slots"]), (
            f"suite {suite} range {entry['episode_range']} built {n_added} slots != {entry['slots']}")
    return slots


def build_and_validate_locked_split(manifest, track):
    """Validate both tracks from the manifest; return (track slots, summary)."""
    allowed = _manifest_locked_suite_names(manifest)
    assert len(allowed) == 11, f"expected 11 primary locked suites in manifest, got {len(allowed)}"
    tracks = {tr: build_locked_track_slots(manifest, tr, allowed) for tr in ("A", "B")}
    for tr in ("A", "B"):
        assert len(tracks[tr]) == 220, f"track{tr} slot count != 220: {len(tracks[tr])}"
        ks = [s["key"] for s in tracks[tr]]
        assert len(set(ks)) == 220, f"track{tr} duplicate slot keys"
        eps = {s["episode_id"] for s in tracks[tr]}
        assert len(eps) == 110, f"track{tr} episode count != 110: {len(eps)}"
    keysA = {s["key"] for s in tracks["A"]}
    keysB = {s["key"] for s in tracks["B"]}
    assert len(keysA & keysB) == 0, f"track A/B key overlap: {sorted(keysA & keysB)[:5]}"
    assert len(keysA | keysB) == 440, f"union keys != 440: {len(keysA | keysB)}"

    expA = {"test": 40, "test_N32": 80, "crossnode": 60, "ghent_unseen": 40}
    expB = {"test": 40, "test_N32": 80, "crossnode": 20, "ghent_unseen": 40, "iot_sensor_test": 40}
    cA = dict(Counter(s["split"] for s in tracks["A"]))
    cB = dict(Counter(s["split"] for s in tracks["B"]))
    assert cA == expA, f"trackA split counts mismatch: {cA} != {expA}"
    assert cB == expB, f"trackB split counts mismatch: {cB} != {expB}"
    cM = dict(Counter(s["split"] for s in tracks["A"] + tracks["B"]))
    totals = manifest["locked_split_inventory"]["totals_primary_5_splits"]
    assert cM == dict(totals["slots_by_split"]), (
        f"merged split counts mismatch: {cM} != {totals['slots_by_split']}")

    nExp = {"N6": 140, "N64": 40, "N100": 40}
    nA = dict(Counter(f"N{s['N']}" for s in tracks["A"]))
    nB = dict(Counter(f"N{s['N']}" for s in tracks["B"]))
    assert nA == nExp and nB == nExp, f"track N counts mismatch A={nA} B={nB}"
    nM = dict(Counter(f"N{s['N']}" for s in tracks["A"] + tracks["B"]))
    assert nM == dict(totals["slots_by_N"]), (
        f"merged N counts mismatch: {nM} != {totals['slots_by_N']}")
    assert len({s["episode_id"] for s in tracks["A"] + tracks["B"]}) == 220

    track_suites = {s["suite"] for tr in ("A", "B")
                    for s in manifest["parallel_track_split"][f"track{tr}"]["suites"]}
    assert track_suites == allowed, f"track suites != manifest locked suites: {track_suites ^ allowed}"

    summary = {
        "slots_trackA": 220, "slots_trackB": 220, "unique_keys_union": 440,
        "episodes_trackA": 110, "episodes_trackB": 110,
        "split_counts_trackA": cA, "split_counts_trackB": cB,
        "split_counts_merged": cM, "n_counts_merged": nM,
        "manifest_totals_slots_by_split": dict(totals["slots_by_split"]),
        "manifest_totals_slots_by_N": dict(totals["slots_by_N"]),
        "suites_union": sorted(track_suites), "suites_union_count": len(track_suites),
        "pass": True,
    }
    return tracks[track], summary


# ------------------------------------------------------------ episode caching
class _BatchEpisodeCache:
    """Cache parsed episode CSVs in-memory for the duration of one batch/pass group.

    Patches backfill_twin.load_episode/load_capacity while active so repeated
    env resets across the 6 policy passes read each CSV once.  reset_from_v1_paths
    imports these functions at call time, so the patch is transparent; parsed
    values are used read-only and results are numerically identical (verified
    by the dryrun parity checks against on-disk receipts).
    """

    def __init__(self):
        self.cache = {}

    def __enter__(self):
        import backfill_twin as BT
        self._BT = BT
        self._orig_load_episode = BT.load_episode
        self._orig_load_capacity = BT.load_capacity
        orig_le, orig_lc, cache = self._orig_load_episode, self._orig_load_capacity, self.cache

        def _cached_load_episode(ep_dir, *a, **k):
            kk = ("episode", str(ep_dir))
            if kk not in cache:
                cache[kk] = orig_le(ep_dir, *a, **k)
            return cache[kk]

        def _cached_load_capacity(ep_dir, *a, **k):
            kk = ("capacity", str(ep_dir))
            if kk not in cache:
                cache[kk] = orig_lc(ep_dir, *a, **k)
            return cache[kk]

        BT.load_episode = _cached_load_episode
        BT.load_capacity = _cached_load_capacity
        return self

    def __exit__(self, exc_type, exc, tb):
        self._BT.load_episode = self._orig_load_episode
        self._BT.load_capacity = self._orig_load_capacity
        self.cache.clear()
        return False


# ------------------------------------------------------------- env execution
def _make_env(items):
    from vec_edge_env import VecEdgeEnv
    E = len(items)
    n_max = max(64, max(int(it["N"]) for it in items))
    specs = [(str(it["path"]), EV._cond_kw(it["cond"])) for it in items]
    env = VecEdgeEnv(n_envs=E, n_max=n_max, ticks=TICKS)
    env.reset_from_v1_paths(specs)
    return env


def _run_fixed_c2(items):
    env = _make_env(items)
    try:
        E = env.E
        alive_counts = np.zeros(E, dtype=np.int64)
        max_iter = env.ticks // 5 + 5
        for _ in range(max_iter):
            done_now = env.done_flag.astype(bool)
            if done_now.all():
                break
            alive_counts += (~done_now).astype(np.int64)
            env.step_baseline("fixed_c2")
            if env.done_flag.all():
                break
        out = []
        for e in range(E):
            m = env._ub.metrics(e)
            n = int(env.active_n[e])
            ages = env.sh_hn[e, :n].astype(np.float64) if n > 0 else np.zeros(0)
            out.append({
                "slaV3": float(m["slaV3"]),
                "pillar_fresh": float(m["pillar_fresh"]),
                "pillar_back": float(m["pillar_back"]),
                "pillar_plr_off": float(m["pillar_plr_off"]),
                "pillar_plr_on": float(m["pillar_plr_on"]),
                "pillar_undel": float(m["pillar_undel"]),
                "pillar_plr_total": float(m["pillar_plr_off"]) + float(m["pillar_plr_on"]),
                "worst_node_age_final": float(ages.max()) if ages.size else 0.0,
                "mean_node_age_final": float(ages.mean()) if ages.size else 0.0,
                "mean_rb": 0.20,
                "p_rb_eq0": 0.0,
                "mean_mu_rb": 0.0,
                "mean_held_rb_offset": 0.0,
                "std_dn": 0.0,
                "mean_abs_dn": 0.0,
                "decision_rb_steps": 0,
                "decision_node_steps": 0,
                "conservation_err": float(m.get("conservation_err", 0.0)),
                "n_alive_macros": int(alive_counts[e]),
            })
    finally:
        del env
        gc.collect()
    return {it["key"]: rec for it, rec in zip(items, out)}


def _pack_record(r):
    return {
        "slaV3": float(r["slaV3"]),
        "pillar_fresh": float(r["pillar_fresh"]),
        "pillar_back": float(r["pillar_back"]),
        "pillar_plr_off": float(r["pillar_plr_off"]),
        "pillar_plr_on": float(r["pillar_plr_on"]),
        "pillar_undel": float(r["pillar_undel"]),
        "pillar_plr_total": float(r["pillar_plr_total"]),
        "worst_node_age_final": float(r["worst_node_age_final"]),
        "mean_node_age_final": float(r["mean_node_age_final"]),
        "mean_rb": float(r["mean_rb"]),
        "p_rb_eq0": float(r["p_rb_eq0"]),
        "mean_mu_rb": float(r["mean_mu_rb"]),
        "mean_held_rb_offset": float(r["mean_held_rb_offset"]),
        "std_dn": float(r["std_dn"]),
        "mean_abs_dn": float(r["mean_abs_dn"]),
        "decision_rb_steps": int(r["decision_rb_steps"]),
        "decision_node_steps": int(r["decision_node_steps"]),
        "conservation_err": float(r.get("conservation_err", 0.0)),
        "n_alive_macros": int(r.get("n_alive_macros", 0)),
    }


def _run_rpq(items):
    env = _make_env(items)
    try:
        res = VS.run_env_eval(env, policy=None, mode="rpq", cadence_rb=1, cadence_node=1)
        recs = [_pack_record(r) for r in res["per_env"]]
    finally:
        del env
        gc.collect()
    return {it["key"]: rec for it, rec in zip(items, recs)}


def _run_v22c_pass(items, actor_policy, policy_key):
    arm, crb, cnd, tr = V22C_VARIANTS[policy_key]
    env = _make_env(items)
    try:
        res = VS.run_env_eval(env, policy=actor_policy, mode=arm, cadence_rb=crb,
                              cadence_node=cnd, rb_trust_region=tr)
        recs = [_pack_record(r) for r in res["per_env"]]
    finally:
        del env
        gc.collect()
    return {it["key"]: rec for it, rec in zip(items, recs)}


def _eval_batch_all(items, actor_policy, rss_state, scope_label, backend_name, pass_log):
    """6 passes on one batch (fresh env per pass, shared parsed-CSV cache active)."""
    keys = [it["key"] for it in items]
    out = {k: {} for k in keys}

    t0 = time.time()
    recs = _run_fixed_c2(items)
    wall = time.time() - t0
    _update_peak(rss_state)
    pass_log.append({"scope": scope_label, "pass": "Fixed-C2", "backend": "none",
                     "n_slots": len(items), "wall_s": float(wall)})
    for k in keys:
        out[k]["Fixed-C2"] = recs[k]

    t0 = time.time()
    recs = _run_rpq(items)
    wall = time.time() - t0
    _update_peak(rss_state)
    pass_log.append({"scope": scope_label, "pass": "RPQ", "backend": "none",
                     "n_slots": len(items), "wall_s": float(wall)})
    for k in keys:
        out[k]["RPQ"] = recs[k]

    for pk in V22C_VARIANT_ORDER:
        t0 = time.time()
        recs = _run_v22c_pass(items, actor_policy, pk)
        wall = time.time() - t0
        _update_peak(rss_state)
        pass_log.append({"scope": scope_label, "pass": pk, "backend": str(backend_name),
                         "n_slots": len(items), "wall_s": float(wall)})
        for k in keys:
            out[k][pk] = recs[k]
    return out


def _eval_v22c_only(items, actor_policy, rss_state, scope_label, backend_name, pass_log):
    out = {it["key"]: {} for it in items}
    for pk in V22C_VARIANT_ORDER:
        t0 = time.time()
        recs = _run_v22c_pass(items, actor_policy, pk)
        wall = time.time() - t0
        _update_peak(rss_state)
        pass_log.append({"scope": scope_label, "pass": pk, "backend": str(backend_name),
                         "n_slots": len(items), "wall_s": float(wall)})
        for it in items:
            out[it["key"]][pk] = recs[it["key"]]
    return out


# -------------------------------------------------- checkpoint / actor checks
def count_actor_params(pol_pt):
    actor = pol_pt.actor
    total = 0
    by_name = {}
    for name, p in actor.named_parameters():
        if name.startswith("critic"):
            continue
        n = int(p.numel())
        total += n
        by_name[name] = n
    return int(total), by_name


def check_pt_json_forward_parity(pol_pt, ckpt_json_path):
    """Synthetic random-batch actor forward parity (style of eval_v22_pilot.check_json_parity)."""
    import torch
    from json_codec import load_from_json

    ref, doc = load_from_json(str(ckpt_json_path))
    torch.manual_seed(5)
    dev = next(pol_pt.actor.parameters()).device
    B, N = 2, 6
    g = torch.randn(B, 18, device=dev)
    x = torch.randn(B, N, 10, device=dev)
    mask = torch.ones(B, N, device=dev)
    h = torch.zeros(B, 32, device=dev)
    with torch.no_grad():
        out = pol_pt.actor(g, x, mask, h)
    r = ref.forward(g.cpu().numpy(), x.cpu().numpy(), mask.cpu().numpy(), h.cpu().numpy())
    per_key = {}
    for k in ("delta_rb", "delta_n", "delta_b", "h"):
        a = out[k].cpu().numpy().astype(np.float64)
        b = np.asarray(r[k], dtype=np.float64)
        per_key[k] = float(np.max(np.abs(a - b)))
    md = float(max(per_key.values()))
    payload = json.dumps({k: doc[k] for k in ("gru", "head_rb", "head_ctx", "node_mlp")},
                         sort_keys=True, separators=(",", ":")).encode()
    canon = hashlib.sha256(payload).hexdigest()
    self_ok = bool(canon == doc.get("sha256_self"))
    return {
        "max_abs_diff": md,
        "per_key_max_abs_diff": per_key,
        "keys": ["delta_rb", "delta_n", "delta_b", "h"],
        "tolerance": TOL_NUM,
        "ok": bool(md < TOL_NUM),
        "pass": bool(md < TOL_NUM),
        "batch": {"torch_seed": 5, "B": B, "N": N,
                  "g": "randn(B,18)", "x": "randn(B,N,10)",
                  "mask": "ones(B,N)", "h": "zeros(B,32)"},
        "json_self_sha": {
            "embedded": doc.get("sha256_self"),
            "computed": canon,
            "match": self_ok,
            "rule": "sha256 over canonical json of weights (gru, head_rb, head_ctx, node_mlp)",
        },
    }


def _compact_ckpt_info(pol_pt_info, pol_json_info, args):
    return {
        "pt": {
            "ckpt": str(args.ckpt_pt),
            "format": pol_pt_info.get("format"),
            "state_schema": pol_pt_info.get("state_schema"),
            "update": pol_pt_info.get("update"),
            "config_version": (pol_pt_info.get("config") or {}).get("version")
            if isinstance(pol_pt_info.get("config"), dict) else None,
        },
        "json": {
            "ckpt": str(args.ckpt_json),
            "format": pol_json_info.get("format"),
        },
    }


def _verify_json_self_sha_torch_free(ckpt_json_path, manifest, input_sha256):
    """Verify exported JSON checkpoint SHA-256 (file + embedded weights sha) without torch."""
    p = Path(ckpt_json_path)
    assert p.is_file(), f"JSON checkpoint missing: {p}"
    doc = json.loads(p.read_text(encoding="utf-8"))
    for k in ("schema_version", "dims", "gru", "head_rb", "head_ctx", "node_mlp",
              "sha256_self", "base_policy"):
        assert k in doc, f"JSON checkpoint missing key {k!r}: {p}"
    assert doc.get("schema_version") == "shadownet_v2.0", (
        f"unexpected JSON schema_version: {doc.get('schema_version')!r}")
    payload = json.dumps({k: doc[k] for k in ("gru", "head_rb", "head_ctx", "node_mlp")},
                         sort_keys=True, separators=(",", ":")).encode()
    canon = hashlib.sha256(payload).hexdigest()
    embedded = doc.get("sha256_self")
    match = bool(canon == embedded)
    assert match, f"JSON sha256_self mismatch: computed={canon} embedded={embedded}"
    pinned = {str(it["path"]): it for it in manifest["pre_unlock_immutability"]["pinned_files"]}
    rel = _relpath(p)
    exp_sha = None
    if rel in pinned:
        exp_sha = str(pinned[rel]["sha256"])
    elif "v2/checkpoints/v22c_pilot_best.json" in pinned:
        exp_sha = str(pinned["v2/checkpoints/v22c_pilot_best.json"]["sha256"])
    file_sha = input_sha256["files"]["ckpt_json"]["sha256"]
    sha_ok = bool(exp_sha is None or file_sha == exp_sha)
    assert sha_ok, f"JSON checkpoint file sha256 {file_sha} != expected {exp_sha}"
    return {
        "embedded": embedded,
        "computed": canon,
        "match": match,
        "expected_sha256": exp_sha,
        "file_sha256": file_sha,
        "file_sha256_matches_expected": sha_ok,
        "schema_version": doc.get("schema_version"),
        "schema_keys_present": True,
        "source": "freshly verified from JSON file in locked_test (stdlib only, no torch)",
        "pass": bool(match and sha_ok),
    }


def _load_json_policy_torch_free(ckpt_json_path):
    """Load NumpyActorPolicy via VS.load_policy(.json) WITHOUT importing real torch.

    val_selector_v22.load_policy() starts with `import torch` and json_codec
    imports torch at module import time, even though the JSON NumPy path never
    executes torch code.  For the json_numpy locked_test backend we keep the
    process torch-free (peak RSS target) by exposing a minimal stub torch module
    only around the VS.load_policy call, then restoring sys.modules exactly.
    Real torch is never imported; the returned NumpyActorPolicy executes the
    unmodified json_codec.ShadowNetV2Numpy forward (pure NumPy).
    """
    if "torch" in sys.modules:
        # real torch already imported in this process (e.g. dryrun)
        return VS.load_policy(str(ckpt_json_path))
    import types
    saved = {n: sys.modules[n] for n in ("torch", "torch.nn", "shadownet_v2", "json_codec")
             if n in sys.modules}
    try:
        stub_torch = types.ModuleType("torch")
        stub_torch.__path__ = []
        stub_nn = types.ModuleType("torch.nn")
        stub_nn.__path__ = []

        class _StubModule:
            pass

        stub_nn.Module = _StubModule
        stub_torch.nn = stub_nn
        sys.modules["torch"] = stub_torch
        sys.modules["torch.nn"] = stub_nn
        sys.modules.pop("shadownet_v2", None)
        sys.modules.pop("json_codec", None)
        pol, info = VS.load_policy(str(ckpt_json_path))
        assert info.get("format") == "json", (
            f"JSON checkpoint load format unexpected: {info.get('format')!r}")
        return pol, info
    finally:
        for n in ("torch", "torch.nn", "shadownet_v2", "json_codec"):
            if n in saved:
                sys.modules[n] = saved[n]
            else:
                sys.modules.pop(n, None)


# ------------------------------------------------------------ comparisons
def _compare_backends_rollout(pt_recs, json_recs, keys, policy_key="V2.2c-u40-cm64"):
    headline_fields = (
        "slaV3",
        "pillar_fresh", "pillar_back", "pillar_plr_off", "pillar_plr_on",
        "pillar_undel", "pillar_plr_total",
        "worst_node_age_final", "mean_node_age_final",
    )
    per_field = {f: 0.0 for f in POLICY_RECORD_FIELDS}
    by_slot = {}
    for k in keys:
        d = {}
        for f in POLICY_RECORD_FIELDS:
            diff = abs(float(json_recs[k][policy_key][f]) - float(pt_recs[k][policy_key][f]))
            d[f] = float(diff)
            if diff > per_field[f]:
                per_field[f] = float(diff)
        by_slot[k] = d
    headline = float(max(per_field[f] for f in headline_fields))
    return {
        "variant": policy_key,
        "fields_headline": list(headline_fields),
        "max_abs_diff": headline,
        "max_abs_diff_all_fields": float(max(per_field.values())),
        "tolerance": TOL_NUM,
        "pass": bool(headline <= TOL_NUM),
        "by_field_max_abs_diff": per_field,
        "by_slot": by_slot,
    }


def _compare_fixed_c2_vs_cache(slots, fixed_recs, cache):
    per_slot = {}
    max_all = 0.0
    for s in slots:
        key = s["key"]
        comp = float(fixed_recs[key]["slaV3"])
        ref = float(cache[key]["fixed_c2"])
        d = abs(comp - ref)
        per_slot[key] = {"computed_slaV3": comp, "reference_slaV3": ref, "abs_diff": float(d)}
        max_all = max(max_all, d)
    return {
        "per_slot": per_slot,
        "max_abs_diff": float(max_all),
        "tolerance": TOL_NUM,
        "pass": bool(max_all <= TOL_NUM),
    }


def _compare_rpq_vs_audit(slots, rpq_recs, audit_per_slot):
    fields = ("slaV3", "pillar_fresh", "pillar_back", "pillar_plr_off",
              "pillar_plr_on", "pillar_undel")
    per_slot = {}
    max_all = 0.0
    for s in slots:
        key = s["key"]
        ref = audit_per_slot[key]["rpq"]
        ours = rpq_recs[key]
        f_d = {}
        for f in fields:
            d = abs(float(ours[f]) - float(ref[f]))
            f_d[f] = float(d)
            max_all = max(max_all, d)
        per_slot[key] = {
            "computed": {f: float(ours[f]) for f in fields},
            "reference": {f: float(ref[f]) for f in fields},
            "abs_diff": f_d,
            "max_abs_diff": float(max(f_d.values())),
        }
    return {
        "per_slot": per_slot,
        "fields": list(fields),
        "max_abs_diff": float(max_all),
        "tolerance": TOL_NUM,
        "pass": bool(max_all <= TOL_NUM),
    }


def _compare_v22c_vs_receipts(slots, recs_by_slot, receipt_by_slot_key):
    by_slot = {}
    by_field = {}
    max_all = 0.0
    max_sla = 0.0
    max_pa = 0.0
    pillar_age_fields = set(PILLAR_FIELDS) | set(AGE_FIELDS)
    for s in slots:
        key = s["key"]
        rcpt = receipt_by_slot_key[key]
        slot_detail = {}
        for pk, (mode, arm) in RECEIPT_MAP.items():
            ref = rcpt["results"][mode][arm]["per_slot"][key]
            ours = recs_by_slot[key][pk]
            f_d = {}
            for f, rv in ref.items():
                if isinstance(rv, bool) or not isinstance(rv, (int, float)):
                    continue
                ov = float(ours.get(f, float("nan")))
                d = abs(ov - float(rv))
                f_d[f] = float(d)
                by_field[f] = float(max(by_field.get(f, 0.0), d))
                max_all = max(max_all, d)
                if f == "slaV3":
                    max_sla = max(max_sla, d)
                if f in pillar_age_fields:
                    max_pa = max(max_pa, d)
            slot_detail[pk] = {
                "mode": mode, "arm": arm, "fields_abs_diff": f_d,
                "max_abs_diff": float(max(f_d.values())) if f_d else 0.0,
            }
        by_slot[key] = slot_detail
    return {
        "per_slot": by_slot,
        "by_field_max_abs_diff": by_field,
        "max_abs_diff": float(max_all),
        "max_abs_diff_sla": float(max_sla),
        "max_abs_diff_pillars_ages": float(max_pa),
        "tolerance": TOL_NUM,
        "pass": bool(max_all <= TOL_NUM),
        "n_slot_variant_checks": int(len(slots) * len(RECEIPT_MAP)),
    }


def _arm_invariants(per_slot):
    keys = list(per_slot.keys())
    rb_std = max(abs(float(per_slot[k]["policies"]["V2.2c-u40-rb_only"]["std_dn"])) for k in keys)
    rb_abs = max(abs(float(per_slot[k]["policies"]["V2.2c-u40-rb_only"]["mean_abs_dn"])) for k in keys)
    node_mu = max(abs(float(per_slot[k]["policies"]["V2.2c-u40-node_only"]["mean_mu_rb"])) for k in keys)
    ok = bool(rb_std == 0.0 and rb_abs == 0.0 and node_mu == 0.0)
    return {
        "rb_only": {
            "policy_key": "V2.2c-u40-rb_only",
            "max_abs_std_dn": float(rb_std),
            "max_abs_mean_abs_dn": float(rb_abs),
            "rule": "rb_only disables node head (dn=db=0): std_dn == 0.0 and mean_abs_dn == 0.0 exactly",
        },
        "node_only": {
            "policy_key": "V2.2c-u40-node_only",
            "max_abs_mean_mu_rb": float(node_mu),
            "rule": "node_only disables rb head (mu_rb forced 0): mean_mu_rb == 0.0 exactly",
        },
        "n_slots": int(len(keys)),
        "pass": ok,
    }


def _pillar_sum_check(per_slot):
    max_err = 0.0
    n_checked = 0
    for _k, rec in per_slot.items():
        for _pk, r in rec["policies"].items():
            s = (float(r["pillar_fresh"]) + float(r["pillar_back"])
                 + float(r["pillar_plr_off"]) + float(r["pillar_plr_on"])
                 + float(r["pillar_undel"]))
            err = abs(float(r["slaV3"]) - s)
            max_err = max(max_err, err)
            n_checked += 1
    return {
        "n_checked": int(n_checked),
        "max_abs_err": float(max_err),
        "tolerance": TOL_PILLAR,
        "rule": "|slaV3 - (pillar_fresh+pillar_back+pillar_plr_off+pillar_plr_on+pillar_undel)| <= 1e-5",
        "pass": bool(max_err <= TOL_PILLAR),
    }


def build_scopes(slots, mode):
    if mode == "dryrun":
        out = {"overall_dryrun_2slots": [s["key"] for s in slots]}
        for cond in ("A", "B"):
            ks = [s["key"] for s in slots if s["cond"] == cond]
            if ks:
                out[f"dryrun|Cond{cond}"] = ks
        return out
    out = {}
    present = [sp for sp in SPLIT_ORDER if any(s["split"] == sp for s in slots)]
    for sp in present:
        sub = [s for s in slots if s["split"] == sp]
        out[f"{sp}|pooled"] = [s["key"] for s in sub]
        for cond in ("A", "B"):
            ks = [s["key"] for s in sub if s["cond"] == cond]
            if ks:
                out[f"{sp}|Cond{cond}"] = ks
    out["overall_track_all_slots"] = [s["key"] for s in slots]
    return out


def compute_aggregates(slots, per_slot, mode, policies=POLICY_KEYS):
    slot_by_key = {s["key"]: s for s in slots}
    scopes = build_scopes(slots, mode)
    out = {}
    for scope, keys in scopes.items():
        assert keys, f"empty scope {scope}"
        agg_scope = {}
        for pk in policies:
            recs = [per_slot[k]["policies"][pk] for k in keys]
            sla = np.array([float(r["slaV3"]) for r in recs], dtype=np.float64)
            agg = {
                "n_slots": int(len(keys)),
                "n_trace_clusters": int(len({slot_by_key[k]["trace_id"] for k in keys})),
                "slaV3_mean": float(np.mean(sla)),
                "slaV3_std": float(np.std(sla)),
                "pillars_mean": {f: float(np.mean([float(r[f]) for r in recs]))
                                 for f in PILLAR_FIELDS},
                "ages": {
                    "worst_age_max": float(max(float(r["worst_node_age_final"]) for r in recs)),
                    "worst_final": float(np.mean([float(r["worst_node_age_final"]) for r in recs])),
                    "mean_age": float(np.mean([float(r["mean_node_age_final"]) for r in recs])),
                },
                "mean_rb": float(np.mean([float(r["mean_rb"]) for r in recs])),
                "p_rb_eq0": float(np.mean([float(r["p_rb_eq0"]) for r in recs])),
                "mean_mu_rb": float(np.mean([float(r["mean_mu_rb"]) for r in recs])),
            }
            deltas = {}
            for ref in ("Fixed-C2", "RPQ"):
                d = [float(per_slot[k]["policies"][pk]["slaV3"])
                     - float(per_slot[k]["policies"][ref]["slaV3"]) for k in keys]
                deltas[f"vs_{ref}"] = {"slaV3": float(np.mean(d))}
            agg["deltas"] = deltas
            agg_scope[pk] = agg
        out[scope] = agg_scope
    return out


def _pair_comparison(keys, slot_by_key, per_slot, a, b, bootstrap, seed):
    diffs = np.array([
        float(per_slot[k]["policies"][b]["slaV3"]) - float(per_slot[k]["policies"][a]["slaV3"])
        for k in keys
    ], dtype=np.float64)
    clusters = {}
    for i, k in enumerate(keys):
        tid = slot_by_key[k]["trace_id"]
        clusters.setdefault(tid, []).append(i)
    cl_sum = []
    cl_n = []
    for tid in sorted(clusters):
        idxs = clusters[tid]
        cl_sum.append(float(np.sum(diffs[idxs])))
        cl_n.append(int(len(idxs)))
    cl_sum = np.array(cl_sum, dtype=np.float64)
    cl_n = np.array(cl_n, dtype=np.float64)
    n_cl = int(cl_sum.size)
    rng = np.random.default_rng(int(seed))
    draw_idx = rng.integers(0, n_cl, size=(int(bootstrap), n_cl))
    boot = cl_sum[draw_idx].sum(axis=1) / cl_n[draw_idx].sum(axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    nonzero = diffs[np.abs(diffs) > 0.0]
    n_nonzero = int(nonzero.size)
    wil_stat = 0.0
    wil_p = 1.0
    wil_status = "not_run_no_nonzero"
    if n_nonzero > 0:
        try:
            from scipy.stats import wilcoxon
            res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            wil_stat = float(res.statistic)
            wil_p = float(res.pvalue)
            wil_status = "ok"
            if not (math.isfinite(wil_stat) and math.isfinite(wil_p)):
                wil_stat, wil_p, wil_status = 0.0, 1.0, "nonfinite_fallback"
        except Exception as exc:  # pragma: no cover - defensive contract
            wil_stat, wil_p = 0.0, 1.0
            wil_status = f"error_fallback:{type(exc).__name__}:{exc}"

    wins = int(np.sum(diffs < -TIE_TOL))
    losses = int(np.sum(diffs > TIE_TOL))
    ties = int(np.sum(np.abs(diffs) <= TIE_TOL))
    return {
        "a": a, "b": b,
        "pair": [a, b],
        "diff_definition": "b - a (SLA_v3; lower is better)",
        "n_slots": int(len(keys)),
        "n_trace_clusters": n_cl,
        "mean_diff": float(np.mean(diffs)) if diffs.size else 0.0,
        "median_diff": float(np.median(diffs)) if diffs.size else 0.0,
        "bootstrap": {
            "B": int(bootstrap),
            "seed": int(seed),
            "unit": "trace cluster (trace_id = suite/ep): resample clusters with replacement preserving all condition slots of a sampled trace within the scope",
            "percentile": [2.5, 97.5],
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "boot_mean": float(np.mean(boot)),
        },
        "wilcoxon": {
            "test": "scipy.stats.wilcoxon two-sided paired signed-rank",
            "zero_method": "wilcox",
            "n_nonzero": n_nonzero,
            "statistic": float(wil_stat),
            "p_value": float(wil_p),
            "status": wil_status,
        },
        "wins_for_b": wins,
        "losses_for_b": losses,
        "ties": ties,
        "win_tie_loss": f"wins_for_b={wins} ties={ties} losses_for_b={losses} (b vs a; lower SLA_v3 better; tie tol {TIE_TOL:g})",
        "tie_tolerance": TIE_TOL,
    }


def compute_comparisons(slots, per_slot, bootstrap, seed, mode):
    slot_by_key = {s["key"]: s for s in slots}
    scopes = build_scopes(slots, mode)
    out = {}
    for scope, keys in scopes.items():
        comp_scope = {}
        for a, b in PAIRS:
            comp_scope[f"{a} vs {b}"] = _pair_comparison(
                keys, slot_by_key, per_slot, a, b, bootstrap, seed)
        out[scope] = comp_scope
    return out


# ------------------------------------------------------------ dryrun evaluation
def run_dryrun(args, manifest, input_sha256, t0, start_utc, rss_state):
    pass_log = []
    slots = build_dryrun_slots()
    assert len(slots) == 2
    items = [{"key": s["key"], "path": s["path"], "cond": s["cond"], "N": s["N"],
              "suite": s["suite"], "ep": s["ep"]} for s in slots]

    pol_pt, info_pt = VS.load_policy(str(args.ckpt_pt))
    pol_json, info_json = VS.load_policy(str(args.ckpt_json))
    assert info_pt.get("format") == "pt", f"PT checkpoint load format unexpected: {info_pt.get('format')}"
    assert info_json.get("format") == "json", f"JSON checkpoint load format unexpected: {info_json.get('format')}"

    param_count, param_by_name = count_actor_params(pol_pt)
    forward = check_pt_json_forward_parity(pol_pt, args.ckpt_json)

    keys = [s["key"] for s in slots]
    with _BatchEpisodeCache():
        pt_all = _eval_batch_all(items, pol_pt, rss_state, "dryrun_batch0_pt",
                                 "pt_torch", pass_log)
        json_v22c = _eval_v22c_only(items, pol_json, rss_state, "dryrun_batch0_json",
                                    "json_numpy", pass_log)
        # RPQ-only every_step E=1 on slot A (for the step-0 zero-init check)
        t_rpq_a = time.time()
        rpq_only_A = _run_rpq([items[0]])
        _update_peak(rss_state)
        pass_log.append({"scope": "dryrun_slotA_rpq_ref", "pass": "RPQ",
                         "backend": "none", "n_slots": 1,
                         "wall_s": float(time.time() - t_rpq_a)})
        # zero-init RPQ equivalence (inside cache; VS.eval_slots loads slot A path)
        slotA_zs = {"key": slots[0]["key"], "suite": slots[0]["suite"],
                    "ep": slots[0]["ep"], "cond": slots[0]["cond"],
                    "stratum": slots[0]["stratum"], "N": slots[0]["N"]}
        rpq_ref_mini = {"per_slot": {slots[0]["key"]: rpq_only_A[slots[0]["key"]]}}
        step0 = VS.zero_init_rpq_equivalence(
            slotA_zs, actor_policy=None, rpq_ref=rpq_ref_mini,
            modes=("cadence_matched", "every_step"),
            arms=("full", "rb_only", "node_only"),
            E_batch=1, rb_trust_region=True)
    _update_peak(rss_state)

    # ---- backend selection & receipt comparisons ---------------------------
    rollout = _compare_backends_rollout(pt_all, json_v22c, keys, "V2.2c-u40-cm64")
    # also record full 4-variant rollout parity for transparency
    rollout_by_variant = {pk: _compare_backends_rollout(pt_all, json_v22c, keys, pk)
                          for pk in V22C_VARIANT_ORDER}

    cache_doc = json.loads((ROOT / "v2" / "eval" / "val_baselines_v1_exact.json").read_text(encoding="utf-8"))
    baseline_cache = cache_doc["cache"]
    audit_doc = json.loads((ROOT / "v2" / "reports" / "v212_audit_m2a_m3.json").read_text(encoding="utf-8"))
    audit_per_slot = audit_doc["part1_per_slot"]
    for s in slots:
        assert s["key"] in baseline_cache, f"dryrun key missing from baseline cache: {s['key']}"
        assert s["key"] in audit_per_slot, f"dryrun key missing from audit part1_per_slot: {s['key']}"

    fixed_recs = {k: pt_all[k]["Fixed-C2"] for k in keys}
    rpq_recs = {k: pt_all[k]["RPQ"] for k in keys}
    fixed_check = _compare_fixed_c2_vs_cache(slots, fixed_recs, baseline_cache)
    rpq_check = _compare_rpq_vs_audit(slots, rpq_recs, audit_per_slot)

    rcptA = json.loads((ROOT / "v2" / "reports" / "v22c_eval_trackA_best.json").read_text(encoding="utf-8"))
    rcptB = json.loads((ROOT / "v2" / "reports" / "v22c_eval_trackB_best.json").read_text(encoding="utf-8"))
    receipt_map = {slots[0]["key"]: rcptA, slots[1]["key"]: rcptB}
    for s in slots:
        for pk, (mode, arm) in RECEIPT_MAP.items():
            assert s["key"] in receipt_map[s["key"]]["results"][mode][arm]["per_slot"], (
                f"dryrun key {s['key']} absent from receipt {mode}/{arm}")
    receipts_pt = _compare_v22c_vs_receipts(slots, pt_all, receipt_map)
    receipts_json = _compare_v22c_vs_receipts(slots, json_v22c, receipt_map)

    forward_ok = bool(forward["ok"] and forward["json_self_sha"]["match"] and param_count == EXPECTED_ACTOR_PARAMS)
    json_receipt_ok = bool(receipts_json["max_abs_diff"] <= TOL_NUM)
    pt_receipt_ok = bool(receipts_pt["max_abs_diff"] <= TOL_NUM)
    if forward_ok and rollout["pass"] and json_receipt_ok:
        chosen = "json_numpy"
    elif pt_receipt_ok:
        chosen = "pt_torch"
    else:
        chosen = "pt_torch" if receipts_pt["max_abs_diff"] <= receipts_json["max_abs_diff"] else "json_numpy"
    chosen_receipts = receipts_pt if chosen == "pt_torch" else receipts_json
    chosen_v22c = pt_all if chosen == "pt_torch" else json_v22c
    chosen_receipts_ok = bool(chosen_receipts["max_abs_diff"] <= TOL_NUM)

    # ---- assemble chosen per-slot records ---------------------------------
    per_slot = {}
    for s in slots:
        key = s["key"]
        pol = {"Fixed-C2": fixed_recs[key], "RPQ": rpq_recs[key]}
        for pk in V22C_VARIANT_ORDER:
            pol[pk] = chosen_v22c[key][pk]
        per_slot[key] = {
            "key": key,
            "episode_id": s["episode_id"],
            "trace_id": s["trace_id"],
            "suite": s["suite"],
            "split": s["split"],
            "N": int(s["N"]),
            "cond": s["cond"],
            "regime": s["regime"],
            "stratum": s["stratum"],
            "ticks": TICKS,
            "episode_range": s["episode_range"],
            "policies": {pk: pol[pk] for pk in POLICY_KEYS},
        }
    assert all(list(per_slot[k]["policies"].keys()) == list(POLICY_KEYS) for k in keys)

    step0_all_zero = bool(
        step0.get("pass") is True
        and len(step0.get("diffs", {})) == 6
        and all(float(v) == 0.0 for v in step0["diffs"].values())
        and all(float(d.get("worst_age_diff", 0.0)) == 0.0 for d in step0["details"].values()))
    assert step0_all_zero, f"zero-init RPQ equivalence FAIL: {step0}"
    assert forward["ok"], f"JSON-vs-PT forward parity FAIL: {forward['max_abs_diff']}"
    assert param_count == EXPECTED_ACTOR_PARAMS, (
        f"actor param count {param_count} != {EXPECTED_ACTOR_PARAMS}")
    assert forward["json_self_sha"]["match"], "JSON self sha mismatch"
    assert fixed_check["pass"], f"Fixed-C2 vs baseline cache FAIL: {fixed_check['max_abs_diff']}"
    assert rpq_check["pass"], f"RPQ vs audit FAIL: {rpq_check['max_abs_diff']}"
    assert chosen_receipts_ok, (
        f"V2.2c receipts comparison FAIL for chosen backend {chosen}: "
        f"max_abs_diff={chosen_receipts['max_abs_diff']}")
    step0_record = dict(step0)
    step0_record.update({
        "slot_key": slots[0]["key"],
        "n_combos": int(len(step0.get("diffs", {}))),
        "all_diffs_zero": step0_all_zero,
        "call": "VS.zero_init_rpq_equivalence(slotA, actor_policy=None, rpq_ref={'per_slot': rpq_only_A}, modes=('cadence_matched','every_step'), arms=('full','rb_only','node_only'), E_batch=1, rb_trust_region=True)",
        "note": "cadence_matched inside zero_init_rpq_equivalence uses VS.MODE_CADENCE default (40,40) because no cadence override was passed; zero-init actor residual is 0 so equivalence is cadence-independent.",
    })

    arm_inv = _arm_invariants(per_slot)
    assert arm_inv["pass"], f"arm invariants FAIL: {arm_inv}"
    pillar_chk = _pillar_sum_check(per_slot)
    assert pillar_chk["pass"], f"pillar sum check FAIL: {pillar_chk}"
    aggregates = compute_aggregates(slots, per_slot, "dryrun")
    comparisons = compute_comparisons(slots, per_slot, int(args.bootstrap), int(args.seed),
                                      "dryrun")
    comp_nonfinite = _count_nonfinite(comparisons, "comparisons")
    comp_finite = bool(len(comp_nonfinite) == 0)
    assert comp_finite, f"bootstrap/Wilcoxon non-finite fields: {comp_nonfinite[:10]}"
    n_comparisons = int(sum(len(v) for v in comparisons.values()))

    checks = {
        "slots_valid": {
            "n_slots": len(slots),
            "zero_locked_paths_accessed": True,
            "paths_exist": True,
            "meta_locked_false": True,
            "suite_prefix_val": True,
            "meta_num_edges_6": True,
            "slot_keys": keys,
            "pass": True,
        },
        "actor_param_count": {
            "count": int(param_count),
            "expected": EXPECTED_ACTOR_PARAMS,
            "params_by_name": param_by_name,
            "rule": "loaded PT ShadowNetV2ActorCritic parameters excluding names starting with 'critic' (critic/critic_gru/critic_node)",
            "pass": bool(param_count == EXPECTED_ACTOR_PARAMS),
        },
        "json_self_sha": {
            "embedded": forward["json_self_sha"]["embedded"],
            "computed": forward["json_self_sha"]["computed"],
            "match": bool(forward["json_self_sha"]["match"]),
            "pass": bool(forward["json_self_sha"]["match"]),
        },
        "json_vs_pt_forward_parity": forward,
        "json_vs_pt_rollout_parity": {
            "primary_variant": "V2.2c-u40-cm64",
            "result": rollout,
            "by_variant_max_abs_diff": {pk: rollout_by_variant[pk]["max_abs_diff"]
                                        for pk in V22C_VARIANT_ORDER},
            "tolerance": TOL_NUM,
            "pass": bool(rollout["pass"]),
        },
        "chosen_backend": {
            "backend": chosen,
            "rule": "json_numpy iff forward parity < 1e-6, json self sha match, actor params==6023, rollout (cm64 SLA/pillars/ages) <= 1e-6 AND JSON receipts max_abs_diff <= 1e-6; else pt_torch",
            "json_receipts_max_abs_diff": float(receipts_json["max_abs_diff"]),
            "pt_receipts_max_abs_diff": float(receipts_pt["max_abs_diff"]),
            "json_forward_ok": bool(forward_ok),
            "json_rollout_ok": bool(rollout["pass"]),
            "json_receipts_ok": bool(json_receipt_ok),
            "pt_receipts_ok": bool(pt_receipt_ok),
            "chosen_receipts_ok": bool(chosen_receipts_ok),
            "pass": bool(chosen_receipts_ok),
        },
        "fixed_c2_vs_cache": fixed_check,
        "rpq_vs_audit": rpq_check,
        "v22c_vs_receipts": {
            "pt_torch": receipts_pt,
            "json_numpy": receipts_json,
            "chosen": chosen,
            "chosen_result": chosen_receipts,
            "tolerance": TOL_NUM,
            "pass": bool(chosen_receipts_ok),
            "at_least_one_backend_pass": bool(receipts_pt["pass"] or receipts_json["pass"]),
            "reference_receipts": {
                slots[0]["key"]: str(ROOT / "v2" / "reports" / "v22c_eval_trackA_best.json"),
                slots[1]["key"]: str(ROOT / "v2" / "reports" / "v22c_eval_trackB_best.json"),
            },
        },
        "step0_zero_init_rpq_equivalence": {
            "pass": step0_all_zero,
            "diffs": step0["diffs"],
            "worst_age_diffs": {k: float(v.get("worst_age_diff", 0.0))
                                for k, v in step0["details"].items()},
            "n_combos": step0_record["n_combos"],
        },
        "arm_invariants": arm_inv,
        "pillar_sum_check": pillar_chk,
        "bootstrap_wilcoxon": {
            "n_comparisons": n_comparisons,
            "n_scopes": int(len(comparisons)),
            "n_pairs_per_scope": len(PAIRS),
            "B": int(args.bootstrap),
            "seed": int(args.seed),
            "nonfinite_fields": comp_nonfinite,
            "all_finite": comp_finite,
            "pass": bool(comp_finite and n_comparisons > 0),
        },
    }
    checks_pass_pre_nan = bool(
        all(bool(v.get("pass", False)) if isinstance(v, dict) else bool(v)
            for k, v in checks.items())
    )

    # ---- timing -----------------------------------------------------------
    end_utc = _utc_now_iso()
    wall_s = float(time.time() - t0)
    suite_wall = float(sum(p["wall_s"] for p in pass_log))
    timing = {
        "start_utc": start_utc,
        "end_utc": end_utc,
        "wall_s": wall_s,
        "passes": pass_log,
        "pass_wall_sum_s": suite_wall,
        "suites": [{"suite": "dryrun_2slot_val (v35_val_N6_derated+ep000, v35_val_N6_faulty+ep001)",
                    "episode_range": "val_dryrun", "N": 6, "n_slots": 2,
                    "wall_s": suite_wall}],
        "peak_rss_mb": rss_state.get("peak"),
    }

    report = {
        "module": "eval_v2_final_locked_test",
        "title": "V2-Final PaperLock locked-test evaluator - DRYRUN (2 Val slots, zero locked-test access)",
        "mode": "dryrun",
        "track": None,
        "status": "DRYRUN_OK" if checks_pass_pre_nan else "DRYRUN_FAIL",
        "wall_s": wall_s,
        "timing": timing,
        "peak_rss_mb": rss_state.get("peak"),
        "n_slots": len(slots),
        "n_episodes": int(len({s["episode_id"] for s in slots})),
        "n_nan_fields": 0,
        "per_slot": per_slot,
        "episode_records": [per_slot[k] for k in keys],
        "aggregates": aggregates,
        "comparisons": comparisons,
        "arm_invariants": arm_inv,
        "pillar_sum_check": pillar_chk,
        "max_pillar_sum_err": float(pillar_chk["max_abs_err"]),
        "config": {
            "mode": "dryrun",
            "policy_keys": list(POLICY_KEYS),
            "policy_backend": chosen,
            "cadence": {
                "V2.2c-u40-cm64": {"arm": "full", "cadence_rb": 64, "cadence_node": 64},
                "V2.2c-u40-m1": {"arm": "full", "cadence_rb": 1, "cadence_node": 1},
                "V2.2c-u40-rb_only": {"arm": "rb_only", "cadence_rb": 64, "cadence_node": 64},
                "V2.2c-u40-node_only": {"arm": "node_only", "cadence_rb": 64, "cadence_node": 64},
            },
            "rb_trust_region": True,
            "E_batch": {"N6": int(args.e_batch_n6), "N64": int(args.e_batch_n64),
                        "N100": int(args.e_batch_n100)},
            "bootstrap_B": int(args.bootstrap),
            "seed": int(args.seed),
            "ticks": TICKS,
            "objective": "lower SLA_v3 is better",
            "dryrun_slots": [{"key": s["key"], "path": s["path"], "suite": s["suite"],
                              "ep": s["ep"], "cond": s["cond"], "N": s["N"],
                              "regime": s["regime"], "meta_locked": s["meta_locked"]}
                             for s in slots],
        },
        "policy_backend": chosen,
        "policy_backend_detail": {
            "name": chosen,
            "selection_rule": "JSON iff forward<1e-6, self-sha match, params==6023, rollout<=1e-6, receipts<=1e-6; else PT torch",
            "json_vs_pt_forward_parity": forward,
            "json_vs_pt_rollout_parity": rollout,
            "receipts_pt_max_abs_diff": float(receipts_pt["max_abs_diff"]),
            "receipts_json_max_abs_diff": float(receipts_json["max_abs_diff"]),
        },
        "checkpoint_sha256": {
            "pt": {"path": str(args.ckpt_pt),
                   "sha256": input_sha256["files"]["ckpt_pt"]["sha256"],
                   "bytes": input_sha256["files"]["ckpt_pt"]["bytes"]},
            "json": {"path": str(args.ckpt_json),
                     "sha256": input_sha256["files"]["ckpt_json"]["sha256"],
                     "bytes": input_sha256["files"]["ckpt_json"]["bytes"]},
        },
        "ckpt_info": _compact_ckpt_info(info_pt, info_json, args),
        "actor_param_count": int(param_count),
        "json_self_sha": checks["json_self_sha"],
        "json_vs_pt_forward_parity": forward,
        "json_vs_pt_rollout_parity": rollout,
        "json_vs_pt_rollout_parity_by_variant": {
            "primary_variant": "V2.2c-u40-cm64",
            "by_variant_max_abs_diff": {pk: rollout_by_variant[pk]["max_abs_diff"]
                                        for pk in V22C_VARIANT_ORDER},
        },
        "fixed_c2_vs_cache": fixed_check,
        "rpq_vs_audit": rpq_check,
        "v22c_vs_receipts": checks["v22c_vs_receipts"],
        "zero_init_step0_check": step0_record,
        "checks": checks,
        "input_sha256": input_sha256,
        "policy_contract": POLICY_CONTRACT_NOTES,
        "schema_note": SCHEMA_NOTE,
    }

    # n_nan check over the full payload (before attaching the count)
    nonfinite = _count_nonfinite(report, "dryrun_report")
    n_nan = int(len(nonfinite))
    checks["n_nan_fields"] = {"count": n_nan, "paths": nonfinite[:20], "pass": bool(n_nan == 0)}
    all_pass = bool(checks_pass_pre_nan and n_nan == 0)
    checks["all_pass"] = all_pass
    report["status"] = "DRYRUN_OK" if all_pass else "DRYRUN_FAIL"
    report["n_nan_fields"] = n_nan
    report["checks"]["all_pass"] = all_pass
    return report, all_pass


# -------------------------------------------------------- locked_test run
def _item_from_slot(s):
    return {"key": s["key"], "path": s["path"], "cond": s["cond"],
            "N": int(s["N"]), "suite": s["suite"], "ep": s["ep"]}


def run_locked_test(args, manifest, input_sha256, t0, start_utc, rss_state):
    track = args.track
    pass_log = []
    print(f"[paperlock] mode=locked_test track={track} loading slots from manifest ...", flush=True)
    slots, split_validation = build_and_validate_locked_split(manifest, track)
    print(f"[paperlock] track={track} slots={len(slots)} episodes={len({s['episode_id'] for s in slots})} "
          f"splits={split_validation['split_counts_track' + track]}", flush=True)

    torch_preexisting = "torch" in sys.modules
    chosen = str(LOCKED_POLICY_BACKEND)
    assert chosen in ("json_numpy", "pt_torch"), f"bad LOCKED_POLICY_BACKEND {chosen!r}"
    ev = DRYRUN_PARITY_EVIDENCE
    pt_loaded_in_locked_test = False
    forward_parity_source = None
    info_pt = None
    if chosen == "json_numpy":
        # Torch-free locked_test path: never import torch, never load the .pt checkpoint.
        ev_fwd = ev.get("json_vs_pt_forward_parity") or {}
        ev_roll = ev.get("json_vs_pt_rollout_parity") or {}
        assert ev_fwd.get("ok") is True, (
            f"embedded dryrun forward parity evidence not ok: {ev_fwd}")
        assert int(ev.get("actor_param_count", -1)) == EXPECTED_ACTOR_PARAMS, (
            f"embedded dryrun actor_param_count {ev.get('actor_param_count')} != {EXPECTED_ACTOR_PARAMS}")
        assert ev_roll.get("pass") is True, (
            f"embedded dryrun rollout parity evidence not pass: {ev_roll}")
        assert ev.get("json_self_sha_match") is True, "embedded dryrun json_self_sha_match not True"
        json_self_sha = _verify_json_self_sha_torch_free(args.ckpt_json, manifest, input_sha256)
        pol_json, info_json = _load_json_policy_torch_free(args.ckpt_json)
        assert torch_preexisting or "torch" not in sys.modules, (
            "torch was imported in the json_numpy locked_test path")
        param_count = int(ev["actor_param_count"])
        assert param_count == EXPECTED_ACTOR_PARAMS
        actor_policy = pol_json
        pt_loaded_in_locked_test = False
        forward_parity_source = "dryrun_verified_evidence"
        forward = {
            "source": "dryrun_verified_evidence",
            "freshly_run_in_locked_test": False,
            "note": "embedded dryrun forward parity (seed 5, B=2, N=6 synthetic batch); NOT freshly re-run in locked_test because PT torch is intentionally not imported in the json_numpy path",
            "max_abs_diff": float(ev_fwd.get("max_abs_diff")),
            "per_key_max_abs_diff": ev_fwd.get("per_key_max_abs_diff"),
            "tolerance": float(ev_fwd.get("tolerance", TOL_NUM)),
            "ok": True,
            "pass": True,
            "batch": {"torch_seed": 5, "B": 2, "N": 6},
        }
        rollout_parity_report = {
            "source": "dryrun_verified_evidence",
            "freshly_run_in_locked_test": False,
            "note": "embedded dryrun 2-slot rollout parity (PT torch vs JSON numpy) for V2.2c-u40-cm64 SLA/pillars/ages; NOT freshly re-run in locked_test because PT torch is intentionally not imported",
            "variant": "V2.2c-u40-cm64",
            "max_abs_diff": float(ev_roll.get("max_abs_diff")),
            "max_abs_diff_all_fields": float(ev_roll.get("max_abs_diff_all_fields")),
            "by_variant_max_abs_diff": ev_roll.get("by_variant_max_abs_diff"),
            "tolerance": float(ev_roll.get("tolerance", TOL_NUM)),
            "pass": True,
        }
        ckpt_info = {
            "pt": {
                "ckpt": str(args.ckpt_pt),
                "loaded_in_locked_test": False,
                "note": "PT .pt checkpoint intentionally NOT loaded in json_numpy locked_test path (torch not imported)",
                "sha256": input_sha256["files"]["ckpt_pt"]["sha256"],
            },
            "json": {
                "ckpt": str(args.ckpt_json),
                "format": "json",
                "loaded_in_locked_test": True,
                "torch_free_loader": True,
                "sha256": input_sha256["files"]["ckpt_json"]["sha256"],
            },
        }
        print(f"[paperlock] track={track} policy_backend=json_numpy (torch-free; PT .pt not loaded) "
              f"actor_params={param_count} forward_evidence={forward['max_abs_diff']:.3e}", flush=True)
    else:
        pol_pt, info_pt = VS.load_policy(str(args.ckpt_pt))
        pol_json, info_json = VS.load_policy(str(args.ckpt_json))
        param_count, param_by_name = count_actor_params(pol_pt)
        forward = check_pt_json_forward_parity(pol_pt, args.ckpt_json)
        assert param_count == EXPECTED_ACTOR_PARAMS, (
            f"actor param count {param_count} != {EXPECTED_ACTOR_PARAMS}")
        assert forward["ok"], f"PT-vs-JSON forward parity FAIL: {forward['max_abs_diff']}"
        assert forward["json_self_sha"]["match"], "JSON self sha mismatch"
        actor_policy = pol_pt
        pt_loaded_in_locked_test = True
        forward_parity_source = "fresh_synthetic_batch"
        json_self_sha = forward["json_self_sha"]
        ev_roll = ev.get("json_vs_pt_rollout_parity") or {}
        rollout_parity_report = {
            "source": ev.get("source"),
            "freshly_run_in_locked_test": False,
            "note": "dryrun-measured full 2-slot rollout parity (PT torch vs JSON numpy) for V2.2c-u40-cm64 SLA/pillars/ages; not re-run in locked_test",
            "variant": "V2.2c-u40-cm64",
            "max_abs_diff": ev_roll.get("max_abs_diff"),
            "max_abs_diff_all_fields": ev_roll.get("max_abs_diff_all_fields"),
            "by_variant_max_abs_diff": ev_roll.get("by_variant_max_abs_diff"),
            "tolerance": TOL_NUM,
            "pass": bool(ev_roll.get("pass", False)),
        }
        ckpt_info = _compact_ckpt_info(info_pt, info_json, args)
        print(f"[paperlock] track={track} policy_backend={chosen} actor_params={param_count} "
              f"forward_json_vs_pt={forward['max_abs_diff']:.3e}", flush=True)

    per_slot = {}
    T = manifest["parallel_track_split"][f"track{track}"]
    suite_summary = []
    for entry in T["suites"]:
        suite = str(entry["suite"])
        er = str(entry["episode_range"])
        N = int(entry["N"])
        sub = [s for s in slots if s["suite"] == suite and s["episode_range"] == er]
        sub.sort(key=lambda s: (s["ep"], 0 if s["cond"] == "A" else 1))
        assert len(sub) == int(entry["slots"]), (
            f"suite {suite} range {er} slot count {len(sub)} != {entry['slots']}")
        e_batch = {6: int(args.e_batch_n6), 64: int(args.e_batch_n64),
                   100: int(args.e_batch_n100)}[N]
        assert e_batch >= 1
        t_suite = time.time()
        n_batches = 0
        for i0 in range(0, len(sub), e_batch):
            chunk = sub[i0:i0 + e_batch]
            items = [_item_from_slot(s) for s in chunk]
            scope_label = f"track{track}|{suite}|{er}|batch{i0 // e_batch}"
            t_b = time.time()
            with _BatchEpisodeCache():
                recs = _eval_batch_all(items, actor_policy, rss_state, scope_label,
                                       chosen, pass_log)
            batch_wall = time.time() - t_b
            for s in chunk:
                key = s["key"]
                rec = recs[key]
                pol = {pk: rec[pk] for pk in POLICY_KEYS}
                assert list(pol.keys()) == list(POLICY_KEYS)
                per_slot[key] = {
                    "key": key,
                    "episode_id": s["episode_id"],
                    "trace_id": s["trace_id"],
                    "suite": s["suite"],
                    "split": s["split"],
                    "N": int(s["N"]),
                    "cond": s["cond"],
                    "regime": s["regime"],
                    "stratum": s["stratum"],
                    "ticks": TICKS,
                    "episode_range": er,
                    "policies": pol,
                }
            # annotate pass records from this batch with suite metadata
            for p in pass_log:
                if p.get("scope") == scope_label:
                    p["track"] = track
                    p["suite"] = suite
                    p["episode_range"] = er
                    p["N"] = N
            n_batches += 1
            print(f"[paperlock] track={track} suite={suite} range={er} "
                  f"batch={i0 // e_batch + 1}/{(len(sub) + e_batch - 1) // e_batch} "
                  f"n_slots={len(chunk)} wall_batch_s={batch_wall:.2f} "
                  f"peak_rss_mb={rss_state.get('peak')}", flush=True)
        suite_summary.append({
            "suite": suite, "episode_range": er, "split": str(entry["split"]),
            "N": N, "n_episodes": int(entry["episodes"]), "n_slots": int(entry["slots"]),
            "n_batches": int(n_batches), "E_batch": int(e_batch),
            "wall_s": float(time.time() - t_suite),
        })
    assert len(per_slot) == 220, f"track{track} evaluated slots != 220: {len(per_slot)}"
    assert len({per_slot[k]["episode_id"] for k in per_slot}) == 110

    # ---- validations ------------------------------------------------------
    arm_inv = _arm_invariants(per_slot)
    assert arm_inv["pass"], f"arm invariants FAIL: {arm_inv}"
    pillar_chk = _pillar_sum_check(per_slot)
    assert pillar_chk["pass"], f"pillar sum check FAIL: {pillar_chk}"

    aggregates = compute_aggregates(slots, per_slot, "locked_test")
    comparisons = compute_comparisons(slots, per_slot, int(args.bootstrap), int(args.seed),
                                      "locked_test")

    _update_peak(rss_state)
    end_utc = _utc_now_iso()
    wall_s = float(time.time() - t0)
    timing = {
        "start_utc": start_utc,
        "end_utc": end_utc,
        "wall_s": wall_s,
        "passes": pass_log,
        "pass_wall_sum_s": float(sum(p["wall_s"] for p in pass_log)),
        "suites": suite_summary,
        "peak_rss_mb": rss_state.get("peak"),
    }

    report = {
        "module": "eval_v2_final_locked_test",
        "title": f"V2-Final PaperLock locked-test evaluation - Track {track} "
                 f"(220 slots / 110 episodes, 6 passes per slot)",
        "mode": "locked_test",
        "track": track,
        "status": "COMPLETE",
        "wall_s": wall_s,
        "timing": timing,
        "peak_rss_mb": rss_state.get("peak"),
        "n_slots": int(len(per_slot)),
        "n_episodes": int(len({per_slot[k]["episode_id"] for k in per_slot})),
        "n_nan_fields": 0,
        "per_slot": per_slot,
        "episode_records": [per_slot[s["key"]] for s in slots],
        "aggregates": aggregates,
        "comparisons": comparisons,
        "arm_invariants": arm_inv,
        "pillar_sum_check": pillar_chk,
        "max_pillar_sum_err": float(pillar_chk["max_abs_err"]),
        "split_validation": split_validation,
        "config": {
            "mode": "locked_test",
            "track": track,
            "policy_keys": list(POLICY_KEYS),
            "policy_backend": chosen,
            "cadence": {
                "V2.2c-u40-cm64": {"arm": "full", "cadence_rb": 64, "cadence_node": 64},
                "V2.2c-u40-m1": {"arm": "full", "cadence_rb": 1, "cadence_node": 1},
                "V2.2c-u40-rb_only": {"arm": "rb_only", "cadence_rb": 64, "cadence_node": 64},
                "V2.2c-u40-node_only": {"arm": "node_only", "cadence_rb": 64, "cadence_node": 64},
            },
            "rb_trust_region": True,
            "E_batch": {"N6": int(args.e_batch_n6), "N64": int(args.e_batch_n64),
                        "N100": int(args.e_batch_n100)},
            "bootstrap_B": int(args.bootstrap),
            "seed": int(args.seed),
            "ticks": TICKS,
            "objective": "lower SLA_v3 is better",
            "passes_per_slot": 6,
            "pass_list": [
                "Fixed-C2 (single pass)",
                "RPQ (single pass)",
                "V2.2c cadence_matched(64/64) full",
                "V2.2c every_step(1/1) full",
                "V2.2c cadence_matched(64/64) rb_only",
                "V2.2c cadence_matched(64/64) node_only",
            ],
        },
        "policy_backend": chosen,
        "pt_loaded_in_locked_test": bool(pt_loaded_in_locked_test),
        "torch_imported_in_locked_test": bool(("torch" in sys.modules) and not torch_preexisting),
        "forward_parity_source": forward_parity_source,
        "actor_param_count": int(param_count),
        "json_self_sha": json_self_sha,
        "json_vs_pt_forward_parity": forward,
        "json_vs_pt_rollout_parity": rollout_parity_report,
        "policy_backend_detail": {
            "name": chosen,
            "pt_loaded_in_locked_test": bool(pt_loaded_in_locked_test),
            "torch_imported_in_locked_test": bool(("torch" in sys.modules) and not torch_preexisting),
            "forward_parity_source": forward_parity_source,
            "actor_param_count": int(param_count),
            "selection_evidence": DRYRUN_PARITY_EVIDENCE,
            "json_self_sha": json_self_sha,
            "json_vs_pt_forward_parity": forward,
            "json_vs_pt_rollout_parity": rollout_parity_report,
            "note": ("chosen from the Wave-2A dryrun (2 Val slots): JSON iff forward<1e-6, self-sha match, "
                     "params==6023, rollout<=1e-6, receipts<=1e-6; else PT torch. "
                     "json_numpy locked_test path imports no torch and loads no .pt checkpoint; "
                     "forward/rollout parity blocks are embedded dryrun-verified evidence (not re-run here). "
                     "pt_torch locked_test path freshly re-verifies forward parity + self-sha + param count on the synthetic batch."),
        },
        "checkpoint_sha256": {
            "pt": {"path": str(args.ckpt_pt),
                   "sha256": input_sha256["files"]["ckpt_pt"]["sha256"],
                   "bytes": input_sha256["files"]["ckpt_pt"]["bytes"]},
            "json": {"path": str(args.ckpt_json),
                     "sha256": input_sha256["files"]["ckpt_json"]["sha256"],
                     "bytes": input_sha256["files"]["ckpt_json"]["bytes"]},
        },
        "ckpt_info": ckpt_info,
        "input_sha256": input_sha256,
        "policy_contract": POLICY_CONTRACT_NOTES,
        "schema_note": SCHEMA_NOTE,
    }

    nonfinite = _count_nonfinite(report, "locked_test_report")
    assert len(nonfinite) == 0, f"non-finite fields in locked_test report: {nonfinite[:10]}"
    report["n_nan_fields"] = 0
    report["status"] = "COMPLETE"
    return report


# ------------------------------------------------------------------- CLI main
def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description="V2-Final PaperLock locked-test evaluator")
    ap.add_argument("--mode", required=True, choices=["dryrun", "locked_test"])
    ap.add_argument("--track", choices=["A", "B"], default=None,
                    help="required for --mode locked_test")
    ap.add_argument("--out", default=None,
                    help="dryrun: optional (if omitted, print to stdout, no file); "
                         "locked_test: default v2/reports/v2_locked_test_track{A|B}.json")
    ap.add_argument("--manifest", default=str(ROOT / "v2" / "reports" / "v2_paperlock_w1_manifest.json"))
    ap.add_argument("--ckpt-pt", default=str(ROOT / "v2" / "checkpoints" / "v22c_pilot_best.pt"))
    ap.add_argument("--ckpt-json", default=str(ROOT / "v2" / "checkpoints" / "v22c_pilot_best.json"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--e-batch-n6", type=int, default=8)
    ap.add_argument("--e-batch-n64", type=int, default=4)
    ap.add_argument("--e-batch-n100", type=int, default=2)
    args = ap.parse_args(argv)
    if args.mode == "locked_test":
        if not args.track:
            ap.error("--track {A,B} is required for --mode locked_test")
    else:
        if args.track:
            ap.error("--track is only valid for --mode locked_test")
    if args.bootstrap < 1:
        ap.error("--bootstrap must be >= 1")
    for name in ("e_batch_n6", "e_batch_n64", "e_batch_n100"):
        if int(getattr(args, name)) < 1:
            ap.error(f"--{name.replace('_', '-')} must be >= 1")
    return args


def main(argv=None):
    t0 = time.time()
    start_utc = _utc_now_iso()
    args = _parse_args(argv)
    rss_state = {"peak": _peak_rss_mb()}

    manifest_path = Path(args.manifest)
    assert manifest_path.is_file(), f"manifest missing: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("module") == "v2_paperlock_w1_manifest", (
        f"unexpected manifest module: {manifest.get('module')!r}")
    assert manifest.get("status") == "PRE_UNLOCK_MANIFEST_COMPLETE_REV1", (
        f"unexpected manifest status: {manifest.get('status')!r}")

    # SHA-256 of every input + manifest pre-unlock immutability checks BEFORE running
    input_sha256 = collect_input_info(args, manifest)

    if args.mode == "dryrun":
        report, all_pass = run_dryrun(args, manifest, input_sha256, t0, start_utc, rss_state)
        end_git_diff_check(input_sha256)
        report["timing"]["end_utc"] = _utc_now_iso()
        report["wall_s"] = float(time.time() - t0)
        report["timing"]["wall_s"] = report["wall_s"]
        report["peak_rss_mb"] = rss_state.get("peak")
        report["timing"]["peak_rss_mb"] = rss_state.get("peak")
        if args.out:
            out_path = _atomic_write_json(args.out, report)
        else:
            out_path = None
        chosen_backend = report["policy_backend"]
        chosen_receipts = (report["checks"]["chosen_backend"]["json_receipts_max_abs_diff"]
                           if chosen_backend == "json_numpy"
                           else report["checks"]["chosen_backend"]["pt_receipts_max_abs_diff"])
        print(f"[paperlock][done] mode=dryrun status={report['status']} slots={report['n_slots']} "
              f"wall_s={report['wall_s']:.2f} n_nan={report['n_nan_fields']} "
              f"backend={chosen_backend} "
              f"forward={report['json_vs_pt_forward_parity']['max_abs_diff']:.3e} "
              f"rollout={report['json_vs_pt_rollout_parity']['max_abs_diff']:.3e} "
              f"chosen_receipts={float(chosen_receipts):.3e}"
              + (f" -> {out_path}" if out_path else " (stdout only)"), flush=True)
        if not args.out:
            print(json.dumps(report, allow_nan=False, indent=1), flush=True)
        if not all_pass:
            raise SystemExit(1)
        return 0

    # locked_test
    if args.out:
        out_path = Path(args.out)
    else:
        out_path = ROOT / "v2" / "reports" / f"v2_locked_test_track{args.track}.json"
    report = run_locked_test(args, manifest, input_sha256, t0, start_utc, rss_state)
    end_git_diff_check(input_sha256)
    # attach end git-diff immutability receipt (recompute wall after final checks)
    wall_final = float(time.time() - t0)
    report["timing"]["end_utc"] = _utc_now_iso()
    report["timing"]["wall_s"] = wall_final
    report["wall_s"] = wall_final
    report["timing"]["peak_rss_mb"] = rss_state.get("peak")
    report["peak_rss_mb"] = rss_state.get("peak")
    # re-check finiteness after final mutations
    nonfinite = _count_nonfinite(report, "locked_test_report_final")
    assert len(nonfinite) == 0, f"non-finite fields after finalization: {nonfinite[:10]}"
    report["n_nan_fields"] = 0
    written = _atomic_write_json(out_path, report)
    print(f"[paperlock][done] mode=locked_test track={args.track} status={report['status']} "
          f"slots={report['n_slots']} wall_s={report['wall_s']:.2f} n_nan={report['n_nan_fields']} "
          f"backend={report['policy_backend']} -> {written}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
