"""Phase 6 verifier (hardened): paper numbers vs manifest + on-disk rehash.

PRIMARY (strong) checks:
 1. ON-DISK REHASH: models/param_edge_*.json (11 files) SHA256 recomputed and
    compared to manifest hashes.before (and manifest before==after consistency).
 2. KEY-CLAIM BINDING: explicit headline claims, each recomputed in this script
    from manifest sections (or from the raw audit/sim2real CSVs where the
    manuscript definition is row-level), compared to tokens found in
    paper/main.tex at the token's displayed precision (exact rounded equality).
    Fraction claims (7/9, 292/298) checked as text fractions.
SECONDARY (weaker) check, labelled as such in output:
 3. Global any-location scan: every float in tex must round (2dp/1dp) to some
    manifest value or to an explicitly listed derived value (tab2 signed gains,
    validation RL gains, seed CI half-widths, the two named C2 cuts in both
    signs ONLY, ensemble/row-wise argmin percentages). No blanket v*100
    percentage variants. Claim-passed tokens are suppressed here.
 4. INTEGER scan: integer tokens with |value| >= 100 must be in the manifest
    integer set (values + numeric dict keys, recursively) or a documented
    derived-count set. Years 1900-2099 are reported separately (info).
Plus structural checks: cite/bib subsets, ref->label, includegraphics/input
existence. Exit nonzero on any defect. If main.tex is absent, claim checks are
PENDING and tables are verified only.
"""
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
MANIFEST = PAPER / "verified_metrics_manifest.json"
MAIN_TEX = PAPER / "main.tex"
TABLES = PAPER / "tables"
MODELS = ROOT / "models"
AUDIT_CSV = ROOT / "results" / "p5a" / "java_vs_twin_audit.csv"
TESTBED_CSV = ROOT / "results" / "p5b" / "testbed_results.csv"
TWIN_MIRROR_CSV = ROOT / "results" / "p5b" / "twin_mirror_results.csv"

T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])[-\u2212]?\d+\.\d+(?:[eE][+-]?\d+)?")
INT_RE = re.compile(r"(?<![\d.,A-Za-z\-])-?\d{1,3}(?:,\d{3})+(?![\d])(?!\.\d)|(?<![\d.,A-Za-z\-])-?\d+(?![\d])(?!\.\d)")

# Documented manuscript constants (values NOT stored as manifest integers).
# Each entry cites the verified source line; see grep provenance in report.
DOCUMENTED_CONSTANTS = {
    1200: "token budget C: ml/env/backfill_twin.py:84 `C_CAPACITY = 1200.0`",
    150: "slaV3 PLR weight: ml/env/backfill_twin.py:5002 `+ 150.0 * _plr` (also ml/env/gym_env.py:353 drop_coef=150.0)",
    6550: "ticks/episode: ml/env/gym_env.py:152 `TOTAL_TICKS = 6550`",
    713: "SelfTest F(iv) reconnect sync tick: ml/selftest_p4trainc.log:744 `[SelfTest] ok: F(iv) ... (tick 713, ...)`",
}


def collect(obj, floats, ints):
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        ints.add(obj)
        floats.append(float(obj))
    elif isinstance(obj, float):
        floats.append(obj)
        if float(obj).is_integer():
            ints.add(int(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lstrip("-").isdigit():
                ints.add(int(k))
            collect(v, floats, ints)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, floats, ints)


def ci_halfwidth(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return T_CRIT[n - 1] * math.sqrt(var) / math.sqrt(n)


def strip_comments(text):
    out_lines = []
    for line in text.splitlines():
        buf = []
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            buf.append(line[i])
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def cleaned(text):
    return re.sub(r"\\(?:includegraphics|input|label|ref|cite|bibliography|bibliographystyle)(\[[^\]]*\])?\{[^}]*\}",
                  "", strip_comments(text))


# ---------------------------------------------------------------- recomputations
def rowwise_argmin():
    """Tie-aware row-wise argmin agreement from the audit CSV (fig6 definition)."""
    rows = list(csv.DictReader(open(AUDIT_CSV, newline="")))
    groups = {}
    for r in rows:
        groups.setdefault((r["split"], r["condition"], r["episode_id"]), []).append(r)

    def argmin_set(grows, col):
        acc = {}
        for r in grows:
            acc.setdefault(r["controller"], []).append(float(r[col]))
        means = {c: sum(v) / len(v) for c, v in acc.items()}
        mn = min(means.values())
        return {c for c, v in means.items() if abs(v - mn) < 1e-12}

    agree = sum(1 for g in groups.values()
                if argmin_set(g, "engine_java_sla") & argmin_set(g, "engine_twin_sla"))
    return agree, len(groups)


def sim2real_rowlevel():
    """Row-level correlations + strict first-in-file argmin from p5b CSVs (fig7)."""
    from scipy.stats import kendalltau, pearsonr, spearmanr

    tb = list(csv.DictReader(open(TESTBED_CSV, newline="")))
    tw = list(csv.DictReader(open(TWIN_MIRROR_CSV, newline="")))
    twin_by_key = {(r["scenario"], r["rep"], r["controller"]): float(r["sla_v3"]) for r in tw}
    pairs = [(float(r["slaV3"]), twin_by_key[(r["scenario"], r["rep"], r["ctrl"])])
             for r in tb if (r["scenario"], r["rep"], r["ctrl"]) in twin_by_key]
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    rho = float(spearmanr(xs, ys).statistic)
    tau = float(kendalltau(xs, ys).statistic)
    pear = float(pearsonr(xs, ys).statistic)

    def argmin_first(rows_, key_col, val_col):
        best = {}
        for r in rows_:
            g = (r["scenario"], r["rep"])
            v = float(r[val_col])
            if g not in best or v < best[g][1]:
                best[g] = (r[key_col], v)
        return {g: c for g, (c, _v) in best.items()}

    am_r = argmin_first(tb, "ctrl", "slaV3")
    am_t = argmin_first(tw, "controller", "sla_v3")
    agree = sum(1 for g in am_r if am_r[g] == am_t.get(g))
    return pear, rho, tau, agree, len(am_r), len(pairs)


def validation_group_diffs():
    """RL-ens minus Fixed-C2 slaV3 per validation group x cond, from raw CSVs.

    Manifest validation section stores only pooled means (no per-group means),
    so per-group diffs are recomputed from the source receipts it cites:
    RL ensemble rows pooled over seeds 101-505
    (results/rl/v35_sweep4_s*_best_model.csv) minus Fixed-C2 rows
    (results/rl/v35_c2baselines_fixed.csv), per (group, condition).
    E.g. v35_val_N6_faulty/A: 59.3733 - 81.8409 = -22.4676 -> manuscript -22.47.
    """
    import glob as _glob

    seed_files = sorted(_glob.glob(str(ROOT / "results" / "rl" / "v35_sweep4_s*_best_model.csv")))
    fixed_file = ROOT / "results" / "rl" / "v35_c2baselines_fixed.csv"
    if not seed_files or not fixed_file.exists():
        print("validation_group_diffs: source CSVs missing, skipping (documented fallback: none)")
        return []
    rl_rows = []
    for f in seed_files:
        rl_rows += list(csv.DictReader(open(f, newline="")))
    fixed_rows = list(csv.DictReader(open(fixed_file, newline="")))
    groups = sorted({r["group"] for r in fixed_rows})
    out = []
    for g in groups:
        for cond in "AB":
            rv = [float(r["slaV3"]) for r in rl_rows if r["group"] == g and r["condition"] == cond]
            fv = [float(r["slaV3"]) for r in fixed_rows if r["group"] == g and r["condition"] == cond]
            if rv and fv:
                out.append(sum(rv) / len(rv) - sum(fv) / len(fv))
    return out


def computed_int_counts():
    """Manuscript integer counts recomputed from the receipt CSVs when present.

    Returns {value: provenance}. Fallbacks (only if a file is missing) are the
    constants with a recount command in the provenance string.
    """
    out = {}
    p5a = ROOT / "results" / "p5a"
    cp = p5a / "sweep_cp_twin.csv"
    if cp.exists():
        n = sum(1 for r in csv.DictReader(open(cp, newline="")) if r.get("variant") in ("lag30", "lag50"))
        out[n] = f"lag30+lag50 rows counted in results/p5a/sweep_cp_twin.csv (n={n})"
    else:
        out[800] = "FALLBACK constant 800 lag rows (sweep_cp_twin.csv missing; recount: grep -c lag results/p5a/sweep_cp_twin.csv)"
    six = ["test_results_twin.csv", "pareto_results_twin.csv", "sweep_cp_twin.csv",
           "sweep_buf_twin.csv", "sweep_timescale_twin.csv", "test_results.csv"]
    paths = [p5a / s for s in six]
    if all(p.exists() for p in paths):
        counts = [sum(1 for _ in csv.DictReader(open(p, newline=""))) for p in paths]
        total = sum(counts)
        out[total] = ("total receipt rows recomputed over six p5a CSVs " +
                      "+".join(str(c) for c in counts) + " (test_twin+pareto+sweep_cp+sweep_buf+sweep_timescale+test_results)")
    else:
        out[14682] = "FALLBACK constant 14682 total receipt rows (a p5a CSV missing; recount per-file data rows)"
    return out


def explicit_derived(m, extra):
    """Documented derived values allowed by the SECONDARY scan (signed, named)."""
    out = []
    # tab2 signed gains: 100*(RL-b)/b, b in {dpp_buf_fixed, fixed_c2}, all groups/conds
    tm = m["test_master"]["by_group_cond_controller_mean_slaV3"]
    for by_cond in tm.values():
        for d in by_cond.values():
            rl = d["RL_ens"]["mean"]
            for base in ("dpp_buf_fixed", "fixed_c2"):
                b = d[base]["mean"]
                if b:
                    out.append(100.0 * (rl - b) / b)
    # validation RL gains vs baselines (signed (RL-b)/b) and the two named C2 cuts
    val = m["validation"]["controllers_cond_mean_slaV3_and_pillars"]
    for cond in "AB":
        rl = val["RL_ens5best"][cond]["slaV3_mean"]
        for base in ("Fixed-C2", "DPP-C2", "DPP-buf-fixed"):
            b = val[base][cond]["slaV3_mean"]
            out.append(100.0 * (rl - b) / b)
    buf_b = val["DPP-buf-fixed"]["B"]["slaV3_mean"]
    cut_fixed = 100.0 * (buf_b - val["Fixed-C2"]["B"]["slaV3_mean"]) / buf_b
    cut_dpp = 100.0 * (buf_b - val["DPP-C2"]["B"]["slaV3_mean"]) / buf_b
    out += [cut_fixed, -cut_fixed, cut_dpp, -cut_dpp]  # only these two get both signs
    # manuscript -3.5% convention: (Fixed-RL)/Fixed pooled B
    pool_b = tm["pooled"]["B"]
    out.append(100.0 * (pool_b["fixed_c2"]["mean"] - pool_b["RL_ens"]["mean"]) / pool_b["fixed_c2"]["mean"])
    # seed CI half-widths (tab1/tab2)
    rl_seeds = m["validation"]["RL_per_seed_cond_mean_slaV3"]
    for cond in "AB":
        out.append(ci_halfwidth([rl_seeds[s][cond] for s in sorted(rl_seeds)]))
    for v in m["ablation"]["variants"].values():
        for cond in "AB":
            out.append(ci_halfwidth([v["per_seed_slaV3_mean"][s][cond]
                                     for s in sorted(v["per_seed_slaV3_mean"])]))
    out += validation_group_diffs()  # per-group RL-Fixed validation diffs (e.g. N6-faulty/A -22.4676)
    # Per-split (Fixed-RL)/Fixed % (manuscript range endpoints, e.g. crossnode B -7.144 -> -7.1)
    for by_cond in tm.values():
        for d in by_cond.values():
            fx = d["fixed_c2"]["mean"]
            if fx:
                out.append(100.0 * (fx - d["RL_ens"]["mean"]) / fx)
    # Freshness RL-Fixed diffs: validation pillars (per cond) + test pooled pillars (per cond)
    for cond in "AB":
        out.append(val["RL_ens5best"][cond]["freshPillar_mean"] - val["Fixed-C2"][cond]["freshPillar_mean"])
    pil = m["pillars"]["pooled_per_controller_by_cond"]
    for cond in "AB":
        out.append(pil[cond]["RL_ens"]["freshPillar_mean"] - pil[cond]["fixed_c2"]["freshPillar_mean"])
    out += extra  # argmin percentages recomputed by claim binding
    return out


# ---------------------------------------------------------------- claims
def build_claims(m):
    val = m["validation"]["controllers_cond_mean_slaV3_and_pillars"]
    tm = m["test_master"]["by_group_cond_controller_mean_slaV3"]
    cross = m["cross_audit"]["main"]
    ens = m["cross_audit"]["argmin_episode_ens"]
    agree_rw, total_rw = rowwise_argmin()
    ens_pct = 100.0 * (ens["n_groups"] - ens["n_differing"]) / ens["n_groups"]
    rw_pct = 100.0 * agree_rw / total_rw
    pear_s2r, rho_s2r, tau_s2r, am_s2r, am_tot, npairs = sim2real_rowlevel()
    buf_b = val["DPP-buf-fixed"]["B"]["slaV3_mean"]
    cut_fixed = 100.0 * (buf_b - val["Fixed-C2"]["B"]["slaV3_mean"]) / buf_b
    cut_dpp = 100.0 * (buf_b - val["DPP-C2"]["B"]["slaV3_mean"]) / buf_b
    pool_b = tm["pooled"]["B"]
    rl_vs_fixed_a = 100.0 * (val["RL_ens5best"]["A"]["slaV3_mean"]
                             - val["Fixed-C2"]["A"]["slaV3_mean"]) / val["Fixed-C2"]["A"]["slaV3_mean"]

    def c2_vs_buf(g):
        return 100.0 * (tm[g]["B"]["fixed_c2"]["mean"] - tm[g]["B"]["dpp_buf_fixed"]["mean"]) / tm[g]["B"]["dpp_buf_fixed"]["mean"]

    claims = [
        # id, patterns, expected(signed), abs_only, required, source note
        ("c2_cut_fixed_pos", [r"(?<![\d\-])39\.0(?!\d)"], cut_fixed, False, True,
         "validation CondB (DPPbuf-FixedC2)/DPPbuf*100"),
        ("c2_cut_fixed_neg", [r"(-39\.0)(?!\d)"], -cut_fixed, False, True,
         "negative of named C2 cut (Fixed-C2)"),
        ("c2_cut_dpp_neg", [r"(-37\.6)(?!\d)"], -cut_dpp, False, True,
         "negative of named C2 cut (DPP-C2)"),
        ("val_rl_beats_fixed_A", [r"(?<![\d\-])20\.1(?!\d)"], rl_vs_fixed_a, True, True,
         "|validation RL vs Fixed-C2 CondA gain| (beats-by magnitude)"),
        ("argmin_rowwise_99.33", [r"(99\.33)(?!\d)"], rw_pct, False, True,
         f"audit CSV tie-aware argmin {agree_rw}/{total_rw}"),
        ("argmin_ens_98.0", [r"(98\.0)(?!\d)"], ens_pct, False, True,
         "manifest cross_audit.argmin_episode_ens"),
        ("meanabs_pct", [r"(0\.76)(?!\d)", r"(0\.7584)(?!\d)"], cross["mean_abs_pct_diff_finite"], False, True,
         "manifest cross_audit.main.mean_abs_pct_diff_finite"),
        ("pearson_java_twin", [r"(0\.9992)(?!\d)", r"(0\.999196)(?!\d)"], cross["pearson_java_twin"], False, True,
         "manifest cross_audit.main.pearson_java_twin"),
        ("spearman_java_twin", [r"(0\.9979)(?!\d)"], cross["spearman_java_twin"], False, True,
         "manifest cross_audit.main.spearman_java_twin"),
        ("latency_d_p99_N1000", [r"(149\.6)(?!\d)"], m["latency_java"]["by_N"]["1000"]["d_MLPalloc"]["p99_us"], False, True,
         "manifest latency_java.by_N.1000.d_MLPalloc.p99_us"),
        ("pooled_RL_A", [r"(36\.27)(?!\d)"], tm["pooled"]["A"]["RL_ens"]["mean"], False, True,
         "manifest test_master pooled A RL_ens mean"),
        ("pooled_RL_B", [r"(42\.13)(?!\d)"], tm["pooled"]["B"]["RL_ens"]["mean"], False, True,
         "manifest test_master pooled B RL_ens mean"),
        ("pooled_Fixed_B", [r"(40\.71)(?!\d)"], pool_b["fixed_c2"]["mean"], False, True,
         "manifest test_master pooled B fixed_c2 mean"),
        ("pooled_DPPc2_B", [r"(41\.58)(?!\d)"], pool_b["dpp_c2"]["mean"], False, True,
         "manifest test_master pooled B dpp_c2 mean"),
        ("pooled_RL_vs_Fixed_B_neg", [r"([-\u2212]3\.5)(?!\d)"],
         100.0 * (pool_b["fixed_c2"]["mean"] - pool_b["RL_ens"]["mean"]) / pool_b["fixed_c2"]["mean"], False, False,
         "(Fixed-RL)/Fixed pooled B, manuscript sign convention"),
        ("c2_vs_dppbuf_pooled", [r"(-?53\.8)(?!\d)"], c2_vs_buf("pooled"), True, False,
         "test_master pooled B (Fixed-DPPbuf)/DPPbuf*100 (magnitude)"),
        ("c2_vs_dppbuf_N64", [r"(-?60\.5)(?!\d)"], c2_vs_buf("N64"), True, False,
         "test_master N64 B (Fixed-DPPbuf)/DPPbuf*100 (magnitude)"),
        ("c2_vs_dppbuf_N100", [r"(-?64\.6)(?!\d)"], c2_vs_buf("N100"), True, False,
         "test_master N100 B (Fixed-DPPbuf)/DPPbuf*100 (magnitude)"),
        ("c2_vs_dppbuf_iot", [r"(-?97\.0)(?!\d)", r"(-?96\.9)(?!\d)"], c2_vs_buf("iot"), True, False,
         "test_master iot B (Fixed-DPPbuf)/DPPbuf*100 (magnitude); 97.0 fails 1dp, 96.9 passes"),
        ("sim2real_rho_rowlevel", [r"(0\.917)(?!\d)"], rho_s2r, False, True,
         f"p5b row-level Spearman recomputed (n={npairs} pairs)"),
        ("sim2real_tau_rowlevel", [r"(0\.780)(?!\d)"], tau_s2r, False, True,
         f"p5b row-level Kendall tau recomputed (n={npairs} pairs)"),
    ]
    fractions = [
        ("argmin_sim2real_7of9", "7/9", f"{am_s2r}/{am_tot}", True,
         "p5b row-level strict first-in-file argmin per (scenario,rep)"),
        ("argmin_ens_292of298", "292/298", f"{ens['n_groups'] - ens['n_differing']}/{ens['n_groups']}", False,
         "manifest cross_audit.argmin_episode_ens counts"),
        ("argmin_rowwise_frac", f"{agree_rw}/{total_rw}", f"{agree_rw}/{total_rw}", False,
         "audit CSV tie-aware argmin counts"),
    ]
    extras = [rw_pct, ens_pct, pear_s2r]
    ctx = {"agree_rw": agree_rw, "total_rw": total_rw, "ens": ens,
           "sim2real": (pear_s2r, rho_s2r, tau_s2r, am_s2r, am_tot, npairs)}
    return claims, fractions, extras, ctx


def decimals_of(tok):
    return len(tok.split(".")[1]) if "." in tok else 0


def run_claims(main_clean_lines, claims, fractions):
    """Returns (defects, passed_positions {(lineno, token)}, report lines)."""
    defects = []
    passed_pos = set()
    report = []
    for cid, patterns, expected, abs_only, required, note in claims:
        found = []  # (lineno, token)
        for li, line in enumerate(main_clean_lines, start=1):
            for pat in patterns:
                for mm in re.finditer(pat, line):
                    tok = mm.group(1) if mm.lastindex else mm.group(0)
                    tok = tok.replace("\u2212", "-")  # ASCII-normalize for console safety
                    found.append((li, tok))
        ok_tokens = []
        for li, tok in found:
            dec = decimals_of(tok)
            tok_norm = tok.replace("\u2212", "-")
            got = abs(float(tok_norm)) if abs_only else float(tok_norm)
            want = abs(expected) if abs_only else expected
            if round(got, dec) == round(want, dec):
                ok_tokens.append((li, tok))
                passed_pos.add((li, tok))
        if ok_tokens:
            report.append(f"CLAIM {cid}: PASS tokens={sorted(set(ok_tokens))} expected={expected:.4f} ({note})")
        elif found:
            defects.append(f"CLAIM {cid}: FAIL found={sorted(set(found))} expected={expected:.4f} ({note})")
            report.append(f"CLAIM {cid}: FAIL found={sorted(set(found))} expected={expected:.4f} ({note})")
        else:
            status = "FAIL" if required else "NOT-FOUND (optional)"
            if required:
                defects.append(f"CLAIM {cid}: MISSING required token(s) ({note})")
            report.append(f"CLAIM {cid}: {status} expected={expected:.4f} ({note})")
    for fid, needle, expected_frac, required, note in fractions:
        hits = [li for li, line in enumerate(main_clean_lines, start=1) if needle in line]
        if needle == expected_frac and hits:
            report.append(f"CLAIM {fid}: PASS text={needle!r} lines={hits} ({note})")
        elif hits:
            defects.append(f"CLAIM {fid}: FAIL found {needle!r} at lines={hits}, expected {expected_frac!r} ({note})")
            report.append(f"CLAIM {fid}: FAIL found={needle!r} expected={expected_frac!r} ({note})")
        else:
            status = "FAIL" if required else "NOT-FOUND (optional)"
            if required:
                defects.append(f"CLAIM {fid}: MISSING required fraction {expected_frac!r} ({note})")
            report.append(f"CLAIM {fid}: {status} expected={expected_frac!r} ({note})")
    return defects, passed_pos, report


# ---------------------------------------------------------------- scans
def secondary_scan(path, text, allowed2, allowed1, skip_pos, defects, label):
    cl = cleaned(text)
    for lineno, line in enumerate(cl.splitlines(), start=1):
        for tok in FLOAT_RE.findall(line):
            tok_n = tok.replace("\u2212", "-")
            if (lineno, tok_n) in skip_pos or (lineno, tok) in skip_pos:
                continue
            x = float(tok_n)
            if round(x, 2) in allowed2 or round(x, 1) in allowed1:
                continue
            defects.append(f"{label} {path.name}:{lineno}: {tok_n} matches no manifest/derived value at 2dp/1dp")


def integer_scan(path, text, allowed_ints, defects, years):
    cl = cleaned(text)
    for lineno, line in enumerate(cl.splitlines(), start=1):
        for mm in INT_RE.finditer(line):
            raw = mm.group(0)
            try:
                v = int(raw.replace(",", ""))
            except ValueError:
                continue
            if abs(v) < 100:
                continue
            if v in allowed_ints:
                continue
            if 1900 <= v <= 2099:
                years.append(f"{path.name}:{lineno}: {raw}")
            else:
                defects.append(f"UNSUPPORTED-INT {path.name}:{lineno}: {raw} (value {v})")


# ---------------------------------------------------------------- main
def main():
    defects = []
    if not MANIFEST.exists():
        print(f"DEFECT: manifest missing: {MANIFEST}")
        return 1
    with open(MANIFEST) as fh:
        m = json.load(fh)

    # ---- 1. ON-DISK REHASH (primary) ----
    exp_before = m["hashes"].get("before", {})
    exp_after = m["hashes"].get("after", {})
    rehash_ok = True
    if exp_before != exp_after:
        defects.append("REHASH: manifest hashes.before != hashes.after")
        rehash_ok = False
    on_disk = {}
    if MODELS.is_dir():
        for f in sorted(MODELS.glob("param_edge_*.json")):
            on_disk[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    if set(on_disk) != set(exp_before):
        defects.append(f"REHASH: model file set mismatch: disk-only={sorted(set(on_disk)-set(exp_before))} "
                       f"manifest-only={sorted(set(exp_before)-set(on_disk))}")
        rehash_ok = False
    mism = [k for k in sorted(set(on_disk) & set(exp_before)) if on_disk[k] != exp_before[k]]
    for k in mism:
        defects.append(f"REHASH: SHA256 mismatch for {k}: disk={on_disk[k]} manifest={exp_before[k]}")
    if mism:
        rehash_ok = False
    print(f"REHASH (on-disk SHA256 of models/param_edge_*.json vs manifest hashes.before): "
          f"{'PASS' if rehash_ok and len(on_disk) == 11 else 'FAIL'} files={len(on_disk)} "
          f"expected={len(exp_before)} mismatches={len(mism)}")

    # ---- claim recomputation inputs ----
    try:
        claims, fractions, extras, ctx = build_claims(m)
        claim_err = None
    except Exception as exc:  # e.g. scipy/CSV unavailable: loud failure, not silent
        claims, fractions, extras, ctx = [], [], [], {}
        claim_err = f"claim recomputation failed: {type(exc).__name__}: {exc}"
        defects.append(f"CLAIMSET: {claim_err}")
    ens = m["cross_audit"]["argmin_episode_ens"]
    derived_ints = {ens["n_groups"], ens["n_differing"], ens["n_groups"] - ens["n_differing"]}
    if ctx:
        derived_ints.add(ctx["agree_rw"])

    # Documented manifest-string-derived integers: standalone integers appearing
    # in manifest string values (e.g. variant names buf4000, tick counts in
    # provenance/definition text). Values >= 100 only.
    def collect_strings(obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for k, v in obj.items():
                yield from collect_strings(k)
                yield from collect_strings(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from collect_strings(v)

    string_ints = set()
    for s in collect_strings(m):
        for mm in re.finditer(r"(?<![\d])(\d{1,3}(?:,\d{3})+|\d+)(?![\d])", s):
            v = int(mm.group(1).replace(",", ""))
            if v >= 100:
                string_ints.add(v)
    derived_ints |= string_ints
    print(f"derived integer allowlist: manifest-string ints={len(string_ints)} "
          f"(incl. variant sizes/seeds/counts embedded in manifest strings)")
    for val, prov in DOCUMENTED_CONSTANTS.items():
        derived_ints.add(val)
        print(f"DOCUMENTED_CONSTANT {val}: {prov}")
    for val, prov in computed_int_counts().items():
        derived_ints.add(val)
        print(f"COMPUTED_COUNT {val}: {prov}")

    floats, ints = [], set()
    collect(m, floats, ints)
    derived = explicit_derived(m, extras) if claims else []
    allowed2 = {round(v, 2) for v in floats + derived if math.isfinite(v)}
    allowed1 = {round(v, 1) for v in floats + derived if math.isfinite(v)}
    allowed_ints = set(ints) | derived_ints

    # ---- tex inventory ----
    tex_paths = []
    if TABLES.is_dir():
        tex_paths += sorted(TABLES.glob("*.tex"))
    if not tex_paths:
        defects.append(f"TABLES: no .tex files under {TABLES}")
    main_exists = MAIN_TEX.exists()
    texts = {}
    for p in tex_paths + ([MAIN_TEX] if main_exists else []):
        texts[p] = p.read_text(encoding="utf-8", errors="replace")

    # ---- 2. KEY-CLAIM BINDING (primary, main.tex only) ----
    claim_defects = []
    skip_pos = set()
    if claim_err:
        print(f"CLAIMS: UNAVAILABLE ({claim_err})")
    elif main_exists:
        main_lines = cleaned(texts[MAIN_TEX]).splitlines()
        claim_defects, skip_pos, report = run_claims(main_lines, claims, fractions)
        for line in report:
            print(line)
        defects += claim_defects
    else:
        print("CLAIMS: PENDING (paper/main.tex absent; table checks only)")

    # ---- 3. SECONDARY global scan (weaker) + INTEGER scan ----
    sec_defects = []
    for p, txt in texts.items():
        sp = set() if p != MAIN_TEX else skip_pos
        secondary_scan(p, txt, allowed2, allowed1, sp, sec_defects, "SECONDARY")
    defects += sec_defects
    print(f"SECONDARY (weaker global-anywhere manifest-rounding scan): "
          f"{'PASS' if not sec_defects else 'FAIL'} unmatched={len(sec_defects)}")
    for d in sec_defects:
        print(f"  {d}")

    int_defects = []
    years = []
    for p, txt in texts.items():
        integer_scan(p, txt, allowed_ints, int_defects, years)
    defects += int_defects
    print(f"INTEGER scan (|v|>=100): unsupported={len(int_defects)}; years reported={len(years)}")
    for d in int_defects:
        print(f"  {d}")
    if years:
        print("  YEAR tokens (info): " + "; ".join(years[:25]) + (" ..." if len(years) > 25 else ""))

    # ---- structural checks (retained) ----
    if main_exists:
        full = "\n".join(texts[p] for p in tex_paths + [MAIN_TEX])
        for inc in re.findall(r"\\input\{([^}]+)\}", full):
            if not any((PAPER / inc).exists() or (PAPER / (inc + ".tex")).exists() for _ in [0]):
                defects.append(f"INPUT missing: {inc}")
        for inc in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full):
            cand = [(PAPER / inc), (PAPER / (inc + ".pdf")), (PAPER / (inc + ".png")), (ROOT / inc)]
            if not any(c.exists() for c in cand):
                defects.append(f"INCLUDEGRAPHICS missing: {inc}")
        labels = set(re.findall(r"\\label\{([^}]+)\}", full))
        refs = {r.strip() for grp in re.findall(r"\\(?:ref|eqref|autoref|cref|Cref)\{([^}]+)\}", full)
                for r in grp.split(",")}
        for r in sorted(refs - labels):
            defects.append(f"REF without LABEL: {r}")
        cites = set()
        for grp in re.findall(r"\\cite[a-zA-Z]*(?:\[[^\]]*\]){0,2}\{([^}]+)\}", full):
            cites.update(k.strip() for k in grp.split(",") if k.strip())
        bibs = sorted(PAPER.glob("*.bib"))
        bibkeys = set()
        for b in bibs:
            bibkeys.update(re.findall(r"@[A-Za-z]+\{([^,\s]+)", b.read_text(encoding="utf-8", errors="replace")))
        if bibs:
            for c in sorted(cites - bibkeys):
                defects.append(f"CITE without BIB entry: {c}")
            for k in sorted(bibkeys - cites):
                defects.append(f"BIB entry never cited: {k}")
        elif cites:
            defects.append("CITES present but no .bib file under paper/")

    if defects:
        print(f"verify_paper_numbers: FAIL ({len(defects)} defect(s); "
              f"claims={len(claim_defects)} secondary={len(sec_defects)} ints={len(int_defects)} "
              f"rehash={'FAIL' if not rehash_ok else 'ok'})")
        return 1
    print("verify_paper_numbers: PASS (rehash + claims + secondary + integers)"
          if main_exists else "verify_paper_numbers: PASS (tables only; main-text claims PENDING)")
    return 0


if __name__ == "__main__":
    sys.exit(main())