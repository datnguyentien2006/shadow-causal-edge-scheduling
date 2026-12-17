"""Phase 6 Step 1A: generate paper tables from verified_metrics_manifest.json.

Booktabs, \\input-ready. All numbers come from the manifest (derived columns:
t-CI half-widths over seeds and percentage gains vs baselines, recomputed from
manifest means; sign conventions stated in % comments).
Outputs: paper/tables/tab1_attribution_ablation.tex, tab2_master_heldout.tex,
tab3_pareto_and_sweeps.tex, tab4_sim2real_and_latency.tex
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "paper" / "verified_metrics_manifest.json"
OUT = ROOT / "paper" / "tables"

T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def ci_halfwidth(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return T_CRIT[n - 1] * math.sqrt(var) / math.sqrt(n)


def f2(x):
    return f"{x:.2f}"


def f1(x):
    return f"{x:.1f}"


def stars(p):
    if p < 0.001:
        return "$^{***}$"
    if p < 0.01:
        return "$^{**}$"
    if p < 0.05:
        return "$^{*}$"
    return ""


def tab1(m):
    val = m["validation"]["controllers_cond_mean_slaV3_and_pillars"]
    rl_seeds = m["validation"]["RL_per_seed_cond_mean_slaV3"]
    abl = m["ablation"]["variants"]
    noc2 = m["ablation"]["NoC2_cites"]["A3_s101_NoC2_sweep3"]
    rl_hw = {c: ci_halfwidth([rl_seeds[s][c] for s in sorted(rl_seeds)]) for c in "AB"}
    lines = []
    lines.append("% Source: manifest validation.controllers_cond_mean_slaV3_and_pillars +")
    lines.append("% RL_per_seed_cond_mean_slaV3 (Param-Edge-PPO CI: t half-width over 5 seeds).")
    lines.append("% Ablation CIs: t half-width over 3 seeds (per_seed_slaV3_mean).")
    lines.append("% NoC2 row: cited single-seed result (A3 s101, sweep3), no CI available.")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Validation attribution (a) and ablation (b). Mean slaV3, lower is better.}")
    lines.append("\\label{tab:attribution_ablation}")
    lines.append("\\begin{tabular}{lcc}")
    lines.append("\\toprule")
    lines.append("(a) Attribution & Cond A & Cond B \\\\")
    lines.append("\\midrule")
    for key, lab in [("DPP-buf-fixed", "DPP-buf-fixed"), ("Fixed-C2", "Fixed-C2"),
                     ("DPP-C2", "DPP-C2"), ("Tuned-C2", "Tuned-C2")]:
        lines.append(f"{lab} & {f2(val[key]['A']['slaV3_mean'])} & {f2(val[key]['B']['slaV3_mean'])} \\\\")
    lines.append(f"Param-Edge-PPO (5-seed) & {f2(val['RL_ens5best']['A']['slaV3_mean'])} $\\pm$ {f2(rl_hw['A'])} & {f2(val['RL_ens5best']['B']['slaV3_mean'])} $\\pm$ {f2(rl_hw['B'])} \\\\")
    lines.append("\\midrule")
    lines.append("(b) Ablation & Cond A & Cond B \\\\")
    lines.append("\\midrule")
    lines.append(f"Full (5-seed) & {f2(val['RL_ens5best']['A']['slaV3_mean'])} $\\pm$ {f2(rl_hw['A'])} & {f2(val['RL_ens5best']['B']['slaV3_mean'])} $\\pm$ {f2(rl_hw['B'])} \\\\")
    for name in ["NoHist", "NoOutage", "NoOccObs", "MetaPPO6"]:
        v = abl[name]
        pa = [v["per_seed_slaV3_mean"][s]["A"] for s in sorted(v["per_seed_slaV3_mean"])]
        pb = [v["per_seed_slaV3_mean"][s]["B"] for s in sorted(v["per_seed_slaV3_mean"])]
        lines.append(f"{name} (3-seed) & {f2(v['mean3_slaV3']['A'])} $\\pm$ {f2(ci_halfwidth(pa))} & {f2(v['mean3_slaV3']['B'])} $\\pm$ {f2(ci_halfwidth(pb))} \\\\")
    lines.append(f"NoC2 (cited s101)$^\\dagger$ & {f2(noc2['A'])} & {f2(noc2['B'])} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("% $^\\dagger$single-seed cited value, no confidence interval (CI).")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def tab2(m):
    tm = m["test_master"]["by_group_cond_controller_mean_slaV3"]
    rl5 = m["test_master"]["RL_5seed_per_group_cond"]
    holm_p = m["test_master"]["holm_pooled_per_cond"]
    groups = ["test_N6", "crossnode", "ghent", "iot", "N64", "N100", "pooled"]
    lines = []
    lines.append("% Source: manifest test_master.by_group_cond_controller_mean_slaV3 +")
    lines.append("% RL_5seed_per_group_cond (ci95_halfwidth_t) + holm_pooled_per_cond.")
    lines.append("% Gain sign: delta_vs_b = 100*(RLens - b)/b for b in {DPP-buf, Fixed-C2};")
    lines.append("% negative means RL ensemble slaV3 is lower (better) than the baseline b.")
    lines.append("% Stars (pooled rows only) from pooled Holm paired-t p-values (m=6 family):")
    lines.append("% vs DPP-buf and vs Fixed-C2 respectively; *** p<0.001, ** p<0.01, * p<0.05.")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Held-out master results by split and condition. RL mean $\\pm$ CI half-width over seeds; gains vs baselines as defined in the file comment.}")
    lines.append("\\label{tab:master_heldout}")
    lines.append("\\begin{tabular}{llc@{}c@{}c@{}cccc}")
    lines.append("\\toprule")
    lines.append("Split & Cond & RL (5-seed) & Fixed-C2 & DPP-C2 & DPP-buf & tuned\\_v3 & FIFO & RL-25 \\\\")
    lines.append("\\midrule")
    for g in groups:
        for cond in ["A", "B"]:
            d = tm[g][cond]
            rl = d["RL_ens"]["mean"]
            hw = rl5[g][cond]["ci95_halfwidth_t"]
            lines.append(
                f"{g} & {cond} & {f2(rl)}$\\pm${f2(hw)}"
                f" & {f2(d['fixed_c2']['mean'])} & {f2(d['dpp_c2']['mean'])}"
                f" & {f2(d['dpp_buf_fixed']['mean'])} & {f2(d['tuned_v3']['mean'])}"
                f" & {f2(d['fifo']['mean'])} & {f2(d['rl_25']['mean'])} \\\\")
        if g != "pooled":
            lines.append("\\addlinespace[1pt]")
    lines.append("\\midrule")
    lines.append("\\multicolumn{9}{l}{Pooled RL gains: vs DPP-buf / vs Fixed-C2} \\\\")
    for cond in ["A", "B"]:
        d = tm["pooled"][cond]
        rl = d["RL_ens"]["mean"]
        g_dpp = 100.0 * (rl - d["dpp_buf_fixed"]["mean"]) / d["dpp_buf_fixed"]["mean"]
        g_fix = 100.0 * (rl - d["fixed_c2"]["mean"]) / d["fixed_c2"]["mean"]
        hp = holm_p[cond]["comparisons_RLens_vs_baseline"]
        s_dpp = stars(hp["dpp_buf_fixed"]["holm_p_paired_t_m6"])
        s_fix = stars(hp["fixed_c2"]["holm_p_paired_t_m6"])
        lines.append(f"pooled gain & {cond} & {f2(g_dpp)}\\ %{s_dpp} / {f2(g_fix)}\\ %{s_fix} & & & & & & \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}")
    return "\n".join(lines) + "\n"


def tab3(m):
    sw = m["sweeps"]
    s2a = sw["sweep2A_cp_per_variant_controller"]
    s2b = sw["sweep2B_buf_per_variant_controller"]
    s2c = sw["sweep2C_timescale_per_split_cond_controller"]
    par = m["pareto"]["by_controller_cond_pooled_pareto_splits"]
    pil_b = m["pillars"]["pooled_per_controller_by_cond"]["B"]
    out = []
    out.append("% Source: manifest pareto.by_controller_cond_pooled_pareto_splits (pooled")
    out.append("% test_N6+iot+N64 splits), pillars.pooled Cond B (Fixed/DPP-C2 rows), and")
    out.append("% sweeps.sweep2A/2B/2C. buf0 is the manifest infinity-sentinel variant.")
    # Pareto
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append("\\caption{Pareto read-out: reward-shaping variants (fresh/balanced/backfill) and pooled C2 references.}")
    out.append("\\label{tab:pareto_sweeps_a}")
    out.append("\\begin{tabular}{lcccc}")
    out.append("\\toprule")
    out.append("Controller & slaV3 A & slaV3 B & Fresh B & Back B \\\\")
    out.append("\\midrule")
    for name in ["fresh", "balanced", "backfill"]:
        out.append(f"{name} & {f2(par[name]['A']['slaV3_mean'])} & {f2(par[name]['B']['slaV3_mean'])} & {f2(par[name]['B']['freshPillar_mean'])} & {f2(par[name]['B']['backPillar_mean'])} \\\\")
    out.append("\\midrule")
    for key, lab in [("fixed_c2", "Fixed-C2 (pooled ref.)"), ("dpp_c2", "DPP-C2 (pooled ref.)")]:
        out.append(f"{lab} & -- & {f2(pil_b[key]['slaV3_mean'])} & {f2(pil_b[key]['freshPillar_mean'])} & {f2(pil_b[key]['backPillar_mean'])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    # 2A
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append("\\caption{Sweep 2A (Cond B, test\\_N6): uplink delay, loss and lag perturbations.}")
    out.append("\\label{tab:pareto_sweeps_b}")
    out.append("\\begin{tabular}{lcccc}")
    out.append("\\toprule")
    out.append("Variant & PPO ens. & DPP-C2 & Fixed-C2 & DPP-buf \\\\")
    out.append("\\midrule")
    for v, lab in [("delay0", "delay 0 ms"), ("delay100", "delay 100 ms"), ("base", "base (300 ms)"),
                   ("delay500", "delay 500 ms"), ("loss0", "loss 0\\% @base"), ("loss5", "loss 5\\% @base"),
                   ("lag30", "lag 30"), ("lag50", "lag 50")]:
        row = [s2a[v][c]["slaV3_mean"] for c in ["param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed"]]
        out.append(f"{lab} & {f2(row[0])} & {f2(row[1])} & {f2(row[2])} & {f2(row[3])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    # 2B
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append("\\caption{Sweep 2B (Cond B, test\\_N6): edge buffer capacity. buf0 denotes the unlimited variant.}")
    out.append("\\label{tab:pareto_sweeps_c}")
    out.append("\\begin{tabular}{lcccc}")
    out.append("\\toprule")
    out.append("Buffer & PPO ens. & DPP-C2 & Fixed-C2 & DPP-buf \\\\")
    out.append("\\midrule")
    for v, lab in [("buf500", "500"), ("buf1000", "1000"), ("buf2000", "2000"),
                   ("buf4000", "4000"), ("buf0", "$\\infty$ (buf0)")]:
        row = [s2b[v][c]["slaV3_mean"] for c in ["param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed"]]
        out.append(f"{lab} & {f2(row[0])} & {f2(row[1])} & {f2(row[2])} & {f2(row[3])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    # 2C
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append("\\caption{Sweep 2C: iot\\_sensor\\_test timescale rescaling by condition.}")
    out.append("\\label{tab:pareto_sweeps_d}")
    out.append("\\begin{tabular}{llccc}")
    out.append("\\toprule")
    out.append("Timescale & Cond & PPO ens. & Fixed-C2 & DPP-buf \\\\")
    out.append("\\midrule")
    for t, lab in [("iot_sensor_test_1x", "1x"), ("iot_sensor_test_10x", "10x"), ("iot_sensor_test_60x", "60x")]:
        for cond in ["A", "B"]:
            row = [s2c[t][cond][c]["slaV3_mean"] for c in ["param_edge_mlp", "fixed_c2", "dpp_buf_fixed"]]
            out.append(f"{lab} & {cond} & {f2(row[0])} & {f2(row[1])} & {f2(row[2])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def tab4(m):
    s2r = m["sim2real"]
    per = s2r["per_scenario_controller"]
    latj = m["latency_java"]["by_N"]["1000"]
    latl = s2r["latency_per_controller_pooled_all_scenarios_reps"]
    out = []
    out.append("% Source: manifest sim2real.per_scenario_controller (real vs twin means,")
    out.append("% pct_diff_vs_twin_recomputed), latency_java.by_N at N=1000, and")
    out.append("% sim2real.latency_per_controller (means over runs of per-run medians/p99).")
    out.append("% Linux latency: testbed CSV carries no obs median and no parse p99 (n/a).")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append("\\caption{Sim-to-real gap per scenario and controller (mean slaV3).}")
    out.append("\\label{tab:sim2real_latency_a}")
    out.append("\\begin{tabular}{llccc}")
    out.append("\\toprule")
    out.append("Scenario & Controller & Real & Twin & Diff (\\%) \\\\")
    out.append("\\midrule")
    order = ["param_edge_mlp", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "fifo"]
    for scen, slab in [("S1_Ideal", "S1 Ideal"), ("S2_Imperfect_Reconnect", "S2 Reconnect"),
                       ("S3_Compound_Chaos", "S3 Chaos")]:
        for c in order:
            v = per[scen][c]
            out.append(f"{slab} & {c} & {f2(v['real_sla_mean_recomputed'])} & {f2(v['twin_sla_mean_recomputed'])} & {f2(v['pct_diff_vs_twin_recomputed'])} \\\\")
        out.append("\\addlinespace[1pt]")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    # Java N=1000
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append("\\caption{Java decision latency at N=1000 (microseconds), by component.}")
    out.append("\\label{tab:sim2real_latency_b}")
    out.append("\\begin{tabular}{lccc}")
    out.append("\\toprule")
    out.append("Component & median & p95 & p99 \\\\")
    out.append("\\midrule")
    for key, lab in [("a_obs", "a obs"), ("b_forward", "b forward"),
                     ("c_C2alloc", "c C2-alloc"), ("d_MLPalloc", "d MLP-alloc")]:
        d = latj[key]
        out.append(f"{lab} & {f1(d['med_us'])} & {f1(d['p95_us'])} & {f1(d['p99_us'])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    # Linux per-controller
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append("\\caption{Linux (WSL2) per-controller latency summary (microseconds, mean over runs).}")
    out.append("\\label{tab:sim2real_latency_c}")
    out.append("\\begin{tabular}{lccccccc}")
    out.append("\\toprule")
    out.append("Controller & parse med & parse p95 & obs p95 & policy med & policy p99 & alloc med & alloc p99 \\\\")
    out.append("\\midrule")
    linux_order = [("param_edge_mlp (testbed param_edge_ppo)", "PPO"),
                   ("fixed_c2 (testbed fixed_c2)", "Fixed-C2"),
                   ("dpp_c2 (testbed dpp_c2)", "DPP-C2"),
                   ("dpp_buf_fixed (testbed dpp_buf)", "DPP-buf"),
                   ("fifo (testbed fifo)", "FIFO")]
    for key, lab in linux_order:
        d = latl[key]
        out.append(f"{lab} & {f1(d['lat_parse_med_us']['mean'])} & {f1(d['lat_parse_p95_us']['mean'])} & {f1(d['lat_obs_p95_us']['mean'])} & {f1(d['lat_policy_med_us']['mean'])} & {f1(d['lat_policy_p99_us']['mean'])} & {f1(d['lat_alloc_med_us']['mean'])} & {f1(d['lat_alloc_p99_us']['mean'])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def main():
    with open(MANIFEST) as fh:
        m = json.load(fh)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tab1_attribution_ablation.tex").write_text(tab1(m), encoding="utf-8")
    (OUT / "tab2_master_heldout.tex").write_text(tab2(m), encoding="utf-8")
    (OUT / "tab3_pareto_and_sweeps.tex").write_text(tab3(m), encoding="utf-8")
    (OUT / "tab4_sim2real_and_latency.tex").write_text(tab4(m), encoding="utf-8")
    print("generate_tables: 4 tables written")


if __name__ == "__main__":
    main()