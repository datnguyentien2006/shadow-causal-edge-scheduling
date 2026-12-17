"""Phase 6B Step 1A: bilingual (EN/VI) research-report tables.

Single source of truth: paper/verified_metrics_manifest.json (plus, for
tab5 only, the raw SelfTest receipt ml/selftest_p5a.log, parsed at
runtime). No result numbers are copied here: all values, CI half-widths,
percentage gains and stars are recomputed from manifest entries; tab5
model_id/profile/seed are parsed from the manifest hashes.before keys.
Vietnamese wording reuses locked terms from
research_report/terminology_en_vi.json where a locked term exists.
Outputs (per language): research_report/{en,vi}/tables/tab1..tab5*.tex
Booktabs fragments, \\input-ready, ported from paper/scripts/generate_tables.py.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "paper" / "verified_metrics_manifest.json"
TERM_PATH = ROOT / "research_report" / "terminology_en_vi.json"
SELFTEST_LOG = ROOT / "ml" / "selftest_p5a.log"
OUTROOT = ROOT / "research_report"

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


def esc(s):
    return s.replace("_", "\\_")


def load_strings(lang, locked):
    lt = locked
    if lang == "en":
        return {
            "tab1_caption": "Validation attribution (a) and ablation (b). Mean slaV3, lower is better; $\\pm$ is the 95\\% CI half-width over seeds (t). $^{\\dagger}$Single-seed cited value, no CI.",
            "tab1_a": "(a) Attribution", "tab1_b": "(b) Ablation", "condA": "Cond A", "condB": "Cond B",
            "tab2_caption": "Held-out master results by split and condition. RL mean $\\pm$ CI half-width over seeds. Gain vs baseline $b$: $100\\times(\\mathrm{RL}-b)/b$ (\\%); negative means RL slaV3 is lower (better) than $b$, for $b\\in\\{$DPP-buf, Fixed-C2$\\}$. Stars (pooled rows only) from pooled Holm paired-t $p$-values (m=6 family): *** $p<0.001$, ** $p<0.01$, * $p<0.05$.",
            "tab2_split": "Split", "tab2_cond": "Cond", "tab2_gain_head": "Pooled RL gains: vs DPP-buf / vs Fixed-C2", "tab2_gain_row": "pooled gain",
            "tab3a_caption": "Pareto read-out: reward-shaping variants (fresh/balanced/backfill) and pooled C2 references.",
            "tab3a_ctrl": "Controller", "tab3a_freshB": "Fresh B", "tab3a_backB": "Back B",
            "tab3b_caption": "Sweep 2A (Cond B, test\\_N6): uplink delay, loss and lag perturbations.",
            "tab3_variant": "Variant", "tab3_buffer": "Buffer",
            "tab3c_caption": "Sweep 2B (Cond B, test\\_N6): edge buffer capacity. buf0 denotes the unlimited variant.",
            "tab3d_caption": "Sweep 2C: iot\\_sensor\\_test timescale rescaling by condition.",
            "tab3_timescale": "Timescale",
            "tab4a_caption": "Sim-to-real gap per scenario and controller (mean slaV3).",
            "tab4_scenario": "Scenario", "tab4_ctrl": "Controller",
            "tab4_real": "Real", "tab4_twin": "Twin", "tab4_diff": "Diff (\\%)",
            "tab4b_caption": "Java decision latency at N=1000 (microseconds), by component.",
            "tab4_comp": "Component", "tab4_median": "median",
            "tab4c_caption": "Linux (WSL2) per-controller latency summary (microseconds, mean over runs).",
            "tab4_parse_med": "parse med", "tab4_parse_p95": "parse p95", "tab4_obs_p95": "obs p95",
            "tab4_policy_med": "policy med", "tab4_policy_p99": "policy p99",
            "tab4_alloc_med": "alloc med", "tab4_alloc_p99": "alloc p99",
            "tab5_caption_pat": "Frozen models registry ({n} JSON models). SHA-256 checksums from manifest hashes.before; SelfTest Part H receipt (ml/selftest\\_p5a.log): all 11 max\\_abs\\_diff < 2e-7 (computed max {mx}).",
            "tab5_model": "Model ID", "tab5_profile": "Profile", "tab5_seed": "Seed", "tab5_hash": "SHA-256",
            "ppo_ens": "PPO ens.",
        }
    condB_l = lt.get("condition B (imperfect)", "điều kiện B (không hoàn hảo)")
    return {
        "tab1_caption": "Quy công trên tập thẩm định (a) và " + lt.get("ablation", "phép loại bỏ thành phần (ablation)") + " (b). slaV3 trung bình, thấp hơn là tốt hơn; $\\pm$ là nửa độ rộng khoảng tin cậy 95\\% trên các seed (t). $^{\\dagger}$Giá trị đơn seed đã trích dẫn, không có khoảng tin cậy.",
        "tab1_a": "(a) Quy công trên tập thẩm định",
        "tab1_b": "(b) " + lt.get("ablation", "phép loại bỏ thành phần (ablation)").capitalize(),
        "condA": "Điều kiện A", "condB": "Điều kiện B",
        "tab2_caption": "Kết quả chính trên các tập giữ lại theo tập chia và điều kiện. RL trung bình $\\pm$ nửa độ rộng khoảng tin cậy trên các seed. Lợi so với cơ sở $b$: $100\\times(\\mathrm{RL}-b)/b$ (\\%); âm nghĩa là slaV3 của RL thấp hơn (tốt hơn) $b$, với $b\\in\\{$DPP-buf, Fixed-C2$\\}$. Sao (chỉ hàng gộp) từ $p$-value Holm của kiểm định t ghép cặp trên tập gộp (họ m=6): *** $p<0,001$, ** $p<0.01$, * $p<0.05$.",
        "tab2_split": "Tập chia", "tab2_cond": "Điều kiện",
        "tab2_gain_head": "Lợi gộp của RL: so với DPP-buf / so với Fixed-C2", "tab2_gain_row": "lợi gộp",
        "tab3a_caption": "Đọc biên Pareto: các biến thể định hình phần thưởng (fresh/balanced/backfill) và tham chiếu C2 gộp.",
        "tab3a_ctrl": "Bộ điều khiển", "tab3a_freshB": "Mới B", "tab3a_backB": "Tồn đọng B",
        "tab3b_caption": "Quét 2A (điều kiện B, test\\_N6): nhiễu độ trễ đường lên, mất gói và lag.",
        "tab3_variant": "Biến thể", "tab3_buffer": "Bộ đệm",
        "tab3c_caption": "Quét 2B (điều kiện B, test\\_N6): " + lt.get("buffer capacity", "dung lượng bộ đệm") + " biên; buf0 là biến thể không giới hạn (" + lt.get("bufferbloat", "bufferbloat (phình bộ đệm)") + ").",
        "tab3d_caption": "Quét 2C: đổi thang thời gian iot\\_sensor\\_test theo điều kiện.",
        "tab3_timescale": "Thang thời gian",
        "tab4a_caption": "Khoảng cách " + lt.get("Sim-to-Real gap", "Sim-to-Real") + " theo kịch bản và bộ điều khiển (slaV3 trung bình).",
        "tab4_scenario": "Kịch bản", "tab4_ctrl": "Bộ điều khiển",
        "tab4_real": "Thực tế", "tab4_twin": "Twin", "tab4_diff": "Chênh lệch (\\%)",
        "tab4b_caption": "Độ trễ quyết định Java tại N=1000 (micro giây), theo thành phần.",
        "tab4_comp": "Thành phần", "tab4_median": lt.get("median", "trung vị"),
        "tab4c_caption": "Tóm tắt độ trễ Linux (WSL2) theo bộ điều khiển (micro giây, trung bình trên các lần chạy).",
        "tab4_parse_med": "parse " + lt.get("median", "trung vị"), "tab4_parse_p95": "parse p95", "tab4_obs_p95": "obs p95",
        "tab4_policy_med": "policy " + lt.get("median", "trung vị"), "tab4_policy_p99": "policy p99",
        "tab4_alloc_med": "alloc " + lt.get("median", "trung vị"), "tab4_alloc_p99": "alloc p99",
        "tab5_caption_pat": "Danh mục mô hình đóng băng ({n} mô hình JSON). " + lt.get("SHA-256 checksum", "tổng kiểm SHA-256") + " từ hashes.before trong manifest; biên nhận SelfTest Part H (ml/selftest\\_p5a.log): cả 11 max\\_abs\\_diff < 2e-7 (giá trị lớn nhất tính được {mx}).",
        "tab5_model": "ID mô hình", "tab5_profile": "Hồ sơ", "tab5_seed": "Seed", "tab5_hash": "SHA-256",
        "ppo_ens": "PPO ens.",
    }


def tab1(m, S, lang):
    val = m["validation"]["controllers_cond_mean_slaV3_and_pillars"]
    rl_seeds = m["validation"]["RL_per_seed_cond_mean_slaV3"]
    abl = m["ablation"]["variants"]
    noc2 = m["ablation"]["NoC2_cites"]["A3_s101_NoC2_sweep3"]
    rl_hw = {c: ci_halfwidth([rl_seeds[s][c] for s in sorted(rl_seeds)]) for c in "AB"}
    L = []
    L.append("% Source: manifest validation.controllers_cond_mean_slaV3_and_pillars +")
    L.append("% RL_per_seed_cond_mean_slaV3 (Param-Edge-PPO CI: t half-width over 5 seeds).")
    L.append("% Ablation CIs: t half-width over 3 seeds (per_seed_slaV3_mean).")
    L.append("% NoC2 row: cited single-seed result (A3 s101, sweep3), no CI available.")
    L.append("\\begin{table}[t]")
    L.append("\\centering")
    L.append(f"\\caption{{{S['tab1_caption']}}}")
    L.append("\\label{tab:attribution_ablation}")
    L.append("\\begin{tabular}{lcc}")
    L.append("\\toprule")
    L.append(f"{S['tab1_a']} & {S['condA']} & {S['condB']} \\\\")
    L.append("\\midrule")
    for key, lab in [("DPP-buf-fixed", "DPP-buf-fixed"), ("Fixed-C2", "Fixed-C2"), ("DPP-C2", "DPP-C2"), ("Tuned-C2", "Tuned-C2")]:
        L.append(f"{lab} & {f2(val[key]['A']['slaV3_mean'])} & {f2(val[key]['B']['slaV3_mean'])} \\\\")
    L.append(f"Param-Edge-PPO (5-seed) & {f2(val['RL_ens5best']['A']['slaV3_mean'])} $\\pm$ {f2(rl_hw['A'])} & {f2(val['RL_ens5best']['B']['slaV3_mean'])} $\\pm$ {f2(rl_hw['B'])} \\\\")
    L.append("\\midrule")
    L.append(f"{S['tab1_b']} & {S['condA']} & {S['condB']} \\\\")
    L.append("\\midrule")
    L.append(f"Full (5-seed) & {f2(val['RL_ens5best']['A']['slaV3_mean'])} $\\pm$ {f2(rl_hw['A'])} & {f2(val['RL_ens5best']['B']['slaV3_mean'])} $\\pm$ {f2(rl_hw['B'])} \\\\")
    for name in ["NoHist", "NoOutage", "NoOccObs", "MetaPPO6"]:
        v = abl[name]
        pa = [v["per_seed_slaV3_mean"][s]["A"] for s in sorted(v["per_seed_slaV3_mean"])]
        pb = [v["per_seed_slaV3_mean"][s]["B"] for s in sorted(v["per_seed_slaV3_mean"])]
        L.append(f"{name} (3-seed) & {f2(v['mean3_slaV3']['A'])} $\\pm$ {f2(ci_halfwidth(pa))} & {f2(v['mean3_slaV3']['B'])} $\\pm$ {f2(ci_halfwidth(pb))} \\\\")
    L.append(f"NoC2 (cited s101)$^\\dagger$ & {f2(noc2['A'])} & {f2(noc2['B'])} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("% $^\\dagger$single-seed cited value, no confidence interval (CI).")
    L.append("\\end{table}")
    return "\n".join(L) + "\n"


def tab2(m, S, lang):
    tm = m["test_master"]["by_group_cond_controller_mean_slaV3"]
    rl5 = m["test_master"]["RL_5seed_per_group_cond"]
    holm_p = m["test_master"]["holm_pooled_per_cond"]
    groups = ["test_N6", "crossnode", "ghent", "iot", "N64", "N100", "pooled"]
    L = []
    L.append("% Source: manifest test_master.by_group_cond_controller_mean_slaV3 +")
    L.append("% RL_5seed_per_group_cond (ci95_halfwidth_t) + holm_pooled_per_cond.")
    L.append("% Gain sign: delta_vs_b = 100*(RLens - b)/b for b in {DPP-buf, Fixed-C2};")
    L.append("% negative means RL ensemble slaV3 is lower (better) than the baseline b.")
    L.append("% Stars (pooled rows only) from pooled Holm paired-t p-values (m=6 family):")
    L.append("% vs DPP-buf and vs Fixed-C2 respectively; *** p<0.001, ** p<0.01, * p<0.05.")
    L.append("\\begin{table*}[t]")
    L.append("\\centering")
    L.append(f"\\caption{{{S['tab2_caption']}}}")
    L.append("\\label{tab:master_heldout}")
    L.append("\\begin{tabular}{llc@{}c@{}c@{}cccc}")
    L.append("\\toprule")
    L.append(f"{S['tab2_split']} & {S['tab2_cond']} & RL (5-seed) & Fixed-C2 & DPP-C2 & DPP-buf & tuned\\_v3 & FIFO & RL-25 \\\\")
    L.append("\\midrule")
    for g in groups:
        for cond in ["A", "B"]:
            d = tm[g][cond]
            rl = d["RL_ens"]["mean"]
            hw = rl5[g][cond]["ci95_halfwidth_t"]
            L.append(f"{esc(g)} & {cond} & {f2(rl)}$\\pm${f2(hw)} & {f2(d['fixed_c2']['mean'])} & {f2(d['dpp_c2']['mean'])} & {f2(d['dpp_buf_fixed']['mean'])} & {f2(d['tuned_v3']['mean'])} & {f2(d['fifo']['mean'])} & {f2(d['rl_25']['mean'])} \\\\")
        if g != "pooled":
            L.append("\\addlinespace[1pt]")
    L.append("\\midrule")
    L.append(f"\\multicolumn{{9}}{{l}}{{{S['tab2_gain_head']}}} \\\\")
    for cond in ["A", "B"]:
        d = tm["pooled"][cond]
        rl = d["RL_ens"]["mean"]
        g_dpp = 100.0 * (rl - d["dpp_buf_fixed"]["mean"]) / d["dpp_buf_fixed"]["mean"]
        g_fix = 100.0 * (rl - d["fixed_c2"]["mean"]) / d["fixed_c2"]["mean"]
        hp = holm_p[cond]["comparisons_RLens_vs_baseline"]
        s_dpp = stars(hp["dpp_buf_fixed"]["holm_p_paired_t_m6"])
        s_fix = stars(hp["fixed_c2"]["holm_p_paired_t_m6"])
        L.append(f"{S['tab2_gain_row']} & {cond} & {f2(g_dpp)}\\ %{s_dpp} / {f2(g_fix)}\\ %{s_fix} & & & & & & \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("\\end{table*}")
    return "\n".join(L) + "\n"


def tab3(m, S, lang):
    sw = m["sweeps"]
    s2a = sw["sweep2A_cp_per_variant_controller"]
    s2b = sw["sweep2B_buf_per_variant_controller"]
    s2c = sw["sweep2C_timescale_per_split_cond_controller"]
    par = m["pareto"]["by_controller_cond_pooled_pareto_splits"]
    pil_b = m["pillars"]["pooled_per_controller_by_cond"]["B"]
    vi = lang == "vi"
    mlp2000 = s2b["buf2000"]["param_edge_mlp"]["slaV3_mean"]
    mlpinf = s2b["buf0"]["param_edge_mlp"]["slaV3_mean"]
    out = []
    out.append("% Source: manifest pareto.by_controller_cond_pooled_pareto_splits (pooled")
    out.append("% test_N6+iot+N64 splits), pillars.pooled Cond B (Fixed/DPP-C2 rows), and")
    out.append("% sweeps.sweep2A/2B/2C. buf0 is the manifest infinity-sentinel variant.")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append(f"\\caption{{{S['tab3a_caption']}}}")
    out.append("\\label{tab:pareto_sweeps}")
    out.append("\\begin{tabular}{lcccc}")
    out.append("\\toprule")
    slaA = "slaV3 A"; slaB = "slaV3 B"
    out.append(f"{S['tab3a_ctrl']} & {slaA} & {slaB} & {S['tab3a_freshB']} & {S['tab3a_backB']} \\\\")
    out.append("\\midrule")
    for name in ["fresh", "balanced", "backfill"]:
        out.append(f"{name} & {f2(par[name]['A']['slaV3_mean'])} & {f2(par[name]['B']['slaV3_mean'])} & {f2(par[name]['B']['freshPillar_mean'])} & {f2(par[name]['B']['backPillar_mean'])} \\\\")
    out.append("\\midrule")
    for key, lab in [("fixed_c2", "Fixed-C2 (pooled ref.)" if not vi else "Fixed-C2 (gộp)"), ("dpp_c2", "DPP-C2 (pooled ref.)" if not vi else "DPP-C2 (gộp)")]:
        out.append(f"{lab} & -- & {f2(pil_b[key]['slaV3_mean'])} & {f2(pil_b[key]['freshPillar_mean'])} & {f2(pil_b[key]['backPillar_mean'])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append(f"\\caption{{{S['tab3b_caption']}}}")
    out.append("\\label{tab:pareto_sweeps_b}")
    out.append("\\begin{tabular}{lcccc}")
    out.append("\\toprule")
    out.append(f"{S['tab3_variant']} & {S['ppo_ens']} & DPP-C2 & Fixed-C2 & DPP-buf \\\\")
    out.append("\\midrule")
    if vi:
        rows2a = [("delay0", "độ trễ 0 ms"), ("delay100", "độ trễ 100 ms"), ("base", "cơ sở (300 ms)"), ("delay500", "độ trễ 500 ms"), ("loss0", "mất 0\\% @cơ sở"), ("loss5", "mất 5\\% @cơ sở"), ("lag30", "lag 30"), ("lag50", "lag 50")]
    else:
        rows2a = [("delay0", "delay 0 ms"), ("delay100", "delay 100 ms"), ("base", "base (300 ms)"), ("delay500", "delay 500 ms"), ("loss0", "loss 0\\% @base"), ("loss5", "loss 5\\% @base"), ("lag30", "lag 30"), ("lag50", "lag 50")]
    for v, lab in rows2a:
        row = [s2a[v][c]["slaV3_mean"] for c in ["param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed"]]
        out.append(f"{lab} & {f2(row[0])} & {f2(row[1])} & {f2(row[2])} & {f2(row[3])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append(f"\\caption{{{S['tab3c_caption']}}}")
    out.append("\\label{tab:pareto_sweeps_c}")
    out.append("\\begin{tabular}{lcccc}")
    out.append("\\toprule")
    out.append(f"{S['tab3_buffer']} & {S['ppo_ens']} & DPP-C2 & Fixed-C2 & DPP-buf \\\\")
    out.append("\\midrule")
    for v, lab in [("buf500", "500"), ("buf1000", "1000"), ("buf2000", "2000"), ("buf4000", "4000"), ("buf0", "$\\infty$ (buf0)")]:
        row = [s2b[v][c]["slaV3_mean"] for c in ["param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed"]]
        out.append(f"{lab} & {f2(row[0])} & {f2(row[1])} & {f2(row[2])} & {f2(row[3])} \\\\")
    out.append("\\midrule")
    note = (f"PPO ens. min @2000 ({f2(mlp2000)}) vs $\\infty$ ({f2(mlpinf)}); bufferbloat at unlimited capacity."
            if not vi else
            f"PPO ens. nhỏ nhất @2000 ({f2(mlp2000)}) so với $\\infty$ ({f2(mlpinf)}); bufferbloat (phình bộ đệm) ở dung lượng không giới hạn.")
    out.append(f"\\multicolumn{{5}}{{l}}{{\\footnotesize {note}}} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append(f"\\caption{{{S['tab3d_caption']}}}")
    out.append("\\label{tab:pareto_sweeps_d}")
    out.append("\\begin{tabular}{llccc}")
    out.append("\\toprule")
    cond_hdr = "Cond" if not vi else "Điều kiện"
    out.append(f"{S['tab3_timescale']} & {cond_hdr} & {S['ppo_ens']} & Fixed-C2 & DPP-buf \\\\")
    out.append("\\midrule")
    for t, lab in [("iot_sensor_test_1x", "1x"), ("iot_sensor_test_10x", "10x"), ("iot_sensor_test_60x", "60x")]:
        for cond in ["A", "B"]:
            row = [s2c[t][cond][c]["slaV3_mean"] for c in ["param_edge_mlp", "fixed_c2", "dpp_buf_fixed"]]
            out.append(f"{lab} & {cond} & {f2(row[0])} & {f2(row[1])} & {f2(row[2])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def tab4(m, S, lang):
    s2r = m["sim2real"]
    per = s2r["per_scenario_controller"]
    latj = m["latency_java"]["by_N"]["1000"]
    latl = s2r["latency_per_controller_pooled_all_scenarios_reps"]
    vi = lang == "vi"
    out = []
    out.append("% Source: manifest sim2real.per_scenario_controller (real vs twin means,")
    out.append("% pct_diff_vs_twin_recomputed), latency_java.by_N at N=1000, and")
    out.append("% sim2real.latency_per_controller (means over runs of per-run medians/p99).")
    out.append("% Linux latency: testbed CSV carries no obs median and no parse p99 (n/a).")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append(f"\\caption{{{S['tab4a_caption']}}}")
    out.append("\\label{tab:sim2real_latency}")
    out.append("\\begin{tabular}{llccc}")
    out.append("\\toprule")
    out.append(f"{S['tab4_scenario']} & {S['tab4_ctrl']} & {S['tab4_real']} & {S['tab4_twin']} & {S['tab4_diff']} \\\\")
    out.append("\\midrule")
    order = ["param_edge_mlp", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "fifo"]
    if vi:
        scen_rows = [("S1_Ideal", "S1 Lý tưởng"), ("S2_Imperfect_Reconnect", "S2 Kết nối lại"), ("S3_Compound_Chaos", "S3 Hỗn loạn")]
    else:
        scen_rows = [("S1_Ideal", "S1 Ideal"), ("S2_Imperfect_Reconnect", "S2 Reconnect"), ("S3_Compound_Chaos", "S3 Chaos")]
    for scen, slab in scen_rows:
        for c in order:
            v = per[scen][c]
            out.append(f"{slab} & {esc(c)} & {f2(v['real_sla_mean_recomputed'])} & {f2(v['twin_sla_mean_recomputed'])} & {f2(v['pct_diff_vs_twin_recomputed'])} \\\\")
        out.append("\\addlinespace[1pt]")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append(f"\\caption{{{S['tab4b_caption']}}}")
    out.append("\\label{tab:sim2real_latency_b}")
    out.append("\\begin{tabular}{lccc}")
    out.append("\\toprule")
    out.append(f"{S['tab4_comp']} & {S['tab4_median']} & p95 & p99 \\\\")
    out.append("\\midrule")
    for key, lab in [("a_obs", "a obs"), ("b_forward", "b forward"), ("c_C2alloc", "c C2-alloc"), ("d_MLPalloc", "d MLP-alloc")]:
        d = latj[key]
        out.append(f"{lab} & {f1(d['med_us'])} & {f1(d['p95_us'])} & {f1(d['p99_us'])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    out.append("\\begin{table}[t]")
    out.append("\\centering")
    out.append(f"\\caption{{{S['tab4c_caption']}}}")
    out.append("\\label{tab:sim2real_latency_c}")
    out.append("\\begin{tabular}{lccccccc}")
    out.append("\\toprule")
    out.append(f"{S['tab4_ctrl']} & {S['tab4_parse_med']} & {S['tab4_parse_p95']} & {S['tab4_obs_p95']} & {S['tab4_policy_med']} & {S['tab4_policy_p99']} & {S['tab4_alloc_med']} & {S['tab4_alloc_p99']} \\\\")
    out.append("\\midrule")
    linux_order = [("param_edge_mlp (testbed param_edge_ppo)", "PPO"), ("fixed_c2 (testbed fixed_c2)", "Fixed-C2"), ("dpp_c2 (testbed dpp_c2)", "DPP-C2"), ("dpp_buf_fixed (testbed dpp_buf)", "DPP-buf"), ("fifo (testbed fifo)", "FIFO")]
    for key, lab in linux_order:
        d = latl[key]
        out.append(f"{lab} & {f1(d['lat_parse_med_us']['mean'])} & {f1(d['lat_parse_p95_us']['mean'])} & {f1(d['lat_obs_p95_us']['mean'])} & {f1(d['lat_policy_med_us']['mean'])} & {f1(d['lat_policy_p99_us']['mean'])} & {f1(d['lat_alloc_med_us']['mean'])} & {f1(d['lat_alloc_p99_us']['mean'])} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append("\\end{table}")
    return "\n".join(out) + "\n"


def selftest_part_h():
    text = None
    for enc in ("utf-16", "utf-8"):
        try:
            text = SELFTEST_LOG.read_text(encoding=enc)
            if "H model" in text:
                break
        except Exception:
            text = None
    assert text and "H model" in text, f"SelfTest Part H receipt not found in {SELFTEST_LOG}"
    found = {}
    for model, val in re.findall(r"H model (\S+) max_abs_diff=([0-9.eE+-]+)", text):
        found[model] = float(val)
    assert found, "no SelfTest Part H lines parsed"
    return found


def tab5(m, S, lang):
    before = m["hashes"]["before"]
    assert len(before) == 11, f"expected 11 frozen models, got {len(before)}"
    receipt = selftest_part_h()
    assert set(receipt) == {k[:-5] for k in before}, (sorted(receipt), sorted(before))
    mx = max(receipt.values())
    assert mx < 2e-7, f"SelfTest Part H max {mx} not < 2e-7"
    L = []
    L.append("% Source: manifest hashes.before (SHA-256) + ml/selftest_p5a.log Part H receipt.")
    L.append(f"% SelfTest Part H computed max_abs_diff = {mx:.6e} (< 2e-7), n={len(receipt)} models.")
    for model in sorted(receipt):
        L.append(f"% [SelfTest] H model {model} max_abs_diff={receipt[model]:.16e}")
    L.append("\\begin{table*}[t]")
    L.append("\\centering")
    mx_str = f"{mx:.3e}".replace(".", ",") if lang == "vi" else f"{mx:.3e}"
    L.append(f"\\caption{{{S['tab5_caption_pat'].format(n=len(before), mx=mx_str)}}}")
    L.append("\\label{tab:frozen_models_registry}")
    L.append("\\begin{tabular}{llcl}")
    L.append("\\toprule")
    L.append(f"{S['tab5_model']} & {S['tab5_profile']} & {S['tab5_seed']} & {S['tab5_hash']} \\\\")
    L.append("\\midrule")
    pat = re.compile(r"^param_edge_(.+)_s(\d+)\.json$")
    for fname, h in before.items():
        mm = pat.match(fname)
        assert mm, fname
        profile, seed = mm.group(1), mm.group(2)
        model_id = fname[:-5]
        L.append(f"{esc(model_id)} & {esc(profile)} & {seed} & {{\\scriptsize\\ttfamily {h}}} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("\\end{table*}")
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(MANIFEST, encoding="utf-8") as fh:
        m = json.load(fh)
    with open(TERM_PATH, encoding="utf-8") as fh:
        term = json.load(fh)
    locked = term.get("locked_terms", {})
    assert locked, "terminology_en_vi.json has no locked_terms"
    for lang in ["en", "vi"]:
        S = load_strings(lang, locked)
        outdir = OUTROOT / lang / "tables"
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / f"tab1_attribution_ablation_{lang}.tex").write_text(tab1(m, S, lang), encoding="utf-8")
        (outdir / f"tab2_master_heldout_{lang}.tex").write_text(tab2(m, S, lang), encoding="utf-8")
        (outdir / f"tab3_pareto_and_sweeps_{lang}.tex").write_text(tab3(m, S, lang), encoding="utf-8")
        (outdir / f"tab4_sim2real_and_latency_{lang}.tex").write_text(tab4(m, S, lang), encoding="utf-8")
        (outdir / f"tab5_frozen_models_registry_{lang}.tex").write_text(tab5(m, S, lang), encoding="utf-8")
        print(f"wrote {lang} tables: tab1_attribution_ablation_{lang}.tex tab2_master_heldout_{lang}.tex tab3_pareto_and_sweeps_{lang}.tex tab4_sim2real_and_latency_{lang}.tex tab5_frozen_models_registry_{lang}.tex")
    print("generate_bilingual_tables: 10 tables written")


if __name__ == "__main__":
    main()