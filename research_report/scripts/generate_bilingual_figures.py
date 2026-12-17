"""Phase 6B Step 1A: bilingual (EN/VI) research-report figures.

Single source of truth: paper/verified_metrics_manifest.json plus the raw
CSVs already used by paper/scripts/generate_figures.py (fig4 pareto/test
twin, fig6 audit, fig7 testbed/twin-mirror). No result numbers are copied
here: every plotted value and annotation is recomputed from the manifest
or those CSVs at runtime. Vietnamese wording reuses locked terms from
research_report/terminology_en_vi.json where a locked term exists.
Style: DejaVu Serif, pdf/ps fonttype 42, width 6.3 in, Okabe-Ito palette.
Outputs: research_report/{en,vi}/figures/<name>_<lang>.pdf and
research_report/{en,vi}/figures/png/<name>_<lang>.png (300 dpi).
Missing-glyph/font warnings during savefig are captured and asserted = 0.
"""
import csv
import json
import logging
import math
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "paper" / "verified_metrics_manifest.json"
TERM_PATH = ROOT / "research_report" / "terminology_en_vi.json"
AUDIT_CSV = ROOT / "results" / "p5a" / "java_vs_twin_audit.csv"
PARETO_CSV = ROOT / "results" / "p5a" / "pareto_results_twin.csv"
TEST_TWIN_CSV = ROOT / "results" / "p5a" / "test_results_twin.csv"
TESTBED_CSV = ROOT / "results" / "p5b" / "testbed_results.csv"
TWIN_MIRROR_CSV = ROOT / "results" / "p5b" / "twin_mirror_results.csv"
FIGROOT = ROOT / "research_report"

OK = {
    "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00",
    "purple": "#CC79A7", "black": "#000000", "grey": "#7F7F7F",
}
CTRL_COLOR = {
    "RL_ens": OK["blue"], "RL_ens5best": OK["blue"], "param_edge_mlp": OK["blue"],
    "fixed_c2": OK["green"], "Fixed-C2": OK["green"],
    "dpp_c2": OK["orange"], "DPP-C2": OK["orange"],
    "dpp_buf_fixed": OK["vermillion"], "DPP-buf-fixed": OK["vermillion"],
    "DPP": OK["vermillion"],
    "tuned_v3": OK["sky"], "Tuned-C2": OK["sky"],
    "fifo": "#999999", "rl_25": OK["purple"],
}
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
FONT_WARNINGS = []


def ci_halfwidth(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return T_CRIT[n - 1] * math.sqrt(var) / math.sqrt(n)


def load_strings(lang, locked):
    lt = locked
    def cap(s):
        return s[:1].upper() + s[1:] if s else s
    if lang == "en":
        return {
            "condA": "Condition A", "condB": "Condition B",
            "condA_long": "Condition A (ideal)", "condB_long": "Condition B (imperfect)",
            "fig1_edge_title": "Edge nodes  $E_1,\\dots,E_N$  (finite buffers)",
            "fig1_edge_sub": "$Q^{f}$ fresh queue, $Q^{b}$ backlog queue per edge",
            "fig1_up_title": "Imperfect uplink (per edge)",
            "fig1_up_l1": "300 ms delay  $\\cdot$  2% loss  $\\cdot$  blind-down",
            "fig1_up_l2": "grants unseen in transit",
            "fig1_up_l3": "telemetry up: queues / heads / link history",
            "fig1_center_title": "Center controller (two-tier)",
            "fig1_center_sub": "shadow-causal telemetry: observed past only",
            "fig1_center_l1": "Upper: Fixed-C2  $\\cdot$  DPP-C2  $\\cdot$  Param-Edge-PPO",
            "fig1_center_l2": "Lower tier: C2 dispatcher (grant allocation)",
            "fig1_sink_title": "Sink ingest + brownout shedding",
            "fig1_sink_l1": "delivered fresh / backlog; DC brownout may shed at sink",
            "fig1_a1": "offered load", "fig1_a2": "telemetry", "fig1_a3": "deliveries", "fig1_a4": "grants",
            "fig1_f1": "No future / hidden simulator state is observed.",
            "fig1_f2": "Closed loop per control tick; grants act after uplink delay/loss.",
            "ylabel_mean_lower": "mean slaV3 (lower is better)",
            "fig2a_title": "(a) Validation attribution",
            "fig2b_title": "(b) Ablation (95% CI)",
            "full5": "Full\n(5-seed)", "noc2_single": "cited (A3), single-seed\nno CI",
            "fig3a_title": "(a) Condition B (imperfect)", "fig3b_title": "(b) Condition A (ideal)",
            "fig3_ann_head": "Fixed-C2 vs DPP-buf (Cond B):",
            "rl_ens_label": "ParamEdgePPO ens.",
            "fig4a_title": "(a) Five-pillar anatomy (Cond B)",
            "fig4a_ylabel": "pillar sum (Cond B, pooled)",
            "fig4b_title": "(b) Pareto read-out (Cond B)",
            "fig4b_xlabel": "Back + Undelivered pillar (Cond B)",
            "fig4b_ylabel": "Fresh pillar (Cond B)",
            "p_fresh": "Fresh", "p_back": "Backlog (back)", "p_off": "PLR offline",
            "p_on": "PLR online", "p_undel": "Undelivered",
            "prof_fresh": "Fresh", "prof_bal": "Balanced", "prof_back": "Backfill",
            "fig5a_title": "(a) Sweep 2A: delay / loss / lag",
            "fig5a_xlabel": "uplink delay (ms)", "fig5a_ylabel": "mean slaV3 (Cond B, test_N6)",
            "fig5_lag_note": "lag30 / lag50 coincide with base\n(300 ms): no measurable change.",
            "loss0": "loss 0%", "loss5": "loss 5%",
            "fig5b_title": "(b) Sweep 2B: buffer",
            "fig5b_xlabel": "buffer capacity", "fig5b_ylabel": "mean slaV3",
            "fig5b_ann_pat": "PPO min @2000 ({a})\nvs $\\infty$ ({b})",
            "fig5c_title": "(c) Sweep 2C: iot timescale",
            "fig5c_xlabel": "", "fig5c_ylabel": "mean slaV3",
            "fig6a_title": "(a) Java latency vs N",
            "fig6a_xlabel": "nodes N (log scale)", "fig6a_ylabel": "latency ($\\mu$s, log)",
            "fig6_budget": "500 ms budget", "fig6_med": "med", "fig6_p99": "p99",
            "fig6b_title_pat": "(b) Java vs twin ({n} pts)",
            "fig6_twin": "twin slaV3", "fig6_java": "Java slaV3",
            "fig6_outlier": "ep017 outlier",
            "fig6_ann_l2_pat": "mean |pct| = {v}%",
            "fig6_ann_l3_pat": "argmin {p}% ({a}/{t}; ens. {e}%)",
            "fig7_scen": {"S1_Ideal": "S1 Ideal", "S2_Imperfect_Reconnect": "S2 Imperfect reconnect",
                          "S3_Compound_Chaos": "S3 Compound chaos"},
            "fig7_real": "real (WSL2)", "fig7_twin": "twin",
            "fig7_head_pat": "(a) Sim-to-real per scenario ({n} pairs)\n$\\rho$ = {rho}, $\\tau$ = {tau}, argmin {a}/{t}; red = real, blue = twin",
            "fig7_ylabel": "mean slaV3",
            "fig7b_title": "(b) Linux latency (parse p99/obs med: n/a)",
            "fig7b_xlabel": "controller (testbed, WSL2 Ubuntu)",
            "fig7b_ylabel": "latency ($\\mu$s, log)",
            "lat_parse_med": "parse med", "lat_policy_med": "policy med", "lat_alloc_med": "alloc med",
            "lat_policy_p99": "policy p99", "lat_alloc_p99": "alloc p99",
            "lat_obs_p95": "obs p95 (marker)", "lat_parse_p95": "parse p95 (x)",
        }
    condA_l = lt.get("condition A (ideal)", "điều kiện A (lý tưởng)")
    condB_l = lt.get("condition B (imperfect)", "điều kiện B (không hoàn hảo)")
    return {
        "condA": "Điều kiện A", "condB": "Điều kiện B",
        "condA_long": cap(condA_l), "condB_long": cap(condB_l),
        "fig1_edge_title": "Các " + lt.get("edge node", "nút biên") + "  $E_1,\\dots,E_N$  (" + lt.get("finite edge buffer", "bộ đệm biên hữu hạn") + ")",
        "fig1_edge_sub": "$Q^{f}$ hàng đợi mới, $Q^{b}$ hàng đợi tồn đọng theo từng nút biên",
        "fig1_up_title": lt.get("imperfect control plane", "mặt phẳng điều khiển không hoàn hảo").capitalize(),
        "fig1_up_l1": "300 ms độ trễ  $\\cdot$  2% mất gói  $\\cdot$  " + lt.get("blind-when-down", "mù khi đường truyền xuống"),
        "fig1_up_l2": "token cấp phát không nhìn thấy khi đang truyền",
        "fig1_up_l3": "telemetry đi lên: hàng đợi / đầu hàng / lịch sử liên kết",
        "fig1_center_title": "Bộ điều khiển trung tâm (hai tầng)",
        "fig1_center_sub": lt.get("shadow-causal telemetry", "telemetry nhân quả bóng") + ": chỉ quá khứ quan sát được",
        "fig1_center_l1": "Tầng trên: Fixed-C2  $\\cdot$  DPP-C2  $\\cdot$  Param-Edge-PPO",
        "fig1_center_l2": "Tầng dưới: bộ điều phối C2 (cấp phát grant)",
        "fig1_sink_title": "Tiếp nhận tại điểm thu + rớt khi " + lt.get("DC brownout", "sụt nguồn DC (brownout)"),
        "fig1_sink_l1": "gói mới/tồn đọng đã giao; sụt nguồn DC có thể rớt tại điểm thu",
        "fig1_a1": "tải cung cấp", "fig1_a2": "telemetry", "fig1_a3": "gói được giao", "fig1_a4": "grant",
        "fig1_f1": "Không quan sát trạng thái tương lai / ẩn của trình mô phỏng.",
        "fig1_f2": "Vòng kín theo tick điều khiển; grant hiệu lực sau độ trễ/mất gói đường lên.",
        "ylabel_mean_lower": "slaV3 trung bình (thấp hơn là tốt hơn)",
        "fig2a_title": "(a) Quy công thẩm định",
        "fig2b_title": "(b) Loại bỏ thành phần",
        "full5": "Full\n(5 seed)", "noc2_single": "trích dẫn (A3), một seed\nkhông CI",
        "fig3a_title": "(a) " + cap(condB_l), "fig3b_title": "(b) " + cap(condA_l),
        "fig3_ann_head": "Fixed-C2 so với DPP-buf (điều kiện B):",
        "rl_ens_label": "ParamEdgePPO ens.",
        "fig4a_title": "(a) Năm trụ cột (điều kiện B)",
        "fig4a_ylabel": "tổng trụ cột (điều kiện B, gộp)",
        "fig4b_title": "(b) " + lt.get("Pareto frontier", "biên Pareto").capitalize() + " (điều kiện B)",
        "fig4b_xlabel": "Trụ cột tồn đọng + chưa giao (điều kiện B)",
        "fig4b_ylabel": lt.get("freshness pillar", "trụ cột độ tươi").capitalize() + " (điều kiện B)",
        "p_fresh": "Độ tươi", "p_back": "Backfill",
        "p_off": lt.get("PLR offline", "PLR ngoại tuyến"), "p_on": lt.get("PLR online", "PLR trực tuyến"),
        "p_undel": "Chưa giao",
        "prof_fresh": "Mới (fresh)", "prof_bal": "Cân bằng", "prof_back": "Backfill",
        "fig5a_title": "(a) Quét 2A: độ trễ/mất gói/lag",
        "fig5a_xlabel": "độ trễ đường lên (ms)", "fig5a_ylabel": "slaV3 trung bình (B, test_N6)",
        "fig5_lag_note": "lag30 / lag50 trùng với cơ sở\n(300 ms): không có thay đổi đo được.",
        "loss0": "mất 0%", "loss5": "mất 5%",
        "fig5b_title": "(b) Quét 2B: bộ đệm",
        "fig5b_xlabel": lt.get("buffer capacity", "dung lượng bộ đệm").capitalize(),
        "fig5b_ylabel": "slaV3 trung bình",
        "fig5b_ann_pat": "PPO nhỏ nhất @2000 ({a})\nvs $\\infty$ ({b})",
        "fig5c_title": "(c) Quét 2C: thang thời gian iot",
        "fig5c_xlabel": "", "fig5c_ylabel": "slaV3 trung bình",
        "fig6a_title": "(a) Độ trễ Java theo N",
        "fig6a_xlabel": "số nút N (thang log)", "fig6a_ylabel": "độ trễ ($\\mu$s, log)",
        "fig6_budget": "ngân sách 500 ms", "fig6_med": lt.get("median", "trung vị"), "fig6_p99": "p99",
        "fig6b_title_pat": "(b) Java vs twin ({n} điểm)",
        "fig6_twin": "slaV3 của twin", "fig6_java": "slaV3 của Java",
        "fig6_outlier": "điểm ngoại lai ep017",
        "fig6_ann_l2_pat": "sai lệch % TB = {v}%",
        "fig6_ann_l3_pat": lt.get("argmin agreement", "tỉ lệ đồng thuận argmin") + "\n{p}% ({a}/{t}; ens. {e}%)",
        "fig7_scen": {"S1_Ideal": "S1 Lý tưởng", "S2_Imperfect_Reconnect": "S2 Kết nối lại",
                      "S3_Compound_Chaos": "S3 Hỗn loạn tổng hợp"},
        "fig7_real": "thực tế (WSL2)", "fig7_twin": "twin",
        "fig7_head_pat": "(a) " + lt.get("sim-to-real", "sim-to-real (mô phỏng sang thực)").capitalize() + " theo kịch bản ({n} cặp)\n$\\rho$ = {rho}, $\\tau$ = {tau}, argmin {a}/{t}; đỏ = thực tế, xanh dương = twin",
        "fig7_ylabel": "slaV3 trung bình",
        "fig7b_title": "(b) Độ trễ Linux (parse p99/obs trung vị: không có)",
        "fig7b_xlabel": "bộ điều khiển (testbed, WSL2)",
        "fig7b_ylabel": "độ trễ ($\\mu$s, log)",
        "lat_parse_med": "parse " + lt.get("median", "trung vị"), "lat_policy_med": "policy " + lt.get("median", "trung vị"),
        "lat_alloc_med": "alloc " + lt.get("median", "trung vị"),
        "lat_policy_p99": "policy p99", "lat_alloc_p99": "alloc p99",
        "lat_obs_p95": "obs p95 (điểm đánh dấu)", "lat_parse_p95": "parse p95 (x)",
    }


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavuserif",
        "axes.unicode_minus": False,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.5,
        "axes.axisbelow": True,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    })


class _Cap(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        try:
            self.msgs.append(record.getMessage())
        except Exception:
            pass


@contextmanager
def capture_font_warnings():
    cap = _Cap()
    root = logging.getLogger()
    old = root.level
    root.addHandler(cap)
    root.setLevel(logging.WARNING)
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            yield cap, w
    finally:
        root.removeHandler(cap)
        root.setLevel(old)


def save(fig, lang, name, tight=True):
    width_in = fig.get_size_inches()[0]
    assert 6.2 <= width_in <= 6.5, f"figure width {width_in} outside 6.2-6.5 in"
    figdir = FIGROOT / lang / "figures"
    pngdir = figdir / "png"
    figdir.mkdir(parents=True, exist_ok=True)
    pngdir.mkdir(parents=True, exist_ok=True)
    base = f"{name}_{lang}"
    with capture_font_warnings() as (cap, w):
        if tight:
            fig.savefig(figdir / f"{base}.pdf", bbox_inches="tight")
            fig.savefig(pngdir / f"{base}.png", dpi=300, bbox_inches="tight")
        else:
            fig.savefig(figdir / f"{base}.pdf")
            fig.savefig(pngdir / f"{base}.png", dpi=300)
    msgs = list(cap.msgs) + [str(x.message) for x in w]
    bad = [m for m in msgs if "missing from current font" in m.lower() or ("glyph" in m.lower() and "missing" in m.lower())]
    FONT_WARNINGS.extend(bad)
    print(f"wrote {base}.pdf / {base}.png warnings={len(msgs)} missing_glyph={len(bad)}")
    for m in bad:
        print(f"MISSING-GLYPH WARNING: {m}")
    assert len(bad) == 0, f"missing-glyph warnings for {base}: {bad}"
    plt.close(fig)


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3)


def fig1(S, lang):
    fig, ax = plt.subplots(figsize=(6.3, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 14.4)
    ax.axis("off")
    ax.set_aspect("auto")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)

    def box(x, y, w, h, fc, z=2):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18", fc=fc, ec="#333333", lw=0.9, zorder=z)
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, color="#333333"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.0, color=color, zorder=5, shrinkA=1, shrinkB=1))

    box(0.3, 11.5, 11.4, 2.5, "#EFF6FB")
    ax.text(6.0, 13.68, S["fig1_edge_title"], fontsize=9, ha="center", va="center", fontweight="bold")
    for i, lab in enumerate(["$E_1$: $Q^{f}$ / $Q^{b}$", "$E_2$: $Q^{f}$ / $Q^{b}$", "$E_N$: $Q^{f}$ / $Q^{b}$"]):
        x = 0.65 + i * 3.78
        box(x, 12.25, 3.35, 0.85, "white")
        ax.text(x + 1.675, 12.67, lab, fontsize=9, ha="center", va="center")
    ax.text(6.0, 11.82, S["fig1_edge_sub"], fontsize=9, ha="center", va="center", style="italic")
    box(0.3, 8.25, 11.4, 2.6, "#FFF4DE")
    ax.text(6.0, 10.47, S["fig1_up_title"], fontsize=9, ha="center", va="center", fontweight="bold")
    ax.text(6.0, 9.87, S["fig1_up_l1"], fontsize=9, ha="center", va="center")
    ax.text(6.0, 9.39, S["fig1_up_l2"], fontsize=9, ha="center", va="center", style="italic")
    ax.text(6.0, 8.91, S["fig1_up_l3"], fontsize=9, ha="center", va="center", style="italic")
    box(0.3, 4.25, 11.4, 3.35, "#EAF6EF")
    ax.text(6.0, 7.28, S["fig1_center_title"], fontsize=9, ha="center", va="center", fontweight="bold")
    if S.get("fig1_center_sub"):
        ax.text(6.0, 6.90, S["fig1_center_sub"], fontsize=8, ha="center", va="center", style="italic")
    box(0.75, 5.55, 10.5, 0.85, "white")
    ax.text(6.0, 5.98, S["fig1_center_l1"], fontsize=9, ha="center", va="center")
    box(0.75, 4.5, 10.5, 0.8, "white")
    ax.text(6.0, 4.90, S["fig1_center_l2"], fontsize=9, ha="center", va="center")
    box(0.3, 1.95, 11.4, 1.8, "#FDECEA")
    ax.text(6.0, 3.37, S["fig1_sink_title"], fontsize=9, ha="center", va="center", fontweight="bold")
    ax.text(6.0, 2.67, S["fig1_sink_l1"], fontsize=9, ha="center", va="center")
    arrow(6.0, 11.48, 6.0, 10.87)
    arrow(6.0, 8.23, 6.0, 7.62)
    arrow(6.0, 4.23, 6.0, 3.77)
    ax.text(6.22, 11.17, S["fig1_a1"], fontsize=9, ha="left", va="center", style="italic")
    ax.text(6.22, 7.92, S["fig1_a2"], fontsize=9, ha="left", va="center", style="italic")
    ax.text(6.22, 4.00, S["fig1_a3"], fontsize=9, ha="left", va="center", style="italic")
    arrow(11.45, 4.90, 11.45, 12.67, color=OK["vermillion"])
    ax.text(11.18, 9.2, S["fig1_a4"], fontsize=9, ha="center", va="center", rotation=90, color=OK["vermillion"], style="italic")
    ax.text(6.0, 1.15, S["fig1_f1"], fontsize=9, ha="center", va="center", style="italic")
    ax.text(6.0, 0.55, S["fig1_f2"], fontsize=9, ha="center", va="center", style="italic")
    save(fig, lang, "fig1_architecture", tight=False)

def fig2(m, S, lang):
    val = m["validation"]["controllers_cond_mean_slaV3_and_pillars"]
    rl_seeds = m["validation"]["RL_per_seed_cond_mean_slaV3"]
    abl = m["ablation"]["variants"]
    noc2 = m["ablation"]["NoC2_cites"]["A3_s101_NoC2_sweep3"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.1))
    width = 0.36
    ax = axes[0]
    labels = ["DPP-buf-fixed", "Fixed-C2", "DPP-C2", "Tuned-C2", "ParamEdgePPO\n(5-seed)" if lang == "en" else "ParamEdgePPO\n(5 seed)"]
    keys = ["DPP-buf-fixed", "Fixed-C2", "DPP-C2", "Tuned-C2", "RL_ens5best"]
    cols = [CTRL_COLOR[k] for k in keys]
    x = range(len(labels))
    lab_off = {}
    for ii, k in enumerate(keys):
        va_, vb_ = val[k]["A"]["slaV3_mean"], val[k]["B"]["slaV3_mean"]
        if abs(va_ - vb_) < 5.0:
            lab_off[(ii, "A" if va_ > vb_ else "B")] = 7.0
    for j, cond in enumerate(["A", "B"]):
        vals = [val[k][cond]["slaV3_mean"] for k in keys]
        offs = [xi + (j - 0.5) * width for xi in x]
        ax.bar(offs, vals, width=width * 0.92, color=cols, edgecolor="white", linewidth=0.5, zorder=3, alpha=1.0 if cond == "A" else 0.62, label=f"Cond {cond}")
        for ii, (xi, v) in enumerate(zip(offs, vals)):
            ax.text(xi, v + lab_off.get((ii, cond), 1.6), f"{v:.1f}", fontsize=8, ha="center", va="bottom")
    for j, cond in enumerate(["A", "B"]):
        seed_vals = [rl_seeds[s][cond] for s in sorted(rl_seeds)]
        hw = ci_halfwidth(seed_vals)
        xi = 4 + (j - 0.5) * width
        mean = val["RL_ens5best"][cond]["slaV3_mean"]
        ax.errorbar(xi, mean, yerr=hw, color="black", lw=1.0, capsize=3, zorder=6)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel(S["ylabel_mean_lower"])
    ax.set_title(S["fig2a_title"], fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(max(val[k][c]["slaV3_mean"] for k in keys) for c in "AB") * 1.22)
    cond_handles = [Patch(facecolor="0.45", alpha=1.0, label=S["condA"]), Patch(facecolor="0.45", alpha=0.55, label=S["condB"])]
    pass  # figure-level legend below
    style_ax(ax)
    ax = axes[1]
    var_labels = [S["full5"], "NoHist\n(3-seed)" if lang == "en" else "NoHist\n(3 seed)", "NoOutage\n(3-seed)" if lang == "en" else "NoOutage\n(3 seed)", "NoOccObs\n(3-seed)" if lang == "en" else "NoOccObs\n(3 seed)", "MetaPPO6\n(3-seed)" if lang == "en" else "MetaPPO6\n(3 seed)", "NoC2\n(cited s101)" if lang == "en" else "NoC2\n(trích s101)"]
    series = []
    full_a = [rl_seeds[s]["A"] for s in sorted(rl_seeds)]
    full_b = [rl_seeds[s]["B"] for s in sorted(rl_seeds)]
    series.append(("Full", sum(full_a) / len(full_a), sum(full_b) / len(full_b), ci_halfwidth(full_a), ci_halfwidth(full_b), None))
    for name in ["NoHist", "NoOutage", "NoOccObs", "MetaPPO6"]:
        v = abl[name]
        pa = [v["per_seed_slaV3_mean"][s]["A"] for s in sorted(v["per_seed_slaV3_mean"])]
        pb = [v["per_seed_slaV3_mean"][s]["B"] for s in sorted(v["per_seed_slaV3_mean"])]
        series.append((name, v["mean3_slaV3"]["A"], v["mean3_slaV3"]["B"], ci_halfwidth(pa), ci_halfwidth(pb), None))
    series.append(("NoC2", noc2["A"], noc2["B"], 0.0, 0.0, "///"))
    x = range(len(series))
    for j, cond in enumerate(["A", "B"]):
        vals = [s[1] if cond == "A" else s[2] for s in series]
        offs = [xi + (j - 0.5) * width for xi in x]
        for xi_off, v, s in zip(offs, vals, series):
            ax.bar(xi_off, v, width=width * 0.92, color=CTRL_COLOR["RL_ens"], edgecolor="white", linewidth=0.5, zorder=3, alpha=1.0 if cond == "A" else 0.55, hatch=s[5])
            ax.text(xi_off, v + (7.0 if (s[0] == "NoC2" and cond == "B") else 1.8), f"{v:.1f}", fontsize=8, ha="center", va="bottom")
            hw = s[3] if cond == "A" else s[4]
            if hw > 0:
                ax.errorbar(xi_off, v, yerr=hw, color="black", lw=1.0, capsize=3, zorder=6)
    ax.annotate(S["noc2_single"], xy=(5.18, noc2["B"] - 3), xytext=(3.15, noc2["B"] + 16), fontsize=8, style="italic", arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xticks(list(x))
    ax.set_xticklabels(var_labels, fontsize=8, rotation=50, ha="right")
    ax.set_ylabel(S["ylabel_mean_lower"])
    ax.set_title(S["fig2b_title"], fontsize=9, fontweight="bold")
    ax.set_ylim(0, noc2["B"] * 1.38)
    pass  # figure-level legend below
    style_ax(ax)
    fig.legend(handles=cond_handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, lang, "fig2_attribution_and_ablation")


def fig3(m, S, lang):
    tm = m["test_master"]["by_group_cond_controller_mean_slaV3"]
    rl5 = m["test_master"]["RL_5seed_per_group_cond"]
    groups = ["test_N6", "crossnode", "ghent", "iot", "N64", "N100", "pooled"]
    ctrls = ["RL_ens", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "tuned_v3", "fifo", "rl_25"]
    labels = [S["rl_ens_label"], "Fixed-C2", "DPP-C2", "DPP-buf", "tuned_v3", "FIFO", "RL-25"]
    n = len(ctrls)
    width = 0.78 / n

    def pct_fixed_vs_dppbuf(g):
        f = tm[g]["B"]["fixed_c2"]["mean"]
        d = tm[g]["B"]["dpp_buf_fixed"]["mean"]
        return 100.0 * (f - d) / d

    ann = (f"{S['fig3_ann_head']}\n" f"pooled {pct_fixed_vs_dppbuf('pooled'):.1f}%, "
           f"N64 {pct_fixed_vs_dppbuf('N64'):.1f}%\n"
           f"N100 {pct_fixed_vs_dppbuf('N100'):.1f}%, iot {pct_fixed_vs_dppbuf('iot'):.1f}%")
    print(f"fig3 annotation ({lang}): {ann}")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3), sharey=False)
    for ax, cond, panel in [(axes[0], "B", S["fig3a_title"]), (axes[1], "A", S["fig3b_title"])]:
        for k, c in enumerate(ctrls):
            vals = [tm[g][cond][c]["mean"] for g in groups]
            offs = [gi + (k - (n - 1) / 2) * width for gi in range(len(groups))]
            ax.bar(offs, vals, width=width * 0.9, color=CTRL_COLOR[c], edgecolor="white", linewidth=0.4, zorder=3, label=labels[k])
            if c == "RL_ens":
                hws = [rl5[g][cond]["ci95_halfwidth_t"] for g in groups]
                ax.errorbar(offs, vals, yerr=hws, fmt="none", color="black", lw=0.9, capsize=2.5, zorder=6)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, fontsize=8, rotation=30, ha="right")
        ax.set_title(panel, fontsize=10, fontweight="bold")
        ax.set_ylabel(S["ylabel_mean_lower"])
        style_ax(ax)
    axes[0].text(0.01, 0.97, ann, transform=axes[0].transAxes, fontsize=8, va="top", ha="left", style="italic", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, ncol=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=7.5, handlelength=1.2, columnspacing=0.9)
    fig.tight_layout()
    save(fig, lang, "fig3_master_heldout_6splits")


def fig4(m, S, lang):
    pooled_b = m["pillars"]["pooled_per_controller_by_cond"]["B"]
    order = ["RL_ens", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "tuned_v3", "fifo", "rl_25"]
    olabels = ["PPO ens.", "Fixed-C2", "DPP-C2", "DPP-buf", "tuned_v3", "FIFO", "RL-25"]
    pillars = [("freshPillar_mean", S["p_fresh"], OK["blue"]), ("backPillar_mean", S["p_back"], OK["sky"]), ("plrOfflinePillar_mean", S["p_off"], OK["orange"]), ("plrOnlinePillar_mean", S["p_on"], OK["vermillion"]), ("undeliveredPillar_mean", S["p_undel"], OK["purple"])]
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 3.25))
    ax = axes[0]
    bottom = [0.0] * len(order)
    for key, lab, col in pillars:
        vals = [pooled_b[c][key] for c in order]
        ax.bar(range(len(order)), vals, bottom=bottom, color=col, edgecolor="white", linewidth=0.5, label=lab, zorder=3)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 1.8, f"{tot:.1f}", fontsize=8, ha="center", va="bottom")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(olabels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel(S["fig4a_ylabel"])
    ax.set_title(S["fig4a_title"], fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    style_ax(ax)
    ax = axes[1]
    pareto_splits = {"v35_test_N6_derated", "v35_test_N6_faulty", "iot_sensor_test", "v35_test_N64_derated", "v35_test_N64_faulty"}
    pareto_rows = [r for r in csv.DictReader(open(PARETO_CSV, newline="")) if r["condition"] == "B" and r["split"] in pareto_splits]
    test_rows = [r for r in csv.DictReader(open(TEST_TWIN_CSV, newline="")) if r["condition"] == "B" and r["split"] in pareto_splits]

    def pareto_xy(rows, ctrl):
        sel = [r for r in rows if r["controller"] == ctrl]
        xs_all = [float(r["backPillar"]) + float(r["undeliveredPillar"]) for r in sel]
        ys_all = [float(r["freshPillar"]) for r in sel]
        seeds = sorted({r["seed"] for r in sel})
        seed_x, seed_y = [], []
        for s in seeds:
            part = [r for r in sel if r["seed"] == s]
            seed_x.append(sum(float(r["backPillar"]) + float(r["undeliveredPillar"]) for r in part) / len(part))
            seed_y.append(sum(float(r["freshPillar"]) for r in part) / len(part))
        return (sum(xs_all) / len(xs_all), sum(ys_all) / len(ys_all), ci_halfwidth(seed_x), ci_halfwidth(seed_y), len(sel))

    for name, rows, ctrl, col, marker, off in [(S["prof_fresh"], pareto_rows, "fresh_mlp", OK["blue"], "o", (7, -13)), (S["prof_bal"], test_rows, "param_edge_mlp", OK["green"], "s", (7, 5)), (S["prof_back"], pareto_rows, "backfill_mlp", OK["vermillion"], "^", (6, 8))]:
        x, y, xe, ye, n = pareto_xy(rows, ctrl)
        print(f"fig4b {name}: n={n} x(back+undel)={x:.4f} y(fresh)={y:.4f} xCI={xe:.4f} yCI={ye:.4f}")
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=marker, color=col, ecolor=col, ms=7, lw=1.1, capsize=3, label=name, zorder=5, markeredgecolor="black", markeredgewidth=0.5)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=off, fontsize=8)
    for ctrl, lab, col, off in [("fixed_c2", "Fixed-C2", OK["green"], (7, 6)), ("dpp_c2", "DPP-C2", OK["orange"], (8, -4))]:
        x, y, xe, ye, n = pareto_xy(test_rows, ctrl)
        print(f"fig4b {lab}: n={n} x(back+undel)={x:.4f} y(fresh)={y:.4f}")
        ax.scatter(x, y, s=110, marker="D", color=col, edgecolor="black", linewidth=0.7, zorder=6, label=lab)
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=off, fontsize=8)
    ax.set_xlabel(S["fig4b_xlabel"])
    ax.set_ylabel(S["fig4b_ylabel"])
    ax.set_title(S["fig4b_title"], fontsize=10, fontweight="bold")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5, markerscale=0.7)
    style_ax(ax)
    fig.tight_layout()
    save(fig, lang, "fig4_pillar_anatomy_and_pareto")


def fig5(m, S, lang):
    sw = m["sweeps"]
    s2a = sw["sweep2A_cp_per_variant_controller"]
    s2b = sw["sweep2B_buf_per_variant_controller"]
    s2c = sw["sweep2C_timescale_per_split_cond_controller"]
    ctrls = ["param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed"]
    clabels = {"param_edge_mlp": S["rl_ens_label"], "dpp_c2": "DPP-C2", "fixed_c2": "Fixed-C2", "dpp_buf_fixed": "DPP-buf"}
    fig = plt.figure(figsize=(6.3, 4.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.60, wspace=0.30, left=0.07, right=0.98, top=0.93, bottom=0.15)
    ax = fig.add_subplot(gs[0, :])
    delay_x = [0, 100, 300, 500]
    delay_v = ["delay0", "delay100", "base", "delay500"]
    for c in ctrls:
        ys = [s2a[v][c]["slaV3_mean"] for v in delay_v]
        ax.plot(delay_x, ys, marker="o", ms=5, lw=1.4, color=CTRL_COLOR[c], label=clabels[c], zorder=4)
        for xv, yv, vname in [(300, s2a["loss0"][c]["slaV3_mean"], "loss0"), (300, s2a["loss5"][c]["slaV3_mean"], "loss5")]:
            dx = -14 if vname == "loss0" else 14
            ax.scatter([xv + dx], [yv], marker="D" if vname == "loss5" else "X", s=52, color=CTRL_COLOR[c], edgecolor="black", linewidth=0.6, zorder=6)
    ax.scatter([], [], marker="X", s=52, color="0.4", edgecolor="black", label=S["loss0"])
    ax.scatter([], [], marker="D", s=52, color="0.4", edgecolor="black", label=S["loss5"])
    ax.set_xlabel(S["fig5a_xlabel"])
    ax.set_ylabel(S["fig5a_ylabel"])
    ax.set_title(S["fig5a_title"], fontsize=10, fontweight="bold")
    ax.set_xticks(delay_x)
    ax.set_ylim(24, 58)
    ax.text(0.99, 0.55, S["fig5_lag_note"], transform=ax.transAxes, fontsize=8, ha="right", va="center", style="italic", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=7.5)
    style_ax(ax)
    ax = fig.add_subplot(gs[1, 0])
    buf_order = ["buf500", "buf1000", "buf2000", "buf4000", "buf0"]
    buf_labels = ["500", "1000", "2000", "4000", "$\\infty$ (buf0)"]
    n = len(ctrls)
    width = 0.78 / n
    for k, c in enumerate(ctrls):
        vals = [s2b[v][c]["slaV3_mean"] for v in buf_order]
        offs = [i + (k - (n - 1) / 2) * width for i in range(len(buf_order))]
        ax.bar(offs, vals, width=width * 0.9, color=CTRL_COLOR[c], edgecolor="white", linewidth=0.4, zorder=3, label=clabels[c])
    mlp2000 = s2b["buf2000"]["param_edge_mlp"]["slaV3_mean"]
    mlpinf = s2b["buf0"]["param_edge_mlp"]["slaV3_mean"]
    ax.text(0.98, 0.96, S["fig5b_ann_pat"].format(a=f"{mlp2000:.1f}", b=f"{mlpinf:.1f}"), transform=ax.transAxes, fontsize=8, ha="right", va="top", style="italic", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    ax.set_xticks(range(len(buf_order)))
    ax.set_ylim(0, 85)
    ax.set_xticklabels(buf_labels, fontsize=8)
    ax.set_xlabel(S["fig5b_xlabel"])
    ax.set_ylabel(S["fig5b_ylabel"])
    ax.set_title(S["fig5b_title"], fontsize=10, fontweight="bold")
    style_ax(ax)
    ax = fig.add_subplot(gs[1, 1])
    ts_order = ["iot_sensor_test_1x", "iot_sensor_test_10x", "iot_sensor_test_60x"]
    ts_labels = ["1x", "10x", "60x"]
    tctrls = ["param_edge_mlp", "fixed_c2", "dpp_buf_fixed"]
    tlabels = {"param_edge_mlp": "PPO", "fixed_c2": "Fixed-C2", "dpp_buf_fixed": "DPP-buf"}
    n2 = len(tctrls) * 2
    width2 = 0.78 / n2
    condA_vals = []
    for k, c in enumerate(tctrls):
        for j, cond in enumerate(["A", "B"]):
            idx = k * 2 + j
            vals = [s2c[t][cond][c]["slaV3_mean"] for t in ts_order]
            if cond == "A":
                condA_vals.extend(vals)
            offs = [i + (idx - (n2 - 1) / 2) * width2 for i in range(3)]
            ax.bar(offs, vals, width=width2 * 0.92, color=CTRL_COLOR[c], edgecolor="white", linewidth=0.4, zorder=3, alpha=1.0 if cond == "A" else 0.55, label=f"{tlabels[c]} {cond}")
    ax.set_xticks(range(3))
    ax.set_xticklabels(ts_labels, fontsize=8)
    ax.set_xlabel(S["fig5c_xlabel"])
    ax.set_ylabel(S["fig5c_ylabel"])
    ax.set_title(S["fig5c_title"], fontsize=10, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7, ncol=3, handlelength=1.2, columnspacing=0.8)
    style_ax(ax)
    save(fig, lang, "fig5_stress_sweeps", tight=False)


def fig6(m, S, lang):
    lat = m["latency_java"]["by_N"]
    cross = m["cross_audit"]["main"]
    Ns = [6, 16, 32, 64, 100, 500, 1000]
    comps = [("a_obs", "a obs", OK["sky"]), ("b_forward", "b forward", OK["green"]), ("c_C2alloc", "c C2-alloc", OK["orange"]), ("d_MLPalloc", "d MLP-alloc (total)" if lang == "en" else "d MLP-alloc (tổng)", OK["blue"])]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2))
    ax = axes[0]
    for key, lab, col in comps:
        thick = 2.0 if key == "d_MLPalloc" else 1.2
        ax.plot(Ns, [lat[str(n)][key]["med_us"] for n in Ns], marker="o", ms=4, color=col, lw=thick, label=f"{lab} {S['fig6_med']}", zorder=4)
        ax.plot(Ns, [lat[str(n)][key]["p99_us"] for n in Ns], marker="s", ms=3.5, color=col, lw=thick * 0.8, linestyle="--", label=f"{lab} {S['fig6_p99']}", zorder=4)
    ax.axhline(500000, color=OK["vermillion"], lw=1.2, linestyle=":", label=S["fig6_budget"])
    d1000 = lat["1000"]["d_MLPalloc"]["p99_us"]
    ax.annotate(f"N=1000 d p99 {d1000:.1f} $\\mu$s", xy=(1000, d1000), xytext=(30, d1000 * 0.45), fontsize=8, style="italic", arrowprops=dict(arrowstyle="->", lw=0.9), bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(S["fig6a_xlabel"])
    ax.set_ylabel(S["fig6a_ylabel"])
    ax.set_title(S["fig6a_title"], fontsize=10, fontweight="bold")
    ax.set_ylim(0.5, 2e6)
    ax.legend(frameon=False, loc="upper left", fontsize=7, ncol=1, handlelength=1.2)
    style_ax(ax)
    rows = list(csv.DictReader(open(AUDIT_CSV, newline="")))
    xs = [float(r["engine_twin_sla"]) for r in rows]
    ys = [float(r["engine_java_sla"]) for r in rows]
    ax = axes[1]
    ax.scatter(xs, ys, s=6, alpha=0.35, color=OK["blue"], edgecolor="none", zorder=3)
    lim = max(max(xs), max(ys)) * 1.04
    ax.plot([0, lim], [0, lim], color=OK["vermillion"], lw=1.1, linestyle="--", zorder=4)
    ep = [r for r in rows if r["episode_id"] == "v35_test_N6_derated/ep017" and r["condition"] == "B" and r["controller"] == "param_edge_mlp" and r["seed"] == "505"][0]
    ex, ey = float(ep["engine_twin_sla"]), float(ep["engine_java_sla"])
    ax.scatter([ex], [ey], s=130, marker="*", color=OK["orange"], edgecolor="black", linewidth=0.8, zorder=7)
    ax.annotate(f"{S['fig6_outlier']}\n(java {ey:.2f}, twin {ex:.2f})", xy=(ex, ey), xytext=(ex + lim * 0.30, ey + lim * 0.08), fontsize=8, style="italic", arrowprops=dict(arrowstyle="->", lw=0.9), bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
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

    agree_n = sum(1 for grows in groups.values() if argmin_set(grows, "engine_java_sla") & argmin_set(grows, "engine_twin_sla"))
    total_n = len(groups)
    ea = m["cross_audit"]["argmin_episode_ens"]
    ens_pct = 100.0 * (ea["n_groups"] - ea["n_differing"]) / ea["n_groups"]
    print(f"fig6b argmin row-wise (tie-aware): {agree_n}/{total_n} = {100.0 * agree_n / total_n:.2f}% (episode-ensemble {ens_pct:.1f}%)")
    assert (agree_n, total_n) == (296, 298), f"fig6b argmin {(agree_n, total_n)} != (296, 298)"
    l2 = S["fig6_ann_l2_pat"].format(v=f"{cross['mean_abs_pct_diff_finite']:.3f}")
    l3 = S["fig6_ann_l3_pat"].format(p=f"{100.0 * agree_n / total_n:.2f}", a=agree_n, t=total_n, e=f"{ens_pct:.1f}")
    ann = f"r = {cross['pearson_java_twin']:.4f}, $\\rho$ = {cross['spearman_java_twin']:.4f}\n{l2}\n{l3}"
    ax.text(0.03, 0.97, ann, transform=ax.transAxes, fontsize=8, va="top", ha="left", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(S["fig6_twin"])
    ax.set_ylabel(S["fig6_java"])
    ax.set_title(S["fig6b_title_pat"].format(n=len(rows)), fontsize=10, fontweight="bold")
    style_ax(ax)
    fig.tight_layout()
    save(fig, lang, "fig6_scalability_and_cross_audit")


def fig7(m, S, lang):
    s2r = m["sim2real"]
    per = s2r["per_scenario_controller"]
    lat = s2r["latency_per_controller_pooled_all_scenarios_reps"]
    scenarios = ["S1_Ideal", "S2_Imperfect_Reconnect", "S3_Compound_Chaos"]
    ctrls = ["param_edge_mlp", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "fifo"]
    clab = {"param_edge_mlp": "PPO", "fixed_c2": "Fixed-C2", "dpp_c2": "DPP-C2", "dpp_buf_fixed": "DPP-buf", "fifo": "FIFO"}
    fig = plt.figure(figsize=(6.3, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.65, wspace=0.35, top=0.80, bottom=0.08, left=0.09, right=0.98)
    for i, scen in enumerate(scenarios):
        ax = fig.add_subplot(gs[0, i])
        width = 0.36
        reals = [per[scen][c]["real_sla_mean_recomputed"] for c in ctrls]
        twins = [per[scen][c]["twin_sla_mean_recomputed"] for c in ctrls]
        x = range(len(ctrls))
        ax.bar([xi - width / 2 for xi in x], reals, width=width, color=OK["vermillion"], edgecolor="white", linewidth=0.4, label=S["fig7_real"] if i == 0 else None, zorder=3)
        ax.bar([xi + width / 2 for xi in x], twins, width=width, color=OK["sky"], edgecolor="white", linewidth=0.4, label=S["fig7_twin"] if i == 0 else None, zorder=3)
        ax.set_xticks(list(x))
        ax.set_xticklabels([clab[c] for c in ctrls], rotation=30, ha="right", fontsize=7.5)
        ax.set_title(S["fig7_scen"][scen], fontsize=8.5, fontweight="bold")
        ax.set_ylabel(S["fig7_ylabel"] if i == 0 else "")
        ymax = max(reals + twins) * 1.18
        ax.set_ylim(0, ymax)
        style_ax(ax)
    from scipy.stats import kendalltau, pearsonr, spearmanr
    tb_rows = list(csv.DictReader(open(TESTBED_CSV, newline="")))
    tw_rows = list(csv.DictReader(open(TWIN_MIRROR_CSV, newline="")))
    twin_by_key = {(r["scenario"], r["rep"], r["controller"]): float(r["sla_v3"]) for r in tw_rows}
    pairs = [((r["scenario"], r["rep"], r["ctrl"]), float(r["slaV3"])) for r in tb_rows if (r["scenario"], r["rep"], r["ctrl"]) in twin_by_key]
    xs = [v for _, v in pairs]
    ys = [twin_by_key[k] for k, _ in pairs]
    r_pear = float(pearsonr(xs, ys).statistic)
    rho = float(spearmanr(xs, ys).statistic)
    tau = float(kendalltau(xs, ys).statistic)

    def argmin_first(rows_, key_col, val_col):
        best = {}
        for r in rows_:
            g = (r["scenario"], r["rep"])
            v = float(r[val_col])
            if g not in best or v < best[g][1]:
                best[g] = (r[key_col], v)
        return {g: c for g, (c, _v) in best.items()}

    am_real = argmin_first(tb_rows, "ctrl", "slaV3")
    am_twin = argmin_first(tw_rows, "controller", "sla_v3")
    agree_n = sum(1 for g in am_real if am_real[g] == am_twin.get(g))
    total_n = len(am_real)
    print(f"fig7a row-level: n={len(pairs)} r={r_pear:.4f} rho={rho:.4f} tau={tau:.4f} argmin {agree_n}/{total_n}")
    assert (agree_n, total_n) == (7, 9), f"fig7a argmin {(agree_n, total_n)} != (7, 9)"
    assert round(rho, 3) == 0.917 and round(tau, 3) == 0.780, (rho, tau)
    fig.text(0.5, 0.98, S["fig7_head_pat"].format(n=len(pairs), rho=f"{rho:.3f}", tau=f"{tau:.3f}", a=agree_n, t=total_n), fontsize=8.5, ha="center", va="top", fontweight="bold")
    ax = fig.add_subplot(gs[1, :])
    order = ["param_edge_mlp (testbed param_edge_ppo)", "fixed_c2 (testbed fixed_c2)", "dpp_c2 (testbed dpp_c2)", "dpp_buf_fixed (testbed dpp_buf)", "fifo (testbed fifo)"]
    olab = ["PPO", "Fixed-C2", "DPP-C2", "DPP-buf", "FIFO"]
    fields = [("lat_parse_med_us", S["lat_parse_med"], OK["sky"], "-"), ("lat_policy_med_us", S["lat_policy_med"], OK["blue"], "-"), ("lat_alloc_med_us", S["lat_alloc_med"], OK["green"], "-"), ("lat_policy_p99_us", S["lat_policy_p99"], OK["blue"], "--"), ("lat_alloc_p99_us", S["lat_alloc_p99"], OK["green"], "--")]
    n = len(fields)
    width = 0.78 / (n + 1)
    for k, (field, lab, col, ls) in enumerate(fields):
        vals = [lat[o][field]["mean"] for o in order]
        offs = [i + (k - n / 2) * width + width / 2 for i in range(len(order))]
        ax.bar(offs, vals, width=width * 0.92, color=col, edgecolor="white", linewidth=0.4, zorder=3, label=lab, linestyle=ls if ls == "--" else "solid", hatch="///" if ls == "--" else None)
    obs = [lat[o]["lat_obs_p95_us"]["mean"] for o in order]
    ax.scatter(range(len(order)), obs, marker="D", s=55, color=OK["vermillion"], edgecolor="black", linewidth=0.6, zorder=7, label=S["lat_obs_p95"])
    parse95 = [lat[o]["lat_parse_p95_us"]["mean"] for o in order]
    offs_p = [i + (0 - n / 2) * width + width / 2 for i in range(len(order))]
    ax.scatter(offs_p, parse95, marker="x", s=60, color="black", linewidth=1.0, zorder=7, label=S["lat_parse_p95"])
    ax.set_yscale("log")
    ax.set_ylim(0.2, 40000)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(olab, fontsize=8)
    ax.set_xlabel(S["fig7b_xlabel"])
    ax.set_ylabel(S["fig7b_ylabel"])
    ax.set_title(S["fig7b_title"], fontsize=10, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", ncol=4, fontsize=7.5)
    style_ax(ax)
    save(fig, lang, "fig7_sim2real_wsl2")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    setup_style()
    with open(MANIFEST, encoding="utf-8") as fh:
        m = json.load(fh)
    with open(TERM_PATH, encoding="utf-8") as fh:
        term = json.load(fh)
    locked = term.get("locked_terms", {})
    assert locked, "terminology_en_vi.json has no locked_terms"
    for lang in ["en", "vi"]:
        S = load_strings(lang, locked)
        fig1(S, lang)
        fig2(m, S, lang)
        fig3(m, S, lang)
        fig4(m, S, lang)
        fig5(m, S, lang)
        fig6(m, S, lang)
        fig7(m, S, lang)
    print(f"generate_bilingual_figures: all 14 PDFs + 14 PNGs written; missing_glyph_warnings={len(FONT_WARNINGS)}")
    assert len(FONT_WARNINGS) == 0, FONT_WARNINGS


if __name__ == "__main__":
    main()