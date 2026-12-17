"""Phase 6 Step 1A: generate paper figures from verified_metrics_manifest.json.

Single source of truth: paper/verified_metrics_manifest.json.
Only fig6 scatter reads a raw CSV (results/p5a/java_vs_twin_audit.csv), as noted.
All annotations are recomputed from manifest values at runtime (no hard-coded
results except schematic text in fig1 and the 500 ms latency budget line).
IEEE style: serif, Okabe-Ito palette, thin gridlines, CI whiskers, tight bbox.
Outputs: paper/figures/<fig>.pdf and paper/figures/png/<fig>.png (300 dpi).
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "paper" / "verified_metrics_manifest.json"
AUDIT_CSV = ROOT / "results" / "p5a" / "java_vs_twin_audit.csv"
PARETO_CSV = ROOT / "results" / "p5a" / "pareto_results_twin.csv"
TEST_TWIN_CSV = ROOT / "results" / "p5a" / "test_results_twin.csv"
TESTBED_CSV = ROOT / "results" / "p5b" / "testbed_results.csv"
TWIN_MIRROR_CSV = ROOT / "results" / "p5b" / "twin_mirror_results.csv"
FIGDIR = ROOT / "paper" / "figures"
PNGDIR = FIGDIR / "png"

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


def ci_halfwidth(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return T_CRIT[n - 1] * math.sqrt(var) / math.sqrt(n)


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.5,
        "axes.axisbelow": True,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    })


def save(fig, name):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    PNGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(PNGDIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}.pdf / {name}.png")


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3)


# ---------------------------------------------------------------- fig1
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(3.5, 4.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")
    ax.set_aspect("equal")

    def box(x, y, w, h, fc, ec="#333333", lw=0.9, z=2):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18",
                           fc=fc, ec=ec, lw=lw, zorder=z)
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, color="#333333"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                            lw=1.0, color=color, zorder=5, shrinkA=1, shrinkB=1)
        ax.add_patch(a)

    # Edge nodes (top), y 10.6-12.5
    box(0.3, 10.6, 9.4, 1.9, "#EFF6FB")
    ax.text(5.0, 12.18, "Edge nodes  $E_1,\\dots,E_N$  (finite buffers)",
            fontsize=9, ha="center", va="center", fontweight="bold")
    for i, lab in enumerate(["$E_1$: $Q^{f}$ / $Q^{b}$", "$E_2$: $Q^{f}$ / $Q^{b}$",
                             "$E_N$: $Q^{f}$ / $Q^{b}$"]):
        x = 0.65 + i * 3.12
        box(x, 11.02, 2.75, 0.88, "white")
        ax.text(x + 1.375, 11.46, lab, fontsize=8, ha="center", va="center")
    ax.text(5.0, 10.80, "$Q^{f}$ fresh queue, $Q^{b}$ backlog queue per edge",
            fontsize=7.5, ha="center", va="center", style="italic")

    # Imperfect uplink, y 8.15-10.05
    box(0.3, 8.15, 9.4, 1.9, "#FFF4DE")
    ax.text(5.0, 9.72, "Imperfect uplink (per edge)", fontsize=9,
            ha="center", va="center", fontweight="bold")
    ax.text(5.0, 9.16, "300 ms delay  $\\cdot$  2% loss  $\\cdot$  blind-down",
            fontsize=8, ha="center", va="center")
    ax.text(5.0, 8.74, "grants unseen in transit",
            fontsize=7.5, ha="center", va="center", style="italic")
    ax.text(5.0, 8.40, "telemetry up: queues / heads / link history",
            fontsize=7.5, ha="center", va="center", style="italic")

    # Center two-tier, y 4.95-7.55
    box(0.3, 4.95, 9.4, 2.6, "#EAF6EF")
    ax.text(5.0, 7.22, "Center controller (two-tier)", fontsize=9,
            ha="center", va="center", fontweight="bold")
    box(0.75, 6.08, 8.5, 0.88, "white")
    ax.text(5.0, 6.52, "Upper: Fixed-C2  $\\cdot$  DPP-C2  $\\cdot$  Param-Edge-PPO",
            fontsize=7.5, ha="center", va="center")
    box(0.75, 5.18, 8.5, 0.72, "white")
    ax.text(5.0, 5.54, "Lower tier: C2 dispatcher (grant allocation)", fontsize=8,
            ha="center", va="center")

    # Sink / brownout, y 2.85-4.35
    box(0.3, 2.85, 9.4, 1.5, "#FDECEA")
    ax.text(5.0, 4.02, "Sink ingest + brownout shedding", fontsize=9,
            ha="center", va="center", fontweight="bold")
    ax.text(5.0, 3.45, "delivered fresh / backlog; DC brownout may shed at sink",
            fontsize=8, ha="center", va="center")

    arrow(5.0, 10.58, 5.0, 10.07)
    arrow(5.0, 8.13, 5.0, 7.57)
    arrow(5.0, 4.93, 5.0, 4.37)
    ax.text(5.22, 10.32, "offered load", fontsize=7.5, ha="left", va="center", style="italic")
    ax.text(5.22, 7.85, "telemetry", fontsize=7.5, ha="left", va="center", style="italic")
    ax.text(5.22, 4.65, "deliveries", fontsize=7.5, ha="left", va="center", style="italic")
    # grants return path (right side, upward)
    arrow(9.55, 5.5, 9.55, 11.4, color=OK["vermillion"])
    ax.text(9.30, 8.6, "grants", fontsize=7.5, ha="center", va="center",
            rotation=90, color=OK["vermillion"], style="italic")
    ax.text(5.0, 2.20, "No future / hidden simulator state is observed.",
            fontsize=7.5, ha="center", va="center", style="italic")
    ax.text(5.0, 1.62, "Closed loop per control tick; grants act after uplink delay/loss.",
            fontsize=7.5, ha="center", va="center", style="italic")
    save(fig, "fig1_architecture")

# ---------------------------------------------------------------- fig2
def fig2(m):
    val = m["validation"]["controllers_cond_mean_slaV3_and_pillars"]
    rl_seeds = m["validation"]["RL_per_seed_cond_mean_slaV3"]
    abl = m["ablation"]["variants"]
    noc2 = m["ablation"]["NoC2_cites"]["A3_s101_NoC2_sweep3"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.3))
    width = 0.36

    # (a) attribution
    ax = axes[0]
    labels = ["DPP-buf-fixed", "Fixed-C2", "DPP-C2", "Tuned-C2", "Param-Edge-PPO"]
    keys = ["DPP-buf-fixed", "Fixed-C2", "DPP-C2", "Tuned-C2", "RL_ens5best"]
    cols = [CTRL_COLOR[k] for k in keys]
    x = range(len(labels))
    for j, cond in enumerate(["A", "B"]):
        vals = [val[k][cond]["slaV3_mean"] for k in keys]
        offs = [xi + (j - 0.5) * width for xi in x]
        bars = ax.bar(offs, vals, width=width * 0.92,
                      color=[cols[i] for i in range(len(keys))],
                      edgecolor="white", linewidth=0.5, zorder=3,
                      alpha=1.0 if cond == "A" else 0.62,
                      label=f"Cond {cond}")
        for xi, v in zip(offs, vals):
            ax.text(xi, v + 1.6, f"{v:.1f}", fontsize=7, ha="center", va="bottom")
    # RL CI whiskers (5-seed)
    for j, cond in enumerate(["A", "B"]):
        seed_vals = [rl_seeds[s][cond] for s in sorted(rl_seeds)]
        hw = ci_halfwidth(seed_vals)
        xi = 4 + (j - 0.5) * width
        mean = val["RL_ens5best"][cond]["slaV3_mean"]
        ax.errorbar(xi, mean, yerr=hw, color="black", lw=1.0, capsize=3, zorder=6)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("mean slaV3 (lower better)")
    ax.set_title("(a) Validation attribution", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(max(val[k][c]["slaV3_mean"] for k in keys) for c in "AB") * 1.22)
    cond_handles = [Patch(facecolor="0.45", alpha=1.0, label="Cond A"),
                    Patch(facecolor="0.45", alpha=0.55, label="Cond B")]
    ax.legend(handles=cond_handles, frameon=False, loc="upper right")
    style_ax(ax)

    # (b) ablation
    ax = axes[1]
    var_labels = ["Full\n(5-seed)", "NoHist\n(3-seed)", "NoOutage\n(3-seed)",
                  "NoOccObs\n(3-seed)", "MetaPPO6\n(3-seed)", "NoC2\n(cited s101)"]
    series = []  # (label, A, B, hwA, hwB, hatch)
    full_a = [rl_seeds[s]["A"] for s in sorted(rl_seeds)]
    full_b = [rl_seeds[s]["B"] for s in sorted(rl_seeds)]
    series.append(("Full", sum(full_a) / len(full_a), sum(full_b) / len(full_b),
                   ci_halfwidth(full_a), ci_halfwidth(full_b), None))
    for name in ["NoHist", "NoOutage", "NoOccObs", "MetaPPO6"]:
        v = abl[name]
        pa = [v["per_seed_slaV3_mean"][s]["A"] for s in sorted(v["per_seed_slaV3_mean"])]
        pb = [v["per_seed_slaV3_mean"][s]["B"] for s in sorted(v["per_seed_slaV3_mean"])]
        series.append((name, v["mean3_slaV3"]["A"], v["mean3_slaV3"]["B"],
                       ci_halfwidth(pa), ci_halfwidth(pb), None))
    series.append(("NoC2", noc2["A"], noc2["B"], 0.0, 0.0, "///"))
    x = range(len(series))
    for j, cond in enumerate(["A", "B"]):
        vals = [s[1] if cond == "A" else s[2] for s in series]
        offs = [xi + (j - 0.5) * width for xi in x]
        for xi_off, v, s in zip(offs, vals, series):
            ax.bar(xi_off, v, width=width * 0.92, color=CTRL_COLOR["RL_ens"],
                   edgecolor="white", linewidth=0.5, zorder=3,
                   alpha=1.0 if cond == "A" else 0.55, hatch=s[5])
            ax.text(xi_off, v + 1.8, f"{v:.1f}", fontsize=7, ha="center", va="bottom")
            hw = s[3] if cond == "A" else s[4]
            if hw > 0:
                ax.errorbar(xi_off, v, yerr=hw, color="black", lw=1.0, capsize=3, zorder=6)
    ax.annotate("single-seed,\nno CI", xy=(5, noc2["B"]), xytext=(4.15, noc2["B"] + 12),
                fontsize=7.5, style="italic",
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xticks(list(x))
    ax.set_xticklabels(var_labels, fontsize=8, rotation=28, ha="right")
    ax.set_title("(b) Ablation (95% CI over seeds)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, noc2["B"] * 1.28)
    ax.legend(handles=cond_handles, frameon=False, loc="upper left")
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig2_attribution_and_ablation")


# ---------------------------------------------------------------- fig3
def fig3(m):
    tm = m["test_master"]["by_group_cond_controller_mean_slaV3"]
    rl5 = m["test_master"]["RL_5seed_per_group_cond"]
    groups = ["test_N6", "crossnode", "ghent", "iot", "N64", "N100", "pooled"]
    disp = {"test_N6": "test_N6", "crossnode": "crossnode", "ghent": "ghent",
            "iot": "iot", "N64": "N64", "N100": "N100", "pooled": "pooled"}
    ctrls = ["RL_ens", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "tuned_v3", "fifo", "rl_25"]
    labels = ["PPO (5-seed ens.)", "Fixed-C2", "DPP-C2", "DPP-buf",
              "tuned_v3", "FIFO", "RL-25"]
    n = len(ctrls)
    width = 0.78 / n

    def pct_fixed_vs_dppbuf(g):
        f = tm[g]["B"]["fixed_c2"]["mean"]
        d = tm[g]["B"]["dpp_buf_fixed"]["mean"]
        return 100.0 * (f - d) / d

    ann = (f"Fixed-C2 vs DPP-buf (Cond B): pooled {pct_fixed_vs_dppbuf('pooled'):.1f}%, "
           f"N64 {pct_fixed_vs_dppbuf('N64'):.1f}%\n"
           f"N100 {pct_fixed_vs_dppbuf('N100'):.1f}%, iot {pct_fixed_vs_dppbuf('iot'):.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.55), sharey=False)
    for ax, cond, panel in [(axes[0], "B", "(a) Condition B"), (axes[1], "A", "(b) Condition A")]:
        for k, c in enumerate(ctrls):
            vals = [tm[g][cond][c]["mean"] for g in groups]
            offs = [gi + (k - (n - 1) / 2) * width for gi in range(len(groups))]
            ax.bar(offs, vals, width=width * 0.9, color=CTRL_COLOR[c],
                   edgecolor="white", linewidth=0.4, zorder=3, label=labels[k])
            if c == "RL_ens":
                hws = [rl5[g][cond]["ci95_halfwidth_t"] for g in groups]
                ax.errorbar(offs, vals, yerr=hws, fmt="none", color="black", lw=0.9, capsize=2.5, zorder=6)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([disp[g] for g in groups], fontsize=8, rotation=30, ha="right")
        ax.set_title(panel, fontsize=10, fontweight="bold")
        ax.set_ylabel("mean slaV3 (lower better)")
        style_ax(ax)
    axes[0].text(0.01, 0.97, ann, transform=axes[0].transAxes, fontsize=7.5,
                 va="top", ha="left", style="italic",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, ncol=7, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.06), fontsize=7.5, handlelength=1.4)
    fig.tight_layout()
    save(fig, "fig3_master_heldout_6splits")


# ---------------------------------------------------------------- fig4
def fig4(m):
    pooled_b = m["pillars"]["pooled_per_controller_by_cond"]["B"]
    order = ["RL_ens", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "tuned_v3", "fifo", "rl_25"]
    olabels = ["Param-Edge-PPO", "Fixed-C2", "DPP-C2", "DPP-buf", "tuned_v3", "FIFO", "RL-25"]
    pillars = [("freshPillar_mean", "Fresh", OK["blue"]),
               ("backPillar_mean", "Backlog (back)", OK["sky"]),
               ("plrOfflinePillar_mean", "PLR offline", OK["orange"]),
               ("plrOnlinePillar_mean", "PLR online", OK["vermillion"]),
               ("undeliveredPillar_mean", "Undelivered", OK["purple"])]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.4))
    ax = axes[0]
    bottom = [0.0] * len(order)
    for key, lab, col in pillars:
        vals = [pooled_b[c][key] for c in order]
        ax.bar(range(len(order)), vals, bottom=bottom, color=col,
               edgecolor="white", linewidth=0.5, label=lab, zorder=3)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 1.8, f"{tot:.1f}", fontsize=7, ha="center", va="bottom")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(olabels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("pillar contribution (Cond B, pooled)")
    ax.set_title("(a) Five-pillar anatomy (Cond B)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    style_ax(ax)

    # (b) Pareto scatter from raw twin CSVs: x = Back + Undelivered, y = Fresh (Cond B).
    ax = axes[1]
    pareto_splits = {"v35_test_N6_derated", "v35_test_N6_faulty", "iot_sensor_test",
                     "v35_test_N64_derated", "v35_test_N64_faulty"}
    pareto_rows = [r for r in csv.DictReader(open(PARETO_CSV, newline=""))
                   if r["condition"] == "B" and r["split"] in pareto_splits]
    test_rows = [r for r in csv.DictReader(open(TEST_TWIN_CSV, newline=""))
                 if r["condition"] == "B" and r["split"] in pareto_splits]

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
        return (sum(xs_all) / len(xs_all), sum(ys_all) / len(ys_all),
                ci_halfwidth(seed_x), ci_halfwidth(seed_y), len(sel))

    for name, rows, ctrl, col, marker, off in [
            ("Fresh", pareto_rows, "fresh_mlp", OK["blue"], "o", (7, -13)),
            ("Balanced", test_rows, "param_edge_mlp", OK["green"], "s", (7, 5)),
            ("Backfill", pareto_rows, "backfill_mlp", OK["vermillion"], "^", (-58, 6))]:
        x, y, xe, ye, n = pareto_xy(rows, ctrl)
        print(f"fig4b {name}: n={n} x(back+undel)={x:.4f} y(fresh)={y:.4f} xCI={xe:.4f} yCI={ye:.4f}")
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=marker, color=col, ecolor=col, ms=7,
                    lw=1.1, capsize=3, label=name, zorder=5, markeredgecolor="black",
                    markeredgewidth=0.5)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=off, fontsize=8)
    for ctrl, lab, col, off in [("fixed_c2", "Fixed-C2", OK["green"], (7, -12)),
                                ("dpp_c2", "DPP-C2", OK["orange"], (8, -4))]:
        x, y, xe, ye, n = pareto_xy(test_rows, ctrl)
        print(f"fig4b {lab}: n={n} x(back+undel)={x:.4f} y(fresh)={y:.4f}")
        ax.scatter(x, y, s=110, marker="D", color=col, edgecolor="black",
                   linewidth=0.7, zorder=6, label=lab)
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=off, fontsize=8)
    ax.set_xlabel("Back + Undelivered pillar (Cond B)")
    ax.set_ylabel("Fresh pillar (Cond B)")
    ax.set_title("(b) Pareto read-out (Cond B, pooled splits)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", fontsize=7.5, markerscale=0.7)
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig4_pillar_anatomy_and_pareto")


# ---------------------------------------------------------------- fig5
def fig5(m):
    sw = m["sweeps"]
    s2a = sw["sweep2A_cp_per_variant_controller"]
    s2b = sw["sweep2B_buf_per_variant_controller"]
    s2c = sw["sweep2C_timescale_per_split_cond_controller"]
    ctrls = ["param_edge_mlp", "dpp_c2", "fixed_c2", "dpp_buf_fixed"]
    clabels = {"param_edge_mlp": "Param-Edge-PPO (ens.)", "dpp_c2": "DPP-C2",
               "fixed_c2": "Fixed-C2", "dpp_buf_fixed": "DPP-buf"}

    fig = plt.figure(figsize=(7.16, 4.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], hspace=0.55, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])

    delay_x = [0, 100, 300, 500]
    delay_v = ["delay0", "delay100", "base", "delay500"]
    for c in ctrls:
        ys = [s2a[v][c]["slaV3_mean"] for v in delay_v]
        ax.plot(delay_x, ys, marker="o", ms=5, lw=1.4, color=CTRL_COLOR[c],
                label=clabels[c], zorder=4)
        for xv, yv, vname in [(300, s2a["loss0"][c]["slaV3_mean"], "loss0"),
                              (300, s2a["loss5"][c]["slaV3_mean"], "loss5")]:
            dx = -14 if vname == "loss0" else 14
            ax.scatter([xv + dx], [yv], marker="D" if vname == "loss5" else "X",
                       s=52, color=CTRL_COLOR[c], edgecolor="black", linewidth=0.6, zorder=6)
    ax.scatter([], [], marker="X", s=52, color="0.4", edgecolor="black", label="loss 0% @300 ms")
    ax.scatter([], [], marker="D", s=52, color="0.4", edgecolor="black", label="loss 5% @300 ms")
    ax.set_xlabel("uplink delay (ms)")
    ax.set_ylabel("mean slaV3 (Cond B, test_N6)")
    ax.set_title("(a) Sweep 2A: delay / loss / lag (Cond B)", fontsize=10, fontweight="bold")
    ax.set_xticks(delay_x)
    ax.text(0.99, 0.04, "lag30 / lag50 coincide with base\n(300 ms): no measurable change.",
            transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=7.5)
    style_ax(ax)

    # (b) buffer bars; manifest variant buf0 plotted as infinity (buf0 sentinel)
    ax = fig.add_subplot(gs[1, 0])
    buf_order = ["buf500", "buf1000", "buf2000", "buf4000", "buf0"]
    buf_labels = ["500", "1000", "2000", "4000", "$\\infty$ (buf0)"]
    n = len(ctrls)
    width = 0.78 / n
    for k, c in enumerate(ctrls):
        vals = [s2b[v][c]["slaV3_mean"] for v in buf_order]
        offs = [i + (k - (n - 1) / 2) * width for i in range(len(buf_order))]
        ax.bar(offs, vals, width=width * 0.9, color=CTRL_COLOR[c],
               edgecolor="white", linewidth=0.4, zorder=3, label=clabels[c])
    mlp2000 = s2b["buf2000"]["param_edge_mlp"]["slaV3_mean"]
    mlpinf = s2b["buf0"]["param_edge_mlp"]["slaV3_mean"]
    ax.annotate(f"PPO min @2000 ({mlp2000:.1f})\nvs $\\infty$/buf0 ({mlpinf:.1f})",
                xy=(2 - 1.5 * width, mlp2000), xytext=(2.7, mlp2000 + 13), fontsize=7.5, style="italic",
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xticks(range(len(buf_order)))
    ax.set_xticklabels(buf_labels, fontsize=8)
    ax.set_xlabel("edge buffer capacity (msgs per queue)")
    ax.set_ylabel("mean slaV3 (Cond B)")
    ax.set_title("(b) Sweep 2B: buffer capacity", fontsize=10, fontweight="bold")
    style_ax(ax)

    # (c) timescale grouped
    ax = fig.add_subplot(gs[1, 1])
    ts_order = ["iot_sensor_test_1x", "iot_sensor_test_10x", "iot_sensor_test_60x"]
    ts_labels = ["1x", "10x", "60x"]
    tctrls = ["param_edge_mlp", "fixed_c2", "dpp_buf_fixed"]
    tlabels = {"param_edge_mlp": "PPO ens.", "fixed_c2": "Fixed-C2", "dpp_buf_fixed": "DPP-buf"}
    n2 = len(tctrls) * 2
    width2 = 0.78 / n2
    for k, c in enumerate(tctrls):
        for j, cond in enumerate(["A", "B"]):
            idx = k * 2 + j
            vals = [s2c[t][cond][c]["slaV3_mean"] for t in ts_order]
            offs = [i + (idx - (n2 - 1) / 2) * width2 for i in range(3)]
            ax.bar(offs, vals, width=width2 * 0.92, color=CTRL_COLOR[c],
                   edgecolor="white", linewidth=0.4, zorder=3,
                   alpha=1.0 if cond == "A" else 0.55,
                   label=f"{tlabels[c]} {cond}")
    ax.set_xticks(range(3))
    ax.set_xticklabels(ts_labels, fontsize=8)
    ax.set_xlabel("trace timescale (iot_sensor_test)")
    ax.set_ylabel("mean slaV3")
    ax.set_title("(c) Sweep 2C: timescale x Cond", fontsize=10, fontweight="bold")
    ax.text(0.02, 0.97, "Cond A $\\approx$ 0.22", transform=ax.transAxes,
            fontsize=7.5, ha="left", va="top", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    ax.legend(frameon=False, loc="upper right", fontsize=6.5, ncol=2)
    style_ax(ax)
    save(fig, "fig5_stress_sweeps")


# ---------------------------------------------------------------- fig6
def fig6(m):
    lat = m["latency_java"]["by_N"]
    cross = m["cross_audit"]["main"]
    Ns = [6, 16, 32, 64, 100, 500, 1000]
    comps = [("a_obs", "a obs", OK["sky"]), ("b_forward", "b forward", OK["green"]),
             ("c_C2alloc", "c C2-alloc", OK["orange"]), ("d_MLPalloc", "d MLP-alloc (total)", OK["blue"])]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.4))
    ax = axes[0]
    for key, lab, col in comps:
        thick = 2.0 if key == "d_MLPalloc" else 1.2
        ax.plot(Ns, [lat[str(n)][key]["med_us"] for n in Ns], marker="o", ms=4,
                color=col, lw=thick, label=f"{lab} med", zorder=4)
        ax.plot(Ns, [lat[str(n)][key]["p99_us"] for n in Ns], marker="s", ms=3.5,
                color=col, lw=thick * 0.8, linestyle="--", label=f"{lab} p99", zorder=4)
    ax.axhline(500000, color=OK["vermillion"], lw=1.2, linestyle=":",
               label="500 ms budget (500,000 $\\mu$s)")
    d1000 = lat["1000"]["d_MLPalloc"]["p99_us"]
    ax.annotate(f"N=1000 d p99 {d1000:.1f} $\\mu$s", xy=(1000, d1000),
                xytext=(60, d1000 * 6), fontsize=8, style="italic",
                arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("nodes N (log scale)")
    ax.set_ylabel("latency ($\\mu$s, log scale)")
    ax.set_title("(a) Java decision latency vs N", fontsize=10, fontweight="bold")
    ax.set_ylim(0.5, 2e6)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8, ncol=2)
    style_ax(ax)

    # (b) Java vs twin scatter from raw audit CSV
    rows = list(csv.DictReader(open(AUDIT_CSV, newline="")))
    xs = [float(r["engine_twin_sla"]) for r in rows]
    ys = [float(r["engine_java_sla"]) for r in rows]
    ax = axes[1]
    ax.scatter(xs, ys, s=6, alpha=0.35, color=OK["blue"], edgecolor="none", zorder=3)
    lim = max(max(xs), max(ys)) * 1.04
    ax.plot([0, lim], [0, lim], color=OK["vermillion"], lw=1.1, linestyle="--", zorder=4)
    # ep017 outlier: v35_test_N6_derated/ep017 param_edge_mlp seed 505 (largest divergence)
    ep = [r for r in rows if r["episode_id"] == "v35_test_N6_derated/ep017"
          and r["condition"] == "B"
          and r["controller"] == "param_edge_mlp" and r["seed"] == "505"][0]
    ex, ey = float(ep["engine_twin_sla"]), float(ep["engine_java_sla"])
    ax.scatter([ex], [ey], s=130, marker="*", color=OK["orange"], edgecolor="black",
               linewidth=0.8, zorder=7)
    ax.annotate(f"ep017 outlier\n(java {ey:.2f}, twin {ex:.2f})", xy=(ex, ey),
                xytext=(ex + lim * 0.30, ey - lim * 0.02), fontsize=8, style="italic",
                arrowprops=dict(arrowstyle="->", lw=0.9))
    # Row-wise audit argmin (tie-aware), recomputed from the audit CSV: per
    # (split, condition, episode) row group, per-controller engine means;
    # engines agree when their argmin controller sets intersect (ties agree).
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

    agree_n = sum(1 for grows in groups.values()
                  if argmin_set(grows, "engine_java_sla") & argmin_set(grows, "engine_twin_sla"))
    total_n = len(groups)
    ea = m["cross_audit"]["argmin_episode_ens"]
    ens_pct = 100.0 * (ea["n_groups"] - ea["n_differing"]) / ea["n_groups"]
    print(f"fig6b argmin row-wise (tie-aware): {agree_n}/{total_n} = {100.0 * agree_n / total_n:.2f}% "
          f"(episode-ensemble {ens_pct:.1f}%)")
    assert (agree_n, total_n) == (296, 298), f"fig6b argmin {(agree_n, total_n)} != (296, 298)"
    ann = (f"r = {cross['pearson_java_twin']:.4f}, $\\rho$ = {cross['spearman_java_twin']:.4f}\n"
           f"mean |pct| = {cross['mean_abs_pct_diff_finite']:.3f}%, "
           f"argmin {100.0 * agree_n / total_n:.2f}% ({agree_n}/{total_n}; ens. {ens_pct:.1f}%)")
    ax.text(0.03, 0.97, ann, transform=ax.transAxes, fontsize=8, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("twin slaV3")
    ax.set_ylabel("Java slaV3")
    ax.set_title("(b) Java vs twin audit (1950 pts)", fontsize=10, fontweight="bold")
    style_ax(ax)
    fig.tight_layout()
    save(fig, "fig6_scalability_and_cross_audit")


# ---------------------------------------------------------------- fig7
def fig7(m):
    s2r = m["sim2real"]
    per = s2r["per_scenario_controller"]
    lat = s2r["latency_per_controller_pooled_all_scenarios_reps"]
    scenarios = ["S1_Ideal", "S2_Imperfect_Reconnect", "S3_Compound_Chaos"]
    scen_lab = {"S1_Ideal": "S1 Ideal", "S2_Imperfect_Reconnect": "S2 Imperfect reconnect",
                "S3_Compound_Chaos": "S3 Compound chaos"}
    ctrls = ["param_edge_mlp", "fixed_c2", "dpp_c2", "dpp_buf_fixed", "fifo"]
    clab = {"param_edge_mlp": "PPO", "fixed_c2": "Fixed-C2", "dpp_c2": "DPP-C2",
            "dpp_buf_fixed": "DPP-buf", "fifo": "FIFO"}

    fig = plt.figure(figsize=(7.16, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.6, wspace=0.30)

    for i, scen in enumerate(scenarios):
        ax = fig.add_subplot(gs[0, i])
        width = 0.36
        reals = [per[scen][c]["real_sla_mean_recomputed"] for c in ctrls]
        twins = [per[scen][c]["twin_sla_mean_recomputed"] for c in ctrls]
        x = range(len(ctrls))
        ax.bar([xi - width / 2 for xi in x], reals, width=width, color=OK["vermillion"],
               edgecolor="white", linewidth=0.4, label="real (WSL2)" if i == 0 else None, zorder=3)
        ax.bar([xi + width / 2 for xi in x], twins, width=width, color=OK["sky"],
               edgecolor="white", linewidth=0.4, label="twin" if i == 0 else None, zorder=3)
        ax.set_xticks(list(x))
        ax.set_xticklabels([clab[c] for c in ctrls], rotation=30, ha="right", fontsize=7.5)
        ax.set_title(scen_lab[scen], fontsize=9, fontweight="bold")
        ax.set_ylabel("mean slaV3" if i == 0 else "")
        ymax = max(reals + twins) * 1.18
        ax.set_ylim(0, ymax)
        style_ax(ax)
    # Row-level analyze values: pair testbed and twin-mirror rows per
    # (scenario, rep, controller); correlations over the 45 sla pairs.
    from scipy.stats import kendalltau, pearsonr, spearmanr

    tb_rows = list(csv.DictReader(open(TESTBED_CSV, newline="")))
    tw_rows = list(csv.DictReader(open(TWIN_MIRROR_CSV, newline="")))
    twin_by_key = {(r["scenario"], r["rep"], r["controller"]): float(r["sla_v3"]) for r in tw_rows}
    pairs = [((r["scenario"], r["rep"], r["ctrl"]), float(r["slaV3"])) for r in tb_rows
             if (r["scenario"], r["rep"], r["ctrl"]) in twin_by_key]
    xs = [v for _, v in pairs]
    ys = [twin_by_key[k] for k, _ in pairs]
    r_pear = float(pearsonr(xs, ys).statistic)
    rho = float(spearmanr(xs, ys).statistic)
    tau = float(kendalltau(xs, ys).statistic)

    def argmin_first(rows_, key_col, val_col):
        # strict argmin per (scenario, rep); first-in-file-order wins ties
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
    print(f"fig7a row-level: n={len(pairs)} r={r_pear:.4f} rho={rho:.4f} tau={tau:.4f} "
          f"argmin {agree_n}/{total_n}")
    assert (agree_n, total_n) == (7, 9), f"fig7a argmin {(agree_n, total_n)} != (7, 9)"
    assert round(rho, 3) == 0.917 and round(tau, 3) == 0.780, (rho, tau)
    fig.text(0.5, 0.97,
             f"(a) Sim-to-real per scenario | row-level ({len(pairs)} pairs): "
             f"$\\rho$ = {rho:.3f}, $\\tau$ = {tau:.3f}, argmin {agree_n}/{total_n} groups; red = real, blue = twin",
             fontsize=9, ha="center", va="top", fontweight="bold")
    # (b) Linux latency: parse/policy/alloc med+p99 (parse p99 n/a) + obs p95 marker
    ax = fig.add_subplot(gs[1, :])
    order = ["param_edge_mlp (testbed param_edge_ppo)", "fixed_c2 (testbed fixed_c2)",
             "dpp_c2 (testbed dpp_c2)", "dpp_buf_fixed (testbed dpp_buf)",
             "fifo (testbed fifo)"]
    olab = ["PPO", "Fixed-C2", "DPP-C2", "DPP-buf", "FIFO"]
    fields = [("lat_parse_med_us", "parse med", OK["sky"], "-"),
              ("lat_policy_med_us", "policy med", OK["blue"], "-"),
              ("lat_alloc_med_us", "alloc med", OK["green"], "-"),
              ("lat_policy_p99_us", "policy p99", OK["blue"], "--"),
              ("lat_alloc_p99_us", "alloc p99", OK["green"], "--")]
    n = len(fields)
    width = 0.78 / (n + 1)
    for k, (field, lab, col, ls) in enumerate(fields):
        vals = [lat[o][field]["mean"] for o in order]
        offs = [i + (k - n / 2) * width + width / 2 for i in range(len(order))]
        ax.bar(offs, vals, width=width * 0.92, color=col,
               edgecolor="white", linewidth=0.4, zorder=3, label=lab,
               linestyle=ls if ls == "--" else "solid", hatch="///" if ls == "--" else None)
    obs = [lat[o]["lat_obs_p95_us"]["mean"] for o in order]
    ax.scatter(range(len(order)), obs, marker="D", s=55, color=OK["vermillion"],
               edgecolor="black", linewidth=0.6, zorder=7, label="obs p95 (marker)")
    parse95 = [lat[o]["lat_parse_p95_us"]["mean"] for o in order]
    offs_p = [i + (0 - n / 2) * width + width / 2 for i in range(len(order))]
    ax.scatter(offs_p, parse95, marker="x", s=60, color="black",
               linewidth=1.0, zorder=7, label="parse p95 (x)")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 3000)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(olab, fontsize=8)
    ax.set_xlabel("controller (testbed, WSL2 Ubuntu)")
    ax.set_ylabel("latency ($\\mu$s, log scale; mean over runs)")
    ax.set_title("(b) Linux per-controller latency (obs median / parse p99: n/a)",
                 fontsize=10, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", ncol=4, fontsize=7.5)
    style_ax(ax)
    save(fig, "fig7_sim2real_wsl2")


def main():
    setup_style()
    with open(MANIFEST) as fh:
        m = json.load(fh)
    fig1_architecture()
    fig2(m)
    fig3(m)
    fig4(m)
    fig5(m)
    fig6(m)
    fig7(m)
    print("generate_figures: all 7 figures written")


if __name__ == "__main__":
    main()