#!/usr/bin/env python3
"""Generate the five paper_v2 publication-grade vector figures (PDF + SVG)
plus figures_manifest.json strictly from frozen on-disk JSON receipts.

Design rules enforced in code:
  * Every plotted value, CI, p-value, latency, count and hash is loaded
    programmatically from pinned receipts (no hand-typed result arrays).
  * Source receipt SHA-256 values are verified against both script pins and
    paper_v2/build_spec.json expected hashes; any drift aborts generation.
  * Selectable vector text: pdf.fonttype=42, ps.fonttype=42, svg.fonttype='none',
    text.usetex=False.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

T0 = time.perf_counter()

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_REL = "paper_v2/scripts/generate_v2_figures.py"
BUILD_SPEC = "paper_v2/build_spec.json"
BUNDLE = "docs/V2_FINAL_PAPER_EVIDENCE_BUNDLE.md"
LOCKED = "v2/reports/v2_final_locked_test_receipt.json"
PARITY = "v2/reports/v2_java_bridge_parity_receipt.json"
PILOT = "v2/reports/v22c_pilot_receipt.json"
PHYS = "v2/reports/v22c_physics_identifiability_receipt.json"
V214 = "v2/reports/v214_proof_of_life_receipt.json"
V22B = "v2/reports/v22b_pilot_receipt.json"
V22 = "v2/reports/v22_pilot_receipt.json"
AUDIT212 = "v2/reports/v212_audit_m2a_m3.json"
CKPT = "v2/checkpoints/v22c_pilot_best.json"
GATES = "v2/reports/phase1_gate_receipts.json"

OUT_DIR = ROOT / "paper_v2" / "figures"
MANIFEST_PATH = OUT_DIR / "figures_manifest.json"

# Frozen pins (provenance constants, not experimental data). Any drift aborts.
EXPECTED_SHA256 = {
    BUILD_SPEC: "75389616058ffae1ddce6272ecbdeae7116af206d556045179e6f91a5ceabe80",
    BUNDLE: "51c75982a96c50eddad5923aa34227671c6783148754b4fc47a5bf00a2a57d3b",
    LOCKED: "9d45c75c59d550c0eb031a3644a103d3d2b1682d456df4a45434754f24460bdd",
    PARITY: "fe0295a961ae1c8865ef1c627777659a2eb9c31d727a86906300375a6c5efac5",
    PILOT: "b81cdf34c13b40053cccf7cb5c2f49f75eb330a494ea0dbfa01d1f3fd1aad229",
    PHYS: "697d2f23f6c3f899cfa099b0fe34abe5c52c85b8b0c17eb6df983174060e21a1",
    V214: "263eef4d04b7460f0f266c30fe1a7f25fa3d2d70f89aa9849900d84e832cbf52",
    V22B: "3fba2d76db283ec4827064d47bd9deb2d58f4d2470eccc188bdded8c37318992",
    V22: "81bed8bdc4fb40d413d2141a654e29d7bd26a9329a22e9920c9c949855805f80",
    AUDIT212: "c620833a776c70fb701a3b4e219e35a2a290d1fccaf40efeb9b86526ae7b497a",
    CKPT: "55c14de853931c7cbb604121ff8d4378d18e14ca843ad298062237ba75e11c7a",
    GATES: "6d47a5c1aaa9d602de4a52800d0e71e470d0f5427539ac17719a72273d454e34",
}
JSON_SOURCES = [LOCKED, PARITY, PILOT, PHYS, V214, V22B, V22, AUDIT212, CKPT, GATES]

# Okabe-Ito colourblind-safe palette + neutral ink.
BLACK = "#000000"
INK = "#1A1A1A"
GREY = "#666666"
LGREY = "#A6A6A6"
BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERM = "#D55E00"
PURPLE = "#CC79A7"
YELLOW = "#F0E442"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 7.6,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.35,
        "grid.alpha": 0.55,
        "axes.grid": False,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "svg.hashsalt": "v2-paper-lock-2026",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

SRC = {}  # rel -> {"bytes", "sha256", "data"}
VERIFIED = {}  # manifest source_receipts map


# ----------------------------------------------------------------------------
# Pinning / loading helpers
# ----------------------------------------------------------------------------
def sha256_bytes(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def verify_and_load_sources():
    # 1) build_spec pinned in script
    bs_path = ROOT / BUILD_SPEC
    bs_bytes = bs_path.read_bytes()
    bs_sha = sha256_bytes(bs_bytes)
    if bs_sha != EXPECTED_SHA256[BUILD_SPEC]:
        raise RuntimeError(
            f"build_spec sha drift: actual {bs_sha} != script pin {EXPECTED_SHA256[BUILD_SPEC]}"
        )
    bs = json.loads(bs_bytes.decode("utf-8-sig"))
    bs_files = bs["evidence_integrity"]["files"]

    # 2) every other source: actual == script pin == build_spec expected sha
    for rel in EXPECTED_SHA256:
        if rel == BUILD_SPEC:
            continue
        path = ROOT / rel
        buf = path.read_bytes()
        actual = sha256_bytes(buf)
        pin = EXPECTED_SHA256[rel]
        if rel not in bs_files:
            raise RuntimeError(f"build_spec has no pin for {rel}")
        bs_sha_expected = bs_files[rel]["sha256"]
        bs_bytes_expected = bs_files[rel]["bytes"]
        if actual != pin:
            raise RuntimeError(f"sha drift vs script pin for {rel}: {actual} != {pin}")
        if actual != bs_sha_expected:
            raise RuntimeError(
                f"sha drift vs build_spec for {rel}: {actual} != {bs_sha_expected}"
            )
        if len(buf) != int(bs_bytes_expected):
            raise RuntimeError(
                f"byte drift vs build_spec for {rel}: {len(buf)} != {bs_bytes_expected}"
            )
        rec = {
            "bytes": len(buf),
            "sha256": actual,
            "build_spec_sha256": bs_sha_expected,
            "script_pin_sha256": pin,
            "matches_build_spec": True,
            "matches_script_pin": True,
        }
        if rel in JSON_SOURCES:
            rec["data"] = json.loads(buf.decode("utf-8-sig"))
        SRC[rel] = rec
        VERIFIED[rel] = {k: rec[k] for k in rec if k != "data"}
    VERIFIED[BUILD_SPEC] = {
        "bytes": len(bs_bytes),
        "sha256": bs_sha,
        "script_pin_sha256": EXPECTED_SHA256[BUILD_SPEC],
        "matches_build_spec": True,
        "matches_script_pin": True,
        "note": "build_spec itself pinned by script; expected hashes for all other sources read from it",
    }
    return bs


# ----------------------------------------------------------------------------
# Formatting / plotting helpers
# ----------------------------------------------------------------------------
def fmt_signed(x: float, big: int = 2, small: int = 3) -> str:
    x = float(x)
    ax = abs(x)
    if ax >= 1.0:
        return f"{x:+.{big}f}"
    if ax >= 0.01:
        return f"{x:+.{small}f}"
    if ax >= 0.001:
        return f"{x:+.4f}"
    if ax == 0.0:
        return "+0.000"
    return f"{x:+.1e}"


def fmt_p(p: float) -> str:
    p = float(p)
    if p >= 0.001:
        return f"{p:.3g}"
    return f"{p:.2e}"


def fmt_stars(p: float | None) -> str:
    if p is None:
        return ""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def style_axis(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="-", linewidth=0.35, color="#D9D9D9", alpha=0.55)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)


SAVED = []


def save_figure(fig, stem: str):
    """Save both vector formats with selectable text; no clipping."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    svg_path = OUT_DIR / f"{stem}.svg"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    preview_dir = os.environ.get("V2_FIG_PREVIEW_DIR")
    if preview_dir:
        pdir = Path(preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        # Re-render from saved? Figure already closed; preview done in callers opt.
    return [pdf_path, svg_path]


def save_preview(fig, stem: str):
    preview_dir = os.environ.get("V2_FIG_PREVIEW_DIR")
    if preview_dir:
        pdir = Path(preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdir / f"{stem}.png", format="png", dpi=150, bbox_inches="tight", pad_inches=0.05)


# ----------------------------------------------------------------------------
# Figure 1 - Architecture and pure-Java deployment
# ----------------------------------------------------------------------------
def make_fig1():
    ckpt = SRC[CKPT]["data"]
    locked = SRC[LOCKED]["data"]
    parity = SRC[PARITY]["data"]
    pilot = SRC[PILOT]["data"]

    dims = ckpt["dims"]
    g_dim, local_dim, z_ctx = dims["g_dim"], dims["local_dim"], dims["z_ctx_dim"]
    gru_h, node_h = dims["gru_hidden"], dims["node_hidden"]

    ck = parity["checkpoint"]
    params_py = ck["actor_param_count_python"]
    params_java = ck["actor_param_count_java"]
    bd = ck["param_breakdown"]
    assert params_py == params_java
    assert sum(bd.values()) == params_py
    assert pilot["gates_summary"]["params"]["actor_exported"] == params_py
    assert pilot["gates_summary"]["params"]["breakdown"]["gru"] == bd["gru"]
    assert pilot["gates_summary"]["params"]["breakdown"]["node_mlp"] == bd["node_mlp"]

    pc = locked["policy_contract"]
    cad = pc["cadences"]["V2.2c-u40-cm64"]
    m_rb, m_node = int(cad[0]), int(cad[1])
    cfg = pilot["train_summary"]["config"]
    assert int(cfg["M_rb"]) == m_rb and int(cfg["M_node"]) == m_node
    assert int(cfg["M_rb"]) > 0 and int(cfg["M_node"]) > 0

    tr = pc["trust_region"]
    low_rule, high_rule = tr["low"], tr["high"]
    m_low = re.fullmatch(r"([0-9.]+)\*rb_base if b_cap>0 else ([0-9.]+)", low_rule)
    m_high = re.fullmatch(
        r"min\(([0-9.]+), rb_base\+([0-9.]+)\) if b_cap>0 else ([0-9.]+)", high_rule
    )
    if not (m_low and m_high):
        raise RuntimeError(f"unexpected trust-region formula strings: {low_rule!r} / {high_rule!r}")
    coeff, zero_val = m_low.group(1), m_low.group(2)
    cap, plus, pos_zero = m_high.group(1), m_high.group(2), m_high.group(3)

    par = parity["parity"]
    recheck = par["python_independent_recheck"]
    max_diff = max(
        float(recheck["max_abs_diff"]),
        max(float(v["max_abs_diff_required"]) for v in par["by_N"].values()),
    )
    assert bool(recheck["all_pass"]) is True
    n_scalars = int(recheck["n_scalar_values_checked"])
    s0 = par["step0_zero_head_rpq"]
    act0 = float(s0["max_abs_diff_actions"])
    assert bool(s0["pass"]) is True and act0 == 0.0
    cases0 = int(s0["cases_count"])

    bench = parity["latency"]["benchmark"]
    Ns = sorted(int(k) for k in bench)
    am_us = [float(bench[str(n)]["amortized_per64_ms"]) * 1000.0 for n in Ns]
    mean_ms = [float(bench[str(n)]["mean_ms"]) for n in Ns]
    java_major = re.search(r"javac\s+(\d+)", parity["toolchain"]["javac_version"]).group(1)

    fig = plt.figure(figsize=(7.2, 3.75))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x0, y0, x1, y1, fc, ec, lw=0.9, rad=0.9):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                boxstyle=f"round,pad=0,rounding_size={rad}",
                linewidth=lw,
                edgecolor=ec,
                facecolor=fc,
                zorder=2,
            )
        )

    def arrow(x0, y0, x1, y1, color="#333333", ls="-", lw=1.05):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=9.5,
                linewidth=lw,
                linestyle=ls,
                color=color,
                zorder=5,
                shrinkA=0,
                shrinkB=0,
            )
        )

    def box_text(xc, y_top, title, lines, body_fs=6.0, title_fs=7.0, title_gap=2.6, line_gap=2.25):
        ax.text(
            xc,
            y_top - title_gap,
            title,
            ha="center",
            va="top",
            fontsize=title_fs,
            fontweight="bold",
            color=INK,
            zorder=6,
        )
        yy = y_top - title_gap - 2.55
        for ln in lines:
            ax.text(xc, yy, ln, ha="center", va="top", fontsize=body_fs, color=INK, zorder=6)
            yy -= line_gap

    ax.text(
        0.8,
        49.9,
        "ShadowNet-V2 Two-Timescale Safe-Residual Architecture and Pure-Java Deployment",
        ha="left",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color="#111111",
    )

    # Main pipeline boxes
    y0, y1 = 28.0, 42.0
    box(0.8, y0, 17.2, y1, "#E9F2FB", BLUE)
    box(20.2, y0, 41.2, y1, "#FDF1DF", "#C98500")
    box(44.2, y0, 60.2, y1, "#E4F3EC", GREEN)
    box(63.2, y0, 86.5, y1, "#F2EAF7", PURPLE)

    box_text(
        9.0,
        y1,
        "Causal Observer",
        [
            f"global G_DIM = {g_dim}",
            f"local = {local_dim} | z_ctx = {z_ctx}",
            "strictly causal telemetry",
            "clipped, no future state",
        ],
    )
    box_text(
        30.7,
        y1,
        "Frozen ShadowNet-V2 Actor",
        [
            f"{params_py:,} parameters (Python = Java)",
            f"GRU({gru_h}) + permutation-",
            f"invariant NodeMLP({node_h})",
            "rb / context residual heads",
        ],
    )
    box_text(
        52.2,
        y1,
        "Two-Timescale Hold",
        [
            f"M_rb = {m_rb} ticks",
            f"M_node = {m_node} ticks",
            "sample-and-hold residuals",
            "between control updates",
        ],
    )
    box_text(
        74.85,
        y1,
        "Safe Trust-Region Projection",
        [
            f"b_cap = 0:  [{zero_val}, {pos_zero}]",
            f"b_cap > 0:  [{coeff}*rb_base,",
            f"min({cap}, rb_base+{plus})]",
            "residual clipped inside region",
        ],
    )

    for xa, xb in [(17.2, 20.2), (41.2, 44.2), (60.2, 63.2)]:
        arrow(xa, 35.0, xb, 35.0)
    arrow(86.5, 35.0, 97.6, 35.0)
    ax.text(92.0, 36.7, "executed\naction", ha="center", va="bottom", fontsize=6.4, color=INK)

    # Bottom-left: pure-Java deployment callout
    jx0, jx1, jy0, jy1 = 0.8, 55.2, 3.0, 19.5
    box(jx0, jy0, jx1, jy1, "#FFF7D6", "#8A6D00")
    box_text(
        0.5 * (jx0 + jx1),
        jy1,
        "Pure-Java JVM Deployment (JDK " + java_major + ", zero external deps)",
        [
            f"Cross-language parity: max |diff| = {max_diff:.2e} over {n_scalars:,} scalars",
            f"Step-0 zero-head RPQ actions exact: {act0:.1f} ({cases0} cases)",
            f"Amortized /{m_rb}-tick overhead: {min(am_us):.3f}-{max(am_us):.3f} μs (N={Ns[0]}-{Ns[-1]})",
            f"Warmed-JVM mean latency: {mean_ms[0]:.4f}-{mean_ms[-1]:.4f} ms (N={Ns[0]}-{Ns[-1]})",
        ],
        body_fs=6.25,
        title_fs=7.0,
    )
    arrow(30.7, y0, 30.7, jy1 + 0.2, color="#7A5C00", ls=(0, (3, 2)))
    ax.text(
        31.6,
        23.6,
        "exported JSON weights (frozen checkpoint)",
        ha="left",
        va="center",
        fontsize=6.2,
        color="#5A4400",
    )

    # Bottom-right: RPQ rule base feeding the residual projection
    rx0, rx1, ry0, ry1 = 59.2, 86.5, 6.2, 19.5
    box(rx0, ry0, rx1, ry1, "#F1F1F1", "#666666")
    box_text(
        0.5 * (rx0 + rx1),
        ry1,
        "Rule-Proactive-Queue (RPQ)",
        [
            "rule rb_base from causal obs",
            "delta_n = delta_b = 0",
            "cadence-independent base",
        ],
        body_fs=6.2,
    )
    arrow(74.85, ry1, 74.85, y0 - 0.2, color="#333333")
    ax.text(
        73.7,
        23.6,
        "rb_base (rule)",
        ha="right",
        va="center",
        fontsize=6.2,
        color=INK,
    )

    save_preview(fig, "fig1_architecture_two_timescale")
    files = save_figure(fig, "fig1_architecture_two_timescale")
    return {
        "stem": "fig1_architecture_two_timescale",
        "title": "ShadowNet-V2 Two-Timescale Safe-Residual Architecture and Pure-Java Deployment",
        "panels": ["single-panel architecture block diagram"],
        "source_receipts_used": [CKPT, LOCKED, PARITY, PILOT],
        "data_paths": [
            f"{CKPT}:dims.{g_dim}/{local_dim}/{z_ctx}/{gru_h}/{node_h}",
            f"{PARITY}:checkpoint.actor_param_count_python/actor_param_count_java/param_breakdown",
            f"{PILOT}:train_summary.config.M_rb/M_node;gates_summary.params.actor_exported",
            f"{LOCKED}:policy_contract.cadences['V2.2c-u40-cm64'];policy_contract.trust_region.low/high",
            f"{PARITY}:parity.python_independent_recheck;parity.step0_zero_head_rpq;latency.benchmark",
        ],
        "files": files,
        "plotted_constants": {
            "g_dim": g_dim,
            "local_dim": local_dim,
            "z_ctx_dim": z_ctx,
            "gru_hidden": gru_h,
            "node_hidden": node_h,
            "actor_params": params_py,
            "m_rb": m_rb,
            "m_node": m_node,
            "max_abs_diff": max_diff,
            "n_scalars": n_scalars,
            "amortized_us_min": min(am_us),
            "amortized_us_max": max(am_us),
        },
    }


# ----------------------------------------------------------------------------
# Figure 2 - Generalization arc and causal identifiability asymmetry
# ----------------------------------------------------------------------------
def make_fig2():
    locked = SRC[LOCKED]["data"]
    phys_r = SRC[PHYS]["data"]
    v214 = SRC[V214]["data"]
    audit212 = SRC[AUDIT212]["data"]

    arc = locked["phase2_arc_data"]
    rows = arc["rows"]
    rpq_overall = rows["RPQ"]["overall160"]
    assert rows["RPQ"]["delta_vs_rpq"]["overall160"] == 0.0

    oof = arc["oof_causal_oracle"]
    oof_delta = float(oof["overall"]) - rpq_overall
    phys = phys_r["track3_identifiability"]
    ocb = phys["causal_oracle_upper_bound"]
    n_fullval = int(phys["labels"]["n_slots"])
    assert abs(ocb["overall_captured_pts"] - oof["captured_pts"]["overall"]) < 1e-9
    assert abs(ocb["CondA_captured"] - oof["captured_pts"]["CondA80"]) < 1e-9
    assert abs(ocb["CondB_captured"] - oof["captured_pts"]["CondB80"]) < 1e-9

    arcs = [
        ("Static Oracle", float(rows["Static_oracle"]["delta_vs_rpq"]["overall160"]), "#7F7F7F", "D"),
        ("OOF Causal Oracle", oof_delta, PURPLE, "P"),
        (
            "V2.2c Safe-Res u40 (best)",
            float(rows["V2.2c_SafeResidual_best_u40_cm64"]["delta_vs_rpq"]["overall160"]),
            BLUE,
            "o",
        ),
        ("RPQ (reference)", 0.0, BLACK, "s"),
        (
            "V2.2b phys-flip u30 (best)",
            float(rows["V2.2b_physics_flipped_u30_best_trained"]["delta_vs_rpq"]["overall160"]),
            SKY,
            "o",
        ),
        (
            "V2.2 misaligned u20 (final)",
            float(rows["V2.2_misaligned_u20_final"]["delta_vs_rpq"]["overall160"]),
            ORANGE,
            "o",
        ),
        (
            "V2.2b phys-flip u60 (final)",
            float(rows["V2.2b_physics_flipped_u60_final"]["delta_vs_rpq"]["overall160"]),
            VERM,
            "o",
        ),
    ]
    # order top-to-bottom as listed
    v22b_u60_delta = arcs[-1][1]
    v22c_u40_delta = arcs[2][1]
    gap_closure = (v22b_u60_delta - v22c_u40_delta) / v22b_u60_delta * 100.0
    derived = arc["derived"]
    assert abs(gap_closure - float(derived["gap_reduction_v22b_u60_to_v22c_u40_pct"])) < 1e-9
    n32_gain = float(rows["V2.2c_SafeResidual_best_u40_cm64"]["N32_80"]) - float(
        rows["RPQ"]["N32_80"]
    )
    assert abs(n32_gain - float(derived["n32_gain_v22c_u40_vs_rpq"])) < 1e-9
    n6_delta = float(rows["V2.2c_SafeResidual_best_u40_cm64"]["N6_80"]) - float(
        rows["RPQ"]["N6_80"]
    )

    probe = phys["probe_summary"]
    auc_cond = float(probe["max_auc_by_task"]["y_cond"])
    assert abs(auc_cond - float(probe["min_auc_by_task"]["y_cond"])) < 1e-12
    top_feat = probe["best_per_task"]["y_cond"]["top5"][0]
    dir_tasks = sorted(
        k for k in probe["max_auc_by_task"] if ("higher_rb" in k or "lower_rb" in k)
    )
    assert len(dir_tasks) == 2
    dir_auc_min = min(float(probe["min_auc_by_task"][t]) for t in dir_tasks)
    dir_auc_max = max(float(probe["max_auc_by_task"][t]) for t in dir_tasks)

    # V2.1.4b site data: load from v214 master_table + v212 per-slot static grid
    mt = {r["id"]: r for r in v214["master_table"]}
    ep1, ep4 = mt["Ep1"], mt["Ep4"]
    p214 = locked["phase214_site_data"]

    def slot_key(row):
        return f"{row['episode']}|{row['suite']}|{row['cond']}"

    def static_best(slot_key_str):
        slot = audit212["part1_per_slot"][slot_key_str]
        smap = {rb: float(v["slaV3"]) for rb, v in slot["static"].items()}
        rb_best = min(smap, key=smap.get)
        return smap[rb_best], rb_best

    ep1_static, ep1_static_rb = static_best(slot_key(ep1))
    ep4_static, ep4_static_rb = static_best(slot_key(ep4))
    assert abs(ep1_static - float(p214["derived"]["ep1_static_oracle"])) < 1e-9
    ep4_row_214 = next(r for r in p214["rows"] if r["id"] == "Ep4")
    assert abs(ep4_static - float(ep4_row_214["best_static_grid"]["sla"])) < 1e-9

    ep1_final, ep1_rpq = float(ep1["final_cadence"]), float(ep1["rpq_sla"])
    ep1_delta = ep1_final - ep1_rpq
    assert abs(ep1_delta - float(ep1["d_cadence_vs_rpq"])) < 1e-9
    ep4_final, ep4_rpq = float(ep4["final_cadence"]), float(ep4["rpq_sla"])
    ep4_delta = ep4_final - ep4_rpq
    assert abs(ep4_delta - float(ep4["d_cadence_vs_rpq"])) < 1e-9
    d4 = ep4["diag_cadence"]
    ep4_worst_pct = (float(d4["worst_age"]) - float(d4["rpq_worst_age"])) / float(
        d4["rpq_worst_age"]
    ) * 100.0
    ep4_mean_pct = (float(d4["mean_age"]) - float(d4["rpq_mean_age"])) / float(
        d4["rpq_mean_age"]
    ) * 100.0
    assert abs(ep4_worst_pct - float(p214["derived"]["ep4_worst_age_reduction_pct"])) < 1e-4
    assert abs(ep4_mean_pct - float(p214["derived"]["ep4_mean_age_reduction_pct"])) < 1e-4
    ep4_static_delta = ep4_static - ep4_rpq
    ep1_static_delta = ep1_static - ep1_rpq

    # ------------------------------- figure -------------------------------
    fig = plt.figure(figsize=(7.16, 3.75))
    ax_a = fig.add_axes([0.170, 0.165, 0.365, 0.745])
    ax_b1 = fig.add_axes([0.618, 0.615, 0.352, 0.295])
    ax_b2 = fig.add_axes([0.618, 0.140, 0.352, 0.345])

    # Panel (a): overall delta lollipop
    n = len(arcs)
    ys = np.arange(n - 1, -1, -1, dtype=float)
    for y, (label, val, col, mk) in zip(ys, arcs):
        is_hl = "V2.2c" in label
        ax_a.hlines(y, 0.0, val, color=col, linewidth=2.4 if is_hl else 1.5, zorder=2, alpha=0.85)
        ax_a.plot(
            [val],
            [y],
            marker=mk,
            markersize=8.5 if is_hl else 6.0,
            color=col,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
            linestyle="none",
        )
        off = 7.0 if is_hl else 5.4
        ax_a.annotate(
            f"{val:+.3f}" if abs(val) < 1 else f"{val:+.2f}",
            xy=(val, y),
            xytext=(off if val >= 0 else -off, 0),
            textcoords="offset points",
            ha="left" if val >= 0 else "right",
            va="center",
            fontsize=6.1,
            color=col if col != BLACK else INK,
            fontweight="bold" if is_hl else "normal",
        )
    ax_a.axvline(0.0, color="#333333", linestyle="--", linewidth=0.8, zorder=1)
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([a[0] for a in arcs], fontsize=6.6)
    for t, a in zip(ax_a.get_yticklabels(), arcs):
        if "V2.2c" in a[0]:
            t.set_fontweight("bold")
            t.set_color(BLUE)
    ax_a.set_xlim(-2.90, 8.55)
    ax_a.set_ylim(-0.65, n - 0.35)
    ax_a.set_xlabel(f"Overall Δ SLA_v3 vs RPQ on Full-Val {n_fullval} (pts; negative = better)")
    ax_a.set_title(f"(a) Validation generalization arc (Full-Val {n_fullval})", loc="left", fontsize=8.4, fontweight="bold")
    style_axis(ax_a, grid_axis="x")
    ax_a.tick_params(axis="y", length=0)

    ax_a.text(
        0.98,
        0.97,
        f"Gap closure u60 -> u40: {gap_closure:.2f}%\n"
        f"Large-N gain: {n32_gain:+.4f} pts vs RPQ\n"
        f"N6 delta: {n6_delta:+.4f} pts (worse)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6),
        zorder=7,
    )

    # Panel (b1): OOF causal oracle captured points
    cap = oof["captured_pts"]
    b1_labels = ["Overall", "Cond A", "Cond B"]
    b1_vals = [float(cap["overall"]), float(cap["CondA80"]), float(cap["CondB80"])]
    b1_cols = ["#4D4D4D", BLUE, VERM]
    xpos = np.arange(3)
    bars = ax_b1.bar(xpos, b1_vals, width=0.58, color=b1_cols, edgecolor="white", linewidth=0.5, zorder=3)
    for x, v in zip(xpos, b1_vals):
        ax_b1.text(
            x,
            v + (0.07 if v >= 0 else -0.07),
            f"{v:+.2f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=6.5,
            fontweight="bold" if x == 2 else "normal",
            color=INK,
        )
    ax_b1.axhline(0.0, color="#333333", linewidth=0.7, zorder=2)
    ax_b1.set_xticks(xpos)
    ax_b1.set_xticklabels(b1_labels, fontsize=6.8)
    ax_b1.set_ylabel("Captured pts vs RPQ", fontsize=7.0)
    ax_b1.set_ylim(-1.85, 4.65)
    ax_b1.set_xlim(-0.6, 2.6)
    ax_b1.set_title("(b) Causal identifiability asymmetry", loc="left", fontsize=8.4, fontweight="bold")
    style_axis(ax_b1, grid_axis="y")
    ax_b1.text(
        0.02,
        0.97,
        f"Cond-A classifier AUC = {auc_cond:.3f} (top feature {top_feat})\n"
        f"Direction AUC range = {dir_auc_min:.4f}-{dir_auc_max:.4f}",
        transform=ax_b1.transAxes,
        ha="left",
        va="top",
        fontsize=6.1,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6),
        zorder=7,
    )

    # Panel (b2): V2.1.4b site-specific breakthrough
    site_rows = [
        ("Ep4", ep4_delta, ep4_static_delta, ep4_final, ep4_static, ep4_worst_pct, ep4_mean_pct),
        ("Ep1", ep1_delta, ep1_static_delta, ep1_final, ep1_static, None, None),
    ]
    y_site = [1.0, 0.0]
    for (eid, delta, static_d, final, static, wpct, mpct), yy, col in zip(site_rows, y_site, [BLUE, "#3C8DC4"]):
        ax_b2.barh(
            yy,
            delta,
            height=0.60,
            color=col,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        ax_b2.plot(
            [static_d, static_d],
            [yy - 0.31, yy + 0.31],
            color="white",
            linewidth=1.8,
            zorder=5,
            solid_capstyle="butt",
        )
        ax_b2.plot(
            [static_d, static_d],
            [yy - 0.31, yy + 0.31],
            color="#1F4E79",
            linewidth=0.5,
            zorder=6,
        )
        if eid == "Ep4":
            txt = (
                f"Δ {delta:+.2f} pts vs RPQ\n"
                f"worst-age {wpct:+.2f}%, mean {mpct:+.2f}%\n"
                f"final-static {final - static:+.2f} pts"
            )
        else:
            txt = f"Δ {delta:+.2f} pts vs RPQ\nfinal {final:.3f} vs static {static:.3f}"
        ax_b2.text(
            0.55,
            yy,
            txt,
            ha="left",
            va="center",
            fontsize=5.65,
            color=INK,
            zorder=7,
            linespacing=1.18,
        )
    ax_b2.axvline(0.0, color="#333333", linewidth=0.8, linestyle="--", zorder=2)
    ax_b2.set_yticks(y_site)
    ax_b2.set_yticklabels([f"Ep4 ({ep4['cond']})", f"Ep1 ({ep1['cond']})"], fontsize=6.9)
    ax_b2.set_xlim(-13.6, 17.0)
    ax_b2.set_ylim(-0.55, 1.78)
    ax_b2.set_xticks([-12, -8, -4, 0, 4, 8, 12, 16])
    ax_b2.set_xlabel("Δ SLA_v3 vs RPQ (pts; negative = better)")
    ax_b2.set_title(
        "V2.1.4b site-specific breakthrough", loc="left", fontsize=7.9, fontweight="bold"
    )
    style_axis(ax_b2, grid_axis="x")
    ax_b2.tick_params(axis="y", length=0)
    ax_b2.legend(
        handles=[Line2D([0], [0], color="#1F4E79", lw=1.8, label="best static rb grid")],
        loc="upper right",
        fontsize=5.8,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        borderpad=0.28,
        handlelength=1.2,
    )

    save_preview(fig, "fig2_generalization_arc_and_identifiability")
    files = save_figure(fig, "fig2_generalization_arc_and_identifiability")
    return {
        "stem": "fig2_generalization_arc_and_identifiability",
        "title": "Validation generalization arc and causal identifiability asymmetry",
        "panels": [
            f"(a) Validation generalization arc (Full-Val {n_fullval})",
            "(b) Causal identifiability asymmetry + V2.1.4b site-specific breakthrough",
        ],
        "source_receipts_used": [LOCKED, PHYS, V214, AUDIT212],
        "data_paths": [
            f"{LOCKED}:phase2_arc_data.rows[*].overall160/delta_vs_rpq/CondA80/CondB80/N6_80/N32_80",
            f"{LOCKED}:phase2_arc_data.oof_causal_oracle.captured_pts;phase2_arc_data.derived",
            f"{PHYS}:track3_identifiability.probe_summary;causal_oracle_upper_bound",
            f"{V214}:master_table[Ep1,Ep4].final_cadence/rpq_sla/d_cadence_vs_rpq/diag_cadence",
            f"{AUDIT212}:part1_per_slot[ep000|v35_val_N6_derated|A,ep001|v35_val_N32_faulty|B].static",
            f"{LOCKED}:phase214_site_data.derived;phase214_site_data.rows",
        ],
        "files": files,
        "plotted_constants": {
            "gap_closure_pct": gap_closure,
            "n32_gain_pts": n32_gain,
            "n6_delta_pts": n6_delta,
            "auc_cond": auc_cond,
            "dir_auc_min": dir_auc_min,
            "dir_auc_max": dir_auc_max,
            "ep1_static_grid": ep1_static,
            "ep1_static_rb": ep1_static_rb,
            "ep1_final": ep1_final,
            "ep4_static_grid": ep4_static,
            "ep4_static_rb": ep4_static_rb,
            "ep4_final": ep4_final,
            "ep4_delta": ep4_delta,
            "ep4_worst_age_pct": ep4_worst_pct,
            "ep4_mean_age_pct": ep4_mean_pct,
        },
    }


# ----------------------------------------------------------------------------
# Figure 3 - Locked-test forest plot
# ----------------------------------------------------------------------------
def make_fig3():
    locked = SRC[LOCKED]["data"]
    comp = locked["comparisons"]
    pairs = comp["pairs"]
    recs = comp["records"]

    overall_scope = "overall_pooled_440"
    split_scopes = [
        ("test|pooled", "test"),
        ("crossnode|pooled", "crossnode"),
        ("ghent_unseen|pooled", "ghent_unseen"),
        ("iot_sensor_test|pooled", "iot_sensor_test"),
        ("test_N32|pooled", "Large-N (test_N32)"),
    ]
    alg = comp["algorithm"]
    boot_m = re.search(r"size=\((\d+),n_clusters\)", alg["bootstrap"])
    seed_m = re.search(r"default_rng\((\d+)\)", alg["bootstrap"])
    ci_m = re.search(r"percentile\(boot,\[([0-9.]+),([0-9.]+)\]\)", alg["bootstrap"])
    holm_m = re.search(r"family of m=(\d+) splits", alg["holm"])
    if not (boot_m and seed_m and ci_m and holm_m):
        raise RuntimeError("could not parse bootstrap/Holm algorithm record")
    boot_B = int(boot_m.group(1))
    boot_seed = int(seed_m.group(1))
    ci_level = float(ci_m.group(2)) - float(ci_m.group(1))
    holm_m_splits = int(holm_m.group(1))
    assert holm_m_splits == len(split_scopes)
    n_overall = int(locked["merged_locked_test_metrics"]["scopes"][overall_scope][0][0])
    assert n_overall == int(comp["scope_n_clusters"][overall_scope][0])
    scope_rows = split_scopes + [(overall_scope, f"Overall {n_overall}")]

    def pair_stats(scope, a, b):
        idx = pairs.index([a, b])
        md, med, ci_low_b, ci_high_b, praw, pholm, wins, ties, losses = recs[scope][idx]
        delta = -float(md)
        ci_lo = -float(ci_high_b)
        ci_hi = -float(ci_low_b)
        assert ci_lo <= ci_hi
        return {
            "delta": delta,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "p_raw": float(praw),
            "p_holm": None if pholm is None else float(pholm),
            "wins": int(wins),
            "ties": int(ties),
            "losses": int(losses),
        }

    a1 = "V2.2c-u40-cm64"
    b1 = "Fixed-C2"
    b2 = "RPQ"
    m1 = "V2.2c-u40-m1"

    # Verify headline invariants from receipt (computed values, not hard-coded).
    st_a = {sc: pair_stats(sc, a1, b1) for sc, _ in scope_rows}
    st_b_cm = {sc: pair_stats(sc, a1, b2) for sc, _ in scope_rows}
    st_b_m1 = {sc: pair_stats(sc, m1, b2) for sc, _ in scope_rows}
    assert st_a[overall_scope]["delta"] < 0.0
    assert st_b_cm[overall_scope]["delta"] < 0.0
    assert st_b_m1[overall_scope]["delta"] > 0.0
    assert st_a[overall_scope]["p_holm"] is None
    assert st_b_cm[overall_scope]["p_holm"] is None
    assert st_b_m1[overall_scope]["p_holm"] is None

    fig = plt.figure(figsize=(7.16, 6.15))
    ax_a = fig.add_axes([0.112, 0.655, 0.405, 0.272])
    tx_a = fig.add_axes([0.522, 0.655, 0.468, 0.272])
    ax_b = fig.add_axes([0.112, 0.120, 0.405, 0.440])
    tx_b = fig.add_axes([0.522, 0.120, 0.468, 0.440])

    y_splits = [5.0, 4.0, 3.0, 2.0, 1.0]
    y_overall = -0.62
    y_rows = y_splits + [y_overall]
    yticks = y_rows
    ylabels = [lab for _, lab in scope_rows]
    bold_scopes = {
        "crossnode|pooled",
        "ghent_unseen|pooled",
        "test_N32|pooled",
        overall_scope,
    }

    def annotation_text(st):
        d, lo, hi = st["delta"], st["ci_lo"], st["ci_hi"]
        praw = st["p_raw"]
        ph = st["p_holm"]
        if ph is None:
            star = fmt_stars(praw)
            return f"Δ {fmt_signed(d)} [{fmt_signed(lo)},{fmt_signed(hi)}]  p_raw {fmt_p(praw)} (Holm n/a) {star}"
        star = fmt_stars(ph)
        return (
            f"Δ {fmt_signed(d)} [{fmt_signed(lo)},{fmt_signed(hi)}]  "
            f"p_raw/Holm {fmt_p(praw)}/{fmt_p(ph)} {star}"
        )

    def draw_forest(ax, tx, stats_map, series, title):
        all_lo, all_hi = [], []
        for scope, lab in scope_rows:
            for s in series:
                st = stats_map[(scope, s["key"])]
                all_lo.append(st["ci_lo"])
                all_hi.append(st["ci_hi"])
        lo_m = min(all_lo)
        hi_m = max(all_hi)
        span = hi_m - lo_m
        ax.set_xlim(lo_m - 0.075 * span, hi_m + 0.075 * span)
        y_lo, y_hi = -1.15, 5.95
        ax.set_ylim(y_lo, y_hi)
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.8, zorder=1)
        ax.axhline(0.32, color="#999999", linestyle=":", linewidth=0.6, zorder=1)
        tx.set_xlim(0, 1)
        tx.set_ylim(y_lo, y_hi)
        tx.axis("off")
        tx.axhline(0.32, color="#999999", linestyle=":", linewidth=0.6, zorder=1)
        # soft shaded overall row
        ax.axhspan(y_lo, 0.10, color="#F2F2F2", zorder=0)
        tx.axhspan(y_lo, 0.10, color="#F2F2F2", zorder=0)

        for scope, lab in scope_rows:
            y_base = y_rows[[s for s, _ in scope_rows].index(scope)]
            for s in series:
                st = stats_map[(scope, s["key"])]
                yy = y_base + s["offset"]
                d, lo, hi = st["delta"], st["ci_lo"], st["ci_hi"]
                ax.errorbar(
                    [d],
                    [yy],
                    xerr=[[d - lo], [hi - d]],
                    fmt=s["marker"],
                    color=s["color"],
                    ecolor=s["color"],
                    elinewidth=1.15,
                    capsize=2.2,
                    capthick=0.8,
                    markersize=5.0,
                    markeredgecolor="white",
                    markeredgewidth=0.55,
                    zorder=4,
                    linestyle="none",
                )
                bold = scope in bold_scopes and s.get("primary", True)
                # choose text y aligned with primary series; secondary series lines both shown
                txt = annotation_text(st)
                tx.text(
                    0.0,
                    yy,
                    txt,
                    ha="left",
                    va="center",
                    fontsize=6.15,
                    color=s["color"] if s["text_color"] else INK,
                    fontweight="bold" if bold else "normal",
                    zorder=5,
                )
        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=6.9)
        for t, (sc, _) in zip(ax.get_yticklabels(), scope_rows):
            if sc == overall_scope:
                t.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, loc="left", fontsize=8.4, fontweight="bold", pad=4.5)
        style_axis(ax, grid_axis="x")
        tx.text(
            0.0,
            5.88,
            f"Δ SLA_v3 [95% CI]   p_raw / p_Holm   stars (Holm family of {holm_m_splits} splits)",
            ha="left",
            va="top",
            fontsize=5.85,
            style="italic",
            color="#333333",
            zorder=5,
        )
        return tx

    # Panel a data: single series cm64 vs Fixed-C2
    stats_a = {(sc, "cm64"): st_a[sc] for sc, _ in scope_rows}
    series_a = [
        {"key": "cm64", "offset": 0.0, "color": BLUE, "marker": "o", "primary": True, "text_color": True}
    ]
    draw_forest(
        ax_a,
        tx_a,
        stats_a,
        series_a,
        "(a) Locked test: cm64 vs V1 Fixed-C2",
    )
    ax_a.set_ylabel(f"Locked-test split (n={n_overall} slots total)", fontsize=7.3)

    # Panel b data: cm64 vs RPQ and m1 vs RPQ
    stats_b = {}
    for sc, _ in scope_rows:
        stats_b[(sc, "cm64")] = st_b_cm[sc]
        stats_b[(sc, "m1")] = st_b_m1[sc]
    series_b = [
        {
            "key": "cm64",
            "offset": 0.18,
            "color": BLUE,
            "marker": "o",
            "primary": True,
            "text_color": True,
        },
        {
            "key": "m1",
            "offset": -0.18,
            "color": "#B36B00",
            "marker": "s",
            "primary": True,
            "text_color": True,
        },
    ]
    draw_forest(
        ax_b,
        tx_b,
        stats_b,
        series_b,
        "(b) Locked test vs RPQ: cm64 and every-step m1",
    )
    ax_b.set_xlabel("SLA_v3 difference vs reference (points; negative = better)", fontsize=7.4)
    ax_b.legend(
        handles=[
            Line2D([0], [0], marker="o", color=BLUE, lw=1.1, markersize=5.0, label="cm64 - RPQ"),
            Line2D([0], [0], marker="s", color="#B36B00", lw=1.1, markersize=5.0, label="m1 - RPQ"),
        ],
        loc="upper left",
        ncol=2,
        fontsize=6.0,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        borderpad=0.28,
        handlelength=1.5,
        columnspacing=0.9,
    )

    fig.text(
        0.5,
        0.012,
        f"Two-sided paired Wilcoxon p-values; {ci_level:g}% paired episode-cluster bootstrap CIs (B={boot_B}, seed={boot_seed}); "
        f"negative = lower SLA_v3 = better; stars: *** p_Holm<0.001, ** <0.01, * <0.05, ns = not significant; "
        f"Overall {n_overall}: p_Holm n/a (outside {holm_m_splits}-split family), stars from p_raw.",
        ha="center",
        va="bottom",
        fontsize=5.75,
        color="#333333",
    )

    save_preview(fig, "fig3_locked_test_forest_plot")
    files = save_figure(fig, "fig3_locked_test_forest_plot")
    return {
        "stem": "fig3_locked_test_forest_plot",
        "title": f"One-shot locked-test forest plot ({n_overall} dual-condition slots)",
        "panels": [
            "(a) V2.2c-u40-cm64 vs V1 Fixed-C2",
            "(b) V2.2c-u40-cm64 vs RPQ and every-step m1 vs RPQ",
        ],
        "source_receipts_used": [LOCKED],
        "data_paths": [
            f"{LOCKED}:comparisons.pairs;comparisons.records[scope][pair_idx];comparisons.scope_n_clusters",
        ],
        "files": files,
        "plotted_constants": {
            "pair1_cm64_vs_Fixed-C2_overall": st_a[overall_scope],
            "pair2_cm64_vs_RPQ_overall": st_b_cm[overall_scope],
            "pair4_m1_vs_RPQ_overall": st_b_m1[overall_scope],
            "pair1_cm64_vs_Fixed-C2_crossnode": st_a["crossnode|pooled"],
            "pair1_cm64_vs_Fixed-C2_test_N32": st_a["test_N32|pooled"],
            "pair1_cm64_vs_Fixed-C2_ghent": st_a["ghent_unseen|pooled"],
        },
    }


# ----------------------------------------------------------------------------
# Figure 4 - Knockout attribution and Cond-B safety / node-age fairness
# ----------------------------------------------------------------------------
def make_fig4():
    locked = SRC[LOCKED]["data"]
    bs = json.loads((ROOT / BUILD_SPEC).read_text(encoding="utf-8-sig"))
    m = locked["merged_locked_test_metrics"]
    cols = m["columns"]
    porder = m["policy_order"]
    scopes = m["scopes"]

    def prow(scope, policy):
        idx = porder.index(policy)
        row = scopes[scope][idx]
        return {c: row[j] for j, c in enumerate(cols)}

    def krow(scope):
        return m["knockout"][scope]

    # Panel (a): knockout attribution deltas vs RPQ for crossnode, test_N32, overall
    n_overall = int(scopes["overall_pooled_440"][0][0])
    groups = [
        ("crossnode|pooled", "crossnode"),
        ("test_N32|pooled", "Large-N (test_N32)"),
        ("overall_pooled_440", f"Overall {n_overall}"),
    ]
    a_vals = {}
    for sc, _ in groups:
        rpq = prow(sc, "RPQ")["slaV3_mean"]
        full = prow(sc, "V2.2c-u40-cm64")["slaV3_mean"]
        rb = prow(sc, "V2.2c-u40-rb_only")["slaV3_mean"]
        nd = prow(sc, "V2.2c-u40-node_only")["slaV3_mean"]
        k = krow(sc)
        assert abs(k[0] - full) < 1e-6 and abs(k[1] - rb) < 1e-6 and abs(k[2] - nd) < 1e-6
        a_vals[sc] = {
            "full": full - rpq,
            "rb_only": rb - rpq,
            "node_only": nd - rpq,
            "rpq": rpq,
            "full_sla": full,
            "rb_sla": rb,
            "node_sla": nd,
        }
    xr = a_vals["crossnode|pooled"]
    x_syn = xr["rb_only"] + xr["node_only"]
    tr = a_vals["test_N32|pooled"]
    ov = a_vals["overall_pooled_440"]
    hl = bs["locked_test_receipt"]["merged_locked_test_metrics"]["headline_overall_pooled_440"]
    assert abs(ov["rb_only"] - float(hl["V2.2c-u40-rb_only"]["delta_vs_RPQ"])) < 1e-5
    assert abs(ov["node_only"] - float(hl["V2.2c-u40-node_only"]["delta_vs_RPQ"])) < 1e-5
    assert abs(x_syn - xr["full"]) < 2e-3, f"crossnode synergy {x_syn} vs full {xr['full']}"

    # Panel (b): Cond-B safety and node-age fairness (5 *|CondB scopes, n=220)
    split_bases = [
        ("test", "test"),
        ("crossnode", "crossnode"),
        ("ghent_unseen", "ghent"),
        ("iot_sensor_test", "iot"),
        ("test_N32", "N64/100"),
    ]
    condb = []
    for base, lab in split_bases:
        sc = f"{base}|CondB"
        rpq_r = prow(sc, "RPQ")
        cm_r = prow(sc, "V2.2c-u40-cm64")
        n = float(cm_r["n_slots"])
        d_sla = float(cm_r["slaV3_mean"]) - float(rpq_r["slaV3_mean"])
        wf_c, wf_r = float(cm_r["worst_age_final_mean"]), float(rpq_r["worst_age_final_mean"])
        ma_c, ma_r = float(cm_r["mean_age_mean"]), float(rpq_r["mean_age_mean"])
        wf_pct = (wf_c - wf_r) / wf_r * 100.0
        ma_pct = (ma_c - ma_r) / ma_r * 100.0
        condb.append(
            {
                "label": lab,
                "scope": sc,
                "n": n,
                "d_sla": d_sla,
                "wf_pct": wf_pct,
                "ma_pct": ma_pct,
                "wf_c": wf_c,
                "wf_r": wf_r,
                "ma_c": ma_c,
                "ma_r": ma_r,
            }
        )
    n_tot = sum(r["n"] for r in condb)
    w_sla = sum(r["n"] * r["d_sla"] for r in condb) / n_tot
    w_wf_c = sum(r["n"] * r["wf_c"] for r in condb) / n_tot
    w_wf_r = sum(r["n"] * r["wf_r"] for r in condb) / n_tot
    w_ma_c = sum(r["n"] * r["ma_c"] for r in condb) / n_tot
    w_ma_r = sum(r["n"] * r["ma_r"] for r in condb) / n_tot
    w_wf_pct = (w_wf_c - w_wf_r) / w_wf_r * 100.0
    w_ma_pct = (w_ma_c - w_ma_r) / w_ma_r * 100.0
    # cross-check derived weighted overall CondB against build_spec wave-1 value
    exp_condb = float(
        bs["locked_test_receipt"]["merged_locked_test_metrics"]["derived_overall_CondA_CondB_220"][
            "CondB"
        ]["cm64_minus_RPQ"]
    )
    assert abs(w_sla - exp_condb) < 1e-5, f"CondB weighted delta {w_sla} vs spec {exp_condb}"
    assert int(round(n_tot)) == int(
        bs["locked_test_receipt"]["merged_locked_test_metrics"]["derived_overall_CondA_CondB_220"][
            "CondB"
        ]["n_slots"]
    )

    # Validation V2.2b u60 CondB collapse for context (loaded from phase2 arc rows)
    val_condb_u60 = float(
        locked["phase2_arc_data"]["rows"]["V2.2b_physics_flipped_u60_final"]["delta_vs_rpq"][
            "CondB80"
        ]
    )

    labels = [lab for _, lab in groups] + ["Overall"]
    condb_plot = condb + [
        {
            "label": "Overall",
            "scope": "CondB overall (n=220)",
            "n": n_tot,
            "d_sla": w_sla,
            "wf_pct": w_wf_pct,
            "ma_pct": w_ma_pct,
        }
    ]

    fig = plt.figure(figsize=(7.16, 5.25))
    ax_a = fig.add_axes([0.088, 0.655, 0.892, 0.280])
    ax_b1 = fig.add_axes([0.088, 0.115, 0.480, 0.395])
    ax_b2 = fig.add_axes([0.668, 0.115, 0.312, 0.395])

    # ---- Panel (a) ----
    xg = np.arange(len(groups))
    width = 0.25
    series_defs = [
        ("full", "full cm64", BLUE, -width),
        ("rb_only", "rb_only", ORANGE, 0.0),
        ("node_only", "node_only", GREEN, width),
    ]
    for key, lab, col, off in series_defs:
        vals = [a_vals[sc][key] for sc, _ in groups]
        ax_a.bar(xg + off, vals, width=width, color=col, edgecolor="white", linewidth=0.5, label=lab, zorder=3)
        for x, v in zip(xg + off, vals):
            ax_a.text(
                x,
                v + (-0.007 if v < 0 else 0.007),
                f"{v:+.4f}",
                ha="center",
                va="top" if v < 0 else "bottom",
                fontsize=5.9,
                color=INK,
                rotation=90,
                zorder=5,
            )
    ax_a.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels([lab for _, lab in groups], fontsize=7.2)
    ax_a.set_ylabel("Δ SLA_v3 vs RPQ (pts; negative = better)", fontsize=7.2)
    ax_a.set_ylim(-0.415, 0.245)
    ax_a.set_title(
        "(a) Component knockout attribution on locked test (arm - RPQ; lower = better)",
        loc="left",
        fontsize=8.4,
        fontweight="bold",
    )
    style_axis(ax_a, grid_axis="y")
    ax_a.legend(
        loc="lower right",
        ncol=3,
        fontsize=6.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        borderpad=0.3,
        columnspacing=1.0,
    )
    ann = (
        f"crossnode additive synergy: rb_only-RPQ {xr['rb_only']:+.4f} + node_only-RPQ {xr['node_only']:+.4f} = {x_syn:+.4f} ≈ full-RPQ {xr['full']:+.4f}\n"
        f"Large-N NodeMLP carry: node_only-RPQ {tr['node_only']:+.4f} pts vs full {tr['full']:+.4f}; rb_only {tr['rb_only']:+.4f}\n"
        f"Overall {n_overall}: full {ov['full']:+.4f}, rb_only {ov['rb_only']:+.4f}, node_only {ov['node_only']:+.4f}"
    )
    ax_a.text(
        0.5,
        0.975,
        ann,
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=6.05,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6),
        zorder=7,
    )

    # ---- Panel (b1): Cond-B SLA delta vs RPQ ----
    xb = np.arange(len(condb_plot))
    dvals = [r["d_sla"] for r in condb_plot]
    bar_cols = [BLUE if v < 0 else VERM for v in dvals]
    bar_cols[-1] = "#1F5C8B" if dvals[-1] < 0 else VERM
    for i, (v, r) in enumerate(zip(dvals, condb_plot)):
        ax_b1.bar(
            i,
            v,
            width=0.62,
            color=bar_cols[i],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
            hatch="///" if i == len(dvals) - 1 else None,
        )
        ax_b1.text(
            i,
            v + (-0.015 if v < 0 else 0.015),
            fmt_signed(v) if abs(v) >= 0.001 else f"{v:+.1e}",
            ha="center",
            va="top" if v < 0 else "bottom",
            fontsize=5.9,
            fontweight="bold" if i == len(dvals) - 1 else "normal",
            color=INK,
            zorder=5,
        )
    ax_b1.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)
    ax_b1.set_xticks(xb)
    ax_b1.set_xticklabels([r["label"] for r in condb_plot], fontsize=6.7, rotation=20, ha="right")
    ax_b1.set_ylabel("Cond-B Δ SLA_v3 vs RPQ (pts)", fontsize=7.1)
    ax_b1.set_ylim(-0.52, 0.45)
    ax_b1.set_title(
        "(b) Unseen Cond-B safety: Δ SLA_v3 vs RPQ", loc="left", fontsize=8.2, fontweight="bold"
    )
    style_axis(ax_b1, grid_axis="y")
    max_bad = max(condb, key=lambda r: r["d_sla"])
    ax_b1.text(
        0.98,
        0.97,
        f"Weighted Overall (n={int(round(n_tot))}): Δ {w_sla:+.4f} pts\n"
        f"Worst split vs RPQ: {max_bad['d_sla']:+.4f} pts ({max_bad['label']})\n"
        f"Val V2.2b u60 CondB was {val_condb_u60:+.2f} pts",
        transform=ax_b1.transAxes,
        ha="right",
        va="top",
        fontsize=5.9,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6),
        zorder=7,
    )
    ax_b1.text(
        0.015,
        0.02,
        "Blue = better than RPQ; red = worse.",
        transform=ax_b1.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.6,
        color="#444444",
    )

    # ---- Panel (b2): Cond-B node-age fairness (% change vs RPQ) ----
    xf = np.arange(len(condb_plot))
    bw = 0.36
    wf_vals = [r["wf_pct"] for r in condb_plot]
    ma_vals = [r["ma_pct"] for r in condb_plot]
    ax_b2.bar(
        xf - bw / 2,
        wf_vals,
        width=bw,
        color=GREEN,
        edgecolor="white",
        linewidth=0.5,
        label="worst-final age",
        zorder=3,
    )
    ax_b2.bar(
        xf + bw / 2,
        ma_vals,
        width=bw,
        color=PURPLE,
        edgecolor="white",
        linewidth=0.5,
        label="mean age",
        zorder=3,
    )
    ax_b2.axhline(0.0, color="#333333", linewidth=0.8, zorder=2)
    ax_b2.set_xticks(xf)
    ax_b2.set_xticklabels([r["label"] for r in condb_plot], fontsize=6.5, rotation=20, ha="right")
    ax_b2.set_ylabel("Node-age change vs RPQ (%)", fontsize=7.0)
    ax_b2.set_ylim(-11.9, 5.7)
    ax_b2.set_title("Cond-B node-age fairness", loc="left", fontsize=7.9, fontweight="bold")
    style_axis(ax_b2, grid_axis="y")
    ax_b2.legend(
        loc="lower right",
        ncol=1,
        fontsize=5.8,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        borderpad=0.28,
        columnspacing=0.8,
        handlelength=1.2,
        labelspacing=0.3,
    )
    worst_wf = min(condb, key=lambda r: r["wf_pct"])
    ax_b2.text(
        0.98,
        0.97,
        f"Overall: worst-final {w_wf_pct:+.2f}%, mean {w_ma_pct:+.2f}%\n"
        f"Worst split: {worst_wf['wf_pct']:+.2f}% ({worst_wf['label']})\n"
        "No Cond-B age blow-up on any split",
        transform=ax_b2.transAxes,
        ha="right",
        va="top",
        fontsize=5.7,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6),
        zorder=7,
    )
    fig.text(
        0.5,
        0.012,
        f"One-shot locked test: {n_overall} dual-condition slots; all bars/annotations computed from frozen receipt scope rows; lower SLA_v3 is better.",
        ha="center",
        va="bottom",
        fontsize=5.75,
        color="#333333",
    )

    save_preview(fig, "fig4_knockout_and_condB_safety")
    files = save_figure(fig, "fig4_knockout_and_condB_safety")
    return {
        "stem": "fig4_knockout_and_condB_safety",
        "title": "Component knockout attribution, Cond-B safety and node-age fairness",
        "panels": [
            "(a) Component knockout attribution (crossnode, test_N32, overall)",
            "(b) Unseen Cond-B SLA safety and node-age fairness",
        ],
        "source_receipts_used": [LOCKED],
        "data_paths": [
            f"{LOCKED}:merged_locked_test_metrics.scopes[*|CondB,*/pooled,overall][policies].slaV3_mean/worst_age_final_mean/mean_age_mean/n_slots",
            f"{LOCKED}:merged_locked_test_metrics.knockout",
            f"{LOCKED}:phase2_arc_data.rows['V2.2b_physics_flipped_u60_final'].delta_vs_rpq.CondB80",
        ],
        "files": files,
        "plotted_constants": {
            "knockout_deltas_vs_rpq": a_vals,
            "crossnode_synergy_sum": x_syn,
            "condb_weighted_overall_sla_delta": w_sla,
            "condb_weighted_overall_worst_final_pct": w_wf_pct,
            "condb_weighted_overall_mean_age_pct": w_ma_pct,
            "condb_n_slots": n_tot,
            "condb_rows": condb,
        },
    }


# ----------------------------------------------------------------------------
# Figure 5 - JVM latency scaling, amortized overhead and parity
# ----------------------------------------------------------------------------
def make_fig5():
    parity = SRC[PARITY]["data"]
    locked = SRC[LOCKED]["data"]
    bench = parity["latency"]["benchmark"]
    Ns = sorted(int(k) for k in bench)
    stats = {int(k): v for k, v in bench.items()}
    for n in Ns:
        assert stats[n]["N"] == n

    mean_ms = [float(stats[n]["mean_ms"]) for n in Ns]
    p50_ms = [float(stats[n]["p50_ms"]) for n in Ns]
    p95_ms = [float(stats[n]["p95_ms"]) for n in Ns]
    p99_ms = [float(stats[n]["p99_ms"]) for n in Ns]
    am_us = [float(stats[n]["amortized_per64_ms"]) * 1000.0 for n in Ns]
    for a, b in zip(["mean_ms", "p50_ms", "p95_ms", "p99_ms"], [mean_ms, p50_ms, p95_ms, p99_ms]):
        assert all(stats[n][a] > 0 for n in Ns)

    fresh = locked["inference_reproducibility_data"]["fresh_pure_numpy_latency"]
    pres = fresh["results"]
    pn_N = sorted(int(k) for k in pres)
    pn_mean = [float(pres[str(n)]["mean_ms"]) for n in pn_N]
    m_rb = int(locked["policy_contract"]["cadences"]["V2.2c-u40-cm64"][0])
    assert m_rb > 0
    assert int(fresh["actor_param_count"]) == int(parity["checkpoint"]["actor_param_count_python"])
    assert pres["6"]["B"] == 1 and pres["32"]["B"] == 1

    par = parity["parity"]
    recheck = par["python_independent_recheck"]
    max_diff = max(
        float(recheck["max_abs_diff"]),
        max(float(v["max_abs_diff_required"]) for v in par["by_N"].values()),
    )
    n_scalars = int(recheck["n_scalar_values_checked"])
    s0 = par["step0_zero_head_rpq"]
    act0 = float(s0["max_abs_diff_actions"])
    assert bool(s0["pass"]) is True and act0 == 0.0
    cases0 = int(s0["cases_count"])
    scenarios = int(parity["fixtures"]["scenarios"])
    ticks = int(parity["fixtures"]["ticks_per_scenario"])

    p99_100 = float(stats[100]["p99_ms"])
    budget_ms = 0.50  # stated real-time budget reference (UI/budget threshold)

    fig = plt.figure(figsize=(7.16, 3.15))
    ax1 = fig.add_axes([0.085, 0.155, 0.535, 0.755])
    ax2 = fig.add_axes([0.710, 0.155, 0.280, 0.755])

    x = np.array(Ns, dtype=float)
    line_defs = [
        ("mean_ms", mean_ms, "Warmed-JVM mean", BLUE, "o", 1.4),
        ("p50_ms", p50_ms, "p50", GREEN, "s", 1.15),
        ("p95_ms", p95_ms, "p95", ORANGE, "^", 1.15),
        ("p99_ms", p99_ms, "p99", VERM, "D", 1.25),
    ]
    for _, vals, lab, col, mk, lw in line_defs:
        ax1.plot(
            x,
            vals,
            marker=mk,
            markersize=4.3,
            linewidth=lw,
            color=col,
            label=lab,
            markeredgecolor="white",
            markeredgewidth=0.4,
            zorder=4,
        )
    ax1.plot(
        pn_N,
        pn_mean,
        linestyle="none",
        marker="P",
        markersize=7.2,
        color=PURPLE,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Pure-NumPy mean (B=1)",
        zorder=6,
    )
    pn_txt = "Pure-NumPy mean (B=1): " + ", ".join(
        f"{m:.4f} ms (N={n})" for n, m in zip(pn_N, pn_mean)
    )
    ax1.text(
        Ns[-1] + 4.0,
        0.405,
        pn_txt,
        ha="right",
        va="bottom",
        fontsize=5.95,
        color=PURPLE,
        zorder=7,
    )
    ax1.axhline(budget_ms, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
    ax1.text(
        Ns[-1] + 5.0,
        budget_ms + 0.016,
        f"{budget_ms:.2f} ms real-time budget",
        ha="right",
        va="bottom",
        fontsize=6.2,
        color="#333333",
    )
    ax1.annotate(
        f"p99 = {p99_100:.4f} ms at N={Ns[-1]}",
        xy=(Ns[-1], p99_100),
        xytext=(63.0, 0.345),
        fontsize=6.2,
        color=INK,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.55, shrinkA=1, shrinkB=2),
        zorder=7,
    )
    ax1.set_xticks(Ns)
    ax1.set_xticklabels([str(n) for n in Ns])
    ax1.set_xlim(0, 108)
    ax1.set_ylim(0.0, 0.69)
    ax1.set_xlabel("Number of nodes N")
    ax1.set_ylabel("Per-call latency on warmed JVM (ms)")
    ax1.set_title("(a) Warmed-JVM latency scaling (single-threaded)", loc="left", fontsize=8.4, fontweight="bold")
    style_axis(ax1, grid_axis="y")
    ax1.legend(
        loc="upper left",
        ncol=2,
        fontsize=5.95,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        borderpad=0.28,
        columnspacing=0.85,
        handlelength=1.4,
    )

    bx = np.array(Ns, dtype=float)
    ax2.bar(bx, am_us, width=11.5, color=SKY, edgecolor=BLUE, linewidth=0.6, zorder=3)
    for n, us in zip(Ns, am_us):
        ax2.text(
            n,
            us + 0.055,
            f"{us:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=INK,
            zorder=5,
        )
    ax2.set_xticks(Ns)
    ax2.set_xticklabels([str(n) for n in Ns])
    ax2.set_xlim(0, 108)
    ax2.set_ylim(0.0, 3.05)
    ax2.set_xlabel("Number of nodes N")
    ax2.set_ylabel(f"Amortized /{m_rb}-tick overhead (μs)", fontsize=7.2)
    ax2.set_title("(b) Amortized overhead & parity", loc="left", fontsize=8.0, fontweight="bold")
    style_axis(ax2, grid_axis="y")
    ax2.text(
        0.5,
        0.975,
        f"Pure-Java vs Python parity\n"
        f"{scenarios} scenarios x {ticks} ticks\n"
        f"max |diff| {max_diff:.2e} / {n_scalars:,} scalars\n"
        f"step-0 RPQ actions {act0:.1f} ({cases0} cases)",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=5.8,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#BBBBBB", linewidth=0.6),
        zorder=7,
    )

    save_preview(fig, "fig5_jvm_latency_scaling_and_parity")
    files = save_figure(fig, "fig5_jvm_latency_scaling_and_parity")
    return {
        "stem": "fig5_jvm_latency_scaling_and_parity",
        "title": "Warmed-JVM latency scaling, amortized tick overhead and cross-language parity",
        "panels": [
            "(a) Warmed-JVM latency scaling vs N (mean/p50/p95/p99 + pure-NumPy mean)",
            f"(b) Amortized /{m_rb}-tick overhead and parity badge",
        ],
        "source_receipts_used": [PARITY, LOCKED],
        "data_paths": [
            f"{PARITY}:latency.benchmark[str(N)].mean_ms/p50_ms/p95_ms/p99_ms/amortized_per64_ms",
            f"{PARITY}:parity.python_independent_recheck;parity.by_N;parity.step0_zero_head_rpq;fixtures",
            f"{LOCKED}:inference_reproducibility_data.fresh_pure_numpy_latency.results[6,32].mean_ms",
        ],
        "files": files,
        "plotted_constants": {
            "Ns": Ns,
            "jvm_mean_ms": mean_ms,
            "jvm_p50_ms": p50_ms,
            "jvm_p95_ms": p95_ms,
            "jvm_p99_ms": p99_ms,
            "amortized_us": am_us,
            "pure_numpy_mean_ms": dict(zip(pn_N, pn_mean)),
            "max_abs_diff": max_diff,
            "n_scalars": n_scalars,
            "step0_actions_max_abs_diff": act0,
        },
    }


# ----------------------------------------------------------------------------
# Manifest + verification
# ----------------------------------------------------------------------------
def build_manifest(bs, fig_infos, wall_s):
    all_files = []
    for info in fig_infos:
        for path in info["files"]:
            rel = path.relative_to(ROOT).as_posix()
            buf = path.read_bytes()
            if path.suffix == ".pdf":
                fmt = "pdf"
                header_ok = buf.startswith(b"%PDF-")
                extra = {
                    "pdf_fontfile2_present": b"/FontFile2" in buf,
                    "pdf_fontfile2_count": buf.count(b"/FontFile2"),
                }
            else:
                fmt = "svg"
                header_ok = buf.startswith(b"<?xml") or buf.startswith(b"<svg")
                extra = {
                    "svg_text_tag_count": buf.count(b"<text"),
                    "svg_path_tag_count": buf.count(b"<path"),
                }
            all_files.append(
                {
                    "path": rel,
                    "figure": info["stem"],
                    "format": fmt,
                    "bytes": len(buf),
                    "sha256": sha256_bytes(buf),
                    "non_empty": len(buf) > 0,
                    "header_valid": bool(header_ok),
                    "title": info["title"],
                    "panels": info["panels"],
                    "source_receipts_used": info["source_receipts_used"],
                    "data_paths": info["data_paths"],
                    **extra,
                }
            )

    script_path = ROOT / SCRIPT_REL
    script_bytes = script_path.read_bytes()

    all_10_exist = len(all_files) == 10 and all((ROOT / f["path"]).exists() for f in all_files)
    all_non_empty = all(f["non_empty"] for f in all_files)
    headers_valid = all(f["header_valid"] for f in all_files)
    pdf_headers = all(f["header_valid"] for f in all_files if f["format"] == "pdf")
    svg_headers = all(f["header_valid"] for f in all_files if f["format"] == "svg")
    svg_text_ok = all(
        f.get("svg_text_tag_count", 0) > 0 for f in all_files if f["format"] == "svg"
    )
    pdf_font_ok = all(
        f.get("pdf_fontfile2_present", False) for f in all_files if f["format"] == "pdf"
    )
    assert len(all_files) == 10, f"expected 10 figure files, got {len(all_files)}"
    assert all_10_exist and all_non_empty and headers_valid
    assert svg_text_ok, "an SVG contains no <text> elements"
    assert pdf_font_ok, "a PDF lacks embedded TrueType (/FontFile2) fonts"

    rc = plt.rcParams
    rc_check = {
        "pdf.fonttype": int(rc["pdf.fonttype"]),
        "ps.fonttype": int(rc["ps.fonttype"]),
        "svg.fonttype": str(rc["svg.fonttype"]),
        "text.usetex": bool(rc["text.usetex"]),
        "font.family": list(rc["font.family"]),
        "font.serif": list(rc["font.serif"]),
        "savefig.pad_inches": float(rc["savefig.pad_inches"]),
    }
    assert rc_check["pdf.fonttype"] == 42
    assert rc_check["ps.fonttype"] == 42
    assert rc_check["svg.fonttype"] == "none"
    assert rc_check["text.usetex"] is False

    gate2 = SRC[GATES]["data"]["GATE2_v1_physics_parity"]
    gate2_expected = float(bs["v1_gate_and_parity"]["gate2_max_abs_diff"])
    gate2_actual = float(gate2["max_abs_diff"])
    assert abs(gate2_actual - gate2_expected) < 1e-18

    verification = {
        "all_10_exist": bool(all_10_exist),
        "all_non_empty": bool(all_non_empty),
        "headers_valid": bool(headers_valid),
        "pdf_headers_start_with_PDF": bool(pdf_headers),
        "svg_headers_xml_or_svg": bool(svg_headers),
        "all_svg_contain_text_elements": bool(svg_text_ok),
        "all_pdf_contain_fontfile2": bool(pdf_font_ok),
        "rcparams_match_required": True,
        "strict_json_serialization_allow_nan_false": True,
        "rasterization_claim": "not_claimed_beyond_rcparams_and_embedded_font_structure_checks",
        "gate2_v1_physics_parity_crosscheck": {
            "source": GATES,
            "max_abs_diff": gate2_actual,
            "build_spec_expected": gate2_expected,
            "match": abs(gate2_actual - gate2_expected) < 1e-18,
        },
        "defects": [],
    }

    counts = {
        "figures": len(fig_infos),
        "files": len(all_files),
        "pdf_files": sum(1 for f in all_files if f["format"] == "pdf"),
        "svg_files": sum(1 for f in all_files if f["format"] == "svg"),
        "source_receipts_verified": len(VERIFIED),
    }

    manifest = {
        "schema": "v2_paper_v2_figures_manifest_wave2",
        "module": SCRIPT_REL,
        "task": "V2-Endgame-Seal-Paper-Figures-README-Push Wave 2 Track 2A",
        "wave": "2A",
        "wall_s": round(float(wall_s), 6),
        "provenance": {
            "repo": bs["provenance"]["repo"],
            "branch": bs["provenance"]["branch"],
            "head": bs["provenance"]["head"],
            "head_subject": bs["provenance"]["head_subject"],
            "source_of_provenance": f"{BUILD_SPEC}:provenance (script-pinned)",
            "agent": "bf-work-impl-a",
            "source_receipts_read_only": True,
            "locked_test_access_or_rerun": False,
            "training_or_retraining": False,
            "git_mutation": False,
            "out_dir": "paper_v2/figures",
            "script": SCRIPT_REL,
            "pinned_receipts_verified_against_build_spec": True,
        },
        "versions": {
            "python": platform.python_version(),
            "python_full": sys.version.replace("\n", " "),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "matplotlib_backend": matplotlib.get_backend(),
        },
        "matplotlib_rc": rc_check,
        "source_receipts": VERIFIED,
        "figures": all_files,
        "counts": counts,
        "vector_text_checks": {
            "pdf_fonttype": rc_check["pdf.fonttype"],
            "ps_fonttype": rc_check["ps.fonttype"],
            "svg_fonttype": rc_check["svg.fonttype"],
            "usetex": rc_check["text.usetex"],
            "all_svg_contain_text_elements": bool(svg_text_ok),
            "all_pdf_contain_fontfile2": bool(pdf_font_ok),
            "svg_text_tag_counts": {
                f["path"]: f["svg_text_tag_count"] for f in all_files if f["format"] == "svg"
            },
            "pdf_fontfile2_counts": {
                f["path"]: f["pdf_fontfile2_count"] for f in all_files if f["format"] == "pdf"
            },
            "note": "Selectable vector text preserved via pdf/ps fonttype 42, svg fonttype none, usetex False; no stronger rasterization claim is made.",
        },
        "script": {
            "path": SCRIPT_REL,
            "bytes": len(script_bytes),
            "sha256": sha256_bytes(script_bytes),
        },
        "verification": verification,
        "defects": [],
    }
    return manifest


def main():
    bs = verify_and_load_sources()
    # Cross-check key shared invariants once up front.
    pilot = SRC[PILOT]["data"]
    parity = SRC[PARITY]["data"]
    assert int(pilot["gates_summary"]["params"]["actor_exported"]) == int(
        parity["checkpoint"]["actor_param_count_python"]
    )

    fig_infos = [make_fig1(), make_fig2(), make_fig3(), make_fig4(), make_fig5()]
    wall_s = time.perf_counter() - T0
    manifest = build_manifest(bs, fig_infos, wall_s)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    MANIFEST_PATH.write_text(text, encoding="utf-8")

    # Post-write strict parse self-check.
    reloaded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert reloaded["counts"]["files"] == 10
    assert reloaded["counts"]["figures"] == 5
    assert reloaded["verification"]["all_10_exist"] is True
    assert reloaded["verification"]["defects"] == []
    for f in reloaded["figures"]:
        p = ROOT / f["path"]
        assert p.exists() and p.stat().st_size == f["bytes"]
        assert sha256_bytes(p.read_bytes()) == f["sha256"]
    print(f"OK: generated {reloaded['counts']['files']} vector figure files "
          f"({reloaded['counts']['figures']} figures) in {reloaded['wall_s']:.3f} s")
    for f in reloaded["figures"]:
        print(f"  {f['path']}  {f['bytes']} B  {f['sha256']}")


if __name__ == "__main__":
    main()
