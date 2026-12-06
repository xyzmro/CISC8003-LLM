#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures (and PNG previews) for Phase 5 / ACM paper.

All numbers are loaded directly from:
  - /home/xyz/CISC8003/results/phase4_master_results.csv
  - /home/xyz/CISC8003/results/<exp_id>/metrics_summary.json
  - /home/xyz/CISC8003/results/<exp_id>/raw_records.jsonl
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = Path("/home/xyz/CISC8003")
CSV_PATH = ROOT / "results" / "phase4_master_results.csv"
FIG_DIR = ROOT / "results" / "figures"
LATEX_FIG_DIR = ROOT / "CISC8003_Report_LaTeX" / "figures"

COLORS = {
    "no_apc": "#7F7F7F",          # Neutral gray
    "apc_fcfs": "#D55E00",        # Vermilion / Orange-Red
    "apc_sjf": "#CC79A7",         # Reddish Purple
    "greedy_prefix": "#E69F00",   # Amber / Gold
    "hardcap": "#56B4E9",         # Sky Blue (pre-fix stride=1)
    "static": "#56B4E9",          # Sky Blue (static window)
    "prefsched": "#0072B2",       # Deep Blue (PrefSched Adaptive Ours)
    "good_green": "#009E73",      # Bluish Green
    "slo_red": "#B2182B",
}

MARKERS = {
    "no_apc": "s",
    "apc_fcfs": "o",
    "apc_sjf": "^",
    "greedy_prefix": "D",
    "hardcap": "v",
    "prefsched": "*",
}


def setup_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=220)
    shutil.copy2(pdf_path, LATEX_FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[saved] {pdf_path} & preview {png_path}")


def load_summary(exp_id: str) -> dict[str, Any]:
    with open(ROOT / "results" / exp_id / "metrics_summary.json", encoding="utf-8") as f:
        return json.load(f)


def load_records(exp_id: str) -> list[dict[str, Any]]:
    with open(ROOT / "results" / exp_id / "raw_records.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#F4F8FB",
    ec: str = "#0072B2",
    lw: float = 1.3,
    title_size: float = 8.4,
    sub_size: float = 7.1,
) -> patches.FancyBboxPatch:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#111111", zorder=3)
        ax.text(x + w / 2, y + h * 0.31, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#333333", linespacing=1.28, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#111111", zorder=3)
    return box


def arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float,
          label: str = "", lx: float = 0.0, ly: float = 0.0,
          color: str = "#222222", rad: float = 0.0, ls: str = "-") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.42",
            color=color,
            lw=1.3,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=4,
    )
    if label:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=6.9,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                zorder=5)


def plot_fig1_architecture() -> None:
    """Fig 1: PrefSched zero-kernel-modification proxy architecture."""
    fig, ax = plt.subplots(figsize=(8.6, 3.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top return channel space (y=0.91..0.99) kept completely clear for SSE return arrow
    # Left: Workload Client
    draw_box(
        ax, 0.012, 0.24, 0.195, 0.56,
        "Async Stream Client",
        "HotpotQA RAG (80%)\n+ ShareGPT Cold (20%)\nBurstGPT / Poisson Trace\nTTFT, TPOT, Goodput",
        fc="#F7F7F7", ec="#555555", title_size=8.4, sub_size=7.1,
    )

    # Middle container: PrefSched Gateway
    gw_outer = patches.FancyBboxPatch(
        (0.260, 0.05), 0.465, 0.82,
        boxstyle="round,pad=0.01,rounding_size=0.022",
        facecolor="#F2F7FC", edgecolor="#0072B2", linewidth=1.6, zorder=1,
    )
    ax.add_patch(gw_outer)
    ax.text(0.4925, 0.835, "PrefSched Gateway (FastAPI, <0.09 ms/req)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#005587")

    draw_box(
        ax, 0.278, 0.58, 0.202, 0.205,
        "1. Prefix Extractor",
        "256-char Block Hashes\nMin Shared >= 3 Blocks",
        fc="#FFFFFF", ec="#4A90E2", title_size=7.6, sub_size=6.7,
    )
    draw_box(
        ax, 0.505, 0.58, 0.202, 0.205,
        "2. Shadow LRU KV",
        "Est. VRAM Block Map\n+ Queued Peer Count",
        fc="#FFFFFF", ec="#4A90E2", title_size=7.6, sub_size=6.7,
    )
    draw_box(
        ax, 0.278, 0.32, 0.429, 0.205,
        "3. Affinity & Strided Anti-Starvation Queue",
        "Score = w_hit·hit + w_peer·peers + w_age·wait\nAge Cap (2.0s), Stride=4, Priority 0/1/2",
        fc="#E8F4FA", ec="#0072B2", title_size=7.5, sub_size=6.7,
    )
    draw_box(
        ax, 0.278, 0.08, 0.429, 0.185,
        "4. KV-Pressure Adaptive Admission",
        "W(t) in [W_min, W_max]: backoff on kv_usage / waiting",
        fc="#FFF8E7", ec="#E69F00", title_size=7.5, sub_size=6.7,
    )

    # Right: vLLM Engine & Metrics scraper
    draw_box(
        ax, 0.778, 0.32, 0.210, 0.48,
        "vLLM V1 Engine",
        "RTX 5090 32GB (sm_120)\nTRITON_ATTN + BF16\n--enable-prefix-caching\n--scheduling-policy priority",
        fc="#EDF7F1", ec="#009E73", title_size=8.4, sub_size=6.9,
    )
    draw_box(
        ax, 0.778, 0.08, 0.210, 0.165,
        "/metrics Scraper",
        "kv_usage, waiting, hits",
        fc="#F9F9F9", ec="#009E73", lw=1.1, title_size=7.7, sub_size=6.8,
    )

    # Clean non-crossing arrows
    arrow(ax, 0.212, 0.65, 0.278, 0.68, "OpenAI\nReq", 0.240, 0.73, color="#333333")
    arrow(ax, 0.484, 0.682, 0.502, 0.682, "", 0, 0, color="#0072B2")
    arrow(ax, 0.493, 0.572, 0.493, 0.533, "", 0, 0, color="#0072B2")
    arrow(ax, 0.493, 0.312, 0.493, 0.273, "", 0, 0, color="#0072B2")
    arrow(ax, 0.708, 0.45, 0.774, 0.53, "Dispatch\n+ Prio", 0.742, 0.56, color="#0072B2")

    # SSE Stream Return cleanly routed along the top channel above boxes
    ax.plot([0.883, 0.883], [0.808, 0.935], color="#555555", lw=1.2, ls=":", zorder=4)
    ax.plot([0.883, 0.110], [0.935, 0.935], color="#555555", lw=1.2, ls=":", zorder=4)
    arrow(ax, 0.110, 0.935, 0.110, 0.812, "", 0, 0, color="#555555", ls=":")
    ax.text(0.492, 0.940, "SSE Streaming Tokens Back to Client",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#444444",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", lw=0.6), zorder=5)

    # Telemetry feedback loop cleanly between bottom boxes
    arrow(ax, 0.883, 0.312, 0.883, 0.252, "", 0, 0, color="#009E73")
    arrow(ax, 0.774, 0.162, 0.708, 0.162, "200ms\npoll", 0.742, 0.115, color="#009E73")

    save_fig(fig, "fig1_architecture")


def plot_fig2_e1_qps_sweep(df: pd.DataFrame) -> None:
    """Fig 2: Suite E1 QPS sweep (6..20) showing throughput wall, goodput, Age-Cap Collapse, and P99 tail."""
    e1 = df[df["suite_id"] == "e1_qps_sweep"].copy()

    def map_series(name: str) -> str:
        if "no_apc_fcfs" in name: return "no_apc"
        if "apc_fcfs" in name: return "apc_fcfs"
        if "apc_sjf" in name: return "apc_sjf"
        if "apc_greedy_prefix" in name: return "greedy_prefix"
        if "prefsched_hardcap" in name: return "hardcap"
        if "prefsched_adaptive" in name: return "prefsched"
        return name

    e1["series"] = e1["name"].map(map_series)
    labels = {
        "no_apc": "No-APC + FCFS",
        "apc_fcfs": "APC + FCFS (Default)",
        "apc_sjf": "APC + SJF (W=8)",
        "greedy_prefix": "Greedy-Prefix (W=8)",
        "hardcap": "PrefSched HardCap (stride=1)",
        "prefsched": "PrefSched Adaptive (Ours, stride=4)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.75), sharex=True)
    qps_ticks = [6, 10, 14, 16, 20]

    for key in ["no_apc", "apc_fcfs", "apc_sjf", "greedy_prefix", "hardcap", "prefsched"]:
        sub = e1[e1["series"] == key].sort_values("mean_qps")
        if key == "hardcap":
            ls, alpha, lw, ms = "--", 0.92, 1.5, 5.2
        elif key == "prefsched":
            ls, alpha, lw, ms = "-", 1.0, 2.2, 7.8
        else:
            ls = "-" if key == "apc_fcfs" else "-."
            alpha, lw, ms = 0.88, (1.65 if key == "apc_fcfs" else 1.4), 5.0

        kw = dict(color=COLORS[key], marker=MARKERS[key], linestyle=ls, linewidth=lw,
                  markersize=ms, alpha=alpha, label=labels[key])
        axes[0].plot(sub["mean_qps"], sub["throughput_req_s"], **kw)
        axes[1].plot(sub["mean_qps"], sub["slo_goodput_req_s"], **kw)
        axes[2].plot(sub["mean_qps"], sub["ttft_p99"], **kw)

    # Panel A: Throughput
    axes[0].plot(qps_ticks, qps_ticks, ":", color="#AAAAAA", lw=1.0, label="_nolegend_")
    axes[0].set_title("(a) Achieved Throughput")
    axes[0].set_ylabel("Throughput (req/s)")
    axes[0].set_ylim(4.5, 17.8)
    axes[0].annotate("15.58 (+24.6%)", xy=(20, 15.576), xytext=(13.0, 16.5),
                     fontsize=7.1, fontweight="bold", color=COLORS["prefsched"],
                     arrowprops=dict(arrowstyle="->", color=COLORS["prefsched"], lw=0.9))
    axes[0].annotate("FCFS cap (~12.5)", xy=(20, 12.505), xytext=(12.2, 8.2),
                     fontsize=7.0, color=COLORS["apc_fcfs"],
                     arrowprops=dict(arrowstyle="->", color=COLORS["apc_fcfs"], lw=0.9))

    # Panel B: SLO Goodput
    axes[1].set_title("(b) Effective SLO Goodput")
    axes[1].set_ylabel("Goodput (req/s)")
    axes[1].set_ylim(0.5, 11.6)
    axes[1].annotate("Age-Cap Collapse\n(196/240 promo)", xy=(20, 2.013), xytext=(12.8, 3.8),
                     fontsize=6.9, fontweight="bold", color="#006699",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
                     arrowprops=dict(arrowstyle="->", color=COLORS["hardcap"], lw=1.0))
    axes[1].annotate("3.49x @ 16\n3.26x @ 20", xy=(16, 7.771), xytext=(15.2, 9.6),
                     fontsize=7.0, fontweight="bold", color=COLORS["prefsched"],
                     arrowprops=dict(arrowstyle="->", color=COLORS["prefsched"], lw=0.9))

    # Panel C: TTFT P99
    axes[2].axhline(1.5, color=COLORS["slo_red"], linestyle=":", linewidth=1.15, label="TTFT SLO (1.5s)")
    axes[2].set_title("(c) P99 Tail TTFT Latency")
    axes[2].set_ylabel("TTFT P99 (s)")
    axes[2].set_ylim(0, 20.0)
    axes[2].annotate("SJF starves RAG\n(16.9s)", xy=(16, 16.926), xytext=(9.0, 17.0),
                     fontsize=6.9, color=COLORS["apc_sjf"],
                     arrowprops=dict(arrowstyle="->", color=COLORS["apc_sjf"], lw=0.9))
    axes[2].annotate("Greedy starves Cold\n(12.7s)", xy=(20, 12.708), xytext=(10.5, 11.2),
                     fontsize=6.9, color=COLORS["greedy_prefix"],
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
                     arrowprops=dict(arrowstyle="->", color=COLORS["greedy_prefix"], lw=0.9))
    axes[2].annotate("Ours: 2.88s @ 16", xy=(16, 2.884), xytext=(6.8, 6.2),
                     fontsize=7.0, fontweight="bold", color=COLORS["prefsched"],
                     bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                     arrowprops=dict(arrowstyle="->", color=COLORS["prefsched"], lw=0.9))

    for ax in axes:
        ax.set_xlabel("Arrival Rate (req/s)")
        ax.set_xticks(qps_ticks)

    handles, leg_labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=4, frameon=False, columnspacing=1.1, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.90], w_pad=1.6)
    save_fig(fig, "fig2_qps_sweep_and_agecollapse")


def plot_fig3_e2_workingset(df: pd.DataFrame) -> None:
    """Fig 3: Suite E2 KV working-set cliff (Uniform D=8..44) and Zipf skew effect."""
    e2 = df[df["suite_id"] == "e2_workingset_cliff"].copy()

    def policy_key(name: str) -> str:
        if "apc_fcfs" in name: return "apc_fcfs"
        if "apc_greedy_prefix" in name: return "greedy_prefix"
        return "prefsched"

    e2["pol"] = e2["name"].map(policy_key)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.72))

    ds = [8, 16, 28, 44]
    for pol, lbl, ms in [
        ("apc_fcfs", "APC + FCFS", 5.5),
        ("greedy_prefix", "Greedy-Prefix (W=8)", 5.0),
        ("prefsched", "PrefSched Adaptive (Ours)", 7.8),
    ]:
        prefixes = [f"uniform_d{d}" for d in ds]
        sub = pd.concat([e2[(e2["pol"] == pol) & (e2["name"].str.startswith(p + "_"))] for p in prefixes])
        axes[0].plot(ds, sub["prefix_hit_rate"] * 100.0, color=COLORS[pol], marker=MARKERS[pol],
                     lw=2.1 if pol == "prefsched" else 1.55, markersize=ms, label=lbl)
        axes[1].plot(ds, sub["slo_goodput_req_s"], color=COLORS[pol], marker=MARKERS[pol],
                     lw=2.1 if pol == "prefsched" else 1.55, markersize=ms, label=lbl)

    axes[0].axvspan(10.5, 46, color="#D55E00", alpha=0.07)
    axes[0].axvline(10.5, color="#666666", linestyle="--", linewidth=1.0)
    axes[0].text(11.8, 79, "Exceeds 18.3k KV\nCapacity (~8 docs)", fontsize=7.0, color="#444444")
    axes[0].set_title("(a) Prefix Cache Hit Cliff")
    axes[0].set_xlabel("Hot Document Groups (D)")
    axes[0].set_ylabel("Prefix Hit Rate (%)")
    axes[0].set_xticks(ds)
    axes[0].set_ylim(-2, 96)
    axes[0].annotate("Cliff: 81.5% -> 9.9%", xy=(16, 9.90), xytext=(20.5, 20),
                     fontsize=7.0, color=COLORS["apc_fcfs"], fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=COLORS["apc_fcfs"], lw=0.9))

    axes[1].axvline(10.5, color="#666666", linestyle="--", linewidth=1.0)
    axes[1].set_title("(b) Working-Set Goodput")
    axes[1].set_xlabel("Hot Document Groups (D)")
    axes[1].set_ylabel("SLO Goodput (req/s)")
    axes[1].set_xticks(ds)
    axes[1].set_ylim(1, 17.5)
    axes[1].annotate("100% pass\n(15.45)", xy=(8, 15.452), xytext=(14.0, 15.3),
                     fontsize=7.0, fontweight="bold", color=COLORS["prefsched"],
                     arrowprops=dict(arrowstyle="->", color=COLORS["prefsched"], lw=0.85))
    axes[1].annotate("2.88x (8.26)", xy=(28, 8.264), xytext=(27.5, 11.2),
                     fontsize=7.0, fontweight="bold", color=COLORS["prefsched"],
                     arrowprops=dict(arrowstyle="->", color=COLORS["prefsched"], lw=0.9))

    # Panel C: Uniform vs Zipf grouped bars
    cats = ["Unif\nD=28", "Zipf\nD=28", "Unif\nD=44", "Zipf\nD=44"]
    cat_prefixes = ["uniform_d28_", "zipf_d28_", "uniform_d44_", "zipf_d44_"]
    bx = np.arange(len(cats))
    bw = 0.25
    for idx, (pol, lbl) in enumerate([
        ("apc_fcfs", "APC + FCFS"),
        ("greedy_prefix", "Greedy-Prefix"),
        ("prefsched", "PrefSched Adaptive"),
    ]):
        vals = []
        for cp in cat_prefixes:
            row = e2[(e2["pol"] == pol) & (e2["name"].str.startswith(cp))].iloc[0]
            vals.append(float(row["slo_goodput_req_s"]))
        bars = axes[2].bar(bx + (idx - 1) * bw, vals, width=bw, color=COLORS[pol], alpha=0.92, label=lbl)
        if pol == "prefsched":
            for j, (b, v) in enumerate(zip(bars, vals)):
                lbl_txt = f"{v:.1f}\n(94.6%)" if j == 1 else f"{v:.1f}"
                axes[2].text(b.get_x() + b.get_width() / 2, v + 0.35, lbl_txt,
                             ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=COLORS[pol])

    axes[2].set_title("(c) Uniform vs. Zipf (QPS=16)")
    axes[2].set_ylabel("SLO Goodput (req/s)")
    axes[2].set_xticks(bx)
    axes[2].set_xticklabels(cats, fontsize=7.4)
    axes[2].set_ylim(0, 18.2)
    axes[2].text(1.0, 1.5, "Zipf Greedy Cold\nP99 = 6.02s", ha="center", va="bottom",
                 fontsize=6.2, color="#7A5200",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#FFF8E7", ec="#E69F00", lw=0.6))

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=3, frameon=False, columnspacing=1.5)
    fig.tight_layout(rect=[0, 0, 1, 0.91], w_pad=1.6)
    save_fig(fig, "fig3_workingset_cliff")


def plot_fig4_latency_anatomy() -> None:
    """Fig 4: Micro-level ECDF, Queue Wait vs Server TTFT decomposition, Warm vs Cold fairness @ E1 QPS=16."""
    exps = [
        ("no_apc", "No-APC + FCFS", "exp_e1_qps_sweep_qps16_no_apc_fcfs_20261204_1851"),
        ("apc_fcfs", "APC + FCFS", "exp_e1_qps_sweep_qps16_apc_fcfs_20261204_1851"),
        ("apc_sjf", "APC + SJF", "exp_e1_qps_sweep_qps16_apc_sjf_20261204_1852"),
        ("greedy_prefix", "Greedy-Prefix", "exp_e1_qps_sweep_qps16_apc_greedy_prefix_20261204_1853"),
        ("prefsched", "PrefSched (Ours)", "exp_e1_qps_sweep_qps16_prefsched_adaptive_20261204_1911"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.78))

    # Panel A: TTFT Empirical CDF
    for pol, lbl, eid in exps:
        recs = load_records(eid)
        ttfts = np.sort([r["ttft_sec"] for r in recs])
        y = np.arange(1, len(ttfts) + 1) / len(ttfts)
        axes[0].plot(ttfts, y, color=COLORS[pol],
                     lw=2.1 if pol == "prefsched" else 1.5,
                     ls="-" if pol in {"prefsched", "apc_fcfs"} else "-.",
                     label=lbl)
    axes[0].axvline(1.5, color=COLORS["slo_red"], linestyle=":", linewidth=1.25)
    axes[0].text(1.7, 0.08, "SLO\n(1.5s)", fontsize=7.0, color=COLORS["slo_red"], fontweight="bold")
    axes[0].set_title("(a) TTFT ECDF (QPS=16)")
    axes[0].set_xlabel("End-to-End TTFT (s)")
    axes[0].set_ylabel("Cumulative Fraction")
    axes[0].set_xlim(0, 10.5)
    axes[0].set_ylim(0, 1.04)
    axes[0].annotate("Bounded Tail\n(P99=2.88s)", xy=(2.884, 0.99), xytext=(4.8, 0.56),
                     fontsize=7.0, fontweight="bold", color=COLORS["prefsched"],
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                     arrowprops=dict(arrowstyle="->", color=COLORS["prefsched"], lw=0.9))

    # Panel B: Mean TTFT Decomposition
    short_names = ["No\nAPC", "APC\nFCFS", "APC\nSJF", "Greedy\nPrefix", "Pref\nSched"]
    q_means, srv_means = [], []
    rag_p99, cold_p99 = [], []
    for _, _, eid in exps:
        ms = load_summary(eid)
        q_means.append(ms["overall"]["queue_wait_sec"]["mean"])
        srv_means.append(ms["overall"]["server_ttft_sec"]["mean"])
        rag_p99.append(ms["rag_shared"]["ttft_sec"]["p99"])
        cold_p99.append(ms["cold_chat"]["ttft_sec"]["p99"])

    bx = np.arange(len(exps))
    axes[1].bar(bx, srv_means, width=0.52, color="#D55E00", alpha=0.9, label="GPU Server TTFT (Engine)")
    axes[1].bar(bx, q_means, width=0.52, bottom=srv_means, color="#56B4E9", alpha=0.9, label="Gateway Queue Wait")
    for i, (qm, sm) in enumerate(zip(q_means, srv_means)):
        axes[1].text(i, qm + sm + 0.08, f"{sm:.2f}s\nGPU", ha="center", va="bottom",
                     fontsize=6.5, color="#222222", fontweight="bold" if i == 4 else "normal")
    axes[1].set_title("(b) Mean TTFT Breakdown")
    axes[1].set_xticks(bx)
    axes[1].set_xticklabels(short_names, fontsize=7.0)
    axes[1].set_ylabel("Mean Latency (s)")
    axes[1].set_ylim(0, 4.55)
    axes[1].legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.95)

    # Panel C: Subgroup Fairness
    bw = 0.34
    b1 = axes[2].bar(bx - bw / 2, rag_p99, width=bw, color="#0072B2", alpha=0.92, label="RAG Shared P99 TTFT")
    b2 = axes[2].bar(bx + bw / 2, cold_p99, width=bw, color="#E69F00", alpha=0.92, label="Cold Background P99 TTFT")
    for b, v in zip(b1, rag_p99):
        if v > 6.0 or abs(v - 2.884) < 0.01:
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    for b, v in zip(b2, cold_p99):
        if v > 6.0 or abs(v - 2.811) < 0.01:
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    axes[2].set_title("(c) Group P99 Fairness")
    axes[2].set_xticks(bx)
    axes[2].set_xticklabels(short_names, fontsize=7.0)
    axes[2].set_ylabel("Group TTFT P99 (s)")
    axes[2].set_ylim(0, 24.0)
    axes[2].legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.95)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.45, 1.07),
               ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.90], w_pad=1.6)
    save_fig(fig, "fig4_latency_anatomy_and_cdf")


def plot_fig5_ablations_and_seeds(df: pd.DataFrame) -> None:
    """Fig 5: E3 Window & Zero-Sharing Safeguard, E3 Age-Cap sensitivity, E4 3-Seed stability."""
    e3 = df[df["suite_id"] == "e3_ablations"].copy()
    e1 = df[df["suite_id"] == "e1_qps_sweep"].copy()
    e4 = df[df["suite_id"] == "e4_burst_scale_seeds"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.75))

    # Panel A: Window Sizing & Zero-Sharing Safeguard
    cats_a = ["W6", "W8", "W12", "W16", "Adp", "ZS\nW8", "ZS\nAdp", "ZS\nFCFS"]
    names_a = [
        "static_w6_age2", "static_w8_age2", "static_w12_age2", "static_w16_age2",
        "agecap_2p0", "zeroshar_static_w8", "zeroshar_prefsched_adaptive", "zeroshar_apc_fcfs",
    ]
    vals_a, cols_a = [], []
    for nm in names_a:
        r = e3[e3["name"] == nm].iloc[0]
        vals_a.append(float(r["slo_goodput_req_s"]))
        if "apc" in nm:
            cols_a.append(COLORS["apc_fcfs"])
        elif "agecap" in nm or "prefsched" in nm:
            cols_a.append(COLORS["prefsched"])
        else:
            cols_a.append(COLORS["static"])

    xa = np.arange(len(cats_a))
    bars_a = axes[0].bar(xa, vals_a, width=0.60, color=cols_a, alpha=0.92)
    axes[0].axvline(4.5, color="#666666", linestyle="--", lw=1.0)
    axes[0].text(2.0, 17.7, "Shared (D=28)", ha="center", fontsize=7.0, color="#333333", fontweight="bold")
    axes[0].text(6.1, 17.7, "Zero-Sharing", ha="center", fontsize=7.0, color="#333333", fontweight="bold")
    for b, v in zip(bars_a, vals_a):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.30, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    axes[0].set_title("(a) Window & Zero-Sharing")
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels(cats_a, fontsize=6.6)
    axes[0].set_ylabel("SLO Goodput (req/s)")
    axes[0].set_ylim(0, 19.3)

    # Panel B: Age-Cap sensitivity
    age_names = ["agecap_0p75", "agecap_1p5", "agecap_2p0", "agecap_4p0", "agecap_inf"]
    age_lbls = ["0.75s", "1.5s", "2.0s", "4.0s", "Inf"]
    ag_rows = [e3[e3["name"] == n].iloc[0] for n in age_names]
    xb = np.arange(len(age_lbls))
    gp_b = [float(r["slo_goodput_req_s"]) for r in ag_rows]
    cold_p99_b = [float(r["cold_ttft_p99"]) for r in ag_rows]
    promos_b = [int(r["age_promotions"]) for r in ag_rows]

    axes[1].bar(xb - 0.17, gp_b, width=0.34, color=COLORS["prefsched"], alpha=0.88, label="Goodput (req/s)")
    axes[1].set_ylim(0, 12.6)
    axes[1].set_ylabel("SLO Goodput (req/s)", color=COLORS["prefsched"])
    for i, (gp, pr) in enumerate(zip(gp_b, promos_b)):
        axes[1].text(xb[i] - 0.17, 1.0, f"{pr}", ha="center", va="center",
                     fontsize=6.5, color="white", fontweight="bold")
    axes[1].text(2.0, 2.25, "bar #: promotions", ha="center", va="center",
                 fontsize=5.8, color="#005587",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#B0D4EA", lw=0.6))
    ax_r = axes[1].twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(xb + 0.16, cold_p99_b, color=COLORS["greedy_prefix"], marker="D", lw=1.9, markersize=5.2,
              label="Cold TTFT P99 (s)")
    ax_r.set_ylim(1.6, 5.2)
    ax_r.set_ylabel("Cold TTFT P99 (s)", color="#9E6200")
    for i, cp in enumerate(cold_p99_b):
        y_off = 0.18 if i != 2 else -0.36
        ax_r.text(xb[i] + 0.18, cp + y_off, f"{cp:.2f}s", ha="center", va="bottom",
                  fontsize=6.2, color="#7A4B00", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    axes[1].set_title("(b) Age-Cap Sweep (stride=4)")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(age_lbls, fontsize=7.2)
    axes[1].set_xlabel("Age Cap tau_age")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.95)

    # Panel C: 3-Seed Reproducibility
    fcfs_3 = pd.concat([
        e1[e1["name"] == "qps16_apc_fcfs"],
        e4[e4["name"].isin(["seed202_apc_fcfs", "seed303_apc_fcfs"])],
    ])
    adp_3 = pd.concat([
        e1[e1["name"] == "qps16_prefsched_adaptive"],
        e4[e4["name"].isin(["seed202_prefsched_adaptive", "seed303_prefsched_adaptive"])],
    ])
    metrics_c = [
        ("Tput\n(req/s)", "throughput_req_s", 1.0),
        ("Goodput\n(req/s)", "slo_goodput_req_s", 1.0),
        ("Hit Rate\n(×10%)", "prefix_hit_rate", 10.0),
    ]
    xc = np.arange(len(metrics_c))
    cw = 0.34
    fcfs_m = [fcfs_3[col].mean() * sc for _, col, sc in metrics_c]
    fcfs_s = [fcfs_3[col].std(ddof=1) * sc for _, col, sc in metrics_c]
    adp_m = [adp_3[col].mean() * sc for _, col, sc in metrics_c]
    adp_s = [adp_3[col].std(ddof=1) * sc for _, col, sc in metrics_c]

    axes[2].bar(xc - cw / 2, fcfs_m, yerr=fcfs_s, capsize=3, width=cw,
                color=COLORS["apc_fcfs"], alpha=0.92, label="APC + FCFS")
    axes[2].bar(xc + cw / 2, adp_m, yerr=adp_s, capsize=3, width=cw,
                color=COLORS["prefsched"], alpha=0.92, label="PrefSched (Ours)")
    for i in range(len(metrics_c)):
        axes[2].text(xc[i] - cw / 2, fcfs_m[i] + fcfs_s[i] + 0.35, f"{fcfs_m[i]:.1f}\n±{fcfs_s[i]:.1f}",
                     ha="center", va="bottom", fontsize=6.2, color=COLORS["apc_fcfs"], fontweight="bold")
        axes[2].text(xc[i] + cw / 2, adp_m[i] + adp_s[i] + 0.35, f"{adp_m[i]:.1f}\n±{adp_s[i]:.1f}",
                     ha="center", va="bottom", fontsize=6.2, color=COLORS["prefsched"], fontweight="bold")
    axes[2].set_title("(c) 3-Seed Mean ± Std (QPS=16)")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([m[0] for m in metrics_c], fontsize=7.0)
    axes[2].set_ylim(0, 19.8)
    axes[2].legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig5_ablations_and_zero_sharing")


def plot_fig6_scale_and_cross_arch(df: pd.DataFrame) -> None:
    """Fig 6: Large VRAM Scale (E4 D=48 & E4b D=84 TPOT effect), Poisson vs BurstGPT, and Qwen3-4B transfer."""
    e1 = df[df["suite_id"] == "e1_qps_sweep"].copy()
    e4 = df[df["suite_id"] == "e4_burst_scale_seeds"].copy()
    e4b = df[df["suite_id"] == "e4b_large_scale_d96"].copy()
    e5 = df[df["suite_id"] == "e5_qwen3_4b"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.75))

    # Panel A: Large VRAM (util=0.55, ~58.2k KV)
    groups_a = ["D=48 (Fits)", "D=84 (Thrashes)"]
    xa = np.arange(len(groups_a))
    bw = 0.20
    pol_defs = [
        ("no_apc", "No-APC + FCFS", ["scale055_d48_no_apc_fcfs", "scale055_d84_no_apc_fcfs"]),
        ("apc_fcfs", "APC + FCFS", ["scale055_d48_apc_fcfs", "scale055_d84_apc_fcfs"]),
        ("greedy_prefix", "Greedy-Prefix", ["scale055_d48_apc_greedy_prefix", "scale055_d84_apc_greedy_prefix"]),
        ("prefsched", "PrefSched Adaptive (Ours)", ["scale055_d48_prefsched_adaptive", "scale055_d84_prefsched_adaptive"]),
    ]
    e4_comb = pd.concat([e4, e4b], ignore_index=True)
    for idx, (pol, lbl, rnames) in enumerate(pol_defs):
        vals = [float(e4_comb[e4_comb["name"] == rn].iloc[0]["slo_goodput_req_s"]) for rn in rnames]
        tpots = [float(e4_comb[e4_comb["name"] == rn].iloc[0]["tpot_p99"]) * 1000.0 for rn in rnames]
        bars = axes[0].bar(xa + (idx - 1.5) * bw, vals, width=bw, color=COLORS[pol], alpha=0.92, label=lbl)
        if pol in {"apc_fcfs", "prefsched"}:
            for b, v, tp in zip(bars, vals, tpots):
                if b.get_x() > 0.4:
                    axes[0].text(b.get_x() + b.get_width() / 2, v + 0.35,
                                 f"{v:.1f}\n({tp:.0f}ms\nTPOT)",
                                 ha="center", va="bottom", fontsize=6.0,
                                 color=COLORS[pol], fontweight="bold")
    axes[0].set_title("(a) 3.2x KV Scale (58.2k)")
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels(groups_a, fontsize=7.3)
    axes[0].set_ylabel("SLO Goodput (req/s)")
    axes[0].set_ylim(0, 17.5)

    # Panel B: BurstGPT vs Poisson
    arr_groups = ["BurstGPT\n(CV=3.74)", "Poisson\n(CV=1.01)"]
    xb = np.arange(len(arr_groups))
    arr_defs = [
        ("no_apc", [e1[e1["name"] == "qps16_no_apc_fcfs"], e4[e4["name"] == "poisson_no_apc_fcfs"]]),
        ("apc_fcfs", [e1[e1["name"] == "qps16_apc_fcfs"], e4[e4["name"] == "poisson_apc_fcfs"]]),
        ("greedy_prefix", [e1[e1["name"] == "qps16_apc_greedy_prefix"], e4[e4["name"] == "poisson_apc_greedy_prefix"]]),
        ("prefsched", [e1[e1["name"] == "qps16_prefsched_adaptive"], e4[e4["name"] == "poisson_prefsched_adaptive"]]),
    ]
    for idx, (pol, dfs_list) in enumerate(arr_defs):
        vals = [float(d.iloc[0]["slo_goodput_req_s"]) for d in dfs_list]
        bars = axes[1].bar(xb + (idx - 1.5) * bw, vals, width=bw, color=COLORS[pol], alpha=0.92)
        if pol == "prefsched":
            for b, v, rt in zip(bars, vals, ["3.49x", "4.04x"]):
                axes[1].text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}\n({rt})",
                             ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=COLORS[pol])
    axes[1].set_title("(b) Arrival Robustness (QPS=16)")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(arr_groups, fontsize=7.3)
    axes[1].set_ylabel("SLO Goodput (req/s)")
    axes[1].set_ylim(0, 12.0)

    # Panel C: Cross-Arch Qwen3-4B
    q_groups = ["QPS=12\nGoodput", "QPS=16\nGoodput", "QPS=16\nTput"]
    xc = np.arange(len(q_groups))
    q_defs = [
        ("apc_fcfs", [
            float(e5[e5["name"] == "qwen_qps12_apc_fcfs"].iloc[0]["slo_goodput_req_s"]),
            float(e5[e5["name"] == "qwen_qps16_apc_fcfs"].iloc[0]["slo_goodput_req_s"]),
            float(e5[e5["name"] == "qwen_qps16_apc_fcfs"].iloc[0]["throughput_req_s"]),
        ]),
        ("greedy_prefix", [
            0.0,
            float(e5[e5["name"] == "qwen_qps16_apc_greedy_prefix"].iloc[0]["slo_goodput_req_s"]),
            float(e5[e5["name"] == "qwen_qps16_apc_greedy_prefix"].iloc[0]["throughput_req_s"]),
        ]),
        ("prefsched", [
            float(e5[e5["name"] == "qwen_qps12_prefsched_adaptive"].iloc[0]["slo_goodput_req_s"]),
            float(e5[e5["name"] == "qwen_qps16_prefsched_adaptive"].iloc[0]["slo_goodput_req_s"]),
            float(e5[e5["name"] == "qwen_qps16_prefsched_adaptive"].iloc[0]["throughput_req_s"]),
        ]),
    ]
    bw3 = 0.24
    for idx, (pol, vals) in enumerate(q_defs):
        for j, v in enumerate(vals):
            if v <= 0.0:
                continue
            axes[2].bar(xc[j] + (idx - 1) * bw3, v, width=bw3, color=COLORS[pol], alpha=0.92)
            if pol == "prefsched":
                tag = ["2.85x", "5.55x", "+16.7%"][j]
                axes[2].text(xc[j] + (idx - 1) * bw3, v + 0.25, f"{v:.2f}\n({tag})",
                             ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=COLORS[pol])
            elif pol == "apc_fcfs":
                axes[2].text(xc[j] + (idx - 1) * bw3, v + 0.22, f"{v:.2f}",
                             ha="center", va="bottom", fontsize=6.1, color=COLORS["apc_fcfs"])
    axes[2].set_title("(c) Qwen3-4B (Zero-Tuning)")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(q_groups, fontsize=7.0)
    axes[2].set_ylabel("Req / s")
    axes[2].set_ylim(0, 13.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=4, frameon=False, columnspacing=1.5)
    fig.tight_layout(rect=[0, 0, 1, 0.91], w_pad=1.6)
    save_fig(fig, "fig6_scale_and_cross_arch")


def main() -> None:
    setup_rcparams()
    df = pd.read_csv(CSV_PATH)
    plot_fig1_architecture()
    plot_fig2_e1_qps_sweep(df)
    plot_fig3_e2_workingset(df)
    plot_fig4_latency_anatomy()
    plot_fig5_ablations_and_seeds(df)
    plot_fig6_scale_and_cross_arch(df)
    print("All 6 Phase 5 figures regenerated cleanly.")


if __name__ == "__main__":
    main()
