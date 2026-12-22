"""Shared plotting helpers and style for Phase 10 charts (new outputs only)."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

WS = Path(r"<workspace>")
OUT = WS / "RTF_Comparison_Charts_and_Research_Validation" / "PHASE10_COMPREHENSIVE_COMPARISON"
SRC = OUT / "Source_Data"
PNG = OUT / "PNG_300DPI"
SVG = OUT / "SVG"
VAL = OUT / "Validation"

DS_ORDER = ["gsm8k_main", "cpython_stdlib", "mbpp_sanitized"]
DS_LABEL = {
    "gsm8k_main": "GSM8K (main)",
    "cpython_stdlib": "CPython Stdlib",
    "mbpp_sanitized": "MBPP (sanitized)",
}
DS_DOCS = {"gsm8k_main": 1319, "cpython_stdlib": 179, "mbpp_sanitized": 257}

ARM_ORDER_CHART = [
    "BYTE_260", "BPE_2K", "RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT",
    "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT",
]
P8_ARM_ORDER = ["RTF_0_3_0_EXACT", "RTF_0_4_0_EXACT", "NRTF_0_2_0_EXACT", "NRTF_0_3_0_EXACT"]

ARM_COLOR = {
    "BYTE_260": "#6B7280",
    "BPE_2K": "#3B6FB6",
    "BPE_2K_CAP_7M": "#2B4C7E",
    "RTF_0_3_0_EXACT": "#F2A65A",
    "RTF_0_4_0_EXACT": "#D95F02",
    "NRTF_0_2_0_EXACT": "#7CC9B8",
    "NRTF_0_3_0_EXACT": "#1B9E77",
    "RTF_0_2_1_ORIG": "#BDBDBD",
    "RTF_0_4_0_STRUCT_BF": "#D9C2A3",
    "NRTF_0_1_0_PROTO": "#A7B8B4",
}
ARM_SHORT = {
    "BYTE_260": "BYTE_260",
    "BPE_2K": "BPE_2K",
    "RTF_0_3_0_EXACT": "RTF 0.3.0",
    "RTF_0_4_0_EXACT": "RTF 0.4.0",
    "NRTF_0_2_0_EXACT": "NRTF 0.2.0*",
    "NRTF_0_3_0_EXACT": "NRTF 0.3.0*",
}
P8_ARM_XLABEL = {
    "RTF_0_3_0_EXACT": "RTF 0.3.0\n(P7 ver; P8 re-bench)",
    "RTF_0_4_0_EXACT": "RTF 0.4.0\n(P8 current)",
    "NRTF_0_2_0_EXACT": "NRTF 0.2.0*\n(P7 ver; P8 re-bench)",
    "NRTF_0_3_0_EXACT": "NRTF 0.3.0*\n(P8 current prototype)",
}
MASTER_XLABEL = {
    "BYTE_260": "BYTE_260\n(P6 ref)",
    "BPE_2K": "BPE_2K\n(P6 ref)",
    "RTF_0_3_0_EXACT": "RTF 0.3.0 exact\n(P7)",
    "RTF_0_4_0_EXACT": "RTF 0.4.0 exact\n(P8 current)",
    "NRTF_0_2_0_EXACT": "NRTF 0.2.0* exact\n(P7)",
    "NRTF_0_3_0_EXACT": "NRTF 0.3.0* exact\n(P8 current)",
}
MASTER_LEGEND_LABEL = {
    "BYTE_260": "BYTE_260 (P6 ref, hatched)",
    "BPE_2K": "BPE_2K (P6 ref, hatched)",
    "RTF_0_3_0_EXACT": "RTF 0.3.0 exact (P7 measured)",
    "RTF_0_4_0_EXACT": "RTF 0.4.0 exact (P8 current, measured)",
    "NRTF_0_2_0_EXACT": "NRTF 0.2.0* exact (P7 measured)",
    "NRTF_0_3_0_EXACT": "NRTF 0.3.0* exact (P8 current, measured)",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "axes.labelweight": "normal",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.2,
    "figure.titlesize": 15.0,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
})

PLOT_LOG = []


def log_plot(chart_id, csv_file, row_key, value, unit):
    PLOT_LOG.append({
        "chart_id": chart_id,
        "csv_file": csv_file,
        "row_key": row_key,
        "value": float(value),
        "unit": unit,
    })


def wrap(text, width):
    return "\n".join(textwrap.wrap(text, width=width))


def save_chart(fig, stem):
    PNG.mkdir(parents=True, exist_ok=True)
    SVG.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(SVG / f"{stem}.svg", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
