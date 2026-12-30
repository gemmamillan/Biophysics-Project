#!/usr/bin/env python3
"""
Plot the alanine scan (step 3).

Example
    python scripts/plot_ala_scan.py results/ala_scan_summary.csv \
           --top 20 --out images/ala_scan.png
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# One colour per dominating term, dark to light so they survive greyscale.
TERM_COLOR = {"electrostatic": "#1F5C8B", "van der Waals": "#C96A2B",
              "solvation": "#5E8C4A"}
TERM_COL = {"electrostatic": "d_elec", "van der Waals": "d_vdw",
            "solvation": "d_solv"}


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", help="ala_scan_summary.csv")
    p.add_argument("--top", type=int, default=20,
                   help="residues shown per interface type (default 20)")
    p.add_argument("--out", default="results/ala_scan.png", help="output image")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def dominant_term(row):
    """Which of the three terms carries most of this residue's ddG.

    Decided by largest absolute value, so it is less meaningful when two
    terms are close.
    """
    best, size = None, -1.0
    for name, col in TERM_COL.items():
        if abs(row[col]) > size:
            best, size = name, abs(row[col])
    return best


def main():
    a = get_args()
    d = pd.read_csv(a.summary)

    # Accept either the merged summary or a single raw scan.
    if "ddG_mean" not in d.columns:
        d = d.rename(columns={"ddG": "ddG_mean"})
        d["ddG_sd"] = 0.0
        d["iface_type"] = "interface"
        if "position" not in d.columns:
            d["position"] = d.residue.str.extract(r"(\d+)$").astype(int)
    d["ddG_sd"] = d["ddG_sd"].fillna(0.0)
    d["term"] = d.apply(dominant_term, axis=1)
    d["label"] = d.resname.str.capitalize() + d.position.astype(str)

    types = sorted(d.iface_type.unique())
    fig, axes = plt.subplots(1, len(types), figsize=(6.2 * len(types), 0.32 * a.top + 2.2),
                             squeeze=False)

    for ax, t in zip(axes[0], types):
        g = d[d.iface_type == t].nlargest(a.top, "ddG_mean").iloc[::-1]
        colors = [TERM_COLOR[x] for x in g.term]
        ax.barh(range(len(g)), g.ddG_mean, xerr=g.ddG_sd,
                color=colors, height=0.72, error_kw=dict(ecolor="#444", lw=0.9, capsize=2.5))
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(g.label, fontsize=9)
        ax.axvline(0, color="#888", lw=0.8)
        # Median of the whole interface, to put a single bar in context.
        med = d[d.iface_type == t].ddG_mean.median()
        ax.axvline(med, color="#888", lw=0.9, ls="--")
        ax.text(med, len(g) - 0.3, f" median {med:.1f}", fontsize=8, color="#666",
                va="top")
        ax.set_xlabel("ddG (kcal/mol)")
        ax.set_title(f"{t} interface", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", lw=0.4, alpha=0.35)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in TERM_COLOR.values()]
    fig.legend(handles, [f"dominated by {k}" for k in TERM_COLOR],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Computational alanine scan: side-chain contribution per residue",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0.055, 1, 0.96])
    fig.savefig(a.out, dpi=a.dpi)
    print(f"Saved: {a.out}")

    # Counts for the discussion in the report.
    print("\nDominating term among the top residues:")
    for t in types:
        g = d[d.iface_type == t].nlargest(a.top, "ddG_mean")
        counts = g.term.value_counts()
        print(f"  {t}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
