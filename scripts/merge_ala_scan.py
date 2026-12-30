#!/usr/bin/env python3
"""
Combine the per-interface alanine scans into one table (step 3).
Writes <prefix>_all.csv and <prefix>_summary.csv.

Example
    python scripts/merge_ala_scan.py \
        --scan A-C results/ala_scan_AC.csv --scan B-D results/ala_scan_BD.csv \
        --scan A-B results/ala_scan_AB.csv --scan C-D results/ala_scan_CD.csv \
        --prefix results/ala_scan
"""
import argparse
import sys

import pandas as pd

# Which chain pair belongs to which interface type.
DEFAULT_TYPES = {"A-C": "A-A'", "B-D": "A-A'", "A-B": "C-C'", "C-D": "C-C'"}


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", nargs=2, action="append", required=True,
                   metavar=("PAIR", "CSV"),
                   help="chain pair and its ala_scan CSV; repeat for each run")
    p.add_argument("--prefix", default="results/ala_scan",
                   help="output prefix (default results/ala_scan)")
    p.add_argument("--type", nargs=2, action="append", metavar=("PAIR", "TYPE"),
                   help="override the interface type of a pair, e.g. --type A-C large")
    return p.parse_args()


def main():
    a = get_args()

    types = dict(DEFAULT_TYPES)
    for pair, t in (a.type or []):
        types[pair] = t

    parts = []
    for pair, path in a.scan:
        d = pd.read_csv(path)
        d["pair"] = pair
        # Unknown pairs keep their own name, so nothing is pooled by accident.
        d["iface_type"] = types.get(pair, pair)
        # "A:ARG385" -> 385, the only part comparable across chains.
        d["position"] = d.residue.str.extract(r"(\d+)$").astype(int)
        parts.append(d)
        print(f"{pair:>5}  {len(d):>4} residues  from {path}")

    allrows = pd.concat(parts, ignore_index=True)
    all_path = f"{a.prefix}_all.csv"
    allrows.to_csv(all_path, index=False)

    # One row per position and interface type. n is how many measurements
    # went in, normally four, and ddG_sd is their spread.
    summary = (allrows
               .groupby(["iface_type", "position", "resname"])
               .agg(n=("ddG", "size"),
                    ddG_mean=("ddG", "mean"),
                    ddG_sd=("ddG", "std"),
                    d_elec=("d_elec", "mean"),
                    d_vdw=("d_vdw", "mean"),
                    d_solv=("d_solv", "mean"))
               .round(3)
               .reset_index()
               .sort_values(["iface_type", "ddG_mean"], ascending=[True, False]))
    sum_path = f"{a.prefix}_summary.csv"
    summary.to_csv(sum_path, index=False)

    print(f"\nWritten: {all_path}  ({len(allrows)} rows)")
    print(f"Written: {sum_path}  ({len(summary)} rows)")

    # Reference numbers for judging a single value later.
    print("\nPer interface type:")
    for t, g in allrows.groupby("iface_type"):
        neg = (g.ddG < 0).sum()
        print(f"  {t}:  median {g.ddG.median():6.2f}   90% quantile {g.ddG.quantile(.9):6.2f}"
              f"   max {g.ddG.max():6.2f}   negative {neg}/{len(g)}")

    # Positions measured only once have no error bar.
    lonely = summary[summary.n == 1]
    if len(lonely):
        print(f"\n{len(lonely)} positions were measured only once (no error bar):")
        print("  " + ", ".join(f"{r.resname}{r.position}" for r in lonely.itertuples()))

    print("\nTop residues per interface type:")
    for t, g in summary.groupby("iface_type"):
        print(f"\n{t}")
        cols = ["position", "resname", "n", "ddG_mean", "ddG_sd", "d_elec", "d_vdw", "d_solv"]
        print(g.head(10)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
