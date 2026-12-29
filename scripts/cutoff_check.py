#!/usr/bin/env python3
"""
How much of the interaction energy is carried by the interface residues,
for several distance cutoffs. The energies are computed once.

Example:
  python cutoff_check.py data/2vgb_amberff.pdbqt data/2vgb_amberff.vdwprm A B \
         --cutoffs 4.5 6 7 8 10 --out results/cutoff_check_A_B.csv
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy_lib as el

DEFAULT_NACCESS = os.environ.get(
    "NACCESS",
    os.path.expanduser("~/pklr_project/BioPhysics/Energy_analysis_project/NACCESS/naccess"))


def get_args():
    p = argparse.ArgumentParser(description="Energy captured by interface residues vs cutoff")
    p.add_argument("pdbqt")
    p.add_argument("vdwprm")
    p.add_argument("chain_a")
    p.add_argument("chain_b")
    p.add_argument("--cutoffs", type=float, nargs="+", default=[4.5, 5, 6, 7, 8, 10])
    p.add_argument("--naccess", default=DEFAULT_NACCESS)
    p.add_argument("--out", help="CSV with the table")
    return p.parse_args()


def main():
    a = get_args()
    st = el.load_structure(a.pdbqt, a.vdwprm)
    tot, rows = el.interaction_energy(st, a.chain_a, a.chain_b, a.naccess)
    total = sum(r["dG_res"] for r in rows.values())
    print(f"\nTotal dG {a.chain_a}-{a.chain_b} = {total:.2f} kcal/mol "
          f"(elec {tot['elec']:.1f}, vdw {tot['vdw']:.1f}, solv {tot['dsolv']:.1f})\n")
    head = f"{'cutoff':>7} {'n_res':>6} {'dG_iface':>10} {'% of total':>11} " \
           f"{'%elec+vdw':>10} {'%solv':>7}"
    print(head)
    table = []
    for c in a.cutoffs:
        keys = el.interface_keys(st, a.chain_a, a.chain_b, c)
        sel = [r for k, r in rows.items() if k in keys]
        dg = sum(r["dG_res"] for r in sel)
        pair = sum(r["elec"] + r["vdw"] for r in sel) * 0.5
        solv = sum(r["dsolv"] for r in sel)
        pct = 100 * dg / total
        # pair terms: sum over both chains of 0.5*(elec+vdw) equals elec+vdw total
        pct_pair = 100 * pair / (tot["elec"] + tot["vdw"])
        pct_solv = 100 * solv / tot["dsolv"] if tot["dsolv"] else float("nan")
        print(f"{c:7.1f} {len(sel):6d} {dg:10.2f} {pct:10.1f}% {pct_pair:9.1f}% {pct_solv:6.1f}%")
        table.append([c, len(sel), round(dg, 2), round(pct, 1), round(pct_pair, 1), round(pct_solv, 1)])
    print("\n(% of total = interface-residue dG_res / sum over all residues; "
          "can exceed 100% if residues outside the interface contribute with opposite sign)")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cutoff", "n_residues", "dG_interface", "pct_total", "pct_elec_vdw", "pct_solv"])
            w.writerows(table)
        print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
