#!/usr/bin/env python3
"""
Interaction energy between two chains (elec + vdW + ASA solvation), total and per residue.

Example:
  python interaction_energy.py data/2vgb_amberff.pdbqt data/2vgb_amberff.vdwprm A B \
         --naccess ~/pklr_project/BioPhysics/Energy_analysis_project/NACCESS/naccess \
         --cutoff 6.0 --out results/energy_A_B.csv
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
    p = argparse.ArgumentParser(description="Interaction energy between two chains")
    p.add_argument("pdbqt", help="PDBQT with charges and atom types")
    p.add_argument("vdwprm", help="vdW / solvation parameter file")
    p.add_argument("chain_a")
    p.add_argument("chain_b")
    p.add_argument("--naccess", default=DEFAULT_NACCESS, help="path to the naccess executable")
    p.add_argument("--cutoff", type=float, default=6.0,
                   help="distance cutoff (A) to flag interface residues (default 6.0)")
    p.add_argument("--top", type=int, default=10, help="residues to print in each ranking")
    p.add_argument("--out", help="CSV with one row per residue")
    return p.parse_args()


def main():
    a = get_args()
    st = el.load_structure(a.pdbqt, a.vdwprm)
    print(f"Loaded {a.pdbqt}: {sum(1 for _ in st.get_atoms())} atoms")
    tot, rows = el.interaction_energy(st, a.chain_a, a.chain_b, a.naccess)
    iface = el.interface_keys(st, a.chain_a, a.chain_b, a.cutoff)
    for key, r in rows.items():
        r["interface"] = key in iface

    print(f"\n=== Interaction energy {a.chain_a}-{a.chain_b} (kcal/mol) ===")
    print(f"  electrostatic : {tot['elec']:10.2f}")
    print(f"  van der Waals : {tot['vdw']:10.2f}")
    print(f"  solvation     : {tot['dsolv']:10.2f}   (complex {tot['solv_complex']:.2f} - "
          f"A {tot['solv_a']:.2f} - B {tot['solv_b']:.2f})")
    print(f"  TOTAL dG      : {tot['dG']:10.2f}")
    print(f"  buried surface: {tot['buried_asa']:10.1f} A^2")
    if tot["n_atoms_no_asa"]:
        print(f"  note: {tot['n_atoms_no_asa']} atoms had no NACCESS area (taken as 0)")

    inter = [r for r in rows.values() if r["interface"]]
    s_if = sum(r["dG_res"] for r in inter)
    s_all = sum(r["dG_res"] for r in rows.values())
    print(f"\nInterface residues at {a.cutoff} A: {len(inter)} of {len(rows)}")
    print(f"  sum dG_res, interface residues: {s_if:9.2f}   all residues: {s_all:9.2f}   "
          f"({100 * s_if / s_all:.0f}% of total)")

    ranked = sorted(rows.values(), key=lambda r: r["dG_res"])
    hdr = f"{'res':>10} {'elec':>8} {'vdw':>8} {'dsolv':>8} {'dG_res':>8}"
    def show(title, lst):
        print(f"\n{title}\n{hdr}")
        for r in lst:
            print(f"{r['chain']}:{r['resname']}{r['resnum']:<5} {r['elec']:8.2f} {r['vdw']:8.2f} "
                  f"{r['dsolv']:8.2f} {r['dG_res']:8.2f}")
    show(f"Most favourable residues (top {a.top})", ranked[:a.top])
    show(f"Most unfavourable residues (top {a.top})", ranked[::-1][:a.top])

    if a.out:
        cols = ["chain", "resnum", "icode", "resname", "interface", "elec", "vdw",
                "dsolv", "dG_res", "dasa"]
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows.values(), key=lambda r: (r["chain"], r["resnum"])):
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"\nPer-residue table saved to {a.out}")


if __name__ == "__main__":
    main()
