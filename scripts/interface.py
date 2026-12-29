#!/usr/bin/env python3
"""
Distance-based interface definition between chains of a protein complex.

A residue belongs to the interface if at least one of its atoms is closer than
--cutoff Angstrom to any atom of another chain.

Usage:
    python interface.py structure.pdb --cutoff 6.0
    python interface.py structure.pdb --cutoff 6.0 --chains A B --out interface_AB.csv
"""
import argparse
import csv
import itertools
import sys

from Bio.PDB import PDBParser, NeighborSearch


def get_args():
    p = argparse.ArgumentParser(description="Distance-based interface residues")
    p.add_argument("pdb", help="input PDB file (hydrogens optional)")
    p.add_argument("--cutoff", type=float, default=6.0,
                   help="distance cutoff in A (default 6.0)")
    p.add_argument("--chains", nargs="*", default=None,
                   help="restrict analysis to these chains (default: all)")
    p.add_argument("--no-hydrogens", action="store_true",
                   help="ignore hydrogen atoms")
    p.add_argument("--out", default=None, help="optional CSV output")
    return p.parse_args()


def interface_residues(model, ch1, ch2, cutoff, skip_h=False):
    """Return (residues of ch1, residues of ch2) in contact, plus min distances."""
    atoms2 = [a for a in ch2.get_atoms() if not (skip_h and a.element == "H")]
    atoms1 = [a for a in ch1.get_atoms() if not (skip_h and a.element == "H")]
    ns2 = NeighborSearch(atoms2)
    ns1 = NeighborSearch(atoms1)

    def contacts(atoms, ns):
        found = {}
        for a in atoms:
            for b in ns.search(a.coord, cutoff):
                res = a.get_parent()
                d = a - b
                if res not in found or d < found[res]:
                    found[res] = d
        return found

    return contacts(atoms1, ns2), contacts(atoms2, ns1)


def main():
    args = get_args()
    structure = PDBParser(QUIET=True).get_structure("s", args.pdb)
    model = structure[0]
    chains = [c for c in model if args.chains is None or c.id in args.chains]

    rows = []
    for c1, c2 in itertools.combinations(chains, 2):
        r1, r2 = interface_residues(model, c1, c2, args.cutoff, args.no_hydrogens)
        if not r1 and not r2:
            continue
        print(f"\n=== Interface {c1.id}-{c2.id} (cutoff {args.cutoff} A) ===")
        for ch, res in ((c1, r1), (c2, r2)):
            lst = sorted(res, key=lambda r: r.id[1])
            print(f"Chain {ch.id}: {len(lst)} residues")
            print("  " + " ".join(f"{r.get_resname()}{r.id[1]}" for r in lst))
            for r in lst:
                rows.append([f"{c1.id}-{c2.id}", ch.id, r.id[1],
                             r.get_resname(), round(res[r], 2)])

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["interface", "chain", "resnum", "resname", "min_dist_A"])
            w.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {args.out}")
    if not rows:
        sys.exit("No interface found. Check chains / cutoff.")


if __name__ == "__main__":
    main()
