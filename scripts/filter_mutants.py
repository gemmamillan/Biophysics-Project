#!/usr/bin/env python3
"""
Find the UniProt variants that sit on an interface (step 5).

Example
    python scripts/filter_mutants.py data/variants.json results/interface_8A.csv \
       --residues data/residues.csv --min-iface-residues 30 \
       --out results/interface_variants.csv
"""
import argparse
import csv
import json
import sys
from collections import defaultdict

# Three-letter to one-letter, for the amino-acid check against the structure.
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Histidine protonation states, in case the structure uses them
    "HID": "H", "HIE": "H", "HIP": "H", "HISD": "H", "HISE": "H", "HISH": "H",
}

# Reverse direction, for the check_structure string, e.g. "A:Arg385Trp".
ONE_TO_THREE = {"A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
                "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
                "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
                "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val"}


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variants", help="JSON from the EBI Proteins API")
    p.add_argument("interface", help="CSV of interface residues")
    p.add_argument("--residues", help="CSV with per-residue energies (optional)")
    p.add_argument("--min-iface-residues", type=int, default=5,
                   help="chain pairs with fewer residues are not treated as a real "
                        "interface and are ignored (default 5)")
    p.add_argument("--out", help="output CSV; without it results are only printed")
    return p.parse_args()


def load_interface(path, min_residues):
    """Read the interface CSV and return three lookups by position: the chain
    pairs it takes part in, its amino acid, and its closest contact.
    """
    rows = list(csv.DictReader(open(path)))

    # A-D and B-C show up with a few stray residues but are not interfaces,
    # so drop any pair with fewer than min_residues.
    count = defaultdict(int)
    for r in rows:
        count[r["interface"]] += 1
    real_pairs = {p for p, n in count.items() if n >= min_residues}

    skipped = sorted(set(count) - real_pairs)
    if skipped:
        print(f"# skipped chain pairs (too few residues): {', '.join(skipped)}")

    pairs_of = defaultdict(set)
    resname = {}
    min_dist = {}
    for r in rows:
        if r["interface"] not in real_pairs:
            continue
        pos = int(r["resnum"])
        pairs_of[pos].add(r["interface"])
        resname[pos] = r["resname"]
        d = float(r["min_dist_A"])
        # A position appears several times, so keep the closest contact.
        if pos not in min_dist or d < min_dist[pos]:
            min_dist[pos] = d
    return pairs_of, resname, min_dist


def load_residue_energies(path):
    """Read residues.csv and return the strongest contribution per position.

    The file has one row per residue and chain pair, so a position appears
    several times and we keep the most favourable value.
    """
    best = {}
    for r in csv.DictReader(open(path)):
        # "B:ARG385" -> 385
        label = r["residue"].split(":")[1]          # "ARG385"
        pos = int(label[3:])                        # 385
        val = float(r["total"])
        if pos not in best or val < best[pos]:
            best[pos] = val
    return best


def classify(feature):
    """DISEASE, BENIGN or UNKNOWN, from the clinicalSignificances field and,
    if that is empty, from the association field.
    """
    sig = [c.get("type", "") for c in feature.get("clinicalSignificances", [])]
    sig_text = " ".join(sig).lower()
    if "pathogenic" in sig_text:                    # covers "Likely pathogenic"
        return "DISEASE"
    if "benign" in sig_text:                        # covers "Likely benign"
        return "BENIGN"

    assoc = feature.get("association", [])
    if any(a.get("disease") for a in assoc):
        return "DISEASE"
    if assoc:                                       # associated, but not as a disease
        return "UNKNOWN"
    return "UNKNOWN"


def load_variants(path):
    """Read the EBI JSON and keep single amino-acid substitutions only.

    Deletions, insertions and stop codons are dropped: mutateside cannot
    build those.
    """
    data = json.load(open(path))
    # ?accession= returns a list, /variation/{acc} a single object.
    if isinstance(data, list):
        features = [f for e in data for f in e.get("features", [])]
    else:
        features = data.get("features", [])
    out = []
    for f in features:
        if f.get("type") != "VARIANT":
            continue
        begin, end = f.get("begin"), f.get("end")
        if begin is None or begin != end:           # spans more than one residue
            continue
        wt = (f.get("wildType") or "").strip()
        mut = (f.get("alternativeSequence") or "").strip()
        if len(wt) != 1 or len(mut) != 1:
            continue
        if wt not in THREE_TO_ONE.values() or mut not in THREE_TO_ONE.values():
            continue
        out.append({
            "pos": int(begin),
            "wt": wt,
            "mut": mut,
            "classification": classify(f),
        })
    return out


def main():
    a = get_args()

    pairs_of, resname, min_dist = load_interface(a.interface, a.min_iface_residues)
    variants = load_variants(a.variants)
    energies = load_residue_energies(a.residues) if a.residues else {}

    print(f"# {len(variants)} single substitutions in the variant list")
    print(f"# {len(pairs_of)} distinct positions on real interfaces")

    hits = []
    mismatches = []
    for v in variants:
        pos = v["pos"]
        if pos not in pairs_of:                     # not on an interface
            continue

        # Does the structure hold the amino acid UniProt names at that position?
        struct_aa = THREE_TO_ONE.get(resname[pos], "?")
        ok = (struct_aa == v["wt"])
        if not ok:
            mismatches.append((pos, v["wt"], resname[pos]))

        hits.append({
            "position": pos,
            "wildtype": v["wt"],
            "variant": v["mut"],
            "mutation": f"{v['wt']}{pos}{v['mut']}",
            "classification": v["classification"],
            "interfaces": "/".join(sorted(pairs_of[pos])),
            "resname_structure": resname[pos],
            "aa_check": "ok" if ok else "MISMATCH",
            "min_dist_A": round(min_dist[pos], 2),
            "dG_res": round(energies[pos], 2) if pos in energies else "",
            # Ready for check_structure once the chain id is filled in.
            "mutateside": f"{{chain}}:{resname[pos].capitalize()}{pos}"
                          f"{ONE_TO_THREE.get(v['mut'], v['mut'])}",
        })

    # Strongest (most negative) contribution first, no value last.
    hits.sort(key=lambda h: h["dG_res"] if h["dG_res"] != "" else 0.0)

    if mismatches:
        print("\n# WARNING, amino acid does not match (wrong isoform or numbering?):")
        for pos, wt, rn in mismatches:
            print(f"#   position {pos}: UniProt says {wt}, structure has {rn}")

    cols = ["position", "mutation", "classification", "interfaces", "aa_check",
            "min_dist_A", "dG_res", "mutateside"]
    print(f"\n{len(hits)} variants sit on an interface\n")
    width = {c: max(len(c), *(len(str(h[c])) for h in hits)) for c in cols} if hits else {}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for h in hits:
        print("  ".join(str(h[c]).ljust(width[c]) for c in cols))

    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(hits[0].keys()) if hits else cols)
            w.writeheader()
            w.writerows(hits)
        print(f"\nSaved: {a.out}")

    if not hits:
        sys.exit("No hits. Do the numbering schemes of both files agree?")


if __name__ == "__main__":
    main()
