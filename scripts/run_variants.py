#!/usr/bin/env python3
"""
Build and score sequence variants (step 5).

Example
    python scripts/run_variants.py data/2vgb_fixed.pdb results/final_variant_candidates.csv \
           --outdir results/variants --out results/variant_energies.csv
"""
import argparse
import csv
import os
import subprocess
import sys

import numpy as np
from openmm import app, unit, VerletIntegrator, Platform, NonbondedForce
import pandas as pd
from pdbfixer import PDBFixer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_energy2 as ie

# Eisenberg-McLachlan solvation coefficients. Step 2 reads fsrf from the
# vdwprm instead, but a mutant has no PDBQT, so we cannot use those here.
SIGMA = {"C": 0.016, "S": 0.021, "N": -0.006, "O": -0.006,
         "N+": -0.050, "O-": -0.024}


def solv_type(r):
    """Solvation class of a heavy atom. Charged groups get their own value."""
    if (r.resn == "LYS" and r["name"] == "NZ") or \
       (r.resn == "ARG" and r["name"] in ("NH1", "NH2")):
        return "N+"
    if (r.resn == "ASP" and r["name"] in ("OD1", "OD2")) or \
       (r.resn == "GLU" and r["name"] in ("OE1", "OE2")) or r["name"] == "OXT":
        return "O-"
    return r.el


ONE_TO_THREE = {"A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
                "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
                "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
                "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val"}


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdb", help="prepared wild-type structure (output of step 1)")
    p.add_argument("variants", help="CSV with a `mutation` column, e.g. R385W")
    p.add_argument("--chains", nargs=2, default=None, metavar=("CH1", "CH2"),
                   help="score every variant at this interface, e.g. --chains A C. "
                        "Without it the interface is taken per variant from the "
                        "`interfaces` column of the CSV.")
    p.add_argument("--mutate-chains", default=None,
                   help="chains to mutate, e.g. ABCD (default: every chain in the file)")
    p.add_argument("--outdir", default="results/variants",
                   help="where the mutant structures go")
    p.add_argument("--out", default="results/variant_energies.csv")
    p.add_argument("--skip-existing", action="store_true",
                   help="reuse mutant PDBs that are already built")
    p.add_argument("--build-only", action="store_true",
                   help="only build the structures, do not score them")
    p.add_argument("--rebuild", action="store_true",
                   help="let Modeller optimise the new side chain while building "
                        "(needs a Modeller licence key, recommended)")
    p.add_argument("--no-relax", action="store_true",
                   help="keep the mutated side chain rigid as well; off by default "
                        "because a freshly placed side chain usually clashes")
    return p.parse_args()


def chains_in(pdb):
    seen = []
    for line in open(pdb):
        if line.startswith("ATOM"):
            c = line[21]
            if c not in seen:
                seen.append(c)
    return "".join(seen)


def build_mutant(pdb, mutation, chains, outdir, rebuild=False):
    """Call check_structure to replace one side chain in every given chain."""
    wt, pos, mut = mutation[0], mutation[1:-1], mutation[-1]
    try:
        spec = f"{ONE_TO_THREE[wt]}{pos}{ONE_TO_THREE[mut]}"
    except KeyError:
        return None, f"cannot parse mutation {mutation}"
    mut_arg = ",".join(f"{c}:{spec}" for c in chains)
    out = os.path.join(outdir, f"mut_{mutation}.pdb")
    cmd = ["check_structure", "-i", pdb, "-o", out, "--non_interactive",
           "mutateside", "--mut", mut_arg]
    if rebuild:
        cmd.append("--rebuild")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        return None, (r.stderr or r.stdout).strip().splitlines()[-1:] or ["unknown error"]
    return out, None


def prepare(path, mobile_resids=()):
    """Same setup as interaction_energy2.prepare, with one difference.

    A side chain just placed by mutateside is put in by geometry, not by
    energy, and often overlaps the partner chain. So we let the heavy atoms of
    the mutated residues move during the minimisation while everything else
    stays frozen, and the rigid-structure approximation holds for the rest.
    """
    mobile = {str(r) for r in mobile_resids}
    fx = PDBFixer(filename=path)
    fx.removeHeterogens(keepWater=False)
    fx.findMissingResidues(); fx.missingResidues = {}
    fx.findMissingAtoms(); fx.addMissingAtoms(); fx.addMissingHydrogens(7.0)
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(fx.topology, nonbondedMethod=app.NoCutoff)
    atoms = list(fx.topology.atoms())
    n_free = 0
    for i, at in enumerate(atoms):
        if at.element.symbol == "H":
            continue
        if at.residue.id in mobile and at.name not in ("N", "CA", "C", "O"):
            n_free += 1                    # mutated side chain: free to move
            continue
        system.setParticleMass(i, 0)       # everything else: frozen
    sim = app.Simulation(fx.topology, system, VerletIntegrator(0.001),
                         Platform.getPlatformByName("CPU"))
    sim.context.setPositions(fx.positions)
    sim.minimizeEnergy(maxIterations=1000 if mobile else 500)
    xyz = sim.context.getState(getPositions=True).getPositions(
        asNumpy=True).value_in_unit(unit.angstrom)
    nb = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    par = [nb.getParticleParameters(i) for i in range(len(atoms))]
    q = np.array([p[0].value_in_unit(unit.elementary_charge) for p in par])
    sig = np.array([p[1].value_in_unit(unit.angstrom) for p in par])
    eps = np.array([p[2].value_in_unit(unit.kilocalorie_per_mole) for p in par])
    df = pd.DataFrame([dict(chain=at.residue.chain.id, resn=at.residue.name,
                            resi=at.residue.id, name=at.name,
                            el=at.element.symbol.upper()) for at in atoms])
    df["res"] = df.chain + ":" + df.resn + df.resi
    if mobile:
        print(f"          {n_free} side-chain atoms relaxed")
    return df, xyz, q, sig, eps


def closest_contact(df, xyz, ch1, ch2, heavy):
    """Shortest heavy-atom distance across the interface, as a clash check."""
    from scipy.spatial import cKDTree
    ia = np.where((df.chain.values == ch1) & heavy)[0]
    ib = np.where((df.chain.values == ch2) & heavy)[0]
    d, _ = cKDTree(xyz[ib]).query(xyz[ia], k=1)
    return float(d.min())


def interaction_energy(pdb, ch1, ch2, mobile_resids=()):
    """Interaction energy between two chains, same three terms as step 2."""
    df, xyz, q, sig, eps = prepare(pdb, mobile_resids)
    heavy = (df.el != "H").values
    df["stype"] = ""
    df.loc[heavy, "stype"] = df[heavy].apply(solv_type, axis=1)
    sigma_solv = df.stype.map(SIGMA).fillna(0).values
    radii = df.el.map(ie.RADII).fillna(1.8).values

    ia = np.where(df.chain.values == ch1)[0]
    ib = np.where(df.chain.values == ch2)[0]
    if not len(ia) or not len(ib):
        raise SystemExit(f"chain {ch1} or {ch2} missing in {pdb}")

    elec = vdw = 0.0
    for s in range(0, len(ia), 400):
        i = ia[s:s + 400]
        r = np.maximum(np.sqrt(((xyz[i, None, :] - xyz[None, ib, :]) ** 2).sum(-1)), 0.5)
        elec += (332.0637 * q[i, None] * q[ib] / (ie.dielectric(r) * r)).sum()
        s6 = ((sig[i, None] + sig[ib]) / 2 / r) ** 6
        vdw += (4 * np.sqrt(eps[i, None] * eps[ib]) * (s6 ** 2 - s6)).sum()

    ha, hb = ia[heavy[ia]], ib[heavy[ib]]
    hab = np.concatenate([ha, hb])
    alone = np.zeros(len(xyz))
    alone[ha] = ie.asa(xyz[ha], radii[ha])
    alone[hb] = ie.asa(xyz[hb], radii[hb])
    cplx = ie.asa(xyz[hab], radii[hab])
    solv = (sigma_solv[hab] * (cplx - alone[hab])).sum()
    return elec, vdw, solv, elec + vdw + solv, closest_contact(df, xyz, ch1, ch2, heavy)


def pair_for(row, override):
    """Which chain pair to score this variant at.

    --chains wins if given, otherwise the first pair in the `interfaces`
    column, e.g. A-C out of "A-C/B-D".
    """
    if override:
        return tuple(override)
    field = (row.get("interfaces") or "").strip()
    if not field:
        raise SystemExit("No --chains given and no `interfaces` column in the CSV.")
    first = field.split("/")[0].strip()
    parts = [p.strip() for p in first.split("-")]
    if len(parts) != 2 or not all(parts):
        raise SystemExit(f"Cannot read a chain pair from `interfaces` value {field!r}")
    return tuple(parts)


def main():
    a = get_args()
    os.makedirs(a.outdir, exist_ok=True)
    mut_chains = a.mutate_chains or chains_in(a.pdb)

    muts, seen = [], set()
    for row in csv.DictReader(open(a.variants)):
        m = (row.get("mutation") or "").strip()
        if not m or m in seen:
            continue
        seen.add(m)
        muts.append((m, row.get("classification", ""), pair_for(row, a.chains)))

    pairs = sorted({p for _, _, p in muts})
    print(f"{len(muts)} variants, mutating chains {mut_chains}")
    print("interfaces to score: " + ", ".join("-".join(p) for p in pairs) + "\n")

    # --- build every structure first, so a typo fails early
    built = []
    for m, cls, pair in muts:
        path = os.path.join(a.outdir, f"mut_{m}.pdb")
        if a.skip_existing and os.path.exists(path):
            print(f"  {m:<8} reusing existing structure")
            built.append((m, cls, pair, path))
            continue
        path, err = build_mutant(a.pdb, m, mut_chains, a.outdir, a.rebuild)
        if err:
            print(f"  {m:<8} FAILED: {err}")
        else:
            print(f"  {m:<8} built")
            built.append((m, cls, pair, path))
    if a.build_only:
        return

    cols = ["mutation", "classification", "interface", "elec", "vdw", "solv", "dG",
            "d_elec", "d_vdw", "d_solv", "ddG", "closest_contact_A", "flag"]
    rows = []

    def flush():
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    # --- one interface at a time, each with its own wild type
    for pair in pairs:
        ch1, ch2 = pair
        here = [b for b in built if b[2] == pair]
        print(f"\n=== interface {ch1}-{ch2}: {len(here)} variants ===")
        print("Scoring wild type ...")
        wt = interaction_energy(a.pdb, ch1, ch2)
        print(f"  elec {wt[0]:9.2f}  vdw {wt[1]:9.2f}  solv {wt[2]:8.2f}  "
              f"total {wt[3]:9.2f}   closest contact {wt[4]:.2f} A")
        rows.append({"mutation": "wild type", "classification": "",
                     "interface": f"{ch1}-{ch2}", "elec": round(wt[0], 2),
                     "vdw": round(wt[1], 2), "solv": round(wt[2], 2),
                     "dG": round(wt[3], 2), "d_elec": 0.0, "d_vdw": 0.0,
                     "d_solv": 0.0, "ddG": 0.0,
                     "closest_contact_A": round(wt[4], 2), "flag": ""})
        flush()

        for n, (m, cls, _, path) in enumerate(here, 1):
            print(f"[{n}/{len(here)}] {m} ...")
            pos = int(m[1:-1])
            e = interaction_energy(path, ch1, ch2, () if a.no_relax else (pos,))
            # A very short contact, or a vdW term that moved by far more than
            # the others, means the side chain is still overlapping.
            flag = "CLASH" if e[4] < 2.0 else ("CHECK vdW" if abs(e[1] - wt[1]) > 20 else "")
            rows.append({"mutation": m, "classification": cls,
                         "interface": f"{ch1}-{ch2}",
                         "elec": round(e[0], 2), "vdw": round(e[1], 2),
                         "solv": round(e[2], 2), "dG": round(e[3], 2),
                         "d_elec": round(e[0] - wt[0], 2),
                         "d_vdw": round(e[1] - wt[1], 2),
                         "d_solv": round(e[2] - wt[2], 2),
                         "ddG": round(e[3] - wt[3], 2),
                         "closest_contact_A": round(e[4], 2), "flag": flag})
            print(f"          dG {e[3]:9.2f}   ddG {e[3]-wt[3]:+7.2f}   "
                  f"closest {e[4]:.2f} A  {flag}")
            flush()                  # write as we go, so nothing is lost

    print(f"\nSaved: {a.out}")
    print("\nPositive ddG means the variant weakens the interface.")
    for pair in pairs:
        tag = "-".join(pair)
        sel = [r for r in rows if r["interface"] == tag and r["mutation"] != "wild type"]
        print(f"\n  {tag}")
        for r in sorted(sel, key=lambda r: -r["ddG"]):
            print(f"    {r['mutation']:<8} {r['classification']:<8} "
                  f"ddG {r['ddG']:+7.2f}  {r['flag']}")
    if any(r["flag"] for r in rows):
        print("\nFlagged rows: the new side chain may still overlap the partner "
              "chain.\nRebuild those with --rebuild (Modeller) and compare.")


if __name__ == "__main__":
    main()
