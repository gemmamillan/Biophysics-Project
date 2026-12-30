#!/usr/bin/env python3
"""
Computational alanine scan of a protein-protein interface (step 3).

Example
    python scripts/ala_scan.py data/2vgb_amberff.pdbqt \
           --vdw data/2vgb_amberff.vdwprm --chains A C \
           --cutoff 8.0 --out results/ala_scan_AC.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_energy2 as ie

# Atoms that stay when a side chain is truncated to alanine.
BACKBONE_PLUS_CB = {"N", "CA", "C", "O", "OXT", "CB"}

# Hydrogens are kept by distance from a kept heavy atom, not by name.
H_BOND_LENGTH = 1.3

# Beyond this an atom cannot change another atom's surface: two vdW radii
# plus two probe radii, with a margin.
ASA_INFLUENCE = 9.0


def get_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdbqt", help="PDBQT with charges and atom types (step 1 output)")
    p.add_argument("--vdw", dest="vdwprm", required=True,
                   help="vdwprm file with epsilon, sigma, mass and fsrf")
    p.add_argument("--chains", nargs=2, required=True, metavar=("CH1", "CH2"),
                   help="the two chains forming the interface, e.g. --chains A C")
    p.add_argument("--cutoff", type=float, default=8.0,
                   help="distance in A that defines an interface residue (default 8.0)")
    p.add_argument("--out", help="output CSV")
    return p.parse_args()


class _PrepArgs:
    """Minimal stand-in for the argparse namespace interaction_energy2 expects."""
    def __init__(self, pdbqt, vdwprm):
        self.pdbqt_file = open(pdbqt)
        self.vdwprm_file = vdwprm
        self.naccess_bin = "naccess"   # never used: surfaces are Shrake-Rupley


def pair_energies_per_atom(xyz, q, sig, eps, idx_a, idx_b, block=400):
    """Interaction of every atom with the whole partner chain.

    Summing over chain A alone gives the total, each pair counted once.
    Removing a side chain is then just a subtraction. Same formulas as
    interaction_energy2.main, so the totals agree.
    """
    elec = np.zeros(len(xyz))
    vdw = np.zeros(len(xyz))
    for s in range(0, len(idx_a), block):
        i = idx_a[s:s + block]
        r = np.sqrt(((xyz[i, None, :] - xyz[None, idx_b, :]) ** 2).sum(-1))
        r = np.maximum(r, 0.5)
        e = 332.0637 * q[i, None] * q[idx_b] / (ie.dielectric(r) * r)
        s6 = ((sig[i, None] + sig[idx_b]) / 2 / r) ** 6
        v = 4 * np.sqrt(eps[i, None] * eps[idx_b]) * (s6 ** 2 - s6)
        elec[i] += e.sum(1)
        vdw[i] += v.sum(1)
        elec[idx_b] += e.sum(0)
        vdw[idx_b] += v.sum(0)
    return elec, vdw


def asa_of(targets, occluders, xyz, radii, probe=1.4, n=96):
    """Accessible surface of `targets`, shadowed by `occluders`.

    Same sampling as interaction_energy2.asa, but for a subset of atoms. That
    is what makes recomputing the surface for every residue affordable.
    """
    k = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    sphere = np.c_[np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)]
    R = radii + probe
    tree = cKDTree(xyz[occluders])
    out = np.zeros(len(targets))
    reach = R[occluders].max() if len(occluders) else 0.0
    for k_, i in enumerate(targets):
        nb = np.array(tree.query_ball_point(xyz[i], R[i] + reach), dtype=int)
        nb = occluders[nb]
        nb = nb[nb != i]
        pts = xyz[i] + R[i] * sphere
        if len(nb):
            d2 = ((pts[:, None, :] - xyz[nb][None]) ** 2).sum(-1)
            free = ~(d2 < R[nb] ** 2).any(1)
        else:
            free = np.ones(n, bool)
        out[k_] = 4 * np.pi * R[i] ** 2 * free.mean()
    return out



def side_chain_atoms(df, xyz, res_label):
    """Indices of the atoms an alanine truncation removes: everything except
    backbone, CB and the hydrogens bonded to them.
    """
    grp = df[df.res == res_label]
    keep_heavy = grp[(grp.el != "H") & (grp["name"].isin(BACKBONE_PLUS_CB))]
    keep = set(keep_heavy.index)
    if len(keep_heavy):
        kept_xyz = xyz[keep_heavy.index.values]
        for h in grp[grp.el == "H"].index:
            if np.min(np.linalg.norm(kept_xyz - xyz[h], axis=1)) <= H_BOND_LENGTH:
                keep.add(h)
    return np.array(sorted(set(grp.index) - keep), dtype=int)


def main():
    a = get_args()
    ch1, ch2 = a.chains

    print(f"Preparing {a.pdbqt} ...")
    st, df, xyz, q, sig, eps, fsrf = ie.prepare(
        _PrepArgs(a.pdbqt, a.vdwprm))

    # As in step 2: only heavy atoms carry a surface, coefficient from fsrf.
    heavy = (df.el != "H").values
    sigma_solv = np.where(heavy, fsrf, 0.0)
    radii = df.el.map(ie.RADII).fillna(1.8).values

    idx_a = np.where(df.chain.values == ch1)[0]
    idx_b = np.where(df.chain.values == ch2)[0]
    if not len(idx_a) or not len(idx_b):
        sys.exit(f"Chain {ch1} or {ch2} not found. Present: {sorted(df.chain.unique())}")
    print(f"Chain {ch1}: {len(idx_a)} atoms, chain {ch2}: {len(idx_b)} atoms")

    heavy_a = idx_a[heavy[idx_a]]
    heavy_b = idx_b[heavy[idx_b]]
    heavy_ab = np.concatenate([heavy_a, heavy_b])

    def surfaces(drop=()):
        """ASA of the complex and of each chain alone, with `drop` taken out."""
        drop = np.asarray(drop, dtype=int)
        keep_ab = heavy_ab[~np.isin(heavy_ab, drop)]
        ka = heavy_a[~np.isin(heavy_a, drop)]
        kb = heavy_b[~np.isin(heavy_b, drop)]
        cplx = np.zeros(len(df)); alone = np.zeros(len(df))
        cplx[keep_ab] = asa_of(keep_ab, keep_ab, xyz, radii)
        alone[ka] = asa_of(ka, ka, xyz, radii)
        alone[kb] = asa_of(kb, kb, xyz, radii)
        return cplx, alone

    # --- wild type -------------------------------------------------------
    print("Wild type: pair energies ...")
    elec_at, vdw_at = pair_energies_per_atom(xyz, q, sig, eps, idx_a, idx_b)
    wt_elec = elec_at[idx_a].sum()
    wt_vdw = vdw_at[idx_a].sum()

    print("Wild type: surfaces ...")
    asa_cplx, asa_alone = surfaces()
    dsolv_at = np.zeros(len(df))
    dsolv_at[heavy_ab] = sigma_solv[heavy_ab] * (asa_cplx[heavy_ab] - asa_alone[heavy_ab])
    wt_solv = dsolv_at[heavy_ab].sum()
    wt_total = wt_elec + wt_vdw + wt_solv
    print(f"\nWild type {ch1}-{ch2}:  elec {wt_elec:9.2f}   vdw {wt_vdw:9.2f}   "
          f"solv {wt_solv:8.2f}   total {wt_total:9.2f} kcal/mol\n")

    # --- which residues to scan -----------------------------------------
    tree_b = cKDTree(xyz[heavy_b])
    tree_a = cKDTree(xyz[heavy_a])
    at_iface = set()
    for idx, tree in ((heavy_a, tree_b), (heavy_b, tree_a)):
        for i in idx:
            if tree.query_ball_point(xyz[i], a.cutoff):
                at_iface.add(df.res.values[i])

    skip = {"GLY", "ALA", "PRO"}
    targets = [lab for lab in sorted(at_iface)
               if df[df.res == lab].resn.iloc[0] not in skip]
    print(f"{len(at_iface)} interface residues at {a.cutoff} A, "
          f"{len(targets)} of them scanned ({', '.join(sorted(skip))} skipped)\n")

    # --- the scan --------------------------------------------------------
    tree_all = cKDTree(xyz)
    rows = []
    for n_done, label in enumerate(targets, 1):
        removed = side_chain_atoms(df, xyz, label)
        if not len(removed):
            continue
        chain_of = df.chain.values[removed[0]]
        own_heavy = heavy_a if chain_of == ch1 else heavy_b
        own = idx_a if chain_of == ch1 else idx_b

        # Pairwise terms are additive, so just drop the removed atoms.
        d_elec = -elec_at[removed].sum()
        d_vdw = -vdw_at[removed].sum()

        # Solvation is not additive: recompute it near the removed atoms.
        gone = set(removed.tolist())
        near = set()
        for i in removed:
            near.update(tree_all.query_ball_point(xyz[i], ASA_INFLUENCE))
        affected = np.array(sorted((near - gone) & set(heavy_ab.tolist())), dtype=int)

        keep_ab = heavy_ab[~np.isin(heavy_ab, removed)]
        keep_own = own_heavy[~np.isin(own_heavy, removed)]
        new_cplx = asa_of(affected, keep_ab, xyz, radii)
        in_own = np.isin(affected, own)
        new_alone = np.empty(len(affected))
        if in_own.any():
            new_alone[in_own] = asa_of(affected[in_own], keep_own, xyz, radii)
        if (~in_own).any():
            # Partner chain: its isolated surface cannot change.
            new_alone[~in_own] = asa_alone[affected[~in_own]]
        new_dsolv = sigma_solv[affected] * (new_cplx - new_alone)
        d_solv = (new_dsolv.sum() - dsolv_at[affected].sum()
                  - dsolv_at[removed].sum())

        ddG = d_elec + d_vdw + d_solv
        rows.append({
            "residue": label,
            "chain": chain_of,
            "resname": df[df.res == label].resn.iloc[0],
            "n_atoms_removed": len(removed),
            "d_elec": round(d_elec, 3),
            "d_vdw": round(d_vdw, 3),
            "d_solv": round(d_solv, 3),
            "ddG": round(ddG, 3),
        })
        if n_done % 10 == 0:
            print(f"  {n_done}/{len(targets)} done")

    rows.sort(key=lambda r: -r["ddG"])

    print(f"\n{'residue':<14}{'d_elec':>9}{'d_vdw':>9}{'d_solv':>9}{'ddG':>9}")
    for r in rows[:20]:
        print(f"{r['residue']:<14}{r['d_elec']:9.2f}{r['d_vdw']:9.2f}"
              f"{r['d_solv']:9.2f}{r['ddG']:9.2f}")
    if len(rows) > 20:
        print(f"... {len(rows) - 20} more, see the CSV")

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved: {a.out}")
        print(f"Wild type reference: {wt_total:.2f} kcal/mol")


if __name__ == "__main__":
    main()
