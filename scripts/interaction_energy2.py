"""Chain-chain interaction energy (Step 2).
Usage from Biophysics-Project folder: python scripts/interaction_energy2.py data/2vgb_repaired.pdb
Install: pip install openmm pdbfixer numpy scipy pandas matplotlib
"""
import sys, itertools
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from pdbfixer import PDBFixer
from openmm import app, unit, VerletIntegrator, Platform, NonbondedForce

CUTOFFS = [4, 5, 6, 8, 10, 12, 15]
MAIN_CUTOFF = 8.0          #Step 1 value

#Eisenberg-McLachlan solvation parameters, kcal/mol/A^2
SIGMA = {"C": 0.016, "S": 0.021, "N": -0.006, "O": -0.006, "N+": -0.050, "O-": -0.024}
RADII = {"C": 1.9, "N": 1.7, "O": 1.4, "S": 1.8, "SE": 1.9}
HYDROPHOBIC = {"ALA","VAL","LEU","ILE","MET","PHE","TRP","PRO","TYR","CYS"}
RINGS = {"PHE": ["CG","CD1","CD2","CE1","CE2","CZ"], "TYR": ["CG","CD1","CD2","CE1","CE2","CZ"],
         "TRP": ["CD2","CE2","CE3","CZ2","CZ3","CH2"], "HIS": ["CG","ND1","CD2","CE1","NE2"]}

def prepare(path):
    """Add missing atoms and hydrogens, get Amber charges/vdW, relax H only."""
    fx = PDBFixer(filename=path)
    fx.removeHeterogens(keepWater=False)
    fx.findMissingResidues(); fx.missingResidues = {}
    fx.findMissingAtoms(); fx.addMissingAtoms(); fx.addMissingHydrogens(7.0)
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(fx.topology, nonbondedMethod=app.NoCutoff)
    atoms = list(fx.topology.atoms())
    for i, a in enumerate(atoms):              # freeze heavy atoms
        if a.element.symbol != "H":
            system.setParticleMass(i, 0)
    sim = app.Simulation(fx.topology, system, VerletIntegrator(0.001), Platform.getPlatformByName("CPU"))
    sim.context.setPositions(fx.positions)
    sim.minimizeEnergy(maxIterations=500)
    xyz = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    nb = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    par = [nb.getParticleParameters(i) for i in range(len(atoms))]
    q = np.array([p[0].value_in_unit(unit.elementary_charge) for p in par])
    sig = np.array([p[1].value_in_unit(unit.angstrom) for p in par])
    eps = np.array([p[2].value_in_unit(unit.kilocalorie_per_mole) for p in par])
    df = pd.DataFrame([dict(chain=a.residue.chain.id, resn=a.residue.name, resi=a.residue.id,
                            name=a.name, el=a.element.symbol.upper()) for a in atoms])
    df["res"] = df.chain + ":" + df.resn + df.resi
    return df, xyz, q, sig, eps

def solv_type(r):
    if (r.resn == "LYS" and r["name"] == "NZ") or (r.resn == "ARG" and r["name"] in ("NH1","NH2")):
        return "N+"
    if (r.resn == "ASP" and r["name"] in ("OD1","OD2")) or (r.resn == "GLU" and r["name"] in ("OE1","OE2")) or r["name"] == "OXT":
        return "O-"
    return "S" if r.el == "SE" else r.el

def asa(xyz, radii, probe=1.4, n=96):
    """Shrake-Rupley accessible surface area per atom."""
    k = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2*k/n), np.pi*(1 + 5**0.5)*k
    sphere = np.c_[np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)]
    R = radii + probe
    tree = cKDTree(xyz)
    out = np.zeros(len(xyz))
    for i, nbrs in enumerate(tree.query_ball_point(xyz, R + R.max())):
        nbrs = np.array([j for j in nbrs if j != i], dtype=int)
        pts = xyz[i] + R[i]*sphere
        free = np.ones(n, bool)
        if len(nbrs):
            d2 = ((pts[:, None, :] - xyz[nbrs][None])**2).sum(-1)
            free = ~(d2 < R[nbrs]**2).any(1)
        out[i] = 4*np.pi*R[i]**2*free.mean()
    return out

def dielectric(r):
    """Mehler-Solmajer distance-dependent dielectric."""
    A = -8.5525; B = 78.4 - A
    return A + B/(1 + 7.7839*np.exp(-0.003627*B*r))

def main(path):
    df, xyz, q, sig, eps = prepare(path)
    heavy = df.el != "H"
    df["stype"] = ""
    df.loc[heavy, "stype"] = df[heavy].apply(solv_type, axis=1)
    sigma = df.stype.map(SIGMA).fillna(0).values
    radii = df.el.map(RADII).fillna(1.8).values
    res_names = df.res.unique()
    rid = pd.Categorical(df.res, categories=res_names).codes.astype(np.int64)    
    nres = len(res_names)
    chains = list(df.chain.unique())

    iso = np.zeros(len(df))                    #ASA of each chain alone
    for c in chains:
        idx = np.where((df.chain == c) & heavy)[0]
        iso[idx] = asa(xyz[idx], radii[idx])

    summary, curve, residues, pairs, contacts = [], [], [], [], []
    for c1, c2 in itertools.combinations(chains, 2):
        a = np.where(df.chain == c1)[0]; b = np.where(df.chain == c2)[0]
        na, nb_ = len(np.unique(rid[a])), len(np.unique(rid[b]))
        ra = (rid[a] - rid[a].min()).astype(np.int64); rb = (rid[b] - rid[b].min()).astype(np.int64)
        Eel = np.zeros((na, nb_)); Evdw = np.zeros((na, nb_)); Dmin = np.full((na, nb_), np.inf)
        hb = heavy.values[b]
        for s in range(0, len(a), 500):        # chunks to save memory
            i = a[s:s+500]
            r = np.sqrt(((xyz[i, None, :] - xyz[None, b, :])**2).sum(-1))
            r = np.maximum(r, 0.5)
            el = 332.0637*q[i, None]*q[b]/(dielectric(r)*r)
            s6 = ((sig[i, None] + sig[b])/2/r)**6
            vdw = 4*np.sqrt(eps[i, None]*eps[b])*(s6**2 - s6)
            key = (ra[s:s+500, None]*nb_ + rb[None, :]).ravel()
            Eel += np.bincount(key, el.ravel(), na*nb_).reshape(na, nb_)
            Evdw += np.bincount(key, vdw.ravel(), na*nb_).reshape(na, nb_)
            h = heavy.values[i]
            np.minimum.at(Dmin, (ra[s:s+500][h][:, None], rb[hb][None, :]), r[h][:, hb])

        both = np.r_[a, b][heavy.values[np.r_[a, b]]]
        dsolv = np.zeros(len(df))
        dsolv[both] = sigma[both]*(asa(xyz[both], radii[both]) - iso[both])
        solv_res = np.bincount(rid, dsolv, nres)
        ida = np.unique(rid[a]); idb = np.unique(rid[b])
        total = Eel.sum() + Evdw.sum() + solv_res.sum()
        tag = f"{c1}-{c2}"
        summary.append(dict(pair=tag, elec=Eel.sum(), vdw=Evdw.sum(), solv=solv_res.sum(), total=total))

        for cut in CUTOFFS:
            ia = (Dmin <= cut).any(1); ib = (Dmin <= cut).any(0)
            e = (Eel + Evdw)[np.ix_(ia, ib)].sum() + solv_res[ida][ia].sum() + solv_res[idb][ib].sum()
            curve.append(dict(pair=tag, cutoff=cut, residues=int(ia.sum() + ib.sum()), energy=e,
                              percent=100*e/total if abs(total) > 5 else np.nan))

        for ids, el, vd in ((ida, Eel.sum(1), Evdw.sum(1)), (idb, Eel.sum(0), Evdw.sum(0))):
            for k, x in enumerate(ids):        # pair terms split 50/50 between partners
                residues.append(dict(pair=tag, residue=res_names[x], elec=el[k]/2, vdw=vd[k]/2,
                                     solv=solv_res[x], total=(el[k] + vd[k])/2 + solv_res[x]))
        for i, j in zip(*np.where(Dmin <= 6)):
            pairs.append(dict(pair=tag, res1=res_names[ida[i]], res2=res_names[idb[j]],
                              elec=Eel[i, j], vdw=Evdw[i, j], elec_vdw=Eel[i, j] + Evdw[i, j],
                              min_dist=Dmin[i, j]))
            contacts.append((tag, res_names[ida[i]], res_names[idb[j]]))

    # classification of contacts
    groups = {k: g for k, g in df.groupby("res", sort=False)}
    H = {res: g[g.el == "H"].index.values for res, g in groups.items()}

    def hbond(d, acc):
        for _, don in d[d.el.isin(["N","O","S"])].iterrows():
            for h in H[don.res]:
                if np.linalg.norm(xyz[h] - xyz[don.name]) > 1.4: continue
                for k in acc[acc.el.isin(["O","N","S"])].index:
                    v1, v2 = xyz[don.name] - xyz[h], xyz[k] - xyz[h]
                    dist = np.linalg.norm(v2)
                    if dist < 2.5 and v1 @ v2/(np.linalg.norm(v1)*dist) < -0.5:   # angle > 120
                        return True
        return False

    def ring(g):
        atoms = g[g["name"].isin(RINGS.get(g.resn.iloc[0], []))]
        return xyz[atoms.index].mean(0) if len(atoms) >= 5 else None

    def classify(r1, r2):
        g1, g2 = groups[r1], groups[r2]
        d = lambda x, y: np.linalg.norm(xyz[x.index.values][:, None] - xyz[y.index.values][None], axis=-1) if len(x) and len(y) else np.array([[np.inf]])
        out = []
        pos = lambda g: g[g.stype == "N+"]
        neg = lambda g: g[g.stype == "O-"]
        if d(pos(g1), neg(g2)).min() <= 4 or d(neg(g1), pos(g2)).min() <= 4: out.append("salt bridge")
        if hbond(g1, g2) or hbond(g2, g1): out.append("H-bond")
        c1_, c2_ = g1[g1.el == "C"], g2[g2.el == "C"]
        if g1.resn.iloc[0] in HYDROPHOBIC and g2.resn.iloc[0] in HYDROPHOBIC and d(c1_, c2_).min() <= 4.5:
            out.append("hydrophobic")
        p1, p2 = ring(g1), ring(g2)
        if p1 is not None and p2 is not None and np.linalg.norm(p1 - p2) <= 5.5: out.append("pi-stacking")
        for center, other in ((p1, g2), (p2, g1)):
            if center is not None and len(pos(other)) and np.linalg.norm(xyz[pos(other).index] - center, axis=1).min() <= 6:
                out.append("cation-pi")
        return ", ".join(out) or "other vdW/electrostatic"

    summary = pd.DataFrame(summary); curve = pd.DataFrame(curve)
    residues = pd.DataFrame(residues); pairs = pd.DataFrame(pairs)
    if len(pairs):
        pairs["type"] = [classify(x, y) for _, x, y in contacts]
        pairs = pairs.sort_values("elec_vdw")
    for name, t in [("summary", summary), ("cutoffs", curve), ("residues", residues.sort_values("total")), ("interactions", pairs)]:
        t.to_csv(f"{name}.csv", index=False, float_format="%.2f")
    print(summary.round(2).to_string(index=False))
    print(curve.round(1).to_string(index=False))
    if len(pairs): print(pairs.head(20).round(2).to_string(index=False))

    # plots
    summary.set_index("pair")[["elec","vdw","solv"]].plot.bar(stacked=True)
    plt.plot(range(len(summary)), summary.total, "ko", label="total"); plt.legend()
    plt.ylabel("kcal/mol"); plt.tight_layout(); plt.savefig("energy_terms.png", dpi=200); plt.close()
    m = pd.DataFrame(np.nan, index=chains, columns=chains)
    for _, s in summary.iterrows():
        c1, c2 = s["pair"].split("-"); m.loc[c1, c2] = m.loc[c2, c1] = s.total
    lim = np.nanmax(np.abs(m.values))
    plt.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim); plt.colorbar(label="kcal/mol")
    plt.xticks(range(len(chains)), chains); plt.yticks(range(len(chains)), chains)
    plt.savefig("heatmap.png", dpi=200); plt.close()
    for tag, g in curve.groupby("pair"):
        if g.percent.notna().any(): plt.plot(g.cutoff, g.percent, "o-", label=tag)
    plt.axhline(100, ls="--", c="gray"); plt.xlabel("cut-off (A)"); plt.ylabel("% of total energy")
    plt.legend(); plt.savefig("cutoffs.png", dpi=200); plt.close()
    top = residues.nsmallest(20, "total")
    plt.barh(top.residue + " (" + top.pair + ")", top.total); plt.gca().invert_yaxis()
    plt.xlabel("kcal/mol"); plt.tight_layout(); plt.savefig("top_residues.png", dpi=200); plt.close()

if __name__ == "__main__":
    main(sys.argv[1])