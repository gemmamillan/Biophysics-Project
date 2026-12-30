#!/usr/bin/env python
"""Chain-chain interaction energy (Step 2).
Usage from Biophysics-Project:
    python scripts/interaction_energy2.py --vdw /Biophysics-Project/data/2vgb_amberff.vdwprm /Biophysics-Project/data/2vgb_amberff.pdbqt
Install: pip/conda install biopython numpy scipy pandas matplotlib
"""
import argparse, copy, itertools, os, sys, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.NACCESS import NACCESS_atomic

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path[:0] = [HERE, os.path.dirname(HERE)]       # forcefield.py next to the script or in the project folder
from forcefield import VdwParamset
#we import from forcefield the parameters of van der Waals taht were already defined

CUTOFFS = [4, 5, 6, 8, 10, 12, 15]#as step 1 we also test for a range of cut off values
#in order to evaluate the cut-off value that recovers most of the total energy for the chain interactions
MAIN_CUTOFF = 8.0         
#we found that the main cut-off vaue, the one that recovered most of the energy, while still mantaining
#a reasonable amount of residues (not too many!)

#Solvation parameters: the surface coefficient (fsrf, kcal/mol/A^2) of each atom type is read from the vdwprm file
#(it is the ASP, used to know how favourable are the atoms in contact with water)

RADII = {"C": 1.9, "N": 1.7, "O": 1.4, "S": 1.8, "SE": 1.9}   

HYDROPHOBIC = {"ALA","VAL","LEU","ILE","MET","PHE","TRP","PRO","TYR","CYS"}#hydrophobis aminoacids

RINGS = {"PHE": ["CG","CD1","CD2","CE1","CE2","CZ"], "TYR": ["CG","CD1","CD2","CE1","CE2","CZ"],
         "TRP": ["CD2","CE2","CE3","CZ2","CZ3","CH2"], "HIS": ["CG","ND1","CD2","CE1","NE2"]}


def get_args():
    parser = argparse.ArgumentParser(prog='interaction_energy', description='chain-chain interaction energy')
    parser.add_argument('--naccess', action='store', dest='naccess_bin',
                        default=HERE + '/soft/NACCESS/naccess', help='NACCESS binary')
    parser.add_argument('--vdw', action='store', dest='vdwprm_file',
                        default=HERE + '/data/vdwprm', help='Vdw parameters')
    parser.add_argument('--outdir', action='store', dest='outdir', default='.', help='Output folder')
    parser.add_argument('pdbqt_file', help='Input PDBQT', type=open)
    return parser.parse_args()


def prepare(args):
    """Load VdW params, read the PDBQT (charges + atom types) and compute coordinates/parameters per atom."""
    print("PDBQT File:", args.pdbqt_file.name)
    print("Parameters File:", args.vdwprm_file)

    # loading VdW parameters
    ff_params = VdwParamset(args.vdwprm_file)

    parser = PDBParser(PERMISSIVE=1, QUIET=True)
    print('Parsing PDB', args.pdbqt_file.name)

    # load structure from PDB file of PDB ifle handler
    st = parser.get_structure('STR', args.pdbqt_file.name)

    # We will use the xtra attribute in Bio.PDB.Atom to hold the new data
    # Getting Charges and Atom type from PDBQT
    params = [{}]

    # Fix atom numbers when they do not start in 1
    i = 1
    for at in st.get_atoms():
        at.serial_number = i
        i += 1

    for line in args.pdbqt_file:
        line = line.rstrip()
        # Skip TER, END, REMARK... records from PDBQT (only atom lines carry charge and type)
        if not line.startswith(("ATOM", "HETATM")):
            continue
        params.append({'charge': line[69:76], 'type': line[77:].replace(' ', '')})

    total_charge = 0.
    for at in st.get_atoms():
        at.xtra['atom_type'] = params[at.serial_number]['type']
        at.xtra['charge'] = float(params[at.serial_number]['charge'])
        at.xtra['vdw'] = ff_params.at_types[at.xtra['atom_type']]
        total_charge += at.xtra['charge']
    print(f'Total Charge: {total_charge:8.2f}')

    # per-atom arrays used by the energy terms (Angstrom, kcal/mol, e)
    atoms = list(st[0].get_atoms())
    xyz = np.array([a.coord for a in atoms], dtype=float)
    q = np.array([a.xtra['charge'] for a in atoms])
    sig = np.array([a.xtra['vdw'].sig for a in atoms])
    eps = np.array([a.xtra['vdw'].eps for a in atoms])
    fsrf = np.array([a.xtra['vdw'].fsrf for a in atoms])
    df = pd.DataFrame([dict(chain=a.get_parent().get_parent().id, resn=a.get_parent().resname,
                            resi=f"{a.get_parent().id[1]}{a.get_parent().id[2].strip()}", name=a.name,
                            el=a.xtra['atom_type'][0].upper()) for a in atoms])
    df["res"] = df.chain + ":" + df.resn + df.resi
    return st, df, xyz, q, sig, eps, fsrf


def charged_type(r):
    """Charged groups (used for the salt bridge / cation-pi classification)."""
    if (r.resn == "LYS" and r["name"] == "NZ") or (r.resn == "ARG" and r["name"] in ("NH1","NH2")):
        return "N+"
    if (r.resn == "ASP" and r["name"] in ("OD1","OD2")) or (r.resn == "GLU" and r["name"] in ("OE1","OE2")) or r["name"] == "OXT":
        return "O-"
    return ""


def naccess_asa(st, chains, n_atoms, naccess_bin):
    """Atomic accessible surface (NACCESS) of the given chains taken alone. Atoms not reported (H) get 0."""
    new = Structure('tmp'); model = Model(0); new.add(model)   # run_naccess writes model.get_parent()
    for c in chains:
        model.add(copy.deepcopy(st[0][c]))
    NACCESS_atomic(model, naccess_binary=naccess_bin)
    out = np.zeros(n_atoms)
    for at in model.get_atoms():
        out[at.serial_number - 1] = at.xtra.get('EXP_NACCESS', 0.0)
    return out


def asa(xyz, radii, probe=1.4, n=96):
    """Shrake-Rupley accessible surface area per atom (fallback if NACCESS cannot be run)."""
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

def main(args):
    st, df, xyz, q, sig, eps, fsrf = prepare(args)
    heavy = df.el != "H"
    df["stype"] = ""
    df.loc[heavy, "stype"] = df[heavy].apply(charged_type, axis=1)
    sigma = np.where(heavy, fsrf, 0.0)         # solvation coefficient of each heavy atom
    radii = df.el.map(RADII).fillna(1.8).values
    res_names = df.res.unique()
    rid = pd.Categorical(df.res, categories=res_names).codes.astype(np.int64)    
    nres = len(res_names)
    chains = list(df.chain.unique())

    # Calculating surfaces: NACCESS goes to .xtra['EXP_NACCESS']; if it cannot run we use Shrake-Rupley
    use_naccess = True
    def surface(chain_ids):
        nonlocal use_naccess
        idx = np.where(df.chain.isin(chain_ids) & heavy)[0]
        if use_naccess:
            try:
                return naccess_asa(st, chain_ids, len(df), args.naccess_bin)
            except Exception as e:
                warnings.warn(f"NACCESS failed ({e}); using Shrake-Rupley ASA instead")
                use_naccess = False
        out = np.zeros(len(df)); out[idx] = asa(xyz[idx], radii[idx])
        return out

    iso = np.zeros(len(df))                    #ASA of each chain alone
    for c in chains:
        iso += surface([c])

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
        cplx = surface([c1, c2])               #ASA of the two chains together
        dsolv = np.zeros(len(df))
        dsolv[both] = sigma[both]*(cplx[both] - iso[both])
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
    os.makedirs(args.outdir, exist_ok=True)
    out = lambda f: os.path.join(args.outdir, f)
    for name, t in [("summary", summary), ("cutoffs", curve), ("residues", residues.sort_values("total")), ("interactions", pairs)]:
        t.to_csv(out(f"{name}.csv"), index=False, float_format="%.2f")
    print(summary.round(2).to_string(index=False))
    print(curve.round(1).to_string(index=False))
    if len(pairs): print(pairs.head(20).round(2).to_string(index=False))

    #plots
    #histogram plot with the types of energy contributions to the total interface energy
    summary.set_index("pair")[["elec","vdw","solv"]].plot.bar(stacked=True)
    plt.plot(range(len(summary)), summary.total, "ko", label="total"); plt.legend()
    plt.ylabel("kcal/mol"); plt.tight_layout(); plt.savefig(out("images/energy_terms.png"), dpi=200); plt.close()
    
    #we produce the heatmap showing the energy values for each pair of binding chains, and the total energy the binding produces
    m = pd.DataFrame(np.nan, index=chains, columns=chains)
    for _, s in summary.iterrows():
        c1, c2 = s["pair"].split("-"); m.loc[c1, c2] = m.loc[c2, c1] = s.total
    lim = np.nanmax(np.abs(m.values))
    plt.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim); plt.colorbar(label="kcal/mol")
    plt.xticks(range(len(chains)), chains); plt.yticks(range(len(chains)), chains)
    plt.savefig(out("images/heatmap.png"), dpi=200); plt.close()

    #for the cutoff trials we plot how much of the total energy they recover for each interface
    for tag, g in curve.groupby("pair"):
        if g.percent.notna().any(): 
            plt.plot(g.cutoff, g.percent, "o-", label=tag)
    plt.axhline(100, ls="--", c="gray"); plt.xlabel("cut-off (A)"); plt.ylabel("% of total energy")
    plt.legend(); plt.savefig(out("images/cutoffs.png"), dpi=200); plt.close()
    
    #we find the top residues and see how much energy do they contribute
    top = residues.nsmallest(20, "total")
    plt.barh(top.residue + " (" + top.pair + ")", top.total); plt.gca().invert_yaxis()
    plt.xlabel("kcal/mol"); plt.tight_layout(); plt.savefig(out("images/top_residues.png"), dpi=200); plt.close()


if __name__ == "__main__":
    main(get_args())