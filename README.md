# Biophysics-Project
Pyruvate Kinase (PKLR, PDB 2VGB) protein-protein interfaces and mutational
analysis, by Noa Bungaroo, Mieke Weiler and Gemma Millán.

Interaction energies between the subunits of the PKLR tetramer are computed
from a simple force-field model (VdW + electrostatics with the Mehler-Solmajer
dielectric + ASA-based solvation), decomposed per residue, compared with an
Ala-scan, applied to known pathogenic variants, and compared with FoldX.

## Repository layout
| Folder | Contents |
|---|---|
| `data/` | Input and prepared structure, force-field parameter and PDBQT files |
| `scripts/` | Python scripts of the pipeline |
| `notebooks/` | Structure setup notebook (with the cleaning log in its outputs) |
| `results/` | Tables and logs (CSV, TXT) |
| `report/` | Report drafts and final PDF |

## Setup
1. Create the environment: `conda env create -f environment.yml`, then
   `conda activate pklr`.
2. Modeller needs a licence key: use the course key, set in
   `<env>/lib/modeller-*/modlib/modeller/config.py` (never commit keys).
3. Clone the course scripts next to this repo, not inside it:
   `git clone https://github.com/jlgelpi/BioPhysics`
4. Compile NACCESS: see `BioPhysics/Energy_analysis_project/NACCESS/BioPhys_README`
   (needs `gfortran` and `csh`).

## Pipeline
1. Structure setup: `notebooks/2vgb_check_setup.ipynb` gives `2vgb_fixed.pdb`,
   `.gro` and the topology. The log is in `results/notebook_outputs.txt`.
2. Parameters: `prepare_files_from_gromacs.py` gives `data/2vgb_amberff.pdbqt`
   and `data/2vgb_amberff.vdwprm`.
3. Interface residues (cutoff 6.0 A):
   `python scripts/interface.py data/2vgb_fixed.pdb --cutoff 6.0 --out results/interface_6A.csv`
4. Interaction energies per residue - TODO
5. Ala scan - `python scripts/ala_scan.py data/2vgb_fixed.pdb --chains A C \
           --cutoff 8.0 --out results/ala_scan_AC.csv`. The scan is run for all four interfaces (here the example of A C).
   All four scans are merged then: `python scripts/merge_ala_scans.py \
        --scan A-C results/ala_scan_AC.csv --scan B-D results/ala_scan_BD.csv \
        --scan A-B results/ala_scan_AB.csv --scan C-D results/ala_scan_CD.csv \
        --prefix results/ala_scan`. Output: ala_scan_all.csv contains the alanine scans of all runs (all four interfaces). ala_scan_summary.csv for each position we averaged over interaction energy changes ddG of all 4 measurements for each interaction surface. 
   The plot: `python scripts/plot_ala_scan.py results/ala_scan_summary.csv \
           --top 20 --out images/ala_scan.png`
   Plot is based on the summary.
7. Variants - TODO
8. FoldX comparison - TODO

## Day 1 summary
- 2VGB: homo 4-mer (A4), D2 symmetry, 2.73 A. Two interface types: A-B (= C-D)
  and A-C (= B-D). A-D and B-C share only one residue and are not interfaces.
- Cutoff 6.0 A: contacts lie within ~4.5 A, plus 1.5 A for adjacent residues.
  Residues per chain: A-B/C-D 44, A-C/B-D 84-87.
- Cleaning: 16 heteroatoms and 65 waters removed; 14 amide flips; loops rebuilt
  with Modeller (B 167-174, 187-196, 229-236; D 167-171); ACE/NME caps.
- Amber99sb-ildn; His72 HISD (A, B, D) / HISH (C), other His HISE; total charge -7 e.
- Things to watch: close like-charge pairs at A-B (Arg442-Arg442 2.4 A), rebuilt
  loops, approximate solvation coefficients.

## Who does what
- TODO
