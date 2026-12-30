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
