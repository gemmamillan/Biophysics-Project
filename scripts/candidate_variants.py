import pandas as pd

#join the interface variants (found in uniprot) with the csv resulting from the alanine scan
var = pd.read_csv("results/classified_variants.csv")
ala = pd.read_csv("results/ala_scan_summary.csv")

m = var.merge(
    ala[["iface_type", "position", "resname", "n",
         "ddG_mean", "ddG_sd", "d_elec", "d_vdw", "d_solv"]],
    on="position", how="left")

m = m.sort_values("ddG_mean", ascending=False)
m.to_csv("results/variant_candidates.csv", index=False)

print(m.head(15).to_string(index=False))
print("\nwithout ddG:")
print(m[m.ddG_mean.isna()][["position", "mutation", "dG_res"]].to_string(index=False))
