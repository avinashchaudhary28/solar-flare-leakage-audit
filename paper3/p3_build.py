"""Paper 3 pilot, step 1: add size (L) and dimensionless twist (tau) columns to the Paper 2 window tables.

Input in AUDIT_WORK: p2_c24.pkl, p2_c25ext.pkl (paper2/p2_build.py) and pinn_data/sharp_*_1h.csv.gz (paper 1 download).
Output in AUDIT_WORK: p3_c24.pkl, p3_c25ext.pkl, p3_out/build_summary.csv.

  A_cm2   = AREA_ACR * 3.044e16        (assumes AREA_ACR in microhemispheres; 1 microhemisphere = 3.044e6 km^2)
  L_Mm    = sqrt(AREA_ACR * 3.044e6 km^2) / 1000 = 1.7447 * sqrt(AREA_ACR)
  tau_last = |MEANALP_last| * L_Mm     (MEANALP in 1/Mm, Bobra et al. 2014; so tau is dimensionless)

The unit of AREA_ACR is checked, not trusted: the implied mean field USFLUX / A_cm2 must have a median between 50 and 5000 G,
otherwise the script stops. Window rows are never dropped; windows without an AREA_ACR record get the median L and are counted.
"""
import os, sys, numpy as np, pandas as pd

os.chdir(os.environ.get("AUDIT_WORK", "."))
UHEM_KM2 = 3.044e6
os.makedirs("p3_out", exist_ok=True)

def to_time(s):
    return pd.to_datetime(s.astype(str).str.replace("_TAI", "", regex=False), format="%Y.%m.%d_%H:%M:%S")

def area_table(files):
    c = pd.concat([pd.read_csv(f, usecols=["HARPNUM", "T_REC", "QUALITY", "AREA_ACR"]) for f in files], ignore_index=True)
    c["time"] = to_time(c.T_REC)
    c = c[c.QUALITY == 0].sort_values(["HARPNUM", "time"]).drop_duplicates(["HARPNUM", "time"])      # same rule as p2_build.py
    c = c.rename(columns={"HARPNUM": "harp"})[["harp", "time", "AREA_ACR"]]
    c["time"] = c.time.astype("datetime64[ns]")
    return c

rows = []
for key, pkl, files in [("24", "p2_c24.pkl", ["pinn_data/sharp_2010_2018_1h.csv.gz"]),
                        ("25ext", "p2_c25ext.pkl", ["pinn_data/sharp_2019_2024_1h.csv.gz", "pinn_data/sharp_2025_1h.csv.gz"])]:
    S = pd.read_pickle(pkl).reset_index(drop=True); n0 = len(S)
    S["time"] = S.time.astype("datetime64[ns]")
    S = S.merge(area_table(files), on=["harp", "time"], how="left", validate="many_to_one")
    assert len(S) == n0, "merge changed the number of windows"
    miss = float(S.AREA_ACR.isna().mean()); bad = float((S.AREA_ACR <= 0).mean())
    assert miss + bad <= 0.001, f"table {key}: {miss:.4%} windows without AREA_ACR and {bad:.4%} with AREA_ACR <= 0"
    ok = S.AREA_ACR.notna() & (S.AREA_ACR > 0)
    B_implied = S.USFLUX_last[ok] / (S.AREA_ACR[ok] * UHEM_KM2 * 1e10)          # Mx / cm^2 = G
    med = float(B_implied.median())
    assert 50 <= med <= 5000, f"table {key}: implied mean field {med:.1f} G is implausible; check the unit of AREA_ACR"
    area = S.AREA_ACR.where(ok, S.AREA_ACR[ok].median())
    S["L_Mm"] = (np.sqrt(area * UHEM_KM2) / 1000.0).astype("float64")
    S["tau_last"] = (S.MEANALP_last.abs() * S.L_Mm).astype("float64")
    assert np.isfinite(S[["L_Mm", "tau_last"]].values).all(), "non-finite L or tau"
    S.to_pickle(f"p3_c{key}.pkl")
    rows.append(dict(table=key, windows=n0, missing_area=int((~ok).sum()), median_implied_field_G=round(med, 1),
                     L_Mm_median=round(float(S.L_Mm.median()), 2), tau_median=round(float(S.tau_last.median()), 3),
                     tau_p99=round(float(S.tau_last.quantile(.99)), 3)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("p3_out/build_summary.csv", index=False)
