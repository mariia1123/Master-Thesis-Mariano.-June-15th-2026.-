"""
STEP 1 of 2 (run this FIRST).

Main forecaster setup: LightGBM with the 28-feature set (no stock-aware features,
Section 6.2.3) and masked targets (Section 5). Writes to OUT_BASE/masked/.

Loads LightGBM ONLY (no torch) to avoid the OpenMP conflict on macOS.
Computes the rolling t+1/t+2 forecast tables for BOTH forecasters and saves them.

MASKING (the method vs. an optional check):
  MASK = True  -> censored-demand handling: stockout weeks masked to NaN (default).
  MASK = False -> stockout zeros kept as real demand (optional no-masking check,
                  not part of the main results; for a possible discussion robustness check).

Outputs (saved in the mask-specific subfolder):
  croston_f1.npy, croston_f2.npy, croston_rmse.npy
  lightgbm_f1.npy, lightgbm_f2.npy, lightgbm_rmse.npy
  keys.npy, demand.npy, init.npy, comp_idx.npy
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np, pandas as pd
from forecasters import (sba_croston, build_frame, mase_scales,
                         train_horizon, FEATURES)

DF_PATH = "/Users/mariano/Desktop/Output/df_with_8weeks.csv"
OUT_BASE = "/Users/mariano/Desktop/Output"
ALPHA = 0.20
TRAIN_END = 125; VAL_END = 141
MASK = False    # <-- the method (masked, default). False = optional no-masking check.
COMP_COLS = ['2024-04-15','2024-04-22','2024-04-29','2024-05-06',
             '2024-05-13','2024-05-20','2024-05-27','2024-06-03']


def main():
    sub = "masked" if MASK else "unmasked"
    out_dir = os.path.join(OUT_BASE, sub)
    os.makedirs(out_dir, exist_ok=True)
    print(f"MASK={MASK}  FEATURES={len(FEATURES)} (no stock-aware)  ->  writing to {out_dir}")

    raw = pd.read_csv(DF_PATH)
    df = build_frame(raw, mask=MASK)
    keys = list(df.groupby(["Store", "Product"]).groups.keys())
    wide = raw.sort_values(["Store","Product","week_date"]).pivot_table(
        index=["Store","Product"], columns="week_date", values="actual_demand")
    dn = wide.to_numpy(); S, T = dn.shape
    comp_idx = [list(wide.columns).index(c) for c in COMP_COLS]
    init = raw.groupby(["Store","Product"]).first()[
        ["End Inventory","In Transit W+1","In Transit W+2"]].to_numpy()

    # ---- Croston rolling tables (unaffected by features or MASK) ----
    # Both forecasters store CONTINUOUS rates and are rounded only ONCE, when the
    # policy converts the lead-time total into an integer order. A forecast rate
    # (e.g. 0.76 units/week) is an average, not a weekly integer; rounding it per
    # week inflates small intermittent rates upward (0.76 -> 1, ~30% bias) and
    # base_stock_order would then round AGAIN. Rounding once at the aggregate is
    # the consistent choice for Croston and LightGBM alike (see Section 6.1).
    print("Computing Croston rolling forecasts...")
    cf1 = np.zeros((S, T))
    for i in range(S):
        for t in range(1, T):
            cf1[i, t] = max(0.0, sba_croston(dn[i, :t], ALPHA))
    cf2 = cf1.copy()
    crmse = np.array([np.sqrt(np.mean([(dn[i, t]-sba_croston(dn[i, :t], ALPHA))**2
                      for t in range(TRAIN_END, VAL_END)])) for i in range(S)])

    # ---- LightGBM rolling tables (NO stock-aware features) ----
    print("Training LightGBM (no stock-aware features)...")
    scale = mase_scales(df, TRAIN_END)
    m1, v1 = train_horizon(df, 1, scale, TRAIN_END, VAL_END)
    m2, v2 = train_horizon(df, 2, scale, TRAIN_END, VAL_END)
    print(f"  LightGBM val MASE: t+1={v1:.4f}  t+2={v2:.4f}")
    ko = {k: i for i, k in enumerate(keys)}
    lf1 = np.zeros((S, T)); lf2 = np.zeros((S, T))
    for widx in range(T):
        block = df[df["widx"] == widx]
        if len(block) == 0: continue
        p1 = np.clip(m1.predict(block[FEATURES]), 0, None)
        p2 = np.clip(m2.predict(block[FEATURES]), 0, None)
        # store CONTINUOUS predictions (no per-week rounding); the policy
        # rounds once when forming the integer order, as it does for Croston
        for j, (s, p) in enumerate(zip(block["Store"], block["Product"])):
            lf1[ko[(s, p)], widx] = p1[j]; lf2[ko[(s, p)], widx] = p2[j]
    va = df[(df["widx"] >= TRAIN_END) & (df["widx"] < VAL_END) & df["target_h1"].notna()].copy()
    va["pred"] = np.clip(m1.predict(va[FEATURES]), 0, None)
    va["err2"] = (va["target_h1"] - va["pred"]) ** 2
    lrmse_d = va.groupby(["Store","Product"])["err2"].mean().pow(0.5).to_dict()
    lrmse = np.array([lrmse_d.get(k, 1.0) for k in keys])

    # ---- save everything ----
    np.save(f"{out_dir}/croston_f1.npy", cf1)
    np.save(f"{out_dir}/croston_f2.npy", cf2)
    np.save(f"{out_dir}/croston_rmse.npy", crmse)
    np.save(f"{out_dir}/lightgbm_f1.npy", lf1)
    np.save(f"{out_dir}/lightgbm_f2.npy", lf2)
    np.save(f"{out_dir}/lightgbm_rmse.npy", lrmse)
    np.save(f"{out_dir}/keys.npy", np.array(keys, dtype=object))
    np.save(f"{out_dir}/demand.npy", dn)
    np.save(f"{out_dir}/init.npy", init)
    np.save(f"{out_dir}/comp_idx.npy", np.array(comp_idx))
    print(f"lightgbm_f1 checksum: {lf1.sum():.2f}  (compare against baseline run)")
    print(f"Saved forecast tables to {out_dir}. Now run run_policies.py on this folder.")


if __name__ == "__main__":
    main()