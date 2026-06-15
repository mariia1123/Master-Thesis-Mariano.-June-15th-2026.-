"""
accuracy.py  --  Forecasting accuracy for Section 9.2 (RQ1).

Run AFTER run_forecasts.py, pointing at the same OUT_DIR (the saved tables).
Computes MASE per series for Croston(SBA) and LightGBM at horizons t+1 and t+2,
on the TEST window, and breaks the result down by Syntetos--Boylan demand class.

MASE convention (matches forecasters.py):
  denominator = mean |y_t - y_{t-1}| of the naive one-step forecast on the
  TRAINING window (Weeks 0..TRAIN_END). A value < 1 beats the naive benchmark.

Outputs:
  - prints a pooled MASE table (forecaster x horizon)
  - prints MASE by Syntetos--Boylan class (intermittent/lumpy/smooth/erratic)
  - writes mase_per_series.csv (one row per series, both forecasters/horizons)
  - writes mase_summary.csv (the pooled + per-class table)

NOTE on alignment: forecast table cell [i, t] is the rate FORECAST AT week t for
the next step(s). The realised target for horizon h at decision week t is
demand[i, t+h]. We score on decision weeks t in [TEST_START, TEST_END) such that
t+h stays in range.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd

OUT_DIR = "/Users/mariano/Desktop/Output/masked"
TRAIN_END = 125          # naive-scale window end (matches run_forecasts.py)
TEST_START = 139         # first decision week scored (matches policy TEST_WIN start)
TEST_END = 165           # exclusive; last full series index in VN2 (165 weeks)


def load(name):
    return np.load(f"{OUT_DIR}/{name}.npy", allow_pickle=True)


def sb_class(demand, train_end):
    """Syntetos--Boylan class from ADI and CV^2 on the training window.
    Thresholds: ADI = 1.32, CV^2 = 0.49 (Syntetos, Boylan & Croston, 2005)."""
    d = np.asarray(demand[:train_end], dtype=float)
    nz = d[d > 0]
    if nz.size < 2:
        return "intermittent"          # too few events to classify otherwise
    n_events = (d > 0).sum()
    adi = len(d) / n_events
    cv2 = (nz.std() / nz.mean()) ** 2 if nz.mean() > 0 else 0.0
    if adi < 1.32 and cv2 < 0.49:
        return "smooth"
    if adi >= 1.32 and cv2 < 0.49:
        return "intermittent"
    if adi < 1.32 and cv2 >= 0.49:
        return "erratic"
    return "lumpy"


def mase_for_series(y, fcast, scale, t_start, t_end, h):
    """MASE for one series at horizon h, scored over decision weeks [t_start, t_end)."""
    if np.isnan(scale) or scale == 0:
        return np.nan
    num, n = 0.0, 0
    for t in range(t_start, t_end):
        if t + h >= len(y):
            break
        num += abs(y[t + h] - fcast[t])   # forecast made at t, realised at t+h
        n += 1
    return (num / n) / scale if n else np.nan


def main():
    keys = load("keys")
    dn = load("demand")                      # (S, T) realised demand (= sales)
    cf1, cf2 = load("croston_f1"), load("croston_f2")
    lf1, lf2 = load("lightgbm_f1"), load("lightgbm_f2")
    S = dn.shape[0]

    rows = []
    for i in range(S):
        y = dn[i]
        diffs = np.abs(np.diff(y[:TRAIN_END]))
        scale = diffs.mean() if diffs.size and diffs.mean() > 0 else np.nan
        store, product = keys[i]
        rows.append(dict(
            Store=store, Product=product, sb_class=sb_class(y, TRAIN_END),
            croston_h1=mase_for_series(y, cf1[i], scale, TEST_START, TEST_END, 1),
            croston_h2=mase_for_series(y, cf2[i], scale, TEST_START, TEST_END, 2),
            lgbm_h1=mase_for_series(y, lf1[i], scale, TEST_START, TEST_END, 1),
            lgbm_h2=mase_for_series(y, lf2[i], scale, TEST_START, TEST_END, 2),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/mase_per_series.csv", index=False)

    cols = ["croston_h1", "croston_h2", "lgbm_h1", "lgbm_h2"]

    # ---- pooled (mean over series, ignoring unclassifiable NaNs) ----
    pooled = df[cols].mean()
    print("\n=== Pooled MASE (mean over series) ===")
    print(f"{'':12}{'t+1':>10}{'t+2':>10}")
    print(f"{'Croston':12}{pooled['croston_h1']:>10.3f}{pooled['croston_h2']:>10.3f}")
    print(f"{'LightGBM':12}{pooled['lgbm_h1']:>10.3f}{pooled['lgbm_h2']:>10.3f}")

    # ---- by Syntetos--Boylan class ----
    by_class = df.groupby("sb_class")[cols].mean()
    counts = df["sb_class"].value_counts()
    print("\n=== MASE by Syntetos-Boylan class ===")
    order = ["intermittent", "lumpy", "smooth", "erratic"]
    print(f"{'class':14}{'n':>5}{'Cro t+1':>10}{'Cro t+2':>10}{'LGBM t+1':>10}{'LGBM t+2':>10}")
    for c in order:
        if c not in by_class.index:
            continue
        r = by_class.loc[c]
        print(f"{c:14}{counts[c]:>5}{r['croston_h1']:>10.3f}{r['croston_h2']:>10.3f}"
              f"{r['lgbm_h1']:>10.3f}{r['lgbm_h2']:>10.3f}")

    # ---- save summary ----
    summary = by_class.copy()
    summary.loc["ALL"] = pooled
    summary["n"] = counts.reindex(summary.index)
    summary.loc["ALL", "n"] = len(df)
    summary.to_csv(f"{OUT_DIR}/mase_summary.csv")
    print(f"\nSaved -> {OUT_DIR}/mase_per_series.csv")
    print(f"Saved -> {OUT_DIR}/mase_summary.csv")

    # ---- quick verdict line for the write-up ----
    better = "LightGBM" if pooled["lgbm_h1"] < pooled["croston_h1"] else "Croston"
    print(f"\nLower pooled t+1 MASE: {better}")


if __name__ == "__main__":
    main()