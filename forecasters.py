"""
Forecasters for the VN2 thesis: Croston SBA + LightGBM (direct multi-horizon).

LightGBM uses the 28-feature set described in Section 6.2.3: demand lags, rolling
statistics, calendar, intermittency, and identity. No stock-aware features are
included, because stockouts are handled by masking the forecasting target
(Section 5), so the in_stock signal does not enter as a predictor.

Croston: sba_croston(history, alpha) -> single flat rate (t+1 == t+2).
LightGBM: build_frame() builds features (with target masking); train_horizon()
          trains one model per horizon with five hand-set hyperparameters.

build_frame(df, mask=True): with mask=True (the method, default) stockout weeks
(in_stock==False) have their demand target set to NaN (censored-demand handling,
Section 5). mask=False keeps stockout zeros as real demand and exists only for an
optional no-masking robustness check; but it is not part of the main results.
"""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Croston (SBA)
# ----------------------------------------------------------------------
def sba_croston(demand, alpha):
    """SBA-Croston one-step rate forecast (flat across horizons)."""
    demand = np.asarray(demand, dtype=float)
    nz = np.flatnonzero(demand > 0)
    if len(nz) == 0:
        return 0.0
    if len(nz) == 1:
        return float(demand.sum() / len(demand))
    z = demand[nz[0]]; p = nz[0] + 1
    gaps = np.diff(nz)
    for k in range(1, len(nz)):
        z = alpha * demand[nz[k]] + (1 - alpha) * z
        p = alpha * gaps[k - 1] + (1 - alpha) * p
    return float((z / p) * (1 - alpha / 2))


def tune_croston_alpha(series_list, train_end, val_end,
                       grid=(0.05, 0.10, 0.15, 0.20, 0.30, 0.40)):
    """Pick global alpha minimising pooled validation MASE."""
    results = {}
    for alpha in grid:
        tot_abs = 0.0; tot_n = 0.0
        for d in series_list:
            d = np.asarray(d, dtype=float)
            sc = np.abs(np.diff(d[:train_end]))
            scale = sc.mean() if sc.size and sc.mean() > 0 else np.nan
            if np.isnan(scale) or scale == 0:
                continue
            for t in range(train_end, val_end):
                tot_abs += abs(d[t] - sba_croston(d[:t], alpha)) / scale
                tot_n += 1
        results[alpha] = tot_abs / tot_n
    best = min(results, key=results.get)
    return best, results


# ----------------------------------------------------------------------
# LightGBM (direct multi-horizon, default L2 + five hand-set hyperparameters)
# ----------------------------------------------------------------------
import lightgbm as lgb

LAGS = list(range(1, 14))
ROLL_WINDOWS = [4, 8, 13]
FEATURES = ([f"lag_{L}" for L in LAGS]
            + [f"rmean_{W}" for W in ROLL_WINDOWS]
            + [f"rstd_{W}" for W in ROLL_WINDOWS]
            + [f"rzero_{W}" for W in ROLL_WINDOWS]
            + ["frac_nz_12", "weekofyear", "month", "year_end",
               "Store_cat", "Product_cat"])
CAT = ["Store_cat", "Product_cat"]


def build_frame(df, mask=True):
    df = df.sort_values(["Store", "Product", "week_date"]).reset_index(drop=True)
    df["in_stock_bool"] = df["in_stock"].map(
        {True: True, False: False, "True": True, "False": False})
    df["demand_masked"] = df["actual_demand"].astype(float)
    if mask:
        df.loc[df["in_stock_bool"] == False, "demand_masked"] = np.nan

    df["week_date_dt"] = pd.to_datetime(df["week_date"])
    df["weekofyear"] = df["week_date_dt"].dt.isocalendar().week.astype(int)
    df["month"] = df["week_date_dt"].dt.month
    df["year_end"] = df["weekofyear"].isin([50, 51, 52]).astype(int)

    grp = df.groupby(["Store", "Product"])["demand_masked"]
    for L in LAGS:
        df[f"lag_{L}"] = grp.shift(L)
    for W in ROLL_WINDOWS:
        df[f"rmean_{W}"] = df.groupby(["Store", "Product"])["demand_masked"].transform(
            lambda s: s.shift(1).rolling(W, min_periods=1).mean())
        df[f"rstd_{W}"] = df.groupby(["Store", "Product"])["demand_masked"].transform(
            lambda s: s.shift(1).rolling(W, min_periods=2).std())
        df[f"rzero_{W}"] = df.groupby(["Store", "Product"])["demand_masked"].transform(
            lambda s: s.shift(1).rolling(W, min_periods=1).apply(
                lambda x: (x == 0).sum(), raw=True))
    df["frac_nz_12"] = df.groupby(["Store", "Product"])["demand_masked"].transform(
        lambda s: (s.shift(1) > 0).astype(float).rolling(12, min_periods=1).mean())

    # (no stock-aware features by design; stockouts handled via target masking)

    df["Store_cat"] = df["Store"].astype("category")
    df["Product_cat"] = df["Product"].astype("category")
    df["target_h1"] = df.groupby(["Store", "Product"])["demand_masked"].shift(-1)
    df["target_h2"] = df.groupby(["Store", "Product"])["demand_masked"].shift(-2)
    df["widx"] = df.groupby(["Store", "Product"]).cumcount()
    return df


def mase_scales(df, train_end):
    scale = {}
    for (s, p), gg in df.groupby(["Store", "Product"]):
        d = gg["actual_demand"].to_numpy()[:train_end]
        diffs = np.abs(np.diff(d))
        scale[(s, p)] = diffs.mean() if diffs.size and diffs.mean() > 0 else np.nan
    return scale


def _pooled_mase(va, pred, scale):
    va = va.copy(); va["pred"] = pred
    tot_abs = 0.0; tot_n = 0
    for (s, p), gg in va.groupby(["Store", "Product"]):
        sc = scale.get((s, p), np.nan)
        if np.isnan(sc) or sc == 0:
            continue
        tot_abs += (np.abs(gg["__tgt__"].values - gg["pred"].values) / sc).sum()
        tot_n += len(gg)
    return tot_abs / tot_n


def train_horizon(df, h, scale, train_end, val_end):
    """Train LightGBM with five hand-set hyperparameters (rest at defaults); report validation MASE.
    Returns (model, val_mase)."""
    tgt = f"target_h{h}"
    tr = df[(df["widx"] < train_end) & df[tgt].notna()].copy()
    va = df[(df["widx"] >= train_end) & (df["widx"] < val_end) & df[tgt].notna()].copy()
    va["__tgt__"] = va[tgt]
    Xtr, ytr, Xva = tr[FEATURES], tr[tgt], va[FEATURES]

    model = lgb.LGBMRegressor(
        num_leaves=31,          # hand-tuned: modest tree complexity
        max_depth=-1,           # hand-tuned: no explicit cap (bounded by num_leaves)
        min_child_samples=50,   # hand-tuned: guards against tiny noisy leaves
        learning_rate=0.05,     # hand-tuned: paired with n_estimators below
        n_estimators=300,       # hand-tuned: more rounds for the lower learning rate
        verbose=-1)             # (all other hyperparameters left at LightGBM defaults)
    model.fit(Xtr, ytr, categorical_feature=CAT)
    val_mase = _pooled_mase(va, np.clip(model.predict(Xva), 0, None), scale)
    return model, val_mase