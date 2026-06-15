import numpy as np, pandas as pd

OUT = "/Users/mariano/Desktop/Output/masked"   # main results folder
keys = np.load(f"{OUT}/keys.npy", allow_pickle=True)
i = next(k for k, key in enumerate(keys) if tuple(key) == (60, 89))   # row index

dn   = np.load(f"{OUT}/demand.npy")
cf1  = np.load(f"{OUT}/croston_f1.npy");  cf2 = np.load(f"{OUT}/croston_f2.npy")
lf1  = np.load(f"{OUT}/lightgbm_f1.npy"); lf2 = np.load(f"{OUT}/lightgbm_f2.npy")

# pick the weeks you want to show — e.g. a stretch around the competition weeks
weeks = range(120, 135)
tbl = pd.DataFrame({
    "week":        list(weeks),
    "demand":      dn[i, list(weeks)],
    "croston_f1":  cf1[i, list(weeks)].round(2),
    "croston_f2":  cf2[i, list(weeks)].round(2),
    "lgbm_f1":     lf1[i, list(weeks)].round(2),
    "lgbm_f2":     lf2[i, list(weeks)].round(2),
})
tbl.to_csv(f"{OUT}/example_60_89.csv", index=False)
print(tbl.to_string(index=False))