"""
plot_inventory_trajectory.py   (Option B)
---------------------------------------------------------------------------
Shows the MECHANISM behind the cost for ONE SKU (default Store 8 / Product 126)
over the eight competition weeks, comparing TWO policies on the SAME forecaster
(default LightGBM): base-stock vs FFNN.

For each policy it plots the inventory trajectory week by week:
  * on-hand inventory at end of week   -> line (area under it = holding cost)
  * realised demand                    -> grey bars (shared, behind both)
  * order arrivals (stock landing this week, after the 2-wk lead time)
        -> small up-triangles on the line
  * stockouts (demand not met)         -> red x at the demand bar top

Holding cost is the area under the on-hand line (x0.20); shortage cost is the
red x's (x1.00). The figure therefore draws, visually, exactly what the cost
metric sums -- which is the point: it explains WHY one policy costs more.

Run AFTER run_forecasts.py, in the same folder as policies.py/run_policies.py.
Saves PNG + PDF. FFNN is a single seed (matches the example table, not the
median across seeds in the cost tables).
---------------------------------------------------------------------------
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import matplotlib.pyplot as plt

from policies import base_stock_order, tune_k, FFNNPolicy, diff_step
from run_policies import set_seed, ffnn_train, bs_window_cost, N_ORDER, VAL_WIN, TEST_WIN

# ---- config ----------------------------------------------------------------
OUT_DIR = "/Users/mariano/Desktop/Output/masked"
TARGET = (61, 48)
FORECASTER = "lightgbm"      # the forecaster held fixed: "lightgbm" or "croston"
SEED = 0
HOLDING_COST = 0.20
SHORTAGE_COST = 1.00
# ----------------------------------------------------------------------------

ACCENT = "#8B5A8F"; GREY = "#5a5a58"; LIGHT = "#cfcfcc"; RED = "#c0392b"


def load(name):
    return np.load(f"{OUT_DIR}/{name}.npy", allow_pickle=True)


def rollout_log(policy, i, dn, f1, f2, rmse, comp_idx, init, k=None,
                net=None, f1_t=None, f2_t=None, scale=None):
    """Replays one SKU's competition-week rollout, logging the full state each
    week. Update logic is identical to bs_optionA / ffnn_optionA."""
    oh, w1, w2 = init[i].astype(float)
    log = []  # one dict per week
    for t, widx in enumerate(comp_idx):
        demand = float(dn[i, widx])
        arrivals = float(w1)                      # stock landing THIS week
        if t < N_ORDER:
            if policy == "basestock":
                order = base_stock_order(f1[i, widx], f2[i, widx], oh, w1, w2,
                                         rmse[i], k)
            else:  # ffnn
                sc = scale[i].reshape(1)
                oh_t = torch.tensor([oh], dtype=torch.float32)
                w1_t = torch.tensor([w1], dtype=torch.float32)
                w2_t = torch.tensor([w2], dtype=torch.float32)
                x = torch.stack([oh_t / sc, w1_t / sc, w2_t / sc,
                                 f1_t[i, widx].reshape(1) / sc,
                                 f2_t[i, widx].reshape(1) / sc], dim=1)
                with torch.no_grad():
                    order = int(torch.round(net(x).squeeze(-1) * sc).item())
        else:
            order = 0

        start = oh + w1
        sales = min(start, demand)
        missed = max(0.0, demand - sales)
        end = start - sales

        log.append(dict(week=int(widx), demand=demand, arrivals=arrivals,
                        order=int(order), end_oh=end, missed=missed,
                        holding=end * HOLDING_COST, shortage=missed * SHORTAGE_COST))
        oh, w1, w2 = end, w2, order
    return log


if __name__ == "__main__":
    keys = load("keys"); dn = load("demand"); init = load("init")
    comp_idx = [int(c) for c in load("comp_idx")]
    i = next(r for r, key in enumerate(keys) if tuple(key) == TARGET)

    scale = torch.tensor(
        [max(1.0, dn[s, :max(TEST_WIN)].mean()) for s in range(dn.shape[0])],
        dtype=torch.float32)

    f1 = load(f"{FORECASTER}_f1"); f2 = load(f"{FORECASTER}_f2")
    rmse = load(f"{FORECASTER}_rmse")
    f1_t = torch.tensor(f1, dtype=torch.float32)
    f2_t = torch.tensor(f2, dtype=torch.float32)

    best_k, _ = tune_k(lambda ws, k: bs_window_cost(dn, f1, f2, rmse, ws, k), VAL_WIN)
    set_seed(SEED)
    net = ffnn_train(dn, f1_t, f2_t, scale, VAL_WIN)

    bs_log = rollout_log("basestock", i, dn, f1, f2, rmse, comp_idx, init, k=best_k)
    ff_log = rollout_log("ffnn", i, dn, f1, f2, rmse, comp_idx, init,
                         net=net, f1_t=f1_t, f2_t=f2_t, scale=scale)

    weeks = [r["week"] for r in bs_log]
    demand = [r["demand"] for r in bs_log]

    # ---- figure: two trajectory panels + one cumulative-cost panel ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.8]})
    panels = [("Base-stock", bs_log, axes[0]), ("FFNN", ff_log, axes[1])]

    for name, log, ax in panels:
        # demand bars (shared shape, drawn behind)
        ax.bar(weeks, demand, width=0.55, color=LIGHT, zorder=1,
               label="Realised demand")
        # on-hand trajectory
        oh = [r["end_oh"] for r in log]
        ax.plot(weeks, oh, color=ACCENT, lw=2, marker="o", ms=4, zorder=3,
                label="On-hand (end of week)")
        ax.fill_between(weeks, oh, color=ACCENT, alpha=0.10, zorder=2)
        # arrivals: up-triangles where stock landed
        for r in log:
            if r["arrivals"] > 0:
                ax.scatter(r["week"], r["end_oh"], marker="^", s=55,
                           color=GREY, zorder=4)
        # stockouts: red x at the demand bar top
        for r in log:
            if r["missed"] > 0:
                ax.scatter(r["week"], r["demand"], marker="x", s=70,
                           color=RED, lw=2, zorder=5)
        # per-panel cost annotation
        H = sum(r["holding"] for r in log)
        Sh = sum(r["shortage"] for r in log)
        ax.set_title(
            f"{name} on {FORECASTER.capitalize()} forecast   "
            f"(holding {H:.1f} + shortage {Sh:.1f} = {H + Sh:.1f})",
            fontsize=9.5, loc="left")
        ax.set_ylabel("Units")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)

    # ---- third panel: cumulative total cost for both policies ----
    axc = axes[2]
    bs_cum = np.cumsum([r["holding"] + r["shortage"] for r in bs_log])
    ff_cum = np.cumsum([r["holding"] + r["shortage"] for r in ff_log])
    axc.plot(weeks, bs_cum, color=GREY, lw=2, marker="o", ms=4, label="Base-stock")
    axc.plot(weeks, ff_cum, color=ACCENT, lw=2, marker="s", ms=4, label="FFNN")
    # shade the gap between them
    axc.fill_between(weeks, ff_cum, bs_cum, where=(bs_cum >= ff_cum),
                     color=RED, alpha=0.08, zorder=1)
    # mark stockout weeks on the base-stock curve (where its cost jumps)
    for r, y in zip(bs_log, bs_cum):
        if r["shortage"] > 0:
            axc.scatter(r["week"], y, marker="x", s=70, color=RED, lw=2, zorder=5)
    # final-gap annotation
    axc.annotate(f"final gap: {bs_cum[-1] - ff_cum[-1]:+.1f}",
                 xy=(weeks[-1], (bs_cum[-1] + ff_cum[-1]) / 2),
                 xytext=(-6, 0), textcoords="offset points",
                 ha="right", va="center", fontsize=8.5, color=RED)
    axc.set_title("Cumulative total cost", fontsize=9.5, loc="left")
    axc.set_ylabel("Cost")
    axc.set_xlabel("Week index")
    axc.legend(frameon=False, fontsize=8, loc="upper left")
    axc.spines[["top", "right"]].set_visible(False)
    axc.grid(axis="y", alpha=0.15)

    # one combined legend for the trajectory panels
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Patch(color=LIGHT, label="Realised demand"),
        Line2D([0], [0], color=ACCENT, lw=2, marker="o", ms=4, label="On-hand inventory"),
        Line2D([0], [0], color=GREY, marker="^", ls="none", ms=8, label="Order arrives (after 2-wk lead)"),
        Line2D([0], [0], color=RED, marker="x", ls="none", ms=8, mew=2, label="Stockout (lost sales)"),
    ]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, ncol=2,
                   loc="lower right", bbox_to_anchor=(1.0, 1.18))

    fig.suptitle(f"Store {TARGET[0]} / Product {TARGET[1]}: inventory trajectory "
                 f"under two policies (same forecaster)", fontsize=11, y=1.04)
    fig.tight_layout()

    png = f"{OUT_DIR}/inventory_trajectory_{TARGET[0]}_{TARGET[1]}.png"
    pdf = f"{OUT_DIR}/inventory_trajectory_{TARGET[0]}_{TARGET[1]}.pdf"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"Saved -> {png}\nSaved -> {pdf}")

    # also print the per-week log so the numbers are checkable
    import pandas as pd
    for name, log in [("BASE-STOCK", bs_log), ("FFNN", ff_log)]:
        print(f"\n--- {name} ({FORECASTER}) ---")
        print(pd.DataFrame(log).to_string(index=False))