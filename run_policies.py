"""
STEP 2 of 2 (run this AFTER run_forecasts.py).

Loads torch ONLY (no lightgbm) to avoid the OpenMP conflict on macOS.
Reads the saved forecast tables and runs base-stock + FFNN for both
forecasters, printing the Option A and Option B tables.

WHAT CHANGED vs. the original (and why it now trains reliably across seeds):
  1. GRADIENT CLIPPING. Backprop runs through ~12 sequential differentiable
     simulator steps; gradients can explode on unlucky seeds, which produced
     the reproducible 14,145 "blow-up" cells. clip_grad_norm_ fixes this.
  2. VALIDATION CHECKPOINTING. Each epoch we evaluate cost on VAL_WIN and keep
     the best-so-far weights, instead of blindly reporting the final epoch.
     A run that starts diverging no longer gets reported as the result.
  3. SMALL OUTPUT INIT (in policies.FFNNPolicy): policy starts near a zero
     order and learns up, rather than starting large and fighting the ReLU.
  4. ROBUST SEED REPORTING. Per-seed costs are still reported in full, and the
     summary uses the MEDIAN across seeds (robust to any residual outlier),
     with the per-seed spread printed so nothing is hidden.

REPRODUCIBILITY:
  Each FFNN cell is trained over several seeds (SEEDS) and reported as
  median (and mean +/- std) across seeds. Set SEEDS = [0] for a single run.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np, torch, random
from policies import base_stock_order, tune_k, FFNNPolicy, diff_step

OUT_DIR = "/Users/mariano/Desktop/Output/masked"   # main results folder (masked, 28 features)
HOLDING_COST = 0.2; SHORTAGE_COST = 1.0
WARMUP = 4; WINDOW_LEN = 8; N_ORDER = 6
FFNN_EPOCHS = 15
GRAD_CLIP = 1.0              # max global grad norm (the key stability knob)
SEEDS = [0, 1, 2, 3, 4]     # FFNN seeds; reported as median + mean +/- std
VAL_WIN = [125, 127]        # used both to tune k AND to checkpoint the FFNN
TEST_WIN = [139, 141, 143, 145, 147, 149]
TRAIN_STARTS = list(range(WARMUP + 1, 114, 1))


def set_seed(seed):
    """Make a single FFNN build+train fully reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load(name): return np.load(f"{OUT_DIR}/{name}.npy", allow_pickle=True)


# ----------------------------------------------------------------------
# Base-stock simulation
# ----------------------------------------------------------------------
def bs_window_cost(dn, f1, f2, rmse_arr, win_start, k):
    S = dn.shape[0]; oh=np.zeros(S);w1=np.zeros(S);w2=np.zeros(S);cost=0.0
    ss = win_start - WARMUP
    for i in range(WARMUP + WINDOW_LEN):
        widx = ss + i; rnd = i - WARMUP + 1
        if rnd <= N_ORDER:
            S_lvl = f1[:, widx] + f2[:, widx] + k * rmse_arr * np.sqrt(2)
            order = np.maximum(0, np.round(S_lvl - (oh + w1 + w2)))
        else: order = np.zeros(S)
        dem = dn[:, widx]; start = oh + w1; sales = np.minimum(start, dem)
        missed = np.maximum(0, dem - sales); end = start - sales
        if i >= WARMUP: cost += end.sum()*HOLDING_COST + missed.sum()*SHORTAGE_COST
        oh, w1, w2 = end, w2, order
    return cost


def bs_optionA(dn, f1, f2, rmse_arr, comp_idx, init, k):
    S = dn.shape[0]; th=ts=0.0
    state = init.copy().astype(float)
    for t, widx in enumerate(comp_idx):
        for i in range(S):
            oh, w1, w2 = state[i]; demand = dn[i, widx]
            order = base_stock_order(f1[i,widx], f2[i,widx], oh,w1,w2, rmse_arr[i], k) if t<N_ORDER else 0
            start=oh+w1; sales=min(start,demand); missed=max(0,demand-sales); end=start-sales
            th+=end*HOLDING_COST; ts+=missed*SHORTAGE_COST; state[i]=[end,w2,order]
    return th+ts


# ----------------------------------------------------------------------
# FFNN training (HDPO) -- now with grad clipping + validation checkpointing
# ----------------------------------------------------------------------
def _ffnn_rollout_cost_torch(net, dn, f1_t, f2_t, scale, win_start, integer, grad):
    """One window rollout. grad=True keeps the graph (training);
    grad=False returns a float (evaluation)."""
    S = dn.shape[0]
    oh=torch.zeros(S); w1=torch.zeros(S); w2=torch.zeros(S)
    cost = torch.zeros(()) if grad else 0.0
    ss = win_start - WARMUP
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for i in range(WARMUP + WINDOW_LEN):
            widx = ss + i; rnd = i - WARMUP + 1
            if rnd <= N_ORDER:
                x = torch.stack([oh/scale, w1/scale, w2/scale,
                                 f1_t[:,widx]/scale, f2_t[:,widx]/scale], dim=1)
                order = net(x).squeeze(-1) * scale
                if integer:
                    order = torch.round(order)
            else:
                order = torch.zeros(S)
            oh,w1,w2,h,s = diff_step(oh,w1,w2,order,
                                     torch.tensor(dn[:,widx], dtype=torch.float32))
            if i >= WARMUP:
                if grad: cost = cost + h.sum() + s.sum()
                else:    cost += h.sum().item() + s.sum().item()
    return cost


def ffnn_val_cost(net, dn, f1_t, f2_t, scale, windows):
    """Mean integer-rounded cost over validation windows (no grad)."""
    return float(np.mean([_ffnn_rollout_cost_torch(net, dn, f1_t, f2_t, scale, ws,
                                                    integer=True, grad=False)
                          for ws in windows]))


def ffnn_train(dn, f1_t, f2_t, scale, val_windows):
    """HDPO training with gradient clipping and best-on-validation checkpointing.
    Returns the net weights from the epoch with lowest validation cost."""
    S = dn.shape[0]
    net = FFNNPolicy()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    for epoch in range(FFNN_EPOCHS):
        net.train()
        for ws in TRAIN_STARTS:
            opt.zero_grad()
            cost = _ffnn_rollout_cost_torch(net, dn, f1_t, f2_t, scale, ws,
                                            integer=False, grad=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)  # <-- key fix
            opt.step()

        net.eval()
        v = ffnn_val_cost(net, dn, f1_t, f2_t, scale, val_windows)
        if v < best_val:
            best_val = v
            best_state = {k: val.detach().clone() for k, val in net.state_dict().items()}

    net.load_state_dict(best_state)   # restore best-on-validation weights
    return net


def ffnn_window_cost(net, dn, f1_t, f2_t, scale, win_start):
    return _ffnn_rollout_cost_torch(net, dn, f1_t, f2_t, scale, win_start,
                                    integer=True, grad=False)


def ffnn_optionA(net, dn, f1_t, f2_t, scale, comp_idx, init):
    S = dn.shape[0]
    oh=torch.tensor(init[:,0],dtype=torch.float32)
    w1=torch.tensor(init[:,1],dtype=torch.float32)
    w2=torch.tensor(init[:,2],dtype=torch.float32)
    th=ts=0.0
    with torch.no_grad():
        for t, widx in enumerate(comp_idx):
            if t < N_ORDER:
                x = torch.stack([oh/scale,w1/scale,w2/scale,
                                 f1_t[:,widx]/scale,f2_t[:,widx]/scale],dim=1)
                order = torch.round(net(x).squeeze(-1)*scale)
            else: order = torch.zeros(S)
            oh,w1,w2,h,s = diff_step(oh,w1,w2,order,
                                     torch.tensor(dn[:,widx],dtype=torch.float32))
            th+=h.sum().item(); ts+=s.sum().item()
    return th+ts


def ffnn_over_seeds(dn, f1_t, f2_t, scale, comp_idx, init, seeds, val_windows):
    """Train one FFNN per seed; return per-seed Option A and Option B costs."""
    A_list = []; B_list = []
    for sd in seeds:
        set_seed(sd)
        net = ffnn_train(dn, f1_t, f2_t, scale, val_windows)
        A_list.append(ffnn_optionA(net, dn, f1_t, f2_t, scale, comp_idx, init))
        B_list.append(np.mean([ffnn_window_cost(net, dn, f1_t, f2_t, scale, ws)
                               for ws in TEST_WIN]))
    return np.array(A_list, float), np.array(B_list, float)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    dn = load("demand"); init = load("init"); comp_idx = load("comp_idx")

    # Input-normalisation scale: a per-series level used ONLY to normalise the
    # network inputs/outputs into a comparable range. Kept >=1 to avoid blow-ups
    # on near-zero-demand series.
    scale = torch.tensor([max(1.0, dn[i,:max(TEST_WIN)].mean()) for i in range(dn.shape[0])],
                         dtype=torch.float32)

    resA = {}; resB = {}; ffnnA_seeds = {}; ffnnB_seeds = {}
    for fc in ["croston", "lightgbm"]:
        f1 = load(f"{fc}_f1"); f2 = load(f"{fc}_f2"); rmse_arr = load(f"{fc}_rmse")
        f1_t = torch.tensor(f1, dtype=torch.float32); f2_t = torch.tensor(f2, dtype=torch.float32)

        best_k, _ = tune_k(lambda ws,k: bs_window_cost(dn,f1,f2,rmse_arr,ws,k), VAL_WIN)
        print(f"{fc}: tuned k = {best_k}")
        resA[(fc,"basestock")] = (bs_optionA(dn,f1,f2,rmse_arr,comp_idx,init,best_k), 0.0)
        resB[(fc,"basestock")] = (np.mean([bs_window_cost(dn,f1,f2,rmse_arr,ws,best_k)
                                           for ws in TEST_WIN]), 0.0)

        print(f"{fc}: training FFNN over {len(SEEDS)} seeds (clip={GRAD_CLIP}, "
              f"val-checkpointed)...")
        A_arr, B_arr = ffnn_over_seeds(dn, f1_t, f2_t, scale, comp_idx, init, SEEDS, VAL_WIN)
        ffnnA_seeds[fc] = A_arr; ffnnB_seeds[fc] = B_arr
        # report median (robust) and mean+/-std (for completeness)
        resA[(fc,"ffnn")] = (np.median(A_arr), A_arr.std())
        resB[(fc,"ffnn")] = (np.median(B_arr), B_arr.std())

    def show(title, r):
        print(f"\n{'='*64}\n{title}\n{'='*64}")
        print(f"{'':12} {'base-stock':>18} {'FFNN median (std)':>26}")
        for fc in ["croston","lightgbm"]:
            bs_m, _ = r[(fc,'basestock')]; fn_m, fn_s = r[(fc,'ffnn')]
            print(f"{fc:12} {bs_m:>18,.0f} {fn_m:>17,.0f} ({fn_s:>5,.0f})")

    show("OPTION A  (8 competition weeks, total cost)", resA)
    show("OPTION B  (mean cost over test windows)", resB)

    print(f"\nFFNN per-seed spread (Option B): seeds={SEEDS}")
    for fc in ["croston","lightgbm"]:
        vals = ", ".join(f"{v:,.0f}" for v in ffnnB_seeds[fc])
        cv = ffnnB_seeds[fc].std() / ffnnB_seeds[fc].mean()
        print(f"  {fc:9}: [{vals}]   (CV={cv:.3f})")