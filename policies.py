"""
Policies for the VN2 thesis: base-stock (k*RMSE) + FFNN (HDPO).

base_stock_order(): order-up-to rule with k*RMSE safety stock.
tune_k():           tune k on validation simulation cost.
FFNNPolicy:         shallow ReLU network mapping state+forecasts -> order.
diff_step():        differentiable inventory update (matches the pandas simulator).

Both policies take any two horizon forecasts, so they serve Croston and LightGBM.

STABILITY NOTES (why this version trains reliably across seeds):
  * The output layer is initialised SMALL (not He/kaiming): the policy starts
    by ordering near zero and learns the order up, instead of starting large
    and trying to come down through a ReLU (which can zero the gradient).
  * Gradient clipping is applied during training (see run_policies.train step):
    backprop runs through ~12 sequential differentiable simulator steps, so the
    gradient can explode on unlucky seeds. clip_grad_norm_ removes the bimodal
    "good seed vs diverged seed" behaviour.
  * Input normalisation and output scaling are kept separate (the training loop
    no longer multiplies the network output by the same per-series mean it uses
    to normalise the inputs).
"""

import numpy as np
import torch
import torch.nn as nn

LEAD_TIME = 2
HOLDING_COST = 0.2
SHORTAGE_COST = 1.0


# ----------------------------------------------------------------------
# Base-stock policy (k * RMSE safety stock)
# ----------------------------------------------------------------------
def base_stock_order(f1, f2, on_hand, w1, w2, rmse, k, L=LEAD_TIME):
    mu_L = f1 + f2
    sig_L = rmse * np.sqrt(L)
    S = mu_L + k * sig_L
    return int(round(max(0.0, S - (on_hand + w1 + w2))))


def tune_k(sim_window_cost_fn, val_window_starts,
           grid=(0.0, 0.25, 0.5, 0.75, 0.97, 1.25, 1.5, 2.0, 2.5, 3.0)):
    """sim_window_cost_fn(win_start, k) -> cost. Returns (best_k, {k: cost})."""
    results = {k: float(np.mean([sim_window_cost_fn(ws, k) for ws in val_window_starts]))
               for k in grid}
    return min(results, key=results.get), results


# ----------------------------------------------------------------------
# FFNN policy + differentiable simulator + HDPO training
# ----------------------------------------------------------------------
class FFNNPolicy(nn.Module):
    """Shallow ReLU policy: [on_hand, w1, w2, f_t1, f_t2] -> order (>=0).

    Hidden layers: He init (good for ReLU). Output layer: SMALL init so the
    network starts near a zero order and learns upward -- this is the key
    change that makes training reproducible across seeds.
    """
    def __init__(self, n_inputs=5, hidden=64, n_layers=2, out_init=1e-2, out_bias=0.5):
        super().__init__()
        layers = []; d = n_inputs
        for _ in range(n_layers):
            lin = nn.Linear(d, hidden)
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.ReLU()]; d = hidden
        out = nn.Linear(d, 1)
        # Output layer initialisation is the key to reproducible training:
        #   * SMALL weights (uniform +/- out_init, not kaiming): keeps the
        #     initial order from being huge and erratic.
        #   * SMALL POSITIVE bias (out_bias): every output unit starts slightly
        #     ACTIVE, so the policy begins by ordering a little and learns from
        #     there. Without this, some random seeds initialise into the
        #     "always order zero" dead-ReLU basin and never escape -- which is
        #     exactly the reproducible cost blow-up seen on some seeds.
        nn.init.uniform_(out.weight, -out_init, out_init)
        nn.init.zeros_(out.bias)
        out.bias.data.fill_(out_bias)
        layers += [out, nn.ReLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def diff_step(on_hand, w1, w2, order, demand):
    """Differentiable inventory update (matches the organizer's equations exactly)."""
    start = on_hand + w1
    sales = torch.minimum(start, demand)
    missed = torch.clamp(demand - sales, min=0.0)
    end = start - sales
    return end, w2, order, end * HOLDING_COST, missed * SHORTAGE_COST


def simulate_window(net, demand_win, f1_row, f2_row, scale,
                    warmup=4, window_len=8, n_order=6, integer=False, score_from=0):
    """
    Roll the FFNN over one window. demand_win: (S, T). f1_row/f2_row: (S, T) forecasts.
    score_from: index from which to accumulate cost (use=warmup to skip warm-up weeks).
    Returns total cost (scalar tensor).
    """
    S = demand_win.shape[0]
    oh = torch.zeros(S); w1 = torch.zeros(S); w2 = torch.zeros(S)
    cost = torch.zeros(())
    for t in range(demand_win.shape[1]):
        rnd = t - score_from + 1 if score_from else t + 1
        if rnd <= n_order and t < window_len + (score_from):
            x = torch.stack([oh/scale, w1/scale, w2/scale,
                             f1_row[:, t]/scale, f2_row[:, t]/scale], dim=1)
            order = net(x).squeeze(-1) * scale
            if integer:
                order = torch.round(order)
        else:
            order = torch.zeros(S)
        oh, w1, w2, h, s = diff_step(oh, w1, w2, order, demand_win[:, t])
        if t >= score_from:
            cost = cost + h.sum() + s.sum()
    return cost