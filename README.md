# Bridging Forecasting and Inventory Control Under Intermittent Demand

Code for the MSc thesis *Bridging Forecasting and Inventory Control Under
Intermittent Demand: A Comparison of Classical and Neural Policies*
(Rotterdam School of Management, Erasmus University, 2026).

## Overview

This project pairs two demand forecasters with two inventory policies on the
[VN2 Inventory Planning Challenge](https://www.datasource.ai/en/home/data-science-competitions-for-startups/vn2-inventory-planning-challenge/description)
dataset, and evaluates all four combinations under a common total-cost
objective. The goal is to separate the effect of the **forecaster** from the
effect of the **ordering policy** on inventory cost under intermittent demand.

- **Forecasters:** Croston (SBA) and a global LightGBM (direct multi-horizon).
- **Policies:** a classical base-stock (order-up-to) benchmark, and a
  feed-forward neural network (FFNN) policy trained directly on simulated
  inventory cost via hindsight differentiable policy optimization (HDPO).

Cost is the sum of holding and shortage cost over the evaluation weeks, computed
by the same simulator for every forecaster–policy pair, so differences reflect
the method rather than the measurement.

## Repository structure

| File | Description |
|------|-------------|
| `forecasters.py` | Croston (SBA) recursion and the global LightGBM forecaster with the 28-feature set and masked targets. |
| `policies.py` | Base-stock rule, the FFNN policy, and the differentiable inventory simulator used to train it. |
| `run_forecasts.py` | **Step 1.** Builds features and saves the rolling t+1/t+2 forecast tables for both forecasters. |
| `run_policies.py` | **Step 2.** Loads the forecast tables, tunes the base-stock `k`, trains the FFNN over multiple seeds, and prints the cost tables. |
| `accuracy.py` | Computes MASE per series, pooled and by Syntetos–Boylan demand class (Section 9.2). |
| `plot_pair.py` | Plots the inventory trajectory for a single SKU under both policies on the same forecaster (Section 9.1). |
| `read_result.py` | Prints forecast values for one example SKU over a chosen week range (worked example, Section 6.1). |

## Requirements

- Python 3.11
- `numpy`, `pandas`, `lightgbm`, `torch`, `matplotlib`

```bash
pip install numpy pandas lightgbm torch matplotlib
```

## How to run

The pipeline runs in two stages. The forecasting stage uses LightGBM only and
the policy stage uses PyTorch only; they are kept separate to avoid an OpenMP
conflict on macOS.

1. **Set the data and output paths.** Edit the path variables at the top of
   `run_forecasts.py` (and the other scripts) to point at your input CSV and a
   writable output folder.

2. **Run the forecasters (Step 1):**
```bash
   python run_forecasts.py
```
   This writes the forecast tables (`croston_f1.npy`, `lightgbm_f1.npy`, …)
   plus `demand.npy`, `keys.npy`, and `init.npy` to the output folder.

3. **Run the policies (Step 2):**
```bash
   python run_policies.py
```
   This prints the total-cost tables for all four combinations, over the eight
   competition weeks and over the rolling test windows, with the FFNN reported
   as the median across seeds.

4. **Reproduce the analysis and figures:**
```bash
   python accuracy.py     # MASE tables
   python plot_pair.py    # single-SKU trajectory figure
   python read_result.py  # worked-example forecast values
```

### Censored-demand handling

Stockout weeks are masked from the LightGBM target by default (`MASK = True` in
`run_forecasts.py`), which is the method used for the main results. Setting
`MASK = False` keeps stockout zeros as real demand and is provided only for the
optional no-masking robustness check.

### Reproducibility

The FFNN is trained stochastically, so each result is reported as the median
over five random seeds (`SEEDS` in `run_policies.py`). Gradient clipping and
best-on-validation checkpointing are used to keep training stable across seeds.

## Citation

If you use this code, please cite the thesis:

> Canovas Martinez, M. (2026). *Bridging Forecasting and Inventory Control
> Under Intermittent Demand: A Comparison of Classical and Neural Policies*
> [MSc thesis]. Rotterdam School of Management, Erasmus University.
