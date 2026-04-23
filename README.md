# LMSR simulation under realistic flow

Monte Carlo simulation of LMSR prediction markets against informed + noise trader flow, with an on-chain-style solvency check enforced on every trade. Measures LP P&L, subsidy realized, solvency binding rate, and distribution shape across four market configurations calibrated to equal LP capital at risk.

## Scripts

- `simulation.py` — core LMSR math, trader models, and the generic σ-truth sweep across binary, coarse (N=21), and dense (N=201) markets.
- `btc_scenarios.py` — four concrete BTC market configurations (1-day binary, 1-day coarse, 1-day dense, 30-day dense), calibrated to realistic BTC volatility. Produces the headline bar charts and P&L distribution histogram.
- `make_table.py` — renders the scenario-setup, results, and entropy-ratio tables as print-quality PNGs.

## Running

Set up a virtualenv and install deps:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy matplotlib scipy
```

Run each script to regenerate figures and raw data:

```bash
.venv/bin/python simulation.py      # ~2 min, writes figures/ and data/
.venv/bin/python btc_scenarios.py   # ~1 min, BTC scenarios
.venv/bin/python make_table.py      # seconds, table PNGs
```

Outputs land in `figures/` (PNG charts and tables) and `data/` (JSON summaries). `figures/` is gitignored and regenerated on each run. `data/` is tracked so the numeric results in the paired writeup can be audited without rerunning the sim.

## Parameters

Default calibration across all scripts:

- LP bound: α·ln(N) = $1,000 (identical capital at risk across configurations)
- Trader flow: 50/50 informed/noise, $1,800 total volume per episode
- Fee: 50 bps
- Horizon: 300 trade steps per episode
- Monte Carlo: 150–200 episodes per condition

All parameters are module-level constants at the top of each script. Change and rerun.

## Solvency modeling

`btc_scenarios.py` enforces the invariant `max(q_i) ≤ pool_balance` on every trade. Trades that would violate it are scaled down to the largest solvency-preserving size, which mirrors the behavior of an on-line solvency check. Binding rate is reported per scenario.

## Reproducibility

Seeded via `np.random.default_rng(seed)` with explicit seed arrays. Results replicate to within $5 on different seed offsets.
