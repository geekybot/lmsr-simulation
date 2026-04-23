"""
LMSR outcome-density simulation, v2.

Core modeling change from v1: truth is a *distribution*, not a point.

At resolution, the winning bucket is sampled from a known truth distribution
with intrinsic variance σ_truth (e.g., BTC's actual price randomness). An
"informed" trader knows the *distribution* but not which draw gets realized —
exactly mirroring how a trader with a correct volatility model still can't
predict the specific closing price.

This separates directional edge (which the trader has) from bucket-level
certainty (which is fundamentally unavailable when the outcome is continuous).

Three market structures, calibrated to identical LP capital at risk
(α·ln(N) constant):

  - Binary LMSR (N=2)       — "will X exceed threshold?"
  - Coarse bucketed (N=21)
  - Dense bucketed (N=201)

Sweeps:
  1. LP P&L distribution at nominal σ_truth
  2. NAV trajectory
  3. Fee break-even
  4. Informed-fraction sensitivity
  5. σ_truth sensitivity — the core plot for the dispersion thesis
  6. Theoretical α·ln(N) bound illustration
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG_DIR = HERE / "figures"
DATA_DIR = HERE / "data"
FIG_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})

# ─────────────────────────────────────────────────────────────────────────────
# LMSR math
# ─────────────────────────────────────────────────────────────────────────────

def lse(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))

def lmsr_cost(q, alpha):
    return alpha * lse(q / alpha)

def lmsr_prices(q, alpha):
    x = q / alpha
    m = np.max(x)
    e = np.exp(x - m)
    return e / e.sum()

def buy_cost(q, dq, alpha):
    return lmsr_cost(q + dq, alpha) - lmsr_cost(q, alpha)

def scale_trade_to_budget(q, dq_dir, alpha, budget):
    """
    Scale `dq_dir` by scalar s so LMSR cost ≈ `budget`.
    Uses a linear-expansion seed for hi, then ~18 bisection steps.
    """
    if np.allclose(dq_dir, 0) or budget <= 0:
        return np.zeros_like(q), 0.0
    # Linear-expansion initial estimate
    # cost(s) ≈ s × Σ p_i × dq_dir_i   for small s
    p = lmsr_prices(q, alpha)
    marg = float(np.dot(p, dq_dir))
    if marg <= 1e-12:
        return np.zeros_like(q), 0.0
    s0 = budget / marg
    lo, hi = 0.0, s0 * 2.0
    # Ensure hi brackets the solution
    tries = 0
    while buy_cost(q, dq_dir * hi, alpha) < budget and tries < 12:
        hi *= 2
        tries += 1
    # Bisection
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        c = buy_cost(q, dq_dir * mid, alpha)
        if c > budget:
            hi = mid
        else:
            lo = mid
    dq = dq_dir * lo
    return dq, buy_cost(q, dq, alpha)

# ─────────────────────────────────────────────────────────────────────────────
# Truth distributions
# ─────────────────────────────────────────────────────────────────────────────

def bucketed_truth_dist(n, center, sigma):
    """Gaussian truth distribution over [0, n) buckets, normalized."""
    x = np.arange(n)
    d = (x - center) / max(sigma, 0.3)
    w = np.exp(-0.5 * d * d)
    return w / w.sum()

def sample_winner_from_truth(truth_dist, rng):
    return int(rng.choice(len(truth_dist), p=truth_dist))

def binary_truth_prob(center, sigma, threshold, n):
    """
    For binary market 'will outcome > threshold', with underlying continuous
    truth distribution. Returns P[X > threshold].
    """
    t = bucketed_truth_dist(n, center, sigma)
    return float(t[threshold:].sum())

# ─────────────────────────────────────────────────────────────────────────────
# Traders — spend exactly `budget` USD per step
# ─────────────────────────────────────────────────────────────────────────────

def informed_binary(q, alpha, p_true, sigma_belief, budget, rng):
    """Informed trader has a noisy belief about the binary truth prob."""
    belief = float(np.clip(p_true + rng.normal(0, sigma_belief), 0.02, 0.98))
    p = lmsr_prices(q, alpha)[1]
    if abs(belief - p) < 1e-3:
        return np.zeros(2), 0.0
    dir_vec = np.array([1.0, 0.0]) if belief < p else np.array([0.0, 1.0])
    return scale_trade_to_budget(q, dir_vec, alpha, budget)

def noise_binary(q, alpha, budget, rng):
    outcome = int(rng.integers(0, 2))
    dir_vec = np.zeros(2); dir_vec[outcome] = 1.0
    return scale_trade_to_budget(q, dir_vec, alpha, budget)

def informed_bucketed(q, alpha, truth_dist, center_noise_std, budget, rng):
    """
    Informed trader has view of truth *distribution* with small macro-level
    center offset (they don't know the exact median perfectly). Their belief
    retains the full intrinsic width of the truth — they know X is volatile
    and can't collapse it to a point.
    """
    n = len(q)
    # Shift the truth distribution by a small observed-center error
    center_offset = rng.normal(0, center_noise_std)
    x = np.arange(n)
    # Approximate the shifted distribution with same width
    # Recover center+sigma from truth_dist: second-moment fit
    mean = float(np.dot(x, truth_dist))
    var = float(np.dot((x - mean)**2, truth_dist))
    sigma = max(np.sqrt(var), 0.5)
    obs_center = mean + center_offset
    d = (x - obs_center) / sigma
    belief = np.exp(-0.5 * d * d)
    belief = belief / belief.sum()

    p = lmsr_prices(q, alpha)
    edge = np.maximum(belief - p, 0.0)
    if edge.sum() < 1e-9:
        return np.zeros_like(q), 0.0
    dir_vec = edge / edge.sum()
    return scale_trade_to_budget(q, dir_vec, alpha, budget)

def noise_bucketed(q, alpha, budget, rng):
    n = len(q)
    k = int(rng.integers(1, max(2, n // 20)))
    idx = rng.choice(n, size=k, replace=False)
    dir_vec = np.zeros_like(q)
    dir_vec[idx] = rng.uniform(0.5, 1.5, size=k)
    return scale_trade_to_budget(q, dir_vec, alpha, budget)

# ─────────────────────────────────────────────────────────────────────────────
# Simulation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Run:
    lp_pnl: float
    fees: float
    subsidy_realized: float
    winning_outcome: int
    informed_spend: float
    noise_spend: float
    informed_recv: float
    noise_recv: float
    nav: np.ndarray
    final_q: np.ndarray

def _finalize(pool, seed_col, fees, q, winner, inf_s, noi_s):
    liab = q[winner]
    lp_pnl = (pool - seed_col) + fees - liab
    subsidy = liab - (pool - seed_col)
    tot = inf_s + noi_s
    inf_r = liab * (inf_s / tot) if tot > 0 else 0.0
    return lp_pnl, subsidy, inf_r, liab - inf_r

def run_binary(alpha, fee_bps, steps, informed_frac, p_true_final,
               sigma_belief, step_budget, seed):
    rng = np.random.default_rng(seed)
    q = np.zeros(2)
    seed_col = alpha * np.log(2)
    pool = seed_col
    fees = 0.0
    nav = np.zeros(steps)
    inf_s = noi_s = 0.0

    for t in range(steps):
        # Belief quality improves linearly (market approaches resolution)
        clarity = (t + 1) / steps
        current_p_true = 0.5 + (p_true_final - 0.5) * clarity
        current_sigma = sigma_belief * (1.3 - 0.6 * clarity)  # shrinks with time

        is_inf = rng.random() < informed_frac
        if is_inf:
            dq, c = informed_binary(q, alpha, current_p_true, current_sigma,
                                    step_budget, rng)
        else:
            dq, c = noise_binary(q, alpha, step_budget, rng)
        if c > 1e-9:
            fee = c * fee_bps / 10000
            q = q + dq; pool += c; fees += fee
            if is_inf: inf_s += c + fee
            else: noi_s += c + fee
        p_now = lmsr_prices(q, alpha)
        nav[t] = (pool - seed_col) + fees - q[int(np.argmax(p_now))]

    winner = 1 if rng.random() < p_true_final else 0
    lp_pnl, subsidy, inf_r, noi_r = _finalize(pool, seed_col, fees, q, winner, inf_s, noi_s)
    return Run(lp_pnl, fees, subsidy, winner, inf_s, noi_s, inf_r, noi_r, nav, q.copy())

def run_bucketed(alpha, fee_bps, steps, informed_frac, n_buckets, truth_center,
                 truth_sigma, center_noise_std_init, step_budget, seed):
    rng = np.random.default_rng(seed)
    q = np.zeros(n_buckets)
    seed_col = alpha * np.log(n_buckets)
    pool = seed_col
    fees = 0.0
    nav = np.zeros(steps)
    inf_s = noi_s = 0.0

    truth = bucketed_truth_dist(n_buckets, truth_center, truth_sigma)

    for t in range(steps):
        clarity = (t + 1) / steps
        # Informed trader's uncertainty about the center shrinks as market matures
        center_noise_std = center_noise_std_init * (1.3 - 0.6 * clarity)

        is_inf = rng.random() < informed_frac
        if is_inf:
            dq, c = informed_bucketed(q, alpha, truth, center_noise_std, step_budget, rng)
        else:
            dq, c = noise_bucketed(q, alpha, step_budget, rng)
        if c > 1e-9:
            fee = c * fee_bps / 10000
            q = q + dq; pool += c; fees += fee
            if is_inf: inf_s += c + fee
            else: noi_s += c + fee
        p_now = lmsr_prices(q, alpha)
        nav[t] = (pool - seed_col) + fees - q[int(np.argmax(p_now))]

    winner = sample_winner_from_truth(truth, rng)
    lp_pnl, subsidy, inf_r, noi_r = _finalize(pool, seed_col, fees, q, winner, inf_s, noi_s)
    return Run(lp_pnl, fees, subsidy, winner, inf_s, noi_s, inf_r, noi_r, nav, q.copy())

# ─────────────────────────────────────────────────────────────────────────────
# Calibration — same LP capital bound across all markets
# ─────────────────────────────────────────────────────────────────────────────

LP_BOUND = 1000.0
STEPS = 300
INFORMED = 0.5
STEP_BUDGET = 6.0             # total flow $1800 — roughly 2× bound
N_RUNS = 150

BELIEF_SIGMA_BIN = 0.08       # informed's prob-estimate noise
CENTER_NOISE_INIT = 5.0       # buckets, informed's view of the center

# Continuous-truth scenario: BTC-like. Intrinsic market volatility.
N_21, CENTER_21, TSIGMA_21 = 21, 10, 3.0       # coarse
N_201, CENTER_201, TSIGMA_201 = 201, 100, 8.0  # dense

# Binary threshold for the equivalent binary market — chosen so p_true_final
# is plausible (≈ 0.70 matches P[X > center-0.55σ] for truth_sigma=8)
BIN_P_TRUE_FINAL = 0.70

def alpha_for_bound(bound, n):
    return bound / np.log(n)

ALPHA_BIN = alpha_for_bound(LP_BOUND, 2)
ALPHA_21 = alpha_for_bound(LP_BOUND, N_21)
ALPHA_201 = alpha_for_bound(LP_BOUND, N_201)

# ─────────────────────────────────────────────────────────────────────────────
# Experiments
# ─────────────────────────────────────────────────────────────────────────────

def monte_carlo(fee_bps=50, n_runs=N_RUNS, truth_sigma_201=TSIGMA_201,
                truth_sigma_21=TSIGMA_21, p_bin=BIN_P_TRUE_FINAL):
    seeds = np.arange(n_runs) * 7919 + 17
    bin_runs = [run_binary(ALPHA_BIN, fee_bps, STEPS, INFORMED, p_bin,
                           BELIEF_SIGMA_BIN, STEP_BUDGET, s) for s in seeds]
    b21 = [run_bucketed(ALPHA_21, fee_bps, STEPS, INFORMED, N_21, CENTER_21,
                        truth_sigma_21, 1.2, STEP_BUDGET, s) for s in seeds]
    b201 = [run_bucketed(ALPHA_201, fee_bps, STEPS, INFORMED, N_201, CENTER_201,
                         truth_sigma_201, CENTER_NOISE_INIT, STEP_BUDGET, s) for s in seeds]
    return bin_runs, b21, b201

def summarize(name, n, alpha, runs):
    bound = alpha * np.log(n)
    pnl = np.array([r.lp_pnl for r in runs])
    fees = np.array([r.fees for r in runs])
    subs = np.array([r.subsidy_realized for r in runs])
    inf_r = np.array([r.informed_recv for r in runs])
    noi_r = np.array([r.noise_recv for r in runs])
    return {
        "market": name, "n_outcomes": n, "alpha": float(alpha),
        "lp_bound_α·ln(N)": float(bound),
        "lp_pnl_mean": float(pnl.mean()),
        "lp_pnl_std": float(pnl.std()),
        "lp_pnl_p05": float(np.percentile(pnl, 5)),
        "lp_pnl_p95": float(np.percentile(pnl, 95)),
        "fees_mean": float(fees.mean()),
        "subsidy_mean": float(subs.mean()),
        "subsidy_frac_of_bound": float(subs.mean() / bound),
        "informed_capture_frac": float(inf_r.sum() / (inf_r.sum() + noi_r.sum())),
        "lp_win_rate": float((pnl > 0).mean()),
    }

# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

COL_BIN = "#b63a2e"
COL_21 = "#d88a2b"
COL_201 = "#2e7d6b"

def fig_pnl_distributions(bin_runs, b21, b201, fee_bps, path):
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    all_pnl = np.concatenate([[r.lp_pnl for r in rs] for rs in [bin_runs, b21, b201]])
    bins = np.linspace(all_pnl.min() - 20, all_pnl.max() + 20, 60)
    for runs, color, label in [
        (bin_runs, COL_BIN, "Binary (N=2)"),
        (b21, COL_21, "Bucketed (N=21)"),
        (b201, COL_201, "Dense bucketed (N=201)"),
    ]:
        pnl = np.array([r.lp_pnl for r in runs])
        ax.hist(pnl, bins=bins, alpha=0.55, color=color,
                label=f"{label}   mean {pnl.mean():+.1f}",
                edgecolor="white", linewidth=0.5)
        ax.axvline(pnl.mean(), color=color, linestyle="--", linewidth=1.3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline(-LP_BOUND, color="black", linewidth=0.6, linestyle=":")
    ax.text(-LP_BOUND + 15, ax.get_ylim()[1] * 0.85, r"  $-\alpha\cdot\ln N$",
            fontsize=9, color="#444")
    ax.set_xlabel(f"LP P&L at resolution (USD) · fee = {fee_bps} bps · equal bound ${LP_BOUND:.0f}")
    ax.set_ylabel("episodes")
    ax.set_title("LP P&L distribution by outcome density (same capital at risk)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

def fig_nav_trajectory(bin_runs, b201, path):
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    def median_run(runs):
        pnl = np.array([r.lp_pnl for r in runs])
        return runs[np.argsort(pnl)[len(pnl)//2]]
    r_bin = median_run(bin_runs)
    r_201 = median_run(b201)
    t = np.arange(STEPS)
    ax.plot(t, r_bin.nav, color=COL_BIN, linewidth=1.4,
            label=f"Binary (N=2), terminal LP = {r_bin.lp_pnl:+.1f}")
    ax.plot(t, r_201.nav, color=COL_201, linewidth=1.4,
            label=f"Dense bucketed (N=201), terminal LP = {r_201.lp_pnl:+.1f}")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(-LP_BOUND, color="black", linewidth=0.6, linestyle=":")
    ax.set_xlabel("trade step  ·  truth clarifies left → right")
    ax.set_ylabel("LP NAV relative to seed (USD)")
    ax.set_title("Mark-to-market LP NAV, median-terminal episode")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

def fig_fee_sweep(path):
    fees_grid = [0, 25, 50, 100, 200, 400]
    bin_m, b21_m, b201_m = [], [], []
    for fee in fees_grid:
        b, c, d = monte_carlo(fee_bps=fee, n_runs=60)
        bin_m.append(np.mean([r.lp_pnl for r in b]))
        b21_m.append(np.mean([r.lp_pnl for r in c]))
        b201_m.append(np.mean([r.lp_pnl for r in d]))
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    ax.plot(fees_grid, bin_m, "-o", color=COL_BIN, label="Binary (N=2)")
    ax.plot(fees_grid, b21_m, "-o", color=COL_21, label="Bucketed (N=21)")
    ax.plot(fees_grid, b201_m, "-o", color=COL_201, label="Dense bucketed (N=201)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("fee rate (bps, symlog)")
    ax.set_ylabel("mean LP P&L over 120 episodes (USD)")
    ax.set_title("Break-even fee rate vs outcome density")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"fee_grid_bps": fees_grid, "binary": bin_m, "b21": b21_m, "b201": b201_m}

def fig_informed_capture(bin_runs, b21, b201, path):
    def capture(runs):
        tot = np.array([r.informed_recv + r.noise_recv for r in runs])
        inf = np.array([r.informed_recv for r in runs])
        return inf / np.maximum(tot, 1e-9)
    c_bin = capture(bin_runs); c_21 = capture(b21); c_201 = capture(b201)
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    bins = np.linspace(0, 1, 30)
    ax.hist(c_bin, bins=bins, alpha=0.55, color=COL_BIN,
            label=f"Binary (mean {c_bin.mean():.2f})", edgecolor="white", linewidth=0.5)
    ax.hist(c_21, bins=bins, alpha=0.55, color=COL_21,
            label=f"Bucketed N=21 (mean {c_21.mean():.2f})", edgecolor="white", linewidth=0.5)
    ax.hist(c_201, bins=bins, alpha=0.55, color=COL_201,
            label=f"Dense N=201 (mean {c_201.mean():.2f})", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("share of winner-side payout captured by informed traders")
    ax.set_ylabel("episodes")
    ax.set_title("Informed-trader edge capture — higher = LPs bleeding to information")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

def fig_theoretical_bound(path):
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    Ns = np.arange(2, 1001)
    alpha_ill = 100
    ax.plot(Ns, alpha_ill * np.log(Ns), color="#222", linewidth=1.6,
            label=r"$\alpha\cdot\ln(N)$   ($\alpha=100$)")
    ax.set_xscale("log")
    ax.set_xlabel("N  (outcome count)")
    ax.set_ylabel("USD")
    ax.set_title(r"LMSR's bounded LP loss grows only logarithmically in $N$")
    for N in [2, 21, 201, 1001]:
        y = alpha_ill * np.log(N)
        ax.scatter([N], [y], color="black", zorder=5, s=20)
        ax.annotate(f"N={N}\n{y:.0f}", (N, y), xytext=(6, -14),
                    textcoords="offset points", fontsize=9)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

def fig_informed_frac_sweep(path):
    frac_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    bin_m, b21_m, b201_m = [], [], []
    for f in frac_grid:
        seeds = np.arange(50) * 7919 + 17
        br = [run_binary(ALPHA_BIN, 50, STEPS, f, BIN_P_TRUE_FINAL,
                         BELIEF_SIGMA_BIN, STEP_BUDGET, s) for s in seeds]
        cr = [run_bucketed(ALPHA_21, 50, STEPS, f, N_21, CENTER_21, TSIGMA_21,
                           1.2, STEP_BUDGET, s) for s in seeds]
        dr = [run_bucketed(ALPHA_201, 50, STEPS, f, N_201, CENTER_201, TSIGMA_201,
                           CENTER_NOISE_INIT, STEP_BUDGET, s) for s in seeds]
        bin_m.append(np.mean([r.lp_pnl for r in br]))
        b21_m.append(np.mean([r.lp_pnl for r in cr]))
        b201_m.append(np.mean([r.lp_pnl for r in dr]))
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    ax.plot(frac_grid, bin_m, "-o", color=COL_BIN, label="Binary (N=2)")
    ax.plot(frac_grid, b21_m, "-o", color=COL_21, label="Bucketed (N=21)")
    ax.plot(frac_grid, b201_m, "-o", color=COL_201, label="Dense (N=201)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("informed-trader fraction of flow")
    ax.set_ylabel("mean LP P&L at 50 bps fee (USD)")
    ax.set_title("Adverse-selection sensitivity")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"informed_frac": frac_grid, "binary": bin_m, "b21": b21_m, "b201": b201_m}

def fig_truth_sigma_sweep(path):
    """
    Core plot for the thesis: LP P&L vs intrinsic truth variance (σ_truth).
    σ_truth = 0 ⇒ deterministic truth ⇒ both structures realize full bound.
    σ_truth > 0 ⇒ continuous outcome ⇒ dispersion kicks in for dense bucketed.
    """
    sigma_grid = np.array([0.5, 2.0, 4.0, 8.0, 16.0, 24.0])
    bin_m, b21_m, b201_m = [], [], []
    seeds = np.arange(60) * 7919 + 17
    for sigma in sigma_grid:
        # Translate σ_truth into an equivalent binary threshold probability.
        # We pick threshold at center - 0.5·σ so that for increasing σ, p
        # stays in a moderately-confident range.
        p_bin = binary_truth_prob(CENTER_201, float(sigma),
                                  threshold=int(CENTER_201 - 0.5 * sigma),
                                  n=N_201)
        # Scale coarse bucket sigma proportionally (N=21 domain is ~1/10 of N=201)
        sigma_21 = max(0.5, sigma * N_21 / N_201)
        br = [run_binary(ALPHA_BIN, 50, STEPS, INFORMED, p_bin,
                         BELIEF_SIGMA_BIN, STEP_BUDGET, s) for s in seeds]
        cr = [run_bucketed(ALPHA_21, 50, STEPS, INFORMED, N_21, CENTER_21,
                           sigma_21, 1.2, STEP_BUDGET, s) for s in seeds]
        dr = [run_bucketed(ALPHA_201, 50, STEPS, INFORMED, N_201, CENTER_201,
                           float(sigma), CENTER_NOISE_INIT, STEP_BUDGET, s) for s in seeds]
        bin_m.append(np.mean([r.lp_pnl for r in br]))
        b21_m.append(np.mean([r.lp_pnl for r in cr]))
        b201_m.append(np.mean([r.lp_pnl for r in dr]))
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ax.plot(sigma_grid, bin_m, "-o", color=COL_BIN, label="Binary (N=2)")
    ax.plot(sigma_grid, b21_m, "-o", color=COL_21, label="Bucketed (N=21)")
    ax.plot(sigma_grid, b201_m, "-o", color=COL_201, label="Dense bucketed (N=201)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(-LP_BOUND, color="black", linewidth=0.6, linestyle=":")
    ax.set_xlabel("intrinsic truth-distribution width σ (buckets, N=201 frame)")
    ax.set_ylabel("mean LP P&L over 120 episodes (USD)")
    ax.set_title("Dispersion dividend — LP P&L vs intrinsic outcome variance")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"sigma_grid": sigma_grid.tolist(), "binary": bin_m,
            "b21": b21_m, "b201": b201_m}

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Parameters:")
    print(f"  LP_BOUND = α·ln(N) = {LP_BOUND} USD  (equal across markets)")
    print(f"  α_bin   = {ALPHA_BIN:.2f}")
    print(f"  α_21    = {ALPHA_21:.2f}")
    print(f"  α_201   = {ALPHA_201:.2f}")
    print(f"  per-step trader budget = ${STEP_BUDGET} × {STEPS} steps = ${STEP_BUDGET*STEPS:.0f} total")
    print(f"  informed fraction      = {INFORMED}")
    print(f"  truth σ (N=201 frame)  = {TSIGMA_201} buckets")
    print(f"  binary equivalent p*   = {BIN_P_TRUE_FINAL}")
    print()

    print("Main MC @ 50 bps ...")
    b, c, d = monte_carlo(fee_bps=50)
    summary = [
        summarize("binary_lmsr_N2", 2, ALPHA_BIN, b),
        summarize("bucketed_lmsr_N21", N_21, ALPHA_21, c),
        summarize("bucketed_lmsr_N201", N_201, ALPHA_201, d),
    ]
    (DATA_DIR / "summary_50bps.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        print(f"\n  {s['market']}:")
        for k, v in s.items():
            if k == "market": continue
            if isinstance(v, float):
                print(f"    {k:26s} = {v:10.3f}")
            else:
                print(f"    {k:26s} = {v}")

    print("\nFig 1: P&L distributions ...")
    fig_pnl_distributions(b, c, d, 50, FIG_DIR / "01_pnl_distribution.png")
    print("Fig 2: NAV trajectory ...")
    fig_nav_trajectory(b, d, FIG_DIR / "02_nav_trajectory.png")
    print("Fig 3: Informed capture ...")
    fig_informed_capture(b, c, d, FIG_DIR / "03_informed_capture.png")
    print("Fig 4: Fee break-even ...")
    fee_data = fig_fee_sweep(FIG_DIR / "04_fee_break_even.png")
    (DATA_DIR / "fee_sweep.json").write_text(json.dumps(fee_data, indent=2))
    print("Fig 5: α·ln(N) bound ...")
    fig_theoretical_bound(FIG_DIR / "05_ln_n_bound.png")
    print("Fig 6: Informed fraction sensitivity ...")
    fd = fig_informed_frac_sweep(FIG_DIR / "06_informed_fraction.png")
    (DATA_DIR / "informed_frac.json").write_text(json.dumps(fd, indent=2))
    print("Fig 7 (key): σ_truth sweep — dispersion dividend ...")
    sd = fig_truth_sigma_sweep(FIG_DIR / "07_truth_sigma.png")
    (DATA_DIR / "truth_sigma.json").write_text(json.dumps(sd, indent=2))

    print(f"\nArtifacts:\n  {FIG_DIR}\n  {DATA_DIR}")

if __name__ == "__main__":
    main()
