"""
BTC-specific LMSR simulation with on-chain solvency check modeled explicitly.

Four scenarios:
  A. Binary (1-day):      "Will BTC close above $76.5K?"
  B. Coarse (1-day):      21 buckets × $100, range $75K-$77.1K
  C. Dense-short (1-day): 201 buckets × $10, range $75K-$77K
  D. Dense-long (30-day): 201 buckets × $50, range $73K-$83.05K

Modeling details:
  - Uniform seeding: x = seed / N shares per bucket at start
  - Pool starts at seed amount
  - Every trade checks solvency: max(q_i after) ≤ pool_balance after
  - If solvency would be violated, trade is scaled down to the largest
    solvency-preserving size (mirrors on-chain _validateRangeSolvency)
  - LP P&L at resolution = pool - (q_winner - x_initial) - seed
    where (q_winner - x_initial) is traders' winning-side claim on the pool

Truth is a gaussian around spot:
  - 1-day:  σ = $1,000  (~1.3% daily vol)
  - 30-day: σ = $8,000  (~10.5% monthly vol)

All four markets calibrated so α·ln(N) = $1,000 (same max theoretical bound).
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
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})

# ─── LMSR math ───────────────────────────────────────────────────────────────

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

# ─── Solvency-aware trade sizing ─────────────────────────────────────────────

def scale_trade(q, dq_dir, alpha, budget, pool):
    """
    Scale dq_dir such that:
      (1) LMSR cost ≤ budget
      (2) max(q + s·dq_dir) ≤ pool + cost (solvency, mirrors contract)
    Returns the largest s satisfying both, and the resulting cost.
    Solvency violations get silently capped, just like a trader doing binary
    search until their tx stops reverting.
    """
    if np.allclose(dq_dir, 0) or budget <= 0:
        return np.zeros_like(q), 0.0

    # Bracket: linear estimate on budget
    p = lmsr_prices(q, alpha)
    marg = float(np.dot(p, dq_dir))
    if marg <= 1e-12:
        return np.zeros_like(q), 0.0
    s0 = budget / marg
    lo, hi = 0.0, s0 * 2.0

    # Expand hi until both constraints are comfortably violated at hi
    for _ in range(12):
        trial_cost = buy_cost(q, dq_dir * hi, alpha)
        trial_max_q = (q + dq_dir * hi).max()
        if trial_cost > budget or trial_max_q > pool + trial_cost:
            break
        hi *= 2
    # Bisect for largest s that respects BOTH constraints
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        cost = buy_cost(q, dq_dir * mid, alpha)
        max_q = (q + dq_dir * mid).max()
        if cost > budget or max_q > pool + cost:
            hi = mid
        else:
            lo = mid
    dq = dq_dir * lo
    return dq, buy_cost(q, dq, alpha)

# ─── Traders ─────────────────────────────────────────────────────────────────

def informed_binary(q, alpha, p_true, sigma, budget, pool, rng):
    belief = float(np.clip(p_true + rng.normal(0, sigma), 0.02, 0.98))
    p = lmsr_prices(q, alpha)[1]
    if abs(belief - p) < 1e-3:
        return np.zeros(2), 0.0
    dir_vec = np.array([1.0, 0.0]) if belief < p else np.array([0.0, 1.0])
    return scale_trade(q, dir_vec, alpha, budget, pool)

def noise_binary(q, alpha, budget, pool, rng):
    outcome = int(rng.integers(0, 2))
    dir_vec = np.zeros(2); dir_vec[outcome] = 1.0
    return scale_trade(q, dir_vec, alpha, budget, pool)

def informed_bucketed(q, alpha, truth_dist, sigma_center, budget, pool, rng):
    n = len(q)
    mean_t = float(np.dot(np.arange(n), truth_dist))
    var_t = float(np.dot((np.arange(n) - mean_t) ** 2, truth_dist))
    sigma_t = max(np.sqrt(var_t), 0.5)
    obs_center = mean_t + rng.normal(0, sigma_center)
    x = np.arange(n)
    d = (x - obs_center) / sigma_t
    belief = np.exp(-0.5 * d * d)
    belief = belief / belief.sum()
    p = lmsr_prices(q, alpha)
    edge = np.maximum(belief - p, 0.0)
    if edge.sum() < 1e-9:
        return np.zeros_like(q), 0.0
    dir_vec = edge / edge.sum()
    return scale_trade(q, dir_vec, alpha, budget, pool)

def noise_bucketed(q, alpha, budget, pool, rng):
    n = len(q)
    k = int(rng.integers(1, max(2, n // 20)))
    idx = rng.choice(n, size=k, replace=False)
    dir_vec = np.zeros_like(q)
    dir_vec[idx] = rng.uniform(0.5, 1.5, size=k)
    return scale_trade(q, dir_vec, alpha, budget, pool)

# ─── Truth ───────────────────────────────────────────────────────────────────

def bucketed_truth_dist(n, center, sigma):
    x = np.arange(n)
    d = (x - center) / max(sigma, 0.3)
    w = np.exp(-0.5 * d * d)
    return w / w.sum()

def sample_winner(dist, rng):
    return int(rng.choice(len(dist), p=dist))

# ─── Simulation: solvency-aware runs ─────────────────────────────────────────

@dataclass
class Run:
    lp_pnl: float
    fees: float
    subsidy_realized: float
    winner: int
    final_q: np.ndarray
    n_solvency_blocks: int    # how often the solvency check bound the trade
    n_trades_attempted: int

def run_binary(alpha, fee_bps, steps, informed_frac, p_true_final,
               sigma_belief, step_budget, seed, seed_amount):
    rng = np.random.default_rng(seed)
    N = 2
    x = seed_amount / N
    q = np.array([x, x])
    pool = seed_amount
    fees = 0.0
    n_blocks = 0
    n_attempts = 0

    for t in range(steps):
        clarity = (t + 1) / steps
        p_true_t = 0.5 + (p_true_final - 0.5) * clarity
        sigma_t = sigma_belief * (1.3 - 0.6 * clarity)
        is_inf = rng.random() < informed_frac

        if is_inf:
            dq, cost = informed_binary(q, alpha, p_true_t, sigma_t, step_budget, pool, rng)
        else:
            dq, cost = noise_binary(q, alpha, step_budget, pool, rng)

        # Count whether solvency was the binding constraint
        n_attempts += 1
        # Compare against what an unconstrained (no-solvency) budget-only trade would cost
        if cost < step_budget * 0.95:
            n_blocks += 1  # solvency capped the trade below the full budget

        if cost > 1e-9:
            fee = cost * fee_bps / 10000
            q = q + dq
            pool += cost
            fees += fee

    winner = 1 if rng.random() < p_true_final else 0
    # Trader side at resolution owns q[winner] - x (LP keeps its x seed shares)
    trader_claim = q[winner] - x
    lp_pnl = (pool - trader_claim) - seed_amount + fees
    subsidy = trader_claim - (pool - seed_amount)
    return Run(lp_pnl=lp_pnl, fees=fees, subsidy_realized=subsidy,
               winner=winner, final_q=q.copy(),
               n_solvency_blocks=n_blocks, n_trades_attempted=n_attempts)

def run_bucketed(alpha, fee_bps, steps, informed_frac, N, center_bucket,
                 sigma_truth, sigma_center_init, step_budget, seed, seed_amount):
    rng = np.random.default_rng(seed)
    x = seed_amount / N
    q = np.full(N, x)
    pool = seed_amount
    fees = 0.0
    n_blocks = 0
    n_attempts = 0

    truth = bucketed_truth_dist(N, center_bucket, sigma_truth)

    for t in range(steps):
        clarity = (t + 1) / steps
        sigma_c = sigma_center_init * (1.3 - 0.6 * clarity)
        is_inf = rng.random() < informed_frac

        if is_inf:
            dq, cost = informed_bucketed(q, alpha, truth, sigma_c, step_budget, pool, rng)
        else:
            dq, cost = noise_bucketed(q, alpha, step_budget, pool, rng)

        n_attempts += 1
        if cost < step_budget * 0.95:
            n_blocks += 1

        if cost > 1e-9:
            fee = cost * fee_bps / 10000
            q = q + dq
            pool += cost
            fees += fee

    winner = sample_winner(truth, rng)
    trader_claim = q[winner] - x
    lp_pnl = (pool - trader_claim) - seed_amount + fees
    subsidy = trader_claim - (pool - seed_amount)
    return Run(lp_pnl=lp_pnl, fees=fees, subsidy_realized=subsidy,
               winner=winner, final_q=q.copy(),
               n_solvency_blocks=n_blocks, n_trades_attempted=n_attempts)

# ─── Scenarios ──────────────────────────────────────────────────────────────

LP_BOUND = 1000.0
STEPS = 300
INFORMED = 0.5
STEP_BUDGET = 6.0
N_RUNS = 200
FEE_BPS = 50

def alpha_for(bound, n):
    return bound / np.log(n)

SPOT = 76_000
VOL_1D = 1_000
VOL_30D = 8_000

SCENARIO_A = dict(
    name="A. Binary 1-day\n'Will BTC close above $76.5K?'",
    type="binary", N=2, alpha=alpha_for(LP_BOUND, 2),
    # P[X > 76500 | N(76000, 1000)] = 1 - Φ(0.5) ≈ 0.309
    p_true=1 - 0.6915,
    sigma_belief=0.08,
)

SCENARIO_B = dict(
    name="B. Coarse 1-day\n21 buckets × $100, range $75K-$77K",
    type="bucketed", N=21, alpha=alpha_for(LP_BOUND, 21),
    center_bucket=10, sigma_truth=10.0, sigma_center_init=1.2,
)

SCENARIO_C = dict(
    name="C. Dense-short 1-day\n201 buckets × $10, range $75K-$77K",
    type="bucketed", N=201, alpha=alpha_for(LP_BOUND, 201),
    center_bucket=100, sigma_truth=100.0, sigma_center_init=5.0,
)

SCENARIO_D = dict(
    name="D. Dense-long 30-day\n201 buckets × $50, range $73K-$83K",
    type="bucketed", N=201, alpha=alpha_for(LP_BOUND, 201),
    center_bucket=100, sigma_truth=160.0, sigma_center_init=8.0,
)

SCENARIOS = [SCENARIO_A, SCENARIO_B, SCENARIO_C, SCENARIO_D]

def compute_entropy_ratio(s):
    if s["type"] == "binary":
        p = s["p_true"]
        H = -(p * np.log(p) + (1 - p) * np.log(1 - p))
        return H / np.log(2)
    dist = bucketed_truth_dist(s["N"], s["center_bucket"], s["sigma_truth"])
    H = -np.sum(dist * np.log(np.maximum(dist, 1e-12)))
    return H / np.log(s["N"])

def run_scenario(s, seed_amount):
    seeds = np.arange(N_RUNS) * 7919 + 17
    runs = []
    for sd in seeds:
        if s["type"] == "binary":
            r = run_binary(s["alpha"], FEE_BPS, STEPS, INFORMED, s["p_true"],
                           s["sigma_belief"], STEP_BUDGET, sd, seed_amount)
        else:
            r = run_bucketed(s["alpha"], FEE_BPS, STEPS, INFORMED, s["N"],
                             s["center_bucket"], s["sigma_truth"],
                             s["sigma_center_init"], STEP_BUDGET, sd, seed_amount)
        runs.append(r)
    return runs

def summarize(s, runs, seed_amount):
    pnl = np.array([r.lp_pnl for r in runs])
    fees = np.array([r.fees for r in runs])
    subs = np.array([r.subsidy_realized for r in runs])
    blocks = np.array([r.n_solvency_blocks for r in runs])
    attempts = np.array([r.n_trades_attempted for r in runs])
    alpha = s["alpha"]
    bound = alpha * np.log(s["N"])
    ratio = compute_entropy_ratio(s)
    return {
        "scenario": s["name"].replace("\n", " · "),
        "N": s["N"], "alpha": float(alpha),
        "seed_amount": seed_amount,
        "theoretical_bound_alpha_ln_N": float(bound),
        "solvency_max_loss_seed_times_N_minus_1_over_N": float(seed_amount * (s["N"]-1)/s["N"]),
        "H_truth_over_lnN": float(ratio),
        "pnl_mean": float(pnl.mean()),
        "pnl_std": float(pnl.std()),
        "pnl_p05": float(np.percentile(pnl, 5)),
        "pnl_p95": float(np.percentile(pnl, 95)),
        "subsidy_realized_mean": float(subs.mean()),
        "fees_mean": float(fees.mean()),
        "lp_win_rate": float((pnl > 0).mean()),
        "pct_trades_hit_solvency": float(blocks.sum() / max(attempts.sum(), 1)),
        "break_even_volume_usd": float(subs.mean() / (FEE_BPS / 10000)),
    }

# ─── Plots ───────────────────────────────────────────────────────────────────

COL = ["#b63a2e", "#d88a2b", "#6ba4c9", "#2e7d6b"]

def fig_distributions(all_runs, summaries):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    all_pnls = np.concatenate([[r.lp_pnl for r in all_runs[s["name"]]] for s in SCENARIOS])
    edges = np.linspace(all_pnls.min() - 30, all_pnls.max() + 30, 60)
    for s, c in zip(SCENARIOS, COL):
        pnl = np.array([r.lp_pnl for r in all_runs[s["name"]]])
        short = s["name"].split("\n")[0]
        ax.hist(pnl, bins=edges, alpha=0.55, color=c,
                label=f"{short}   mean {pnl.mean():+.0f}",
                edgecolor="white", linewidth=0.5)
        ax.axvline(pnl.mean(), color=c, linestyle="--", linewidth=1.2)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_xlabel(f"LP P&L at resolution (USD) · fee = {FEE_BPS} bps · equal bound ${LP_BOUND:.0f}")
    ax.set_ylabel("episodes")
    ax.set_title("BTC scenarios: LP P&L distribution by market structure")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "btc_scenarios.png")
    plt.close(fig)

def fig_bars(summaries):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    names = ["A\nBinary\n1-day", "B\nCoarse\n1-day", "C\nDense-short\n1-day", "D\nDense-long\n30-day"]
    means = [s["pnl_mean"] for s in summaries]
    subs = [s["subsidy_realized_mean"] for s in summaries]
    solv = [s["pct_trades_hit_solvency"] * 100 for s in summaries]

    x = np.arange(len(names))

    # --- Panel 1: LP P&L
    lo, hi = min(means), max(means)
    pad = (hi - lo) * 0.30
    axes[0].bar(x, means, color=COL, alpha=0.85)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=9)
    axes[0].set_ylabel("Mean LP P&L (USD)")
    axes[0].set_title("LP P&L per resolution (50 bps fee)")
    axes[0].set_ylim(lo - pad, hi + pad)
    for i, m in enumerate(means):
        offset = (hi - lo) * 0.05
        if m >= 0:
            axes[0].text(i, m + offset, f"{m:+.0f}", ha="center", va="bottom", fontsize=9)
        else:
            axes[0].text(i, m - offset, f"{m:+.0f}", ha="center", va="top", fontsize=9)

    # --- Panel 2: Subsidy
    lo, hi = min(subs), max(subs)
    pad = (hi - lo) * 0.30
    axes[1].bar(x, subs, color=COL, alpha=0.85)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=9)
    axes[1].set_ylabel("Subsidy paid by LP (USD)")
    axes[1].set_title("LMSR subsidy  ·  negative = LP collects")
    axes[1].set_ylim(lo - pad, hi + pad)
    for i, v in enumerate(subs):
        offset = (hi - lo) * 0.05
        if v >= 0:
            axes[1].text(i, v + offset, f"{v:+.0f}", ha="center", va="bottom", fontsize=9)
        else:
            axes[1].text(i, v - offset, f"{v:+.0f}", ha="center", va="top", fontsize=9)

    # --- Panel 3: Solvency binding
    hi_s = max(max(solv), 0.05)
    pad_s = hi_s * 0.30
    axes[2].bar(x, solv, color=COL, alpha=0.85)
    axes[2].set_xticks(x); axes[2].set_xticklabels(names, fontsize=9)
    axes[2].set_ylabel("% of trades capped by solvency")
    axes[2].set_title("How often solvency binds the trade")
    axes[2].set_ylim(0, hi_s + pad_s)
    for i, v in enumerate(solv):
        axes[2].text(i, v + hi_s * 0.05, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "btc_scenarios_bars.png")
    plt.close(fig)

# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    # Seed amount = LP bound. This is the minimum seed under the stricter solvency rule;
    # in practice you'd seed seed ≥ x + α·ln(N) for strict safety.
    SEED = LP_BOUND

    print(f"Parameters:")
    print(f"  Equal LP bound α·ln(N): ${LP_BOUND}")
    print(f"  Seed amount:            ${SEED} (uniform x=${SEED/max(1,1)}/bucket varies per N)")
    print(f"  Trader volume:          ${STEP_BUDGET * STEPS}")
    print(f"  Fee rate:               {FEE_BPS} bps")
    print(f"  Episodes per scenario:  {N_RUNS}")
    print()

    all_runs = {}
    summaries = []
    for s in SCENARIOS:
        print(f"Running {s['name'].splitlines()[0]}  (N={s['N']}, α=${s['alpha']:.1f}, "
              f"x=${SEED/s['N']:.1f}/bucket)")
        runs = run_scenario(s, SEED)
        all_runs[s["name"]] = runs
        summaries.append(summarize(s, runs, SEED))

    (DATA_DIR / "btc_scenarios.json").write_text(json.dumps(summaries, indent=2))

    print("\n" + "=" * 115)
    print(f"{'Scenario':<30} {'N':>4} {'H/lnN':>6} {'Subs':>8} {'LP P&L':>10} {'σ':>7} "
          f"{'BE Vol':>12} {'Win%':>6} {'Solv%':>7}")
    print("=" * 115)
    for s in summaries:
        name = s["scenario"].split("·")[0].strip()
        print(f"{name:<30} {s['N']:>4} {s['H_truth_over_lnN']:>6.2f} "
              f"{s['subsidy_realized_mean']:>8.1f} "
              f"{s['pnl_mean']:>+10.1f} {s['pnl_std']:>7.1f} "
              f"${s['break_even_volume_usd']:>10,.0f} "
              f"{s['lp_win_rate']*100:>5.1f}% "
              f"{s['pct_trades_hit_solvency']*100:>6.2f}%")

    fig_distributions(all_runs, summaries)
    fig_bars(summaries)
    print(f"\nArtifacts:")
    print(f"  {FIG_DIR}/btc_scenarios.png")
    print(f"  {FIG_DIR}/btc_scenarios_bars.png")
    print(f"  {DATA_DIR}/btc_scenarios.json")

if __name__ == "__main__":
    main()
