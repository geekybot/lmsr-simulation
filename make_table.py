"""
Render every table in the article as a print-quality PNG.
Unified style: italic caption, gray header, color accent stripe per row,
thin row separators, horizontal lines above and below the data block.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

HERE = Path(__file__).parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "figure.dpi": 120,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "text.parse_math": False,
})

# Scenario-color palette, matches btc_scenarios_bars.png and btc_scenarios.png
COL_ACCENT = ["#b63a2e", "#d88a2b", "#6ba4c9", "#2e7d6b"]

def render_table(
    headers,
    rows,
    col_weights,
    col_align,
    caption,
    out_path,
    figsize=(11, 2.8),
    bold_cols=(0,),
    accents=None,
):
    """
    Generic table renderer.

    headers:      list[str]
    rows:         list[list[str]]
    col_weights:  relative widths of columns (len == len(headers))
    col_align:    "left" | "right" per column
    caption:      italic caption at top (str)
    out_path:     Path
    figsize:      (w, h) inches
    bold_cols:    tuple of column indices to bold
    accents:      optional list[str] of accent colors, one per data row.
                  Defaults to COL_ACCENT[:len(rows)].
    """
    if accents is None:
        accents = COL_ACCENT[: len(rows)]

    total_w = sum(col_weights)
    PAD = 0.04
    usable = 1.0 - 2 * PAD
    x_edges = [PAD]
    for w in col_weights:
        x_edges.append(x_edges[-1] + usable * w / total_w)

    n_rows = len(rows)
    n_lines = n_rows + 1
    row_h = 0.85 / n_lines
    top = 0.95

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header strip
    header_y = top
    ax.add_patch(patches.Rectangle(
        (PAD, header_y - row_h), usable, row_h,
        transform=ax.transAxes, facecolor="#f2f0ea", edgecolor="none", zorder=0,
    ))
    for i, h in enumerate(headers):
        xt = x_edges[i] + 0.01 if col_align[i] == "left" else x_edges[i + 1] - 0.01
        ha = "left" if col_align[i] == "left" else "right"
        ax.text(xt, header_y - row_h / 2, h,
                ha=ha, va="center", fontsize=11.5, weight="bold",
                transform=ax.transAxes)

    # Line below header
    ax.plot([PAD, PAD + usable], [header_y - row_h] * 2,
            transform=ax.transAxes, color="#111", linewidth=1.2)

    # Data rows
    for r, row in enumerate(rows):
        y = header_y - (r + 1) * row_h
        # Accent stripe on left edge
        ax.add_patch(patches.Rectangle(
            (PAD, y - row_h), 0.008, row_h,
            transform=ax.transAxes, facecolor=accents[r], edgecolor="none", zorder=1,
        ))
        for i, cell in enumerate(row):
            xt = x_edges[i] + (0.015 if i == 0 else 0.01) if col_align[i] == "left" else x_edges[i + 1] - 0.01
            ha = "left" if col_align[i] == "left" else "right"
            weight = "semibold" if i in bold_cols else "normal"
            ax.text(xt, y - row_h / 2, cell,
                    ha=ha, va="center", fontsize=10.5, weight=weight,
                    transform=ax.transAxes)
        if r < n_rows - 1:
            ax.plot([PAD, PAD + usable], [y - row_h] * 2,
                    transform=ax.transAxes, color="#dcd9d1", linewidth=0.6)

    # Bottom line
    bottom_y = header_y - n_lines * row_h
    ax.plot([PAD, PAD + usable], [bottom_y] * 2,
            transform=ax.transAxes, color="#111", linewidth=1.0)

    # Caption above
    ax.text(0.5, 0.98, caption,
            ha="center", va="top", fontsize=11, style="italic", color="#444",
            transform=ax.transAxes)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")

# ──────────────────────────────────────────────────────────────────────────
# Table 1: Four-scenario setup
# ──────────────────────────────────────────────────────────────────────────

TABLE_1_HEADERS = ["Scenario", "N", "Range", "Bucket width", "Horizon", "Equivalent question"]
TABLE_1_ROWS = [
    ["A. Binary",       "2",   "n/a",         "n/a",  "1-day",  "\"Will BTC close above $76.5K?\""],
    ["B. Coarse",       "21",  "$75K–$77K",   "$100", "1-day",  "\"Which $100 bucket does BTC land in?\""],
    ["C. Dense-short",  "201", "$75K–$77K",   "$10",  "1-day",  "\"Which $10 bucket does BTC land in?\""],
    ["D. Dense-long",   "201", "$73K–$83K",   "$50",  "30-day", "\"Which $50 bucket does BTC land in?\""],
]

# ──────────────────────────────────────────────────────────────────────────
# Table 2: Results (P&L, win rate, solvency binds)
# ──────────────────────────────────────────────────────────────────────────

TABLE_2_HEADERS = ["Scenario", "Mean LP P&L", "LP win rate", "Solvency binds"]
TABLE_2_ROWS = [
    ["A. Binary 1-day",       "−$66",  "33%", "0.33% of trades"],
    ["B. Coarse 1-day",       "+$35",  "50%", "0%"],
    ["C. Dense-short 1-day",  "+$55",  "59%", "0%"],
    ["D. Dense-long 30-day",  "+$57",  "60%", "0%"],
]

# ──────────────────────────────────────────────────────────────────────────
# Table 3: Entropy ratio and its meaning
# ──────────────────────────────────────────────────────────────────────────

TABLE_3_HEADERS = ["Scenario", "H / ln(N)", "What it means"]
TABLE_3_ROWS = [
    ["Binary",                  "0.89", "Truth is informationally rich relative to N=2. Informed traders extract subsidy."],
    ["Coarse / Dense 1-day",    "1.00", "Truth is as spread-out as the market. Nothing to extract."],
    ["Dense 30-day",            "1.00", "Same. Noise traders fund the LP via fees; informed flow has no edge to work with."],
]

# For table 3, rows group: Binary (red), Coarse+Dense 1-day (averaged - use orange/blue blend), Dense 30-day (green)
TABLE_3_ACCENTS = ["#b63a2e", "#8e97a0", "#2e7d6b"]  # gray middle for group-combined row

def main():
    render_table(
        headers=TABLE_1_HEADERS,
        rows=TABLE_1_ROWS,
        col_weights=[1.4, 0.5, 1.3, 1.0, 0.9, 3.2],
        col_align=["left", "right", "left", "right", "left", "left"],
        caption="Four LMSR market setups, calibrated to equal LP capital at risk (α·ln(N) = $1,000)",
        out_path=FIG_DIR / "btc_scenarios_table.png",
        figsize=(11, 2.8),
    )

    render_table(
        headers=TABLE_2_HEADERS,
        rows=TABLE_2_ROWS,
        col_weights=[2.2, 1.1, 1.0, 1.4],
        col_align=["left", "right", "right", "right"],
        caption="Mean LP P&L across 200 Monte Carlo episodes per scenario, 50 bps fee",
        out_path=FIG_DIR / "btc_results_table.png",
        figsize=(10, 2.5),
        bold_cols=(0, 1),
    )

    render_table(
        headers=TABLE_3_HEADERS,
        rows=TABLE_3_ROWS,
        col_weights=[1.6, 1.0, 5.0],
        col_align=["left", "right", "left"],
        caption="Entropy ratio H / ln(N): why binary bleeds and bucketed doesn't",
        out_path=FIG_DIR / "btc_entropy_table.png",
        figsize=(12, 2.2),
        bold_cols=(0, 1),
        accents=TABLE_3_ACCENTS,
    )

if __name__ == "__main__":
    main()
