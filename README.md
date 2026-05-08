# Trader Performance vs Market Sentiment
### Primetrade.ai — Data Science Intern Assignment

## Setup

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
```

## How to Run

1. Place `fear_greed_index.csv` and `historical_data.csv` in the same folder as the notebook.
2. Launch Jupyter:
   ```bash
   jupyter notebook trader_sentiment_analysis.ipynb
   ```
3. Run all cells (Kernel → Restart & Run All).

Charts are saved as PNG files in the working directory.

---

## Methodology

- **Fear/Greed:** 2,644 daily records (2018–2025). Binary label: *Extreme Fear + Fear → Fear*; *Neutral + Greed + Extreme Greed → Greed*.
- **Trader data:** 211,224 rows, 32 unique Hyperliquid traders (2023–2025). IST timestamps parsed with `dayfirst=True`. Spot Dust Conversion events removed. Net PnL = `Closed PnL − Fee`. Aligned to Fear/Greed via inner join on calendar date.
- **Metrics:** Daily per-account aggregates (PnL, trade count, win rate, size, volume, long ratio), plus account-level stats and three manual segments.
- **Clustering:** K-Means (k=4) on six scaled features.
- **Model:** Gradient Boosting classifier predicting next-day account profitability.

---

## Key Findings (Real Data)

| Metric | Fear Days | Greed Days |
|---|---|---|
| Mean daily PnL | **$5,142** | $3,948 |
| Win rate | 36.5% | 36.7% |
| % Profitable account-days | 60.5% | **64.1%** |
| Long ratio (openings) | **63.8%** | 49.4% |
| Avg trades/day | **107** | 84 |
| Mann-Whitney p-value | **0.039 (significant)** | — |

**Insight 1:** Fear-day aggregate PnL is actually higher ($5,142 vs $3,948), driven by a few large winners — but the *median* and *% profitable days* are lower for Fear, meaning the typical trader does worse; outlier big wins skew the mean.

**Insight 2:** Traders are substantially more long-biased on Fear days (64% vs 49% long), suggesting contrarian positioning — buying dips — which works for skilled traders but increases drawdown for the rest.

**Insight 3:** Trade frequency spikes on Fear days (107 vs 84 avg trades/day), indicating heightened reactivity to volatility. High-frequency, lower-skill traders show the worst drawdowns under this behavior.

---

## Strategy Recommendations

**Strategy 1 — Sentiment-Gated Position Sizing:**  
Reduce per-trade size 30–40% on Fear days for large-size and frequent traders. Consistent/high-win-rate traders can maintain normal size but should reduce frequency.

**Strategy 2 — Contrarian Long Bias on Extreme Fear (Index < 20):**  
Only open longs when index < 20 AND prior-day PnL was positive (momentum confirmation). Avoid opening fresh shorts immediately after a Fear-day loss. The GBM model confirms the Fear/Greed index value and lagged PnL are the top two predictive features.
