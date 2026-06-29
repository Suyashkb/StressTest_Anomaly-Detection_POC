# Company-Specific Economic Stress Testing via Anomaly Detection

> A POC for learning company-level tolerance surfaces in joint macro-financial feature space, and querying economic breaking points through boundary extrapolation.

---

## Motivation

Traditional stress tests ask: *"What if GDP drops 3%?"* — a human-designed scenario applied uniformly across companies. This approach asks a different question: **at what economic coordinates does a specific company's operating profile become historically unprecedented?**

The core idea is to embed a company into a high-dimensional feature space — combining macroeconomic indicators with company-specific financials — learn the boundary of its "normal" operating region from historical data, and then sweep along individual economic axes to find where the company exits that region. The result is a company-specific, data-driven tolerance surface rather than a one-size-fits-all scenario.

---

## Conceptual Architecture

### Feature Space

Each quarter is a single data point in a joint feature vector:

```
point_t = [macro_features | company_financials | interaction_features]
```

**Macro features** (observable, span full real-number range):
- Unemployment rate
- CPI / inflation rate
- Federal Funds Rate
- 10Y-2Y Treasury spread (yield curve)
- Credit spreads (HY OAS)
- Real GDP growth (QoQ)
- PMI

**Company financial features**:
- Revenue growth (YoY)
- Operating margin
- Net profit margin
- Debt-to-equity ratio
- Interest coverage ratio
- Capex / Revenue
- Hiring rate (headcount change)
- Free cash flow margin

**Interaction / derived features**:
- Company revenue growth vs. GDP growth (relative performance)
- Interest coverage × Fed Funds Rate (debt sensitivity)
- Rolling 4Q correlations between company margin and unemployment

### Decision Boundary

A One-Class anomaly detector is trained **only on non-crisis quarters**, learning what "normal" looks like for this specific company. The boundary separates the normal operating manifold from anomalous territory.

The breaking point on any economic axis is found by fixing all other features at current values and sweeping that axis until the anomaly score crosses the threshold.

---

## Repository Structure

```
stress-test-poc/
│
├── data/
│   ├── macro/              # FRED pulls (unemployment, CPI, rates, etc.)
│   └── company/            # Simfin / EDGAR financials per company
│
├── notebooks/
│   ├── 01_data_pipeline.ipynb      # Pull and align macro + company data
│   ├── 02_feature_space.ipynb      # Build joint feature matrix, visualize
│   ├── 03_boundary_fitting.ipynb   # Train anomaly detector, validate on crises
│   ├── 04_breaking_points.ipynb    # Sweep axes, find tolerance limits
│   └── 05_stress_surface.ipynb     # 2D stress surface heatmaps
│
├── src/
│   ├── data_pull.py        # FRED and Simfin API wrappers
│   ├── features.py         # Feature construction and alignment
│   ├── model.py            # Anomaly detector training and scoring
│   └── sweep.py            # Axis sweep and breaking point queries
│
└── README.md
```

---

## Data Sources

| Source | What | Access |
|---|---|---|
| [FRED](https://fred.stlouisfed.org/) | All macro indicators | Free, API key from fred.stlouisfed.org |
| [Simfin](https://simfin.com/) | Quarterly company fundamentals | Free tier, API key from simfin.com |
| [Yahoo Finance](https://finance.yahoo.com/) | Market cap, stock price | Free, no key needed (`yfinance`) |
| [NBER](https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions) | Recession date labels | Free, copy manually |

### Setup

```bash
pip install fredapi simfin yfinance pandas numpy scikit-learn umap-learn plotly
```

```python
# fredapi
from fredapi import Fred
fred = Fred(api_key='YOUR_FRED_KEY')

# simfin
import simfin as sf
sf.set_api_key('YOUR_SIMFIN_KEY')
sf.set_data_dir('data/company/')
```

---

## Experiment Roadmap

### Experiment 1 — Feature Space Sanity Check

**Goal**: Verify that crisis quarters are visibly separable from normal quarters in your joint feature space before fitting any model.

**Steps**:
1. Pull macro data from FRED (2000–2024, quarterly)
2. Pull company financials from Simfin for your chosen companies
3. Align on quarter timestamps, forward-fill missing values
4. Label quarters as crisis / normal using NBER recession dates (add 2020 Q1-Q2 manually)
5. Run PCA → 2 components, plot colored by crisis label
6. Run UMAP → 2 components, same plot

**What success looks like**: Crisis quarters (2008 Q3-Q4, 2009 Q1-Q2, 2020 Q1-Q2) cluster away from normal quarters in at least one of the projections.

**If it fails**: Your feature set lacks discriminative signal. Add more interaction features or check for data alignment errors.

---

### Experiment 2 — Boundary Fitting and Crisis Recall

**Goal**: Train the anomaly detector on normal periods only, then verify it flags known crises.

**Steps**:
1. Split data: train on all non-recession quarters pre-2007, test on everything including 2008 and 2020
2. Train One-Class SVM and Isolation Forest separately
3. Score all quarters and plot anomaly score time series
4. Compute: what fraction of 2008/2020 recession quarters are flagged at your chosen threshold?

**Metrics to report**:
- Crisis recall @ threshold (what % of recession quarters are flagged)
- False positive rate on normal quarters
- Compare One-Class SVM vs. Isolation Forest

**What success looks like**: >70% crisis recall with <20% false positive rate on either model. If both models agree on a flagged quarter, that's a strong signal.

---

### Experiment 3 — Single-Axis Breaking Point Query

**Goal**: For a specific company, find the unemployment rate (and separately, the inflation rate) at which it exits its normal operating region.

**Steps**:
1. Take the most recent quarter's feature vector as the baseline
2. Sweep unemployment from 3% to 30% in 0.5% steps, holding all other features fixed
3. Score each point with your trained model
4. Plot: anomaly score vs. unemployment rate, mark the threshold crossing
5. Repeat for inflation rate, interest rates

**Key output**: A breaking point per axis, e.g.:
```
Ford (Q3 2024 baseline):
  Unemployment breaking point:  ~11.5%
  Inflation breaking point:     ~9.2%
  Fed Funds Rate breaking point: ~8.8%
```

**Compare across companies**: A defensive company (J&J) should have a higher breaking point than a cyclical (Ford). If it doesn't, debug your features.

---

### Experiment 4 — Two-Axis Stress Surface

**Goal**: Visualize the tolerance surface as a 2D heatmap over two economic axes simultaneously.

**Steps**:
1. Create a grid: unemployment (3%–25%) × inflation (0%–20%), 50×50 resolution
2. For each grid point, set macro features to those values, hold company features at baseline
3. Score every grid point with your model
4. Plot as a heatmap (anomaly score as color), overlay the threshold contour as a line
5. Mark the current economic position as a dot on the map

**What this shows**: The shape of the company's tolerance boundary in macro space — is it symmetric? Which direction is it most vulnerable? Where is the current economy relative to the boundary?

This is the most presentable output from the whole POC.

---

## Company Selection

Pick one from each category to make the comparison interesting:

| Type | Suggested | Ticker | Why |
|---|---|---|---|
| Cyclical | Ford Motor | F | High macro sensitivity, survived 2009 near-bankruptcy |
| Defensive | Johnson & Johnson | JNJ | Low cyclicality, good contrast baseline |
| Financial | JPMorgan Chase | JPM | Directly exposed to credit/rate cycles |

Start with just Ford for Experiments 1-3. Add J&J for comparison in Experiment 4.

---

## Known Limitations to Document

**Extrapolation uncertainty**: The boundary is learned from historical data. Sweeping unemployment to 25% is extrapolating far beyond training data density — the boundary location there is an educated extrapolation of learned correlations, not an empirical observation. Flag this explicitly in results.

**Correlation instability**: Correlations between macro and company features often change regime during crises (contagion, forced deleveraging). A model trained on normal-period correlations may misplace the boundary for novel crisis types.

**Sparse tail data**: Per company, you have at most 3-4 genuine crisis episodes in 25 years of quarterly data. The model is learning the normal manifold, not the crisis manifold — it cannot characterize what happens *after* the boundary is crossed.

**Quarterly granularity**: All signals here are quarterly. This is a strategic/credit risk tool, not a trading signal.

---

## Interpreting Results

| Anomaly Score | Interpretation |
|---|---|
| < 0.3 | Well within normal operating range |
| 0.3 – 0.6 | Elevated stress, monitor closely |
| 0.6 – 0.8 | Approaching historical extremes |
| > 0.8 | Beyond normal operating boundary — stress territory |

Thresholds should be calibrated per model and per company using the validation set (known crisis quarters).

---

## Extensions (Post-POC)

- **Uncertainty bands on breaking points**: Use bootstrap resampling of the training set to get confidence intervals on where each axis breaks
- **Sector-level hierarchical model**: Pool crisis-regime data across companies in the same sector to improve tail estimation
- **Multi-axis breaking point optimization**: Find the minimum-norm economic perturbation that crosses the boundary (worst-case direction in macro space)
- **Real-time dashboard**: Feed current FRED data automatically and track distance-to-boundary over time

---

## References

- Schölkopf et al. (2001) — Estimating the Support of a High-Dimensional Distribution (One-Class SVM foundation)
- Liu et al. (2008) — Isolation Forest
- Ruff et al. (2018) — Deep One-Class Classification (Deep SVDD)
- Federal Reserve DFAST Stress Testing Methodology (for comparison with standard approach)
- NBER Business Cycle Dating: https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions