# Anomaly Detection Stress Testing — Complete Reference

> A company-specific, data-driven approach to economic stress testing via one-class anomaly detection.

---

## Table of Contents

1. [Project Overview & Motivation](#1-project-overview--motivation)
2. [Feature Space Design](#2-feature-space-design)
3. [Data Pipeline Details](#3-data-pipeline-details)
4. [Model Mechanics — One-Class SVM](#4-model-mechanics--one-class-svm)
5. [Model Mechanics — Isolation Forest](#5-model-mechanics--isolation-forest)
6. [Dimensionality Reduction — PCA & UMAP](#6-dimensionality-reduction--pca--umap)
7. [Per-Experiment Deep Dive](#7-per-experiment-deep-dive)
8. [Axis Sweep Mathematics](#8-axis-sweep-mathematics)
9. [Stress Surface Interpretation](#9-stress-surface-interpretation)
10. [Known Limitations](#10-known-limitations)
11. [Score Interpretation Table](#11-score-interpretation-table)
12. [Kaggle-Specific Notes](#12-kaggle-specific-notes)
13. [Extensions Roadmap](#13-extensions-roadmap)
14. [References](#14-references)

---

## 1. Project Overview & Motivation

### The problem with traditional stress tests

The Federal Reserve's DFAST (Dodd-Frank Act Stress Test) applies a single macro scenario — e.g., "unemployment rises to 10%, GDP falls 4%" — uniformly across all institutions. This has two problems:

1. **One size fits none**: A pharmaceutical company and an auto manufacturer face fundamentally different stress profiles. Applying identical shocks treats them as structurally identical.
2. **Human-designed scenarios**: The scenario is constructed by economists before the test. It may miss the specific combination of macro variables that actually breaks a given company.

### What this project does differently

For a specific company, we ask: **"At what point in macro space does this company's operating profile become historically unprecedented?"**

The key insight is that each quarter is a point in a high-dimensional joint space:

```
point_t = [macro_features | company_financials | interaction_features]
```

A one-class anomaly detector learns what "normal" looks like for a specific company from its historical quarters. The decision boundary is the surface separating the company's historical normal operating region from everything outside it.

**Breaking point queries** then sweep individual economic axes to find where the company exits its normal region. The result is a company-specific, data-driven tolerance surface.

### How this differs from DFAST

| DFAST | This Approach |
|---|---|
| Uniform scenario applied to all | Company-specific boundary |
| Human-designed stress scenario | Data-driven boundary |
| Forward-looking model (loss forecasts) | Historical normality boundary |
| Designed for regulatory compliance | Designed for understanding risk topology |
| GDP + unemployment + house prices | Arbitrary macro feature set |

---

## 2. Feature Space Design

### 2.1 Macroeconomic Features

#### Unemployment Rate (`unemployment`)
- **FRED ID**: `UNRATE`
- **Units**: Percent (%)
- **Frequency**: Monthly → resampled to quarterly mean
- **Typical range**: 3.5% (2019 low) to 14.7% (2020 COVID peak)
- **Economic rationale**: The single best summary statistic for aggregate demand and consumer stress. For cyclical companies, revenue is directly correlated with employment. For financial companies, unemployment drives loan default rates.
- **2008 GFC behavior**: Rose from 4.7% (Q4 2007) to 9.9% (Q3 2009). Peaked at 10% in Q4 2009.
- **2020 COVID behavior**: Spiked from 3.5% (Q4 2019) to 14.7% (April 2020), then recovered to 6.7% by Q4 2020.

#### CPI YoY Inflation (`cpi_yoy`)
- **FRED ID**: `CPIAUCSL` (computed as 12-month % change)
- **Units**: Percent change year-over-year
- **Typical range**: -0.4% (2015) to 9.1% (June 2022)
- **Economic rationale**: High inflation erodes consumer purchasing power and compresses corporate margins (input costs rise faster than pricing power allows). It also triggers rate hikes, which affects debt service costs.
- **2008 GFC behavior**: CPI spiked to 5.6% in mid-2008 (commodity bubble), then crashed to -2% in mid-2009 as the recession collapsed demand.
- **2020 COVID behavior**: CPI initially fell to 0.1% in May 2020, then surged to 9.1% by June 2022 due to supply chain disruptions.

#### Federal Funds Rate (`fedfunds`)
- **FRED ID**: `FEDFUNDS`
- **Units**: Percent (%)
- **Typical range**: 0.08% (ZLB era 2009-2015, 2020-2022) to 5.33% (2023 peak)
- **Economic rationale**: Directly affects cost of capital for companies with floating-rate debt. For financial companies, it drives net interest margin. A rapidly rising Fed Funds Rate is one of the most reliable predictors of credit stress.
- **2008 GFC behavior**: Fed cut from 5.25% (2007) to 0-0.25% (December 2008) — an emergency 500bp cut.
- **2022-2023 cycle**: 0% to 5.33% in 18 months — fastest hiking cycle since the 1980s.

#### 10Y-2Y Treasury Spread (`yield_spread_10y2y`)
- **FRED ID**: `T10Y2Y`
- **Units**: Percent (percentage points)
- **Typical range**: -1.5% (inverted, recessionary signal) to +3% (steep curve, growth signal)
- **Economic rationale**: The yield curve inversion (10Y < 2Y) is one of the most reliable leading indicators of recession — it has preceded every U.S. recession since the 1960s with no false positives (typically 12-18 months leading). Banks profit from borrowing short and lending long; inversion compresses bank net interest margins.
- **2008 GFC**: Curve inverted in 2006Q1 through 2007Q1 (correctly predicted GFC).
- **2019-2023**: Inverted in 2019 (predicted COVID recession), re-inverted in 2022Q3 (predicted 2023 slowdown).

#### HY Credit Spread (`hy_credit_spread`)
- **FRED ID**: `BAMLH0A0HYM2` (ICE BofA US High Yield Index OAS)
- **Units**: Percentage points (basis points / 100)
- **Typical range**: 2.5% (tight, risk-on) to 21% (2008 peak crisis)
- **Economic rationale**: High-yield spreads reflect the aggregate credit risk premium demanded by investors for holding below-investment-grade debt. They spike dramatically in crises as credit markets seize. For companies with HY-rated debt (Ford at times had near-junk status), this directly affects refinancing costs.
- **2008 GFC behavior**: Spreads widened from 2.8% (2007) to 21.4% (December 2008). Companies couldn't refinance at any reasonable rate.
- **2020 COVID behavior**: Spiked from 3.4% to 10.8% in 6 weeks (fastest ever), then recovered as the Fed intervened.

#### Real GDP Growth (`gdp_growth`)
- **FRED ID**: `A191RL1Q225SBEA`
- **Units**: Annualized percent change (QoQ, seasonally adjusted)
- **Typical range**: -33% (Q2 2020 annualized) to +34% (Q3 2020 rebound)
- **Economic rationale**: The broadest measure of economic activity. Revenue growth for most companies tracks nominal GDP growth over the long run. Negative GDP growth formally defines recession (two consecutive negative quarters by common convention, though NBER uses a broader definition).
- **Note**: This series is already quarterly — no resampling needed.

#### Industrial Production Index QoQ (`indpro_qoq`)
- **FRED ID**: `INDPRO` (computed as quarterly % change)
- **Units**: Percent change QoQ
- **What it proxies**: Manufacturing and industrial activity — a leading indicator for cyclical companies, especially manufacturers like Ford.
- **Why not ISM PMI**: ISM PMI is not available on FRED for the full period without licensing. INDPRO is a reasonable proxy: it measures the actual output of industrial facilities rather than survey sentiment.
- **2008 GFC behavior**: Fell 18% from peak to trough — the largest drop since the Great Depression.

---

### 2.2 Company Financial Features

All derived from SimFin quarterly income statements, balance sheets, and cash flow statements.

#### Revenue Growth YoY (`revenue_growth_yoy`)
- **Formula**: `(Revenue_t / Revenue_{t-4}) - 1`, expressed as %
- **Uses 4 quarters back** (not 1 quarter) to compute year-over-year growth, eliminating seasonality
- **Economic rationale**: The most fundamental measure of a company's top-line trajectory. Negative revenue growth in a recession signals demand destruction. For cyclical companies, revenue can fall 20-40% in severe recessions (Ford revenue fell ~30% in 2009).
- **Key issue**: Raw quarter-over-quarter revenue is heavily seasonal for many companies; using 4-quarter lag removes this.

#### Operating Margin (`operating_margin`)
- **Formula**: `Operating Income / Revenue × 100`
- **Units**: Percent
- **Typical ranges**: Ford 3-8% | JNJ 20-30% | JPM (net interest margin equivalent) 30-50%
- **Economic rationale**: Captures how efficiently a company converts revenue to profit before interest and taxes. In recessions, margins compress due to (a) fixed costs become larger as % of lower revenue, (b) pricing power weakens, (c) input costs may remain elevated.

#### Net Profit Margin (`net_margin`)
- **Formula**: `Net Income / Revenue × 100`
- **Units**: Percent
- **Note**: Can go deeply negative in severe downturns (Ford was -36% margin in 2008-09).
- **Clip behavior**: We do NOT clip this — extreme negative margins are meaningful signals.

#### Debt-to-Equity Ratio (`debt_to_equity`)
- **Formula**: `Total Debt / Total Equity` (Total Debt = Long-term Debt + Short-term Debt)
- **Units**: Ratio (unitless)
- **Caution**: Financial companies (JPM) have asset-heavy balance sheets — their D/E can be 10-15x by nature of fractional reserve banking. Compare only within sector.
- **Economic rationale**: Highly leveraged companies are more vulnerable to rising interest rates (higher interest expense as % of earnings) and credit market tightening (harder to refinance).

#### Interest Coverage Ratio (`interest_coverage`)
- **Formula**: `Operating Income / Interest Expense`
- **Clipped**: to [-50, 50] to prevent extreme values from distorting the model
- **Red flags**: Coverage < 1.5x is considered distressed. Coverage < 1.0x means the company cannot pay interest from operating income alone.
- **2008 GFC**: Ford's interest coverage ratio went to ~0.3x in 2009 — dangerously low. This is why Ford required government emergency credit support.

#### Capex to Revenue (`capex_to_revenue`)
- **Formula**: `Capital Expenditures / Revenue × 100`
- **Units**: Percent
- **Economic rationale**: Companies cut capex sharply in downturns as a cash conservation measure. A falling capex/revenue ratio during a downturn can signal defensive posture. Heavy capex industries (automotive, semiconductors) are more vulnerable during tightening credit conditions.

#### Free Cash Flow Margin (`fcf_margin`)
- **Formula**: `(Operating Cash Flow - Capex) / Revenue × 100`
- **Units**: Percent
- **Why FCF matters**: Unlike net income (which can be manipulated by accounting choices), free cash flow represents cash actually generated. A company with positive FCF can service debt and weather downturns even if reporting losses.

---

### 2.3 Interaction Features

These features are not directly available in any data source — they are computed from existing features to capture cross-dimensional stress dynamics.

#### Relative Revenue vs GDP (`rel_revenue_vs_gdp`)
- **Formula**: `revenue_growth_yoy - gdp_growth`
- **What it captures**: Whether the company is outperforming or underperforming the broader economy. During recessions, cyclical companies typically underperform GDP (their revenue falls more than aggregate output). A large negative value suggests company-specific stress beyond the macro environment.
- **Interpretation**: 
  - Positive value → company growing faster than economy (competitive gain)
  - Negative value → company losing market share or more exposed than average

#### Debt-Rate Sensitivity (`debt_rate_sensitivity`)
- **Formula**: `debt_to_equity × fedfunds`
- **What it captures**: The interaction between leverage and the interest rate environment. A highly leveraged company with high rates faces compounding pressure — not just from the leverage itself, but from the cost of carrying that leverage. This feature spikes when both D/E is high AND rates are high simultaneously.
- **Historical behavior**: This feature was near-zero in 2009-2015 (high leverage but near-zero rates), then rose sharply in 2022-2023 as leveraged companies faced the first rate hikes in a decade.

#### Rolling Margin-Unemployment Correlation (`rolling_margin_unemp_corr`)
- **Formula**: 4-quarter rolling Pearson correlation between `net_margin` and `unemployment`
- **What it captures**: Whether a company's profitability tends to be inversely correlated with unemployment (cyclical — bad when unemployment rises) or uncorrelated/positively correlated (defensive).
- **Note**: This feature requires 4 valid quarters to compute; the first 3-4 rows will be NaN.
- **Interpretation**: 
  - Negative rolling correlation → cyclical company (margins fall as unemployment rises)
  - Near-zero → company's margins decouple from labor market conditions
  - Positive → unusual; may indicate companies that benefit from economic distress (e.g., debt collectors, discount retailers)

---

## 3. Data Pipeline Details

### 3.1 FRED API Setup

```python
from fredapi import Fred
fred = Fred(api_key='YOUR_KEY')
```

- **Rate limits**: FRED free API allows ~120 requests per minute. We make 7 series requests — well within limits.
- **Authentication**: API key is free at https://fred.stlouisfed.org/docs/api/api_key.html. Register, verify email, generate key.
- **Data vintage**: FRED provides the most recent vintage of historical data. Economic data is often revised — unemployment estimates from 2008 that are available today may differ slightly from what was known in real-time. For this POC, vintage does not matter significantly.

### 3.2 Monthly → Quarterly Resampling

Most FRED series are monthly. We resample to quarterly using:

```python
series_quarterly = series_monthly.resample('QE').mean()
```

The `QE` frequency means **quarter-end** (e.g., March 31, June 30, September 30, December 31). Each quarter's value is the **mean** of the monthly observations within that quarter.

**Why mean and not last?**
- Mean is more robust — it smooths within-quarter volatility
- For the unemployment rate, the quarterly mean is the standard convention
- For the Fed Funds Rate, the quarterly mean represents the average rate environment the company faced

**Why quarter-end and not quarter-start?**
- Financial statements (SimFin) report for the quarter ending on a specific date
- Using QE ensures both FRED and SimFin data align to the same quarter label

**GDP exception**: `A191RL1Q225SBEA` is already quarterly — we use `.resample('QE').last()` to align the date index without averaging.

### 3.3 SimFin Free Tier

SimFin's free tier allows **bulk data downloads** for the US market. The Python library downloads the full dataset (all companies, all years) as a large CSV, which is then filtered by ticker.

```python
import simfin as sf
sf.set_api_key('YOUR_KEY')
sf.set_data_dir('./simfin_cache/')  # local cache location

income   = sf.load_income(variant='quarterly', market='us')    # ~100MB first download
balance  = sf.load_balance(variant='quarterly', market='us')
cashflow = sf.load_cashflow(variant='quarterly', market='us')
```

The downloaded data uses a **MultiIndex** `(Ticker, Report Date)`. To get a single company:

```python
ford_income = income.loc['F']  # returns DataFrame indexed by Report Date
```

**Free tier limitations**:
- Data may be 1-2 quarters behind the most recent reporting date
- Some smaller companies may have data gaps
- API rate limits apply if you use per-ticker endpoints (we avoid this by using bulk download)

### 3.4 NBER Recession Dates

The NBER Business Cycle Dating Committee officially determines recession start/end dates. These are not available via FRED API directly — they must be hardcoded from the NBER website.

**Official recession periods used in this POC:**

| Recession | NBER Peak | NBER Trough | Quarters Marked |
|---|---|---|---|
| 2001 Dot-com / 9-11 | March 2001 | November 2001 | 2001Q1 – 2001Q4 |
| 2008 Great Financial Crisis | December 2007 | June 2009 | 2007Q4 – 2009Q2 |
| 2020 COVID-19 | February 2020 | April 2020 | 2020Q1 – 2020Q2 |

**Note**: The 2020 recession is the shortest on record — technically just 2 months. However, both Q1 and Q2 2020 showed massive economic disruption (GDP fell -5% annualized in Q1 and -31% annualized in Q2). Including both quarters is appropriate.

**Quarters NOT marked as recession** (often asked about):
- 2022Q1-Q2: GDP was technically negative two consecutive quarters, but NBER did not declare a recession. Unemployment remained low and the labor market was strong. Not included.

### 3.5 Data Alignment: Quarter Period Index

Both macro and company data are converted to `pd.PeriodIndex(freq='Q')`. This ensures:
- `'2008Q3'` from FRED matches `'2008Q3'` from SimFin
- Merging with `.join()` works correctly without date-matching issues
- Period arithmetic works correctly (e.g., `period + 4` gives the same quarter one year later)

```python
macro.index  = pd.PeriodIndex(macro.index, freq='Q')
company.index = pd.PeriodIndex(company.index, freq='Q')
```

### 3.6 Forward-Fill Logic

We forward-fill missing values with `limit=2` (for macro) and `limit=1` (for company financials):

```python
macro_df = macro_df.ffill(limit=2)
```

**Why forward-fill?**
- Some FRED series have reporting lags (e.g., GDP revisions arrive 1-2 months after quarter-end)
- SimFin may have 1-2 missing quarters for a company (delayed filings)
- Forward-fill propagates the last known value, which is the best estimate given information available at the time

**Why limit=2 (2 quarters)?**
- Forward-filling indefinitely would give stale data high confidence
- 2 quarters (6 months) is the maximum plausible reporting lag for any series we use
- After 2 quarters of NaN, we drop the row — it indicates a real data gap, not just a lag

### 3.7 Data Quality Checks

After loading, verify:

1. **Date range continuity**: No quarter gaps in the index
2. **NaN rate per feature**: Should be < 10% after forward-fill
3. **Company financial consistency**: Revenue should be positive (negative revenue means a data error, not a loss)
4. **Interest coverage sanity**: Values beyond ±50 are likely data errors (SimFin occasionally has division anomalies)

---

## 4. Model Mechanics — One-Class SVM

### 4.1 Conceptual Goal

Train on normal data only. Learn a function that returns:
- **Positive score** → point is inside the normal region (support of the training distribution)
- **Negative score** → point is outside (anomalous)

### 4.2 Mathematical Formulation

The One-Class SVM (Schölkopf et al., 2001) maps data into a high-dimensional feature space via a kernel function φ, then finds the hyperplane that separates the origin from the data with maximum margin.

**Optimization problem:**

```
minimize:   ½||w||² + (1/νn) Σᵢ ξᵢ - ρ
subject to: ⟨w, φ(xᵢ)⟩ ≥ ρ - ξᵢ,   ξᵢ ≥ 0
```

Where:
- `w` is the normal vector of the hyperplane in feature space
- `ρ` is the offset (margin from origin)
- `ξᵢ` are slack variables allowing some points to be inside (soft margin)
- `ν ∈ (0, 1]` controls the trade-off (see below)

The **decision function** for a new point x:

```
f(x) = sign(Σᵢ αᵢ K(xᵢ, x) - ρ)
```

Where K is the kernel function and αᵢ are the dual variables from the optimization.

### 4.3 RBF Kernel

We use the Radial Basis Function (RBF) kernel:

```
K(x, y) = exp(-γ ||x - y||²)
```

**What this does**: Maps data points to an infinite-dimensional feature space where even non-linearly separable data can be linearly separated. Two points that are close in input space (small Euclidean distance) get a kernel value close to 1. Points far apart get a value close to 0.

**γ parameter** (`gamma='scale'`):
- `gamma='scale'` sets γ = 1 / (n_features × X.var()) — adapts to the data scale
- Smaller γ → smoother, wider decision boundary (more generalization)
- Larger γ → tighter boundary around training data (more memorization)
- We use `gamma='scale'` to avoid manual tuning

### 4.4 The ν Parameter

`nu` is the most important hyperparameter:

- **Upper bound on the fraction of training outliers**: At most ν of training points will be on the wrong side of the boundary
- **Lower bound on the fraction of support vectors**: At least ν of training points will be support vectors
- **Practical interpretation**: `nu=0.05` allows up to 5% of training points to be treated as outliers

**Choosing nu**:
- If your "normal" training set is very clean (no mislabeled crisis quarters), use `nu=0.01-0.05`
- If training data may contain some noisy/unusual quarters, use `nu=0.05-0.10`
- For this POC: we train on pre-2008 non-recession quarters, which should be relatively clean → `nu=0.05`

### 4.5 Score Normalization

The raw decision function output has no fixed scale. We normalize to [0, 1]:

```python
raw_scores = -ocsvm.decision_function(X_all)  # flip: positive = anomalous
scores_norm = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())
```

**Important**: This normalization is global (over all scored quarters). A score of 0.5 means the point is exactly at the midpoint between the most normal and most anomalous observed quarters — not necessarily at the decision boundary.

### 4.6 Why Only Train on Normal Data?

This is the core insight of one-class learning. We do NOT train on crisis data because:

1. **We have very few crisis samples** (8-10 recession quarters in 25 years)
2. **The crisis distribution is unknown** — we don't know what the "next crisis" will look like
3. **Learning the normal manifold is easier** — we have ~90 normal quarters vs ~10 crisis quarters

The model learns "what does a normal quarter look like for this company?" and flags anything that doesn't match.

### 4.7 Strengths and Weaknesses

| Strength | Weakness |
|---|---|
| Works in high-dimensional spaces | No probability output (just anomaly/normal) |
| Kernel can capture non-linear boundaries | Sensitive to feature scaling (must StandardScale) |
| Theoretically well-grounded | Slow to train on large datasets (O(n²) kernel matrix) |
| Nu parameter has clear interpretation | Harder to tune than IForest |
| Flexible boundary shapes | Decision boundary not interpretable |

---

## 5. Model Mechanics — Isolation Forest

### 5.1 Key Insight

Anomalies are **rare and different** — they can be isolated from normal points in fewer random partitioning steps. Normal points are dense and require many partitions to isolate.

### 5.2 Algorithm

1. Draw a random subsample of n_samples from the training data
2. Randomly select a feature f
3. Randomly select a split value v uniformly between the min and max of f in the subsample
4. Recurse until each point is isolated (in its own leaf) or a maximum depth is reached
5. Repeat 100-200 times to build an ensemble of isolation trees

**Path length h(x)**: The number of splits required to isolate point x in a given tree. Short path → anomaly. Long path → normal point (needs many splits to isolate from its neighbors).

### 5.3 Scoring Formula

The anomaly score for a point x with n training samples:

```
s(x, n) = 2^(-E[h(x)] / c(n))
```

Where:
- `E[h(x)]` = average path length across all trees in the ensemble
- `c(n)` = expected path length of an unsuccessful Binary Search Tree search = `2H(n-1) - (2(n-1)/n)`
- `H(i)` = the i-th harmonic number ≈ `ln(i) + 0.5772`

**Score interpretation**:
- `s → 1`: Short path = anomaly
- `s → 0.5`: Path length similar to expected = indeterminate
- `s → 0`: Long path = clearly normal

In our code, we use `-model.score_samples(X)` (sklearn returns negative anomaly scores, we flip them so high = anomalous).

### 5.4 Contamination Parameter

`contamination=0.05` tells sklearn:
- What fraction of the training set is expected to be anomalous
- Used to set the threshold for `.predict()` (not for `.score_samples()`)
- For our use case (pre-2008 clean normal quarters), contamination should be low (0.01-0.05)

**We use `score_samples()` directly rather than `predict()`** because we want continuous scores, not binary labels.

### 5.5 n_estimators

```python
IsolationForest(n_estimators=200)
```

- 100 trees is typically sufficient for score stability
- 200 trees gives smoother score landscapes (important for the 2D surface in exp4)
- Diminishing returns beyond 200 for most datasets this size

### 5.6 Advantages over One-Class SVM for This Use Case

- **Faster**: O(n log n) vs O(n²) for kernel SVM
- **No kernel selection needed**: Tree-based, non-parametric
- **More interpretable scores**: Path length has a clear geometric meaning
- **Handles mixed importance features**: Random feature selection is implicit feature importance estimation
- **Scales better**: Can handle more features without hyperparameter sensitivity

---

## 6. Dimensionality Reduction — PCA & UMAP

### 6.1 PCA (Principal Component Analysis)

**What it does**: Finds orthogonal linear combinations of features (principal components) that capture maximum variance.

**Algorithm**:
1. Center and scale the data (we use StandardScaler before PCA)
2. Compute the covariance matrix C = XᵀX / (n-1)
3. Eigendecompose: C = VΛVᵀ
4. Project: X_pca = XV where V is the matrix of eigenvectors (principal components)

**Key outputs**:
- **Explained variance ratio**: PC1 explains what fraction of total variance? Ideally PC1+PC2 > 50%
- **Loadings**: Which features contribute most to PC1? These are the dominant sources of variation.
- **2D scatter**: Projects all 15+ dimensional feature vectors into 2D for visual inspection

**What it preserves**: Linear structure. Global distances are approximately preserved.

**What it loses**: Non-linear structure. Two clusters that are non-linearly separable may appear merged in PCA space.

**Why crisis quarters might appear as outliers in PCA space**: 
If the first principal component captures the "economic stress" direction (high unemployment + wide spreads + negative GDP), then crisis quarters will project to extreme values on PC1. This is what we're testing in Experiment 1.

**Interpreting PCA loadings**:
```
PC1 Loading: unemployment = +0.45, hy_credit_spread = +0.40, gdp_growth = -0.38
```
This means PC1 is primarily an "economic stress" axis: high values = high unemployment + wide spreads + negative GDP. Crisis quarters score high on PC1.

### 6.2 UMAP (Uniform Manifold Approximation and Projection)

**What it does**: Non-linear dimensionality reduction that preserves local neighborhood structure. Unlike PCA, UMAP can "unfold" complex manifolds.

**Core math** (simplified):
1. Compute k-nearest neighbors in high-dimensional space (k = n_neighbors = 15 by default)
2. Construct a fuzzy simplicial set (a topological representation of the data's structure)
3. Optimize a 2D embedding by minimizing the cross-entropy between the high-D fuzzy sets and their 2D counterparts

**n_neighbors parameter**:
- Controls how much local vs global structure is preserved
- Smaller → focuses on local cluster structure
- Larger → preserves more global relationships
- Default 15 is appropriate for our dataset size (~100 quarters)

**min_dist parameter**:
- Controls how tightly packed points are in the 2D embedding
- Smaller (0.0-0.1) → tighter clusters, more visible separation
- Larger (0.5-1.0) → more uniformly distributed
- We use 0.1 to make cluster structure visible

**What UMAP preserves vs distorts**:
- ✅ Preserves: local neighborhood relationships, cluster membership
- ❌ Distorts: global distances (two clusters being "far apart" in UMAP doesn't mean they're far in original space)
- ❌ Distorts: absolute positions (UMAP embedding orientation is arbitrary)

**Why crisis quarters cluster in UMAP**:
The 2008 GFC and 2020 COVID crises share macro signatures (rising unemployment, widening credit spreads, negative GDP). UMAP places nearby points close together, so quarters with similar macro+financial profiles form clusters. If crisis quarters cluster away from normal quarters, the feature set captures the relevant economic structure.

**GPU acceleration (RAPIDS cuML)**:
Kaggle T4 notebooks have RAPIDS cuML available. `cuml.manifold.UMAP` runs on GPU and is 10-50x faster than the CPU `umap-learn` implementation for this dataset size. The interface is identical.

```python
try:
    from cuml.manifold import UMAP  # GPU
except ImportError:
    from umap import UMAP  # CPU fallback
```

---

## 7. Per-Experiment Deep Dive

### Experiment 0 — Data Download (Local)

**Purpose**: Pull all data once, freeze as CSVs, upload to Kaggle.

**Critical steps**:
1. Run on local machine (no Kaggle GPU needed for download)
2. Check FRED API key is valid before running Cell 3
3. SimFin first run downloads ~100MB — expect 2-5 minutes
4. After running Cell 6, verify ALL files exist with `OK` status before zipping

**Debugging checklist**:
- `KeyError: 'F'` in SimFin → Ticker format issue. SimFin uses 'F' for Ford, 'JNJ' for JNJ, 'JPM' for JPM. Check with `income.index.get_level_values(0).unique()` to see available tickers.
- High NaN rate in company financials → Some SimFin columns have different names. The `safe_col()` helper tries multiple aliases, but you may need to `print(income.loc['F'].columns.tolist())` to see actual column names.
- FRED API error → Most common cause is incorrect API key or network issue. Check the key at `api.stlouisfed.org/fred/series?series_id=UNRATE&api_key=YOUR_KEY&file_type=json`.

**What to zip and upload**:
```
kaggle_dataset/
├── macro/
│   └── fred_macro_quarterly.csv
├── company/
│   ├── f_financials.csv
│   ├── jnj_financials.csv
│   └── jpm_financials.csv
└── labels/
    └── recession_labels.csv
```
Do NOT include `simfin_cache/` in the zip — it contains the full SimFin bulk download (~100MB) which is unnecessary to upload.

### Experiment 1 — Feature Space Sanity Check

**Success criteria**:
- PCA: At least 50% of crisis quarters appear more than 2 standard deviations from the centroid of normal quarters
- UMAP: Crisis quarters form a distinguishable cluster or region separate from the main normal cluster
- PC1 + PC2 explain at least 40% of total variance

**Common failure modes**:

| Symptom | Likely Cause | Fix |
|---|---|---|
| Crisis quarters indistinguishable in PCA | Macro features dominate, company features don't add signal | Add more company-specific interaction features |
| PC1+PC2 < 30% variance | Feature set has many weak, diverse signals | Use PCA with more components, or apply feature selection |
| UMAP shows only one cluster | Too few quarters for UMAP to find structure | Try smaller n_neighbors (7-10) |
| 2020 COVID cluster merges with GFC cluster | Expected! They share macro signatures | Fine — the model doesn't need to distinguish *which* crisis |

**Reading the PCA scatter**:
- Crisis quarters that appear as isolated points far from the normal cluster → strong separation
- Crisis quarters that overlap with normal quarters → the 2D projection is losing discriminative dimensions; check 3D PCA or UMAP

**What the loadings tell you**:
If `unemployment` and `hy_credit_spread` dominate PC1, this means the first axis of variation in your data is "economic stress level." This is a good sign — it means your feature set encodes the macro stress signal.

### Experiment 2 — Boundary Fitting & Crisis Recall

**Train/test split rationale**:
- Training on **pre-2008 normal quarters only** ensures:
  - The model never sees GFC or COVID in training
  - We can measure true out-of-sample crisis detection
  - The normal manifold is learned from a relatively stable period
- This is more conservative than training on all normal quarters (which would give the model access to post-2020 data that might "look like" crisis quarters in structure)

**Threshold selection**:
The default threshold is 0.5 (midpoint of the normalized score range). This is not the optimal threshold — it's a starting point. To calibrate properly:
1. Plot precision-recall curve varying threshold from 0 to 1
2. Choose threshold that satisfies your desired recall/FPR trade-off
3. For this POC, recall > 60% is the primary criterion (catch crises), FPR < 30% is secondary

**Model comparison — which to prefer**:
- Isolation Forest is generally more reliable for this dataset size and dimensionality
- One-Class SVM is more sensitive to the choice of kernel and nu
- Use both and report where they agree (high-confidence anomalies)

**Interpreting the time series plot**:
- High scores in 2008-2009 and 2020 → model is detecting the known crises correctly
- Spikes in 2015-2016 (normal) → possible false positives, or genuinely unusual quarters (China slowdown, energy sector stress)
- Score should be highest in 2009Q1 or Q2 (peak GFC unemployment)

### Experiment 3 — Single-Axis Breaking Point Queries

**The baseline vector**:
The most recent quarter in the dataset is used as baseline. This represents "where the company stands today." The sweep then asks: starting from today's financial profile, how much can we stress one macro variable before the model flags it as anomalous?

**Interpreting the sweep plots**:
- **Steep curve**: The anomaly score rises rapidly — the company is very sensitive to this axis
- **Flat-then-cliff curve**: Score stays low, then jumps — there's a clear threshold-like breaking point
- **Monotone curve**: Score rises steadily across the entire sweep — the model assigns continuous stress levels

**The breaking point IS NOT a precise forecast**:
If unemployment breaking point = 11.5%, this does NOT mean "Ford is definitely fine at 11.4% unemployment and definitely breaks at 11.5%." It means:
- At 11.5% unemployment, Ford's macro+financial profile would look unlike any quarter in our training data
- The actual behavior beyond the boundary is unknown
- The boundary is an educated extrapolation of learned correlations

**Company comparison (Ford vs JNJ)**:
A well-calibrated model should show:
- Ford with LOWER breaking points (more sensitive to macro stress)
- JNJ with HIGHER breaking points (defensive — can tolerate more macro stress)
- JPM (if run) with HIGH rate sensitivity but potentially lower credit spread tolerance

If the opposite occurs, debug by:
1. Checking that the company features differ between Ford and JNJ (print baseline vectors)
2. Checking that the model was trained on company-specific data (not shared features)

### Experiment 4 — Two-Axis Stress Surface

**Grid resolution trade-off**:
- 50×50 = 2,500 evaluations → takes ~5-30 seconds on CPU (T4 GPU cuts this to <5 seconds)
- 100×100 = 10,000 evaluations → smoother surface, 4× longer
- 25×25 = 625 evaluations → fast but blocky heatmap

**The boundary contour**:
The black dashed line is the decision boundary at threshold=0.5. Points inside (green) are where the company looks normal. Points outside (red) are anomalous.

**Shape of the boundary**:
- **Convex outward**: Company has a smooth, well-defined tolerance region
- **Irregular/jagged**: The model may be overfit (too many estimators, or too few training quarters)
- **Tilted ellipse**: Indicates correlation between the two axes in how they affect the company

---

## 8. Axis Sweep Mathematics

### 8.1 What the Sweep Computes

Given:
- A trained model f(x) → anomaly score
- A baseline vector b ∈ ℝᵈ (d features)
- A feature axis j to sweep
- Sweep values v₁, v₂, ..., vₙ

For each vᵢ, construct:
```
xᵢ = b  except  xᵢ[j] = vᵢ
```

Compute: `sᵢ = f(xᵢ)` for all i

The **breaking point** is: `bp = vᵢ*` where i* = min{i : sᵢ > threshold}

### 8.2 The Independence Assumption

This sweep assumes all other features remain at their baseline values while the swept feature changes. This is **the key limitation** of 1D sweeps.

In reality, economic variables co-move:
- When unemployment rises → GDP growth falls → revenue growth falls
- When interest rates rise → credit spreads typically widen → yield curve steepens

A sweep that raises unemployment while holding GDP growth at baseline creates an internally inconsistent economic scenario. This is knowingly unrealistic.

**When this matters most**:
- At the breaking point, the actual economic scenario would have OTHER features also stressed
- This means the true breaking point (under correlated stress) might be LOWER than what the 1D sweep reports
- The 1D sweep gives an upper bound on resilience — the company might break sooner under realistic correlated stress

**When this matters less**:
- When sweeping across the range where the company is still well within normal territory (the 1D and correlated answers converge near the current position)
- When comparing two companies on the same axis (the bias is similar for both, so relative ordering is still informative)

### 8.3 Extrapolation Beyond Training Data

At unemployment = 25%, we are far outside the range of the training data. The model is extrapolating the learned decision function into regions it has never seen.

For Isolation Forest, this extrapolation works by:
- Trees split on observed feature ranges from training data
- A point at unemployment = 25% may fall outside all observed splits in the unemployment dimension
- Its path length depends on how the trees happen to generalize beyond the training range

**Reliability degradation**: As we sweep further from the training data distribution, the model's boundary location becomes less reliable. The first 5-10% of the sweep (values close to observed historical values) are relatively reliable. Values beyond the historical maximum (e.g., unemployment > 10% if training only saw max 10%) are extrapolations and should be flagged as uncertain.

### 8.4 Why We Normalize Scores Per Sweep

The score normalization:
```python
scores_norm = (scores - scores.min()) / (scores.max() - scores.min())
```
is computed over the sweep array, not over all quarters. This means:
- The "most anomalous" point in the sweep = 1.0
- The "most normal" point in the sweep = 0.0
- The threshold = 0.5 is relative to the sweep's own range

**Implication**: The breaking point threshold is relative. A model that gives uniformly low anomaly scores (perhaps because Isolation Forest is conservative) might never cross 0.5 even at extreme values. In that case, consider lowering the threshold or checking that the model is actually producing meaningful score variation.

---

## 9. Stress Surface Interpretation

### 9.1 How to Read the Heatmap

```
Y-axis:  CPI YoY Inflation (0% = deflation risk, 20% = hyperinflation)
X-axis:  Unemployment Rate (3% = tight labor market, 25% = depression)
Color:   Anomaly score (0 = green/safe, 1 = red/anomalous)
Contour: Black dashed line = decision boundary (score = 0.5)
Star:    Blue = current economic position (most recent quarter)
```

**Safe zone**: Everything inside the boundary (green region). The company's operating profile looks "normal" for any macro combination in this region.

**Anomaly zone**: Everything outside the boundary (red region). At these macro combinations, the company's current financial profile would be historically unprecedented.

### 9.2 Interpreting the Shape

**Wide safe zone (large green area)**:
The company is robust to a wide range of macro environments. JNJ typically shows a wider safe zone than Ford — its defensive business model tolerates economic extremes that would be unusual for a cyclical company.

**Narrow safe zone**:
The company already sits close to its historical boundaries. This could mean:
- The company's current financials are already stressed (high debt, low margins)
- The model has learned a tight normal region (few training quarters)
- The feature set overweights macro features vs company-specific features

**Tilted/diagonal boundary**:
The boundary is not perpendicular to either axis — both unemployment AND inflation jointly matter. The tilt reflects the correlation structure between the two macro variables and how they jointly affect the company.

**Asymmetric safe zone**:
The safe zone extends further in one direction than another. Example: Ford might tolerate high inflation (cost pass-through, pricing power in some periods) better than high unemployment (directly hits auto sales). The surface will show this asymmetry.

### 9.3 Safety Margin Calculation

The safety margin in the unemployment direction (holding CPI at current):

```python
# Score slice along unemployment axis at current CPI level
cpi_row = np.argmin(np.abs(cpi_range - current_cpi))
unemp_slice = Z[cpi_row, :]  # scores at each unemployment level

# Find first crossing
crossings = np.where(unemp_slice > 0.5)[0]
if len(crossings) > 0:
    breaking_point = unemp_range[crossings[0]]
    safety_margin = breaking_point - current_unemployment
```

This margin tells you: starting from current conditions, how many percentage points can unemployment rise before the company enters anomalous territory?

**Contextualizing the margin**:
- < 2pp → Very little buffer. Historical recessions regularly move unemployment 2-5pp.
- 2-5pp → Moderate buffer. A typical recession (2001, mild downturns) might not breach this.
- 5-10pp → Significant buffer. Only GFC-level recessions (peak unemployment = 10%) would approach this.
- > 10pp → Large buffer. Only Depression-era scenarios threaten this boundary.

### 9.4 Ford vs JNJ Expected Differences

A well-calibrated model should show:

| Metric | Ford (Cyclical) | JNJ (Defensive) |
|---|---|---|
| Safe zone area (% of grid) | Smaller (~40-60%) | Larger (~60-80%) |
| Unemployment safety margin | 4-8 pp | 8-15 pp |
| CPI safety margin | 3-7 pp | 6-12 pp |
| Gradient steepness | Steep (rapid transition) | Gradual (smooth boundary) |
| Boundary tilt | Tilted (both axes matter) | More horizontal (unemp less critical) |

If these patterns are NOT observed, the most likely cause is that company-specific features (operating margin, debt structure) are not sufficiently differentiated between the two companies in the training data.

---

## 10. Known Limitations

### 10.1 Extrapolation Uncertainty

**The problem**: At unemployment = 25%, there are zero quarters in U.S. history since 1950 with that level. The Great Depression saw ~25% unemployment in the 1930s, but we have no company financial data from that period.

**Quantification**: Our training set (2000-2024) has unemployment ranging from 3.5% to 14.7%. Extrapolating to 25% is moving 10+ percentage points beyond the observed maximum. Isolation Forest splits are defined by observed ranges — points outside the range fall into the most extreme tree leaves, which may produce unreliable path lengths.

**Mitigation**: Flag any breaking point beyond `training_max + 1 standard deviation` as "extrapolated (uncertain)." In practice, mark anything above ~12% unemployment as extrapolated given GFC peak of 10%.

### 10.2 Sparse Crisis Tail Data

**The problem**: We have at most 3 distinct crisis episodes in 25 years:
- 2001 recession: 4 quarters
- 2008-2009 GFC: 7 quarters
- 2020 COVID: 2 quarters

Total: ~13 recession quarters out of ~100 total.

**Why this matters for one-class learning**: We're learning the normal manifold from ~87 quarters. The crisis quarters are NOT in training — they're only in the test set. So the model has no information about what happens IN crisis territory, only where the boundary is.

**Implication**: The model cannot tell you how bad it gets after crossing the boundary. It can only tell you where the boundary is.

### 10.3 Correlation Instability During Crises

**The problem**: Features that are largely uncorrelated during normal periods become highly correlated during crises. During the 2008 GFC, virtually all risky asset classes moved together (contagion). The cross-asset correlations that define the normal manifold break down precisely when you need the model most.

**Example**: During normal times, the correlation between Ford's operating margin and HY credit spreads might be 0.2. During the GFC, this correlation shot to 0.8 as both deteriorated simultaneously. A model trained on the normal correlation structure will misplace the boundary for novel crisis types.

**Mitigation**: This is a fundamental limitation of all models trained on historical normal data. It can be partially addressed by stress-testing the model on held-out crisis periods (which we do in exp2).

### 10.4 Quarterly Granularity

**The problem**: All data is quarterly. The COVID crisis unfolded entirely within Q1 2020 (February to March 2020). The 2008 Lehman bankruptcy happened in September 2008 (Q3 2008). By the time a quarterly signal appears, a significant portion of the stress has already occurred.

**Implication**: This is a **strategic risk tool**, not a real-time warning system. It identifies vulnerabilities, not triggers. The appropriate use is: "Based on Q3 2024 data, here is the unemployment level at which Ford would be in anomalous territory" — not "Ford is entering crisis in the next 3 weeks."

### 10.5 Feature Independence in 1D Sweeps

Already covered in Section 8.2. The 1D sweep's assumption that other features stay at baseline is internally inconsistent with realistic economic scenarios.

**Practical guidance**: Use 1D sweeps for ranking and comparing companies. Use 2D surfaces (exp4) for visualizing the joint risk landscape. For formal stress testing, you would want to use correlated macro scenarios from e.g., a VAR model.

### 10.6 SimFin Data Quality

SimFin's free tier data is generally reliable but:
- Can have missing quarters for some companies
- Some financial line items may be classified differently across companies (especially for financial companies like JPM where "revenue" is not the same concept as for manufacturers)
- Restated earnings may appear as outliers

**For JPM specifically**: Bank financials are fundamentally different. "Revenue" for a bank includes net interest income, fee income, and trading revenue — conceptually different from Ford's vehicle sales revenue. The features computed from bank financials may not be directly comparable to non-financial companies.

---

## 11. Score Interpretation Table

| Score Range | Label | Economic Meaning | Historical Analog |
|---|---|---|---|
| 0.0 – 0.2 | **Deep Normal** | Well within historical operating range. Current macro profile resembles the most stable, uneventful quarters. | 2005-2007 pre-crisis (for non-financial companies), or 2014-2019 stable expansion |
| 0.2 – 0.4 | **Normal** | Within normal operating territory but some deviation from the most typical quarters. | Early stages of a macro shift, or quarters with some idiosyncratic company stress |
| 0.4 – 0.5 | **Elevated** | Approaching the boundary. Monitor. This may correspond to early recession signals or company-specific stress. | 2007Q1-Q2 (before Lehman), 2019Q4 (yield curve already inverted) |
| 0.5 – 0.6 | **Near Boundary** | At or just beyond the decision boundary. The operating profile is unusual relative to historical normal. | 2008Q1-Q2, 2020Q1 (early crisis) |
| 0.6 – 0.8 | **Anomalous** | Clear anomaly. Multiple features are simultaneously in unusual configurations. | 2008Q3-Q4, 2009Q1 (peak GFC), 2020Q2 |
| 0.8 – 1.0 | **Severe Anomaly** | Extreme combination of macro and company stress. Resembles historical worst cases. | 2009Q1-Q2 for cyclical companies, 2020Q1 for financials |

**Note**: These score ranges correspond to the normalized [0, 1] scale after linear normalization over the dataset. The absolute values are dataset-specific — what matters is the relative position and whether the score is above or below the threshold, not the exact number.

---

## 12. Kaggle-Specific Notes

### 12.1 Dataset Naming Convention

When you upload the zip to Kaggle:
1. Go to Datasets → New Dataset → Upload zip
2. Give it a name (e.g., "anomaly-stress-test" or "econ-stress-test-data")
3. The dataset will be available at `/kaggle/input/<your-dataset-slug>/`

The slug is the URL-friendly name Kaggle assigns. If you name it "Anomaly Stress Test Data", the slug will be `anomaly-stress-test-data`. Update the `DATASET = "/kaggle/input/..."` variable in each notebook accordingly.

### 12.2 Attaching the Dataset to a Notebook

In each experiment notebook:
1. Open the notebook in Kaggle
2. Click **Data** (right panel) → **Add Data** → **Your Datasets**
3. Search for your dataset name → Add
4. The dataset will appear at `/kaggle/input/<slug>/`

### 12.3 GPU Usage

Enable T4 GPU:
- **Settings** → **Accelerator** → **GPU T4**

Which notebooks benefit from GPU:
- **exp1**: UMAP with RAPIDS cuML benefits significantly
- **exp2**: CPU-bound (scikit-learn OneClassSVM and IForest) — GPU doesn't help
- **exp3**: CPU-bound — GPU doesn't help
- **exp4**: The 2,500-point grid scoring loop benefits from GPU if batch scoring is implemented; currently sequential → CPU-bound. GPU helps with RAPIDS if you implement vectorized scoring.

### 12.4 Kaggle Session Persistence

Within a Kaggle session (while your notebook is running):
- Files written to `/kaggle/working/` persist for the session duration
- They are lost when the session ends or is restarted
- Do NOT rely on `/kaggle/working/` for inter-notebook data sharing; use the private dataset for that

### 12.5 Running Order

```
exp0 (local)  →  upload zip to Kaggle  →  exp1  →  exp2  →  exp3  →  exp4
```

Experiments 1-4 are independent once the dataset is uploaded. They can be run in any order, but conceptually exp1 validates the feature set before exp2 trains on it.

---

## 13. Extensions Roadmap

### 13.1 Bootstrap Confidence Intervals on Breaking Points

**Problem**: The breaking point from a single model is a point estimate with no uncertainty quantification.

**Approach**:
1. Draw B = 200 bootstrap samples from the training set (sample with replacement)
2. For each bootstrap sample, train a new Isolation Forest
3. Run the breaking point sweep on each bootstrap model
4. Collect B breaking point estimates
5. Report mean ± 1 standard deviation, or 5th/95th percentile interval

**Expected result**: "Ford's unemployment breaking point is 11.5% ± 2.1% (95% CI: 8.2% – 14.9%)"

**Implementation note**: This requires 200× more model training. For small datasets, this is fast (<5 minutes on CPU).

### 13.2 Minimum-Norm Economic Perturbation

**Problem**: 1D sweeps find the breaking point along one axis. But the shortest path to the boundary might be in a diagonal direction in macro space.

**Approach**: Formulate as an optimization problem:
```
minimize:   ||δ||₂
subject to: f(b + δ) ≥ threshold
            δ_macro components only (don't stress company financials)
```

This finds the smallest perturbation to macro conditions that pushes the company over its boundary. The result is the worst-case efficient stress direction.

**Implementation**: Use gradient-free optimization (scipy.optimize.minimize with method='Nelder-Mead') since the model is not differentiable.

### 13.3 Sector-Level Hierarchical Model

**Problem**: Individual companies have only ~90 quarters of data. With 15+ features, this is sparse.

**Approach**:
1. Pool company financial data across all companies in the same GICS sector
2. Train a sector-level normal manifold using the combined pool
3. Use the sector model as a prior; fine-tune on individual company data

This is a form of hierarchical Bayesian modeling applied to one-class learning.

### 13.4 Real-Time FRED Feed

**Approach**:
1. Set up a scheduled Kaggle notebook (Kaggle supports scheduled runs)
2. Pull the latest FRED data (same code as exp0, but delta updates)
3. Score the most recent quarter against the trained model
4. Track anomaly score over time as an early warning indicator

**Practical setup**: Pin the model (trained on historical data) and only update the input data. Do not retrain the model on new data — that would move the boundary as new quarters are added.

---

## 14. References

### Core Algorithms

**Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., & Williamson, R. C. (2001)**.  
*Estimating the Support of a High-Dimensional Distribution.*  
Neural Computation, 13(7), 1443–1471.  
→ Original One-Class SVM paper. Defines the optimization problem and proves the nu-parameter interpretation.

**Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008)**.  
*Isolation Forest.*  
2008 Eighth IEEE International Conference on Data Mining, 413–422.  
→ Defines the Isolation Forest algorithm, path length scoring, and score normalization formula.

**McInnes, L., Healy, J., & Melville, J. (2018)**.  
*UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.*  
arXiv:1802.03426.  
→ UMAP theory, including the fuzzy simplicial set construction and the optimization objective.

**Ruff, L., Vandermeulen, R., Goernitz, N., et al. (2018)**.  
*Deep One-Class Classification.*  
Proceedings of the 35th ICML.  
→ Deep SVDD: neural network-based one-class classification. The next step after this POC if you need better generalization.

### Stress Testing Methodology

**Board of Governors of the Federal Reserve System**.  
*Supervisory Stress Test Methodology.*  
Federal Reserve DFAST Documentation (updated annually).  
→ Standard approach this project is contrasted against. Shows what uniform macro scenarios look like.

**Breuer, T., Jandačka, M., Rheinberger, K., & Summer, M. (2009)**.  
*How to Find Plausible, Severe, and Useful Stress Scenarios.*  
International Journal of Central Banking.  
→ The academic argument for why stress scenarios should be data-driven, not ad-hoc. Strong theoretical motivation for this approach.

### Data Sources

**Federal Reserve Bank of St. Louis — FRED**.  
https://fred.stlouisfed.org/  
→ All macroeconomic data. FRED API documentation: https://fred.stlouisfed.org/docs/api/fred/

**SimFin — Financial Data Platform**.  
https://simfin.com/  
→ Quarterly company financial statements. Bulk download documentation: https://simfin.readthedocs.io/

**NBER Business Cycle Dating Committee**.  
https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions  
→ Official U.S. recession dates. The authoritative source — do not use Wikipedia or news sources for these dates.

---

*This reference covers the theory, data pipeline, and experimental methodology for the Anomaly Detection Stress Testing POC. Read it alongside the notebooks, not instead of them — the code is the ground truth for implementation details.*
