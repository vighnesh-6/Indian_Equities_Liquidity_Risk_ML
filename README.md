# ML-Based Liquidity & Trading-Risk Intelligence for Indian Equities

**An institutional-grade quantitative decision-support radar that forecasts 5-day forward liquidity freezes (`HRE_5d`), scores current cross-sectional liquidity risk (`LRS`), and detects structural market anomalies (`Isolation Forest`) across 300 NSE-listed Indian equities—strictly from daily OHLCV data and market benchmarks.**

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Vercel-000000.svg?logo=vercel)](https://liquidity-risk-intelligence.vercel.app/)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.13-blue.svg)](#quick-start--verification)
[![ML](https://img.shields.io/badge/scikit--learn-HistGradientBoosting%20%2B%20IF-orange.svg)](#5-target-engineering-lrs--hre_5d--validation-methodology)
[![Frontend](https://img.shields.io/badge/Frontend-Next.js%20App%20Router-black.svg)](#7-combined-research--production-architecture)
[![Database](https://img.shields.io/badge/Database-Neon%20PostgreSQL-00e599.svg)](#7-combined-research--production-architecture)
[![Tests](https://img.shields.io/badge/Research%20Tests-119%20Passing-brightgreen.svg)](#9-quick-start--verification)

**Live Production Dashboard:** [https://liquidity-risk-intelligence.vercel.app/](https://liquidity-risk-intelligence.vercel.app/)

---

> **IMPORTANT DISCLAIMER — DECISION-SUPPORT ONLY (NOT INVESTMENT ADVICE)**  
> This system is strictly a **quantitative decision-support and risk-intelligence tool**. It does **not** constitute investment advice, generate buy/sell stock recommendations, or execute automated trades. All outputs (`LRS`, `P(HRE_5d)`, and `Isolation Forest` flags) are statistical risk indicators derived from historical daily OHLCV microstructure proxies.

---

## Table of Contents

1. [Problem Statement & Why I Built This](#1-problem-statement--why-i-built-this)
2. [Who Can Use This & How](#2-who-can-use-this--how)
3. [Data Universe, Sources & Cleaning Pipeline](#3-data-universe-sources--cleaning-pipeline)
4. [Exploratory Data Analysis & Feature Engineering](#4-exploratory-data-analysis--feature-engineering)
5. [Target Engineering (`LRS` & `HRE_5d`) & Validation Methodology](#5-target-engineering-lrs--hre_5d--validation-methodology)
6. [Empirical Results, Model Selection & Stress Testing](#6-empirical-results-model-selection--stress-testing)
7. [Combined Research & Production Architecture](#7-combined-research--production-architecture)
8. [Repository Structure](#8-repository-structure)
9. [Quick Start & Verification](#9-quick-start--verification)
10. [Methodological Limitations & Governance](#10-methodological-limitations--governance)

---

## 1. Problem Statement & Why I Built This

In Indian equities (NSE), **liquidity can evaporate non-linearly during market stress**, especially in mid-cap and small-cap stocks. Traditional risk frameworks (such as standard Gaussian Value-at-Risk) assume assets can always be liquidated near prevailing screen quotes. In reality, when market-wide panic hits, bid-ask spreads blow out, order books thin out, and traders suffer severe **execution slippage** or get trapped near circuit limits.

At the same time, institutional **Level-2 real-time order-book tick feeds cost INR 10+ Lakh/year**, putting microstructural liquidity intelligence out of reach for independent researchers, smaller desks, and retail participants.

**What I solved:**  
I engineered and validated an end-to-end ML system that extracts equivalent early-warning liquidity signals **strictly from free daily OHLCV bars** (`Open`, `High`, `Low`, `Close`, `Volume`) and market benchmarks (`^NSEI`, `^NSEBANK`, `^INDIAVIX`), pairing a deterministic current-state risk meter with a supervised 5-day forward freeze forecaster and an unsupervised anomaly tripwire.

---

## 2. Who Can Use This & How

| User / Stakeholder | Core Operational Need | How This System Is Used |
| :--- | :--- | :--- |
| **Execution Desks** | Avoid crossing wide bid-ask spreads during thin order-book sessions | When `P(HRE_5d) >= 0.534`, shift from aggressive market orders to passive limit orders or multi-day VWAP/TWAP slicing |
| **Portfolio & Risk Managers** | Prevent capital from getting trapped in illiquid mid/small-cap positions | Enforce participation caps (`<= 5% ADV`) when `amihud_ma20` enters the top quintile and track segment-level breadth |
| **Market Surveillance / Quants** | Catch unprecedented structural dislocations (elections, halts, flash shocks) | Monitor `Isolation Forest` anomaly clustering (`scaled score >= 43.12`) as an orthogonal market-wide tripwire |
| **Retail Traders & Analysts** | Understand hidden slippage risk before placing large orders | Check current `LRS` (`0–100`) and 5-day freeze probability before entering or sizing trades |

---

## 3. Data Universe, Sources & Cleaning Pipeline

### 3.1 Universe & Data Sources
I constructed a **stratified 300-stock NSE universe** (`configs/universe.json`) combined with 3 systematic benchmarks and a curated regulatory/macro event calendar:
* **300 Equities:** `100` Large-Cap (**NIFTY 100**), `150` Mid-Cap (**NIFTY Midcap 150**), and `50` Small-Cap (**Top 50 by 6-month trailing ADTV** from **NIFTY Smallcap 250** to exclude inactive "zombie" listings).
* **3 Market Benchmarks:** NIFTY 50 (`^NSEI`, `2,171` rows), Bank NIFTY (`^NSEBANK`, `2,172` rows), and India VIX (`^INDIAVIX`, `2,156` rows).
* **86 Verified Market Events (`data/events/market_events.csv`):** Elections, Union Budgets, COVID-19 halts, credit defaults (IL&FS), geopolitical shocks, and SEBI/NSE regulatory actions.
* **Acquisition Engine (`src/data/fetcher.py`):** Acquired via `yfinance` with sequential rate-limiting (`request_delay_seconds=1.0`, `batch_size=20`, `max_retries=3`, `backoff_factor=2.0`) and stored in compressed Apache Parquet (`float32` downcasting, ~50% RAM/disk reduction), verified by SHA-256 Merkle root.

### 3.2 Observation Accounting & Data Cleaning
| Partition / Dataset | Row Count | Cleaning & Isolation Rules Applied |
| :--- | :---: | :--- |
| **Raw & Cleaned SSOT (`ohlcv_clean.parquet`)** | **565,190** | `2,176` trading sessions (`2018-01-01` to `2026-10-23`). **0 rows dropped**; anomalies flagged to keep rolling time windows intact. |
| **Post-Warmup Analysis Set** | **541,190** | First **80 sessions** per stock flagged `is_warmup=True` so 60-day rolling betas, correlations, and MAs stabilize with zero burn-in `NaN`s. |
| **Eligible Training Partition** | **466,346** | Dates `<= 2025-10-10` with valid `hre_5d_train` labels (`18.22%` positive prevalence). |
| **Boundary Embargo** | **1,424** | `2025-10-13` to `2025-10-17` (5 sessions masked to `NaN` to strictly isolate training from holdout). |
| **Terminal Holdout Partition** | **74,334** (`71,756` valid) | `250` sessions (`2025-10-20` to `2026-10-23`); `2,578` rows excluded for trailing 5-day horizon/halts (`16.55%` positive prevalence). |

* **Zero-Volume Sessions (`751` rows):** Flagged (`is_zero_volume=True`) with return set to `0.0` rather than deleted, preserving continuous lookback arrays.
* **Corporate Actions & Invariants:** Audited `> 50%` single-day price jumps against NSE splits/bonuses; flagged 3 legitimate short-history listings (`VAML.NS`, `VOGL.NS`, `VISL.NS`, `91` rows each); tagged 1-hour **Diwali Muhurat** sessions (`is_muhurat_session`) and causally aligned 5 unmatched `^NSEI` benchmark dates using `t-1`; asserted `High >= max(Open, Close)` and `Low <= min(Open, Close)` across 100% of rows.

---

## 4. Exploratory Data Analysis & Feature Engineering

### 4.1 Key Empirical EDA Findings
* **Severe Fat Tails (Leptokurtosis):** Daily returns exhibit excess kurtosis from **`11.42` (Large Cap)** to **`16.94` (Small Cap)**, and downside semi-deviation exceeds **`30`**—proving Gaussian assumptions fail and justifying non-linear tree ensembles.
* **Bid-Ask Spread Skew:** Median **Corwin–Schultz** spread widens from **`0.62%` (`62 bps`)** in Large Caps to **`1.08%` (`108 bps`)** in Mid Caps and **`1.74%` (`174 bps`)** in Small Caps (**`2.8x` wider**).
* **Amihud Price Impact Skew:** Median **Amihud illiquidity** scales from **`3.16e-06` (Large)** to **`2.01e-05` (Mid)** and **`3.74e-05` (Small)** (`7.15x` overall Small vs. Large median ratio; surged **`15.3x`** during COVID-19 March 2020).
* **Multicollinearity Clusters:** Spearman correlation exposed dense redundancies (`volume_ratio` vs. `turnover_ratio` `r = 0.995`; `parkinson_vol` vs. `daily_range_ma20` `r = 0.991`; `amihud_ma20` vs. `turnover_ma20` `r = -0.941`), driving disciplined feature pruning.

### 4.2 Feature Families (`55` Core + `3` India VIX = `58` Candidates)
1. **Returns & Price Behaviour (`F01–F10`):** `daily_return`, `log_return`, 5d/20d/60d returns, Z-scores (`return_z5`, `return_z20`), MA ratios (`price_rel_ma20`, `price_rel_ma60`).
2. **Volatility & Downside Risk (`F11–F22`):** `vol_5d/20d/60d`, `vol_ratio_5_20`, `parkinson_vol`, `atr_20d`, `downside_vol_20d`, `max_drawdown_20d`, `rsi_14`, `vol_of_vol`.
3. **Liquidity & Trading Activity (`F23–F36`):** `amihud_ratio`, `amihud_ma20`, `amihud_z20`, `log_volume`, `volume_z20`, `log_turnover`, `turnover_ratio`, `low_volume_streak`.
4. **Price Gap & Impact (`F37–F45`):** `cs_spread_est` (Corwin–Schultz 2012), `cs_spread_ma10`, `daily_range`, `daily_range_ma20`, `range_z20`, `overnight_gap`, `overnight_gap_abs`.
5. **Market-Relative & Macro Stress (`F46–F58`):** `excess_return_1d`, `rolling_beta_60d`, `rolling_corr_60d`, `relative_volume` (`F51`), `nifty_vol_20d`, `nifty_return_20d`, `vol_beta`, `vix_close`.

### 4.3 Model-Specific Feature Selection
| Model Configuration | Input Features | Selection Rationale |
| :--- | :---: | :--- |
| **`CFG_05_HGBT` & `CFG_04_RF_B`** | **36** | Pruned 22 collinear/redundant features while keeping `F51 relative_volume` (`+0.62 pp` PR-AUC gain in RF ablation). |
| **`CFG_03_RF_A`** | **35** | Identical to Candidate B, excluding `F51 relative_volume` as a controlled ablation benchmark. |
| **`CFG_01/02_LOGREG`** | **20** | Heavily pruned to 1–4 weakly correlated representatives per cluster + `SimpleImputer(median)` + Scaler. |
| **`CFG_06_IF` (Isolation Forest)** | **12** | Focused 12-feature microstructure dislocation subspace (`amihud_ratio`, `amihud_z20`, `volume_ratio`, `volume_z20`, `vol_20d`, `vol_ratio_5_20`, `daily_range`, `range_z20`, `overnight_gap_abs`, `cs_spread_est`, `nifty_vol_20d`, `return_z20`) to avoid high-dimensional dilution. |

---

## 5. Target Engineering (`LRS` & `HRE_5d`) & Validation Methodology

### 5.1 Rule-Based Composite Liquidity Risk Score (`LRS`, `0–100`)
Computed daily via cross-sectional percentile ranking **independently within each market-cap tier** (`Large`, `Mid`, `Small`) so Small Caps are not structurally penalized against Large Caps (`src/labels/lrs.py`):

```text
LRS(i, t, s) = 0.35 * Rank(amihud_ma20)
             + 0.25 * Rank(cs_spread_ma10)
             + 0.20 * InvRank(volume_z20)
             + 0.20 * Rank(downside_vol_20d)
```

### 5.2 Forward 5-Day High-Risk Event Target (`HRE_5d`)
A binary label (`1/0`) indicating whether a stock enters the **worst 10% of historical liquidity conditions** at any point over the **next 5 trading days** (`t+1` to `t+5`), evaluated against **frozen training-set 90th-percentile thresholds**:
* **Large Cap:** `73.8298` | **Mid Cap:** `72.3251` | **Small Cap:** `72.4359`

```text
HRE_5d(t) = 1  if  max(LRS[t+1 .. t+5]) >= segment_90th_percentile_threshold
          = 0  otherwise
```

### 5.3 Leakage-Safe Time-Series Validation
* **No raw `date` or `time` columns** are ever fed into the models; time-series structure is encoded strictly via causal rolling windows.
* **10-Fold Purged Expanding-Window Walk-Forward CV:** Training expands chronologically (`~260k` to `~460k` rows) across `10` out-of-fold `60`-day validation blocks (`163,357` OOS rows), with a **5-session purge** and **1-session embargo** between train and validation folds so forward 5-day labels never overlap across boundaries.
* **No SMOTE:** Class imbalance (`18.22%` train / `16.55%` holdout) is handled via `class_weight='balanced'`, **PR-AUC** evaluation, and inner-CV threshold calibration (`tau* = 0.534`) rather than synthetic time-series interpolation.

---

## 6. Empirical Results, Model Selection & Stress Testing

### 6.1 Terminal Holdout Leaderboard (`250` Sessions, `N = 71,756` Valid Rows)
| Model | Features | Preprocessing | WF Mean PR-AUC | Holdout PR-AUC | Retention | ROC-AUC | Brier Score | Monthly Wins | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CFG_05_HGBT`** | **36** | Native NaN split-routing | **0.6107** | **0.5723** | **93.72%** | **0.8460** | **0.1167** | **13 / 13** | **Champion** |
| **`CFG_04_RF_B`** | 36 | Native NaN routing | 0.5829 | 0.5380 | 92.30% | 0.8211 | 0.1249 | 0 / 13 | Runner-Up |
| **`CFG_03_RF_A`** | 35 | Native NaN routing | 0.5814 | 0.5318 | 91.46% | 0.8186 | 0.1261 | 0 / 13 | Ablation |
| **`CFG_01_LR_STD`** | 20 | Median + StandardScaler | 0.4990 | 0.4051 | 81.18% | 0.7938 | 0.1298 | 0 / 13 | Baseline |
| **`CFG_02_LR_ROB`** | 20 | Median + RobustScaler | 0.4990 | 0.4050 | 81.17% | 0.7937 | 0.1298 | 0 / 13 | Sensitivity |

* **HGBT Operating Point (`tau* = 0.534`):** Calibrated `F1 = 0.5313` (**Precision `50.50%`**, **Recall `56.04%`**, **Balanced Accuracy `72.57%`**, **Raw Accuracy `83.64%`**), **Kendall's tau = `+1.000`** rank preservation, and **Large-Cap PR-AUC `0.6268`** / **Mid-Cap `0.5912`** / **Small-Cap `0.5879`**.
* **Unsupervised Anomaly Surveillance (`CFG_06_IF`):** Completely target-independent (`100` trees). At scaled threshold **`43.12`**, flagged **`2.34%`** of holdout sessions (`1,738 / 74,334`) with **`1.18x` HRE enrichment** (`19.38%` realized HRE when flagged vs. `16.48%` unflagged) and stable score distribution (Holdout Mean `13.91` vs. CV Mean `14.25`).

### 6.2 Explainability (`XAI`) & Macro Stress Findings
* **Top Permutation Importance Drivers (Out-of-Sample PR-AUC Loss):**
  1. `amihud_ma20` (**`-0.2233`**, `> 35%` of total predictive signal)
  2. `cs_spread_ma10` (**`-0.1291`**, market-maker adverse selection)
  3. `downside_vol_20d` (**`-0.0890`**, **7x stronger** than symmetric `vol_20d` `-0.0126`, proving sell-side panic drives freezes)
  4. `log_volume` (**`-0.0558`**), `vix_close` (**`-0.0279`**), `nifty_vol_20d` (**`-0.0193`**)
* **86-Event Study & 7 Stress Episodes (`reports/phase9/`):** Regulatory interventions (`+130.6%` median spread jump) and electoral shocks (`+103.4%`) hit hardest; non-parametric **Wilcoxon signed-rank** tests confirmed significant crisis deterioration (`p < 0.05`). In **COVID-19 (Mar 2020)**, `CFG_06_IF` flagged **`99.4%`** of equities; in the out-of-sample **Lok Sabha 2024** shock, anomaly flags surged **`4.9x`** (`8.1% -> 39.9%`, **`5.73x`** in Small Caps); and **SEBI's Mar 2024 froth warning** produced a delayed post-event wave (`15.1%` Small-Cap anomalies over `t+1` to `t+5`).

---

## 7. Combined Research & Production Architecture

The repository cleanly separates the **frozen quantitative research core** from the **automated production & web delivery stack**:

```mermaid
flowchart TB
    subgraph Research["Frozen Research Core"]
        SRC["src/ - data, features, labels, modeling"]
        MOD["models/phase8_batch5/ - Frozen HGBT, RF, IF"]
        DATA["data/ - raw, interim, processed, events"]
    end

    subgraph Automation["Production Ingestion & Inference"]
        GHA["GitHub Actions: Daily Ingestion at 16:00 IST"]
        PIPE["production/pipeline/ - reconcile & audit"]
        FEAT["production/features/ - engine & migration 005"]
        INTEL["production/intelligence/ - daily LRS, HGBT & IF"]
    end

    subgraph Cloud["Database & Web Application"]
        NEON[("Neon Serverless PostgreSQL")]
        WEB["production/web/ - Next.js App Router on Vercel"]
    end

    MOD -.->|"Read-Only Hash-Verified"| INTEL
    GHA --> PIPE
    PIPE --> FEAT
    FEAT --> INTEL
    INTEL --> NEON
    NEON -->|"Read-Only SSL Queries"| WEB
```

* **Daily Automation:** `.github/workflows/liquidity-risk-daily-ingestion.yml` runs on weekdays (`30 10 * * 1-5` UTC = `16:00 IST`) with pinned hash-verified wheels (`production/pipeline/requirements-collector.lock`) and executes `production.pipeline.reconcile` followed by `production.intelligence.daily`.
* **Production Database:** **Neon PostgreSQL** populated via locked transactional migrations (`005_feature_store.sql`, `006_intelligence.sql`), storing `569,690` intelligence observations and `545,690` frozen HGBT/IF scores through `2026-11-16` with atomic cohort guards.
* **Live Web Dashboard (`production/web/`):** Deployed at [https://liquidity-risk-intelligence.vercel.app/](https://liquidity-risk-intelligence.vercel.app/) — a 6-page **Next.js App Router** application (`/`, `/screener`, `/stock`, `/anomalies`, `/events`, `/status`) backed by 7 read-only API routes, `vercel.json`, and 14 passing Playwright desktop/mobile smoke checks (`production/web/tests/smoke.spec.ts`). *(The legacy Streamlit scaffold in `app/` is preserved untouched.)*

### 7.1 Technology Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Data Ingestion & Storage** | Python (`3.10` research / `3.13.5` production), `yfinance`, `pandas`, `numpy`, `pyarrow` (Apache Parquet + Snappy) |
| **Machine Learning & Statistics** | `scikit-learn` (`HistGradientBoostingClassifier`, `RandomForestClassifier`, `LogisticRegression`, `IsolationForest`), `joblib`, `scipy` (Wilcoxon, Mann-Whitney U) |
| **Production Database** | **Neon Serverless PostgreSQL** (locked SQL migrations `005_feature_store.sql` and `006_intelligence.sql`) |
| **Automation & CI/CD** | **GitHub Actions** (`liquidity-risk-daily-ingestion.yml`, `phase1-runtime-validation.yml`), hash-pinned `pip` lockfiles |
| **Web Frontend & API** | **Next.js App Router**, **React**, **TypeScript**, **Vercel** hosting ([liquidity-risk-intelligence.vercel.app](https://liquidity-risk-intelligence.vercel.app/)) |
| **Testing & Quality Assurance** | `pytest` (`119` research tests + production integration tests), **Playwright** (`14` desktop/mobile smoke checks) |

### 7.2 Final Deliverables

| Deliverable | Location / Link | Description |
| :--- | :--- | :--- |
| **Live Production Web App** | [https://liquidity-risk-intelligence.vercel.app/](https://liquidity-risk-intelligence.vercel.app/) (`production/web/`) | 6-page interactive decision-support dashboard with 7 read-only API routes |
| **Automated Daily Pipeline** | `.github/workflows/liquidity-risk-daily-ingestion.yml` & `production/` | Weekday post-market EOD ingestion, feature computation, LRS, HGBT, and IF scoring |
| **Frozen ML Model Binaries** | `models/phase8_batch5/` | Champion `CFG_05_HGBT`, Runner-Up `CFG_04_RF_B`, Baselines, and `CFG_06_IF` with manifests |
| **Research Feature & Label Library** | `src/` & `configs/` | Modular Python package for `F01–F55` + VIX features, 4-pillar `LRS`, and `HRE_5d` targets |
| **Curated Event & Stress Studies** | `data/events/market_events.csv` & `reports/phase9/` | 86 historical Indian market shocks, 7 crisis stress tests, and permutation XAI reports |
| **Audit & Technical Documentation** | `reports/FINAL_RESEARCH_AUDIT.md` & `production/docs/` | Full research audit trail, mathematical specifications, and production handoff docs |

---

## 8. Repository Structure

```text
Indian_Equities_Liquidity_Risk_ML-main/
├── .github/workflows/           # Automated daily ingestion & runtime validation workflows
├── configs/                     # universe.json (300 stocks), pipeline/model/dashboard YAMLs
├── data/                        # Frozen research datasets (raw, interim, processed, predictions, events)
├── models/phase8_batch5/        # Frozen joblib binaries, configs & feature manifests (HGBT, RF, IF)
├── notebooks/                   # Research notebooks 01–10
├── production/                  # Production runtime & cloud delivery stack
│   ├── phase1/                  # Runtime & wheel verification
│   ├── pipeline/                # Daily ingestion, reconciliation & DB persistence
│   ├── features/                # Production feature store & SQL migration 005
│   ├── intelligence/            # Daily LRS, HGBT/IF inference, web launcher & SQL migration 006
│   ├── web/                     # Next.js App Router frontend, API routes, Playwright tests & vercel.json
│   └── docs/                    # Production completion reports & viva handoff
├── reports/                     # Consolidated FINAL_RESEARCH_AUDIT.md, phase reports, figures & PDFs
├── scripts/                     # Core research reproducibility scripts
├── src/                         # Modular Python research library (data, features, labels, modeling)
├── tests/                       # 119 passing pytest unit & leakage-guard tests
├── app/                         # Preserved legacy Streamlit scaffold
├── pyproject.toml               # Package metadata & pytest config
└── requirements.txt             # Research Python dependencies
```

---

## 9. Quick Start & Verification

### Research Test Suite (`119/119 Passing`)
```bash
pip install -r requirements.txt
python -m pytest tests
```

### Production Intelligence & Local Web Preview
```bash
# Required server-side secret (never expose with NEXT_PUBLIC_)
export LIQUIDITY_NEON_DATABASE_URL="postgresql://..."

# Run daily intelligence pipeline after ingestion
python -B -m production.intelligence.daily --report /tmp/liquidity-daily.json

# Build and preview Next.js web application
cd production/web
npm ci
npm run build
cd ../..
python -B -m production.intelligence.serve_web --production --port 3003
```

---

## 10. Methodological Limitations & Governance

1. **Survivorship Bias:** Historical universe constituents (2018–2026) reflect active NIFTY index constituents; companies delisted prior to 2026 are excluded.
2. **EOD Resolution:** Daily OHLCV bars cannot observe 15-minute intraday flash crashes that mean-revert before market close.
3. **Circuit-Breaker Spread Truncation:** On extreme lower-circuit halt days (e.g., March 2020), locked prices collapse High–Low ranges and attenuate `cs_spread_est`; `amihud_ma20` and `CFG_06_IF` flags remain authoritative on halt sessions.
4. **Point-in-Time Labeling:** Pre-`2025-10-20` historical intelligence rows are explicitly labeled `TRAINING_PERIOD_REPLAY`; `HRE_5d` ground-truth realization requires 5 subsequent trading sessions and remains pending until matured.
5. **Storage Footprint:** Populated Neon intelligence database measured `513.11 MiB` (within `1 GB` configured server cap).
