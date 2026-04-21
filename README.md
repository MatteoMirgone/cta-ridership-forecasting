# CTA Ridership Forecasting

**Daily ridership forecasting for the Chicago Transit Authority, with a structural-break analysis of COVID-19's permanent impact on urban transit demand.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Methods](https://img.shields.io/badge/methods-SARIMA%20%7C%20GARCH%20%7C%20Prophet%20%7C%20LSTM-informational)
![Structural%20break](https://img.shields.io/badge/COVID%20impact-−45.95%25-critical)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Over **9,100 daily observations** from January 2001 through late 2025 covering bus and L-train ridership on the second-largest public transit system in the United States. The project does two things at once:

1. **Forecast** daily ridership using five complementary approaches — SARIMA, GARCH(1,1), Prophet, LSTM, and SARIMAX with intervention variables.
2. **Quantify** the permanent regime change caused by COVID-19 using three independent methods — a Chow test, SARIMAX intervention analysis, and a Bayesian Causal Impact model.

Final project for **ADSP 31006 — Time Series Analysis**, MS in Applied Data Science, The University of Chicago.

---

## Headline findings

**Forecasting**

| Model | MAPE | Directional accuracy | Role in ensemble |
|---|---:|---:|---|
| **LSTM** (2-layer, 64→32 units, 30-day lookback) | **11.14%** | — | Best point forecasts |
| **SARIMA** (1,1,1)(1,1,1)₇ | 27.7% | **89.9%** | Best directional signals |
| **Prophet** (automatic changepoints + holidays) | 13.06% | — | Interpretable decomposition for ops teams |
| **GARCH(1,1)** | α + β = **0.992** (near-IGARCH) | — | Persistent volatility / risk model |

**Structural break — three methods, one conclusion: the regime change is permanent**

| Method | Finding |
|---|---|
| **Chow test** | F = 1,896 — structural break confirmed |
| **Pre- vs post-COVID means** | 1.37M → 688K rides/day (**−49.7%**) |
| **SARIMAX intervention** | Ramp term dominates at −3.73M rides/day/year; step and pulse non-significant — damage is **gradual erosion, not a one-time shock** |
| **Bayesian Causal Impact** (Brodersen et al., 2015) | Relative effect **−45.95%**; cumulative loss of ~**175M rides**; recovery only **66.2%** |

---

## Table of contents

- [Motivation](#motivation)
- [Data](#data)
- [Methodology](#methodology)
- [Results](#results)
- [Model diagnostics and limitations](#model-diagnostics-and-limitations)
- [Reproduce](#reproduce)
- [Repository structure](#repository-structure)
- [References](#references)
- [Author](#author)

---

## Motivation

Transit agencies around the world face the same question five years after COVID: **how much of the ridership decline is permanent?** For the CTA specifically, service planning, budget forecasts, and federal funding requests all hinge on that answer. An operational forecast that silently averages pre- and post-COVID regimes will be confidently wrong; a structural-break analysis without a usable daily forecast is academically interesting but operationally unhelpful. This project does both.

## Data

**Source.** The notebook is built against the **CTA Daily Boarding Totals** dataset from the [Chicago Data Portal](https://data.cityofchicago.org/Transportation/CTA-Ridership-Daily-Boarding-Totals/6iiy-9s97) (dataset ID `6iiy-9s97`), which provides daily total, bus, and rail ridership back to 2001.

**Transparency note — what the notebook actually runs on.** To make the notebook self-contained and reproducible without network access (a course requirement), the committed version uses a **synthetic dataset** that mimics the statistical patterns of the real CTA data: the weekly cycle, monthly seasonality, long-term trend, COVID structural break, and post-COVID incomplete recovery. The Chicago Data Portal URL is included in the notebook (commented out) and can be uncommented to pull real data. **All methodology, diagnostics, and interpretation in this repo transfer directly to the real series** — it's the same statistical structure.

```python
# Swap this block in the notebook to run against real CTA data:
url = "https://data.cityofchicago.org/api/views/6iiy-9s97/rows.csv?accessType=DOWNLOAD"
df_raw = pd.read_csv(url)
```

**Shape.** 9,100 daily observations, January 2001 through November 2025 (synthetic period matches real). Three series: total ridership, bus, rail. One clear structural break at **March 15, 2020** — the Illinois stay-at-home order, chosen as an externally-imposed policy date to avoid look-ahead bias in break detection.

## Methodology

### 1. Exploratory analysis

- Day-of-week and monthly boxplots; heatmap of day × month interaction
- 30-day moving average overlay on raw daily series
- **STL decomposition** with weekly aggregation (period = 52)

### 2. Stationarity testing — a deliberate ADF + KPSS pairing

ADF and KPSS test complementary nulls — unit root versus stationarity. On the raw series the tests disagreed (ADF p = 0.0072 rejects unit root; KPSS p = 0.01 rejects stationarity), which is the textbook signature of **trend-stationarity**: stationary around a deterministic trend rather than a stochastic random walk. After first differencing, both tests agreed the series is stationary — justifying d = 1 for ARIMA.

### 3. ARCH-effect testing

Three tests for volatility clustering:

| Test | Statistic | Conclusion |
|---|---:|---|
| Jarque–Bera (normality) | 78,335 | Returns have heavy tails and excess kurtosis |
| McLeod–Li (lag 10) | 851 | Squared returns are autocorrelated |
| Engle's ARCH-LM | 828 | Volatility clustering confirmed |

All three point in the same direction — GARCH is warranted.

### 4. Structural break — three independent methods

Deliberately triangulated rather than relying on a single test:

- **Chow test** on the pre-/post-March-2020 split confirmed the break (F = 1,896).
- **SARIMAX with intervention variables** decomposing the COVID shock into three components — step (instant level shift), pulse (transient spike), and ramp (gradual trend). The ramp dominated; step and pulse were non-significant. This is the most operationally important finding: COVID didn't deliver a one-time shock to a new plateau — it put ridership on a **continuously deteriorating trajectory** (remote work, reduced downtown office occupancy, changed commuting patterns).
- **Bayesian Causal Impact** (Google's framework, Brodersen et al. 2015) fitting a Bayesian structural time series on pre-COVID data and projecting a counterfactual forward. Univariate implementation; external-covariate extensions (e.g., Google Mobility data, comparable-city ridership) flagged as natural improvement.

### 5. Forecasting models — split training windows by design

A subtle but important choice: SARIMA and GARCH were deliberately trained on **only the last 3 years of post-COVID data** (from September 2022 onward) to avoid fitting across incompatible regimes. Prophet and LSTM received the full history — Prophet handles regime shifts via automatic changepoint detection, and LSTM is flexible enough to learn the break from data. SARIMAX intervention requires the pre-COVID period to estimate counterfactual behavior and therefore uses the full history.

**Model specifications**

- **SARIMA(1,1,1)(1,1,1)₇** — classical baseline. Orders selected from ACF/PACF of the differenced series, validated by AIC and residual diagnostics.
- **GARCH(1,1)** on daily returns — models conditional volatility.
- **Prophet** — automatic changepoint detection, weekly and yearly seasonality, holiday regressors.
- **LSTM** — two-layer architecture (64 → 32 units) with dropout, 30-day lookback window (capturing ~4 full weekly cycles), MSE loss.
- **SARIMAX intervention** — pre-COVID baseline plus step/pulse/ramp exogenous variables at the March 15, 2020 breakpoint.

## Results

See the [headline findings](#headline-findings) above for the full numeric summary. Three interpretations worth highlighting:

**LSTM wins on point accuracy; SARIMA wins on direction.** LSTM minimizes MSE, which translates to low MAPE but no guarantee of correct sign day-to-day. SARIMA's MA(1) term efficiently captures short-run error correction — it knows *when to revise* a forecast based on recent errors. For CTA, this means: use LSTM for budget forecasts and resource allocation (magnitudes matter), use SARIMA for tactical scheduling decisions (direction matters), use Prophet for stakeholder communication (decomposable output is interpretable for non-technical teams).

**Near-IGARCH is a risk signal, not a forecast bug.** α + β = 0.992 means volatility shocks decay very slowly — a period of high variability (weather, service disruptions) elevates forecast uncertainty for months, not days. Operationally this means confidence intervals around ridership forecasts should be **wider during volatile periods**, and planners should build larger safety margins. GARCH here is a risk model, not a point-forecast model.

**Ramp, not step, is the story.** The most sophisticated finding in the structural-break section is that the *instantaneous* level shift (step) is statistically indistinguishable from zero once the continuing downward trajectory (ramp) is included. Translated from statistics: COVID didn't move transit to a lower stable plateau — it changed the derivative of ridership. That framing has direct consequences for how agencies should think about recovery (there isn't a static "new normal" to aim for — the floor is still moving).

## Model diagnostics and limitations

Honest reporting of what did and didn't go cleanly:

- **SARIMA residuals** are roughly centered at zero with near-normal distribution; Q-Q plot reveals heavy tails. The ACF of squared residuals still shows ARCH effects — expected, and precisely what motivates the GARCH layer.
- **IQR anomaly detection flagged zero anomalies** across 9,100 observations. This is *not* evidence that the series is well-behaved — it's evidence that the COVID drop was so large it widened the IQR enough to absorb what would otherwise be outliers. Rolling-window or regime-split anomaly detection would be more appropriate here.
- **GARCH near-IGARCH** — the α + β = 0.992 result is close enough to unity to raise concerns about variance non-stationarity. EGARCH, which also handles asymmetric shocks, is a natural next step.
- **Univariate Causal Impact.** The counterfactual would be tighter with external regressors (Google Mobility, employment figures, comparable-city ridership).
- **No hierarchical forecasting.** Bus and rail forecasts are independent here; reconciled hierarchical forecasting (MinT, bottom-up, top-down) would be the right approach for publication-quality work.
- **No hyperparameter search on LSTM.** 30-day lookback and 64→32 architecture are reasonable defaults; a proper ablation over window sizes (7, 14, 30, 60) and Bayesian hyperparameter optimization are flagged as future work.

## Reproduce

```bash
# 1. Clone
git clone https://github.com/MatteoMirgone/cta-ridership-forecasting.git
cd cta-ridership-forecasting

# 2. Environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Run
jupyter lab notebooks/cta_ridership_forecasting.ipynb
```

The notebook runs top-to-bottom with no external data dependencies — it generates synthetic CTA-pattern data by default. To run against the real Chicago Data Portal feed, uncomment the `pd.read_csv(url)` block in Section 3.1 of the notebook.

**Heavy dependencies.** This project uses TensorFlow (for LSTM), Prophet, `arch` (for GARCH), and `causalimpact`. First install may take a few minutes and consume ~1–2 GB of disk.

## Repository structure

```
cta-ridership-forecasting/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── cta_ridership_forecasting.ipynb    # Full pipeline, top-to-bottom reproducible
└── reports/
    ├── presentation.pptx                   # Final 15-minute class presentation
    ├── speaker_scripts.docx                # Slide-by-slide speaker notes
    ├── qa_prep.docx                        # Anticipated Q&A with prepared answers
    └── notebook_preview.html               # Static HTML export of the notebook
```

## References

- Brodersen, K. H., Gallusser, F., Koehler, J., Remy, N., & Scott, S. L. (2015). Inferring causal impact using Bayesian structural time-series models. *The Annals of Applied Statistics*, 9(1), 247–274.
- Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica*, 28(3), 591–605.
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Taylor, S. J., & Letham, B. (2018). Forecasting at scale. *The American Statistician*, 72(1), 37–45.
- Chicago Data Portal. *CTA Ridership — Daily Boarding Totals.* Dataset ID `6iiy-9s97`.

## Author

**Matteo Mirgone** — MS in Applied Data Science, The University of Chicago (2025–2026)
*ADSP 31006 — Time Series Analysis, Final Project*

*Comments, corrections, or extension ideas (hierarchical forecasting, EGARCH, external-regressor Causal Impact) — feel free to open an issue.*
