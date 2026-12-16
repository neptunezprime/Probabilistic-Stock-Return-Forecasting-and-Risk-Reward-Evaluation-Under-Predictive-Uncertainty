# Probabilistic Stock Return Forecasting and Risk–Reward Evaluation Under Predictive Uncertainty
MSc project: probabilistic forecasting of 5-day stock returns, and whether forecast distributions improve risk-reward trade decisions. Compares Historical Simulation, GARCH-t, LightGBM quantile regression and a deep-ensemble Student-t model

Table of contents

1. [The story behind this project](#1-the-story-behind-this-project)
2. [Research question and objectives](#2-research-question-and-objectives)
3. [How the project is built (pipeline overview)](#3-how-the-project-is-built-pipeline-overview)
4. [Data](#4-data)
5. [The four forecasting models](#5-the-four-forecasting-models)
6. [Part 1: Are the forecasts honest? (Calibration)](#6-part-1-are-the-forecasts-honest-calibration)
7. [Part 2: Can the forecasts pick better trades? (Decision rules)](#7-part-2-can-the-forecasts-pick-better-trades-decision-rules)
8. [Part 3: Does the classic reward-to-risk rule hold up? (Stop/target brackets)](#8-part-3-does-the-classic-reward-to-risk-rule-hold-up-stoptarget-brackets)
9. [Part 4: Is it skill or luck? (Costs and random-entry nulls)](#9-part-4-is-it-skill-or-luck-costs-and-random-entry-nulls)
10. [Figures produced](#10-figures-produced)
11. [Results summary](#11-results-summary)
12. [Repository structure](#12-repository-structure)
13. [Getting started](#13-getting-started)
14. [Configuration](#14-configuration)
15. [Limitations and honest caveats](#15-limitations-and-honest-caveats)
16. [Future work](#16-future-work)
17. [References](#17-references)
18. [Acknowledgements and licence](#18-acknowledgements-and-licence)

---

## 1. The story behind this project

Most stock-prediction projects ask one question: **will the price go up or down?** A model outputs a single number or a direction, and a trading rule acts on it.

This is a problem, because markets don't give you one future. They give you a *range* of possible futures, each with its own probability. Two stocks can both have a 55% chance of rising over the next week. One might move ±1%, while the other could jump 10% or crash 15%. A directional model treats them the same. A risk manager would not.

Traders also lean on rules of thumb such as *"only take trades with a 1:2 reward-to-risk ratio"*: risk £1 to make £2. On paper this sounds sensible. In practice it assumes that:

- the stop-loss will be filled exactly where it was set (markets gap overnight, so it often isn't), and
- the chance of reaching the target is high enough to make the ratio pay off (which the rule never actually checks).

This project draws on two ideas:

- **Nassim Taleb, *Fooled by Randomness*.** Good-looking results can come from luck, and a strategy has to be tested against what randomness alone would produce.
- **Daniel Kahneman, *Thinking, Fast and Slow*.** People trust simple, confident stories (like "1:2 R:R is good") more than the evidence supports.

So instead of predicting *a* return, this project predicts the **whole distribution** of 5-day returns. It then asks three practical questions:

1. **Are the probabilities honest?** When a model says "60% chance", does the event happen about 60% of the time?
2. **Do honest probabilities lead to better decisions?** Can they pick trades with a higher expected payoff than direction-only signals or fixed reward-to-risk rules?
3. **Does any edge survive reality?** Does it hold after transaction costs, slippage at the stop, and comparison with randomly chosen trades?

---

## 2. Research question and objectives

**Main research question**

> Do calibrated probabilistic forecasts of stock returns support better risk–reward evaluation than directional predictions or conventional fixed reward-to-risk rules?

**Objectives**

| # | Objective | Where it is addressed |
|---|-----------|----------------------|
| O1 | Build probabilistic forecasting models for 5-day stock returns, from simple statistical baselines to machine-learning and deep-learning models | Section 5 |
| O2 | Evaluate how well calibrated each model's predicted distribution is | Section 6, Figs 2–3 |
| O3 | Turn forecast distributions into trading decisions using expected payoff and uncertainty-aware rules | Section 7, Fig 4 |
| O4 | Compare nominal reward-to-risk ratios with what was actually realised, including gap risk at the stop | Section 8, Fig 6 |
| O5 | Test whether performance survives transaction costs and beats random-entry portfolios | Section 9, Figs 5 and 7 |
| O6 | Deliver a reproducible Python research pipeline | Sections 12–14 |

---

## 3. How the project is built (pipeline overview)

```
 ┌──────────────┐    ┌────────────────┐    ┌──────────────────────┐
 │ Market data  │ →  │ Feature        │ →  │ Probabilistic models │
 │ prices + VIX │    │ engineering    │    │ HS · GARCH-t ·       │
 └──────────────┘    │ (returns, vol, │    │ LGBM-QR · DE-t       │
                     │  regime, …)    │    └──────────┬───────────┘
                     └────────────────┘               │
                                                      ▼
                                       ┌──────────────────────────┐
                                       │ Forecast distributions   │
                                       │ of 5-day returns         │
                                       └──────────┬───────────────┘
              ┌───────────────────────────────────┼──────────────────────────────┐
              ▼                                   ▼                              ▼
 ┌─────────────────────────┐   ┌───────────────────────────────┐  ┌───────────────────────────┐
 │ Calibration             │   │ Decision rules                │  │ Stop/target brackets      │
 │ PIT · reliability       │   │ DIR · EV · DE-LCB vs ALWAYS   │  │ nominal vs realised R:R,  │
 └─────────────────────────┘   └──────────────┬────────────────┘  │ gap risk at the stop      │
                                              ▼                   └───────────────────────────┘
                               ┌───────────────────────────────┐
                               │ Portfolio backtest            │
                               │ costs 0/10/25/50 bp ·         │
                               │ random-entry null tests       │
                               └───────────────────────────────┘
```

The analysis uses a strict **time-based split**. Models are trained only on data before the test start date (`CFG["test_start"]`), and every reported result comes from the out-of-sample test period. This avoids look-ahead bias, one of the most common mistakes in financial machine learning.

---

## 4. Data

| Item | Description |
|------|-------------|
| **Asset universe** | <!-- TODO: e.g. constituents of the S&P 500 / a set of N large-cap US stocks --> |
| **Price data** | Daily prices, converted to log returns. <!-- TODO: source, e.g. Yahoo Finance via yfinance --> |
| **Volatility index** | CBOE VIX, aligned to trading days and used as a market-regime indicator |
| **Sample period** | From mid-2010 <!-- TODO: exact start and end dates --> |
| **Test period** | From `CFG["test_start"]` onwards <!-- TODO: date --> |
| **Forecast horizon** | 5 trading days (one trading week) |

**Market context (Figure 1).** The top panel shows the growth of £1 invested in an equal-weighted portfolio of the universe on a log scale, with the start of the test period marked. The bottom panel shows the VIX, with reference lines at **15** (calm markets) and **25** (stressed markets). Showing this first lets the reader see which market conditions the models were tested in.

> **Note:** Raw data files are not stored in this repository. See [Getting started](#13-getting-started) for how to download them again.

---

## 5. The four forecasting models

The models are ordered from simplest to most complex. A complex model should only be preferred if it actually beats the simple ones.

| Code | Model | Type | Main idea | Why it is included |
|------|-------|------|-----------|--------------------|
| **HS** | Historical Simulation | Non-parametric baseline | The future distribution is the empirical distribution of recent past returns | The honest "do nothing clever" benchmark used widely in risk management (e.g. Value-at-Risk) |
| **GARCH-t** | GARCH(1,1) with Student-t errors | Econometric | Volatility clusters: calm periods follow calm periods and turbulent periods follow turbulent ones. Fat tails are modelled with the Student-t distribution | The standard statistical model for financial volatility |
| **LGBM-QR** | LightGBM Quantile Regression | Machine learning (gradient boosting) | Predicts a set of quantiles directly from features, with no fixed distribution shape assumed | A flexible, non-linear, distribution-free ML baseline |
| **DE-t** | Deep Ensemble with Student-t output | Deep learning | Several neural networks each predict the location, scale and tail-thickness of a Student-t distribution. Averaging them captures both data noise and model uncertainty | The main model: it represents *predictive uncertainty* explicitly |

Every model produces a full predictive distribution for each stock and week. From that distribution the pipeline derives:

- **P(5-day return > 0):** the probability the trade makes money
- **P(target before stop):** the probability that a price target is hit before the stop-loss
- **Expected payoff:** the probability-weighted average outcome of a bracketed trade
- **PIT values:** used to test calibration (see below)

---

## 6. Part 1: Are the forecasts honest? (Calibration)

A forecast distribution is only useful if its probabilities can be trusted. Two tools are used.

### 6.1 PIT histograms (Figure 2)

The **Probability Integral Transform (PIT)** takes each realised return and asks: *"What percentile of the predicted distribution did this land on?"*

- If the model is well calibrated, PIT values are **uniform**, and the histogram is flat at height 1 (the dashed line).
- **U-shaped** means the predicted distribution is too narrow: the model is overconfident and surprised too often.
- **Hump-shaped** means the predicted distribution is too wide: the model is underconfident.
- **Skewed** means the model is biased up or down.

### 6.2 Reliability curves (Figure 3)

Forecasts are grouped into deciles of predicted probability, and each group's average forecast is compared with how often the event actually happened.

- **Left panel:** P(5-day return > 0)
- **Right panel:** P(target is reached before stop)

Points on the diagonal mean "when the model says X%, it happens X% of the time". This matters most for the right panel, because the target-before-stop probability feeds directly into the expected-payoff trading rule.

---

## 7. Part 2: Can the forecasts pick better trades? (Decision rules)

Each week, the pipeline turns forecasts into trade selections using these rules:

| Rule | How it selects trades | What it represents |
|------|----------------------|--------------------|
| **ALWAYS** | Takes every candidate trade | The passive benchmark |
| **DIR** | Takes trades where the forecast says "up" (P(return > 0) above a threshold) | A conventional **directional** model |
| **EV** | Takes trades with a positive **expected payoff** under the forecast distribution | Uses the full distribution, not just its direction |
| **DE-LCB** | Takes trades where a **lower confidence bound** on expected payoff, built from the deep-ensemble spread, is positive | Only trades when the model is confident in its edge: uncertainty-aware decision-making |

Rules are written as `RULE|MODEL`, for example `EV|GARCH-t` or `DE-LCB|DE-t`.

### Does the predicted payoff rank trades correctly? (Figure 4)

Trades are sorted into deciles by *predicted* expected payoff, and the *realised* average payoff in each decile is plotted in basis points. A useful model shows a rising pattern: trades it rates higher really do pay more. The dashed line marks the average across all trades. A flat line means the model cannot tell good trades from bad ones, however good its calibration looks.

---

## 8. Part 3: Does the classic reward-to-risk rule hold up? (Stop/target brackets)

Every trade is a **bracket**: a stop-loss below the entry price and a profit target above it, both sized in multiples of the stock's volatility (σ). Several stop distances are tested (`KS_GRID`, e.g. 1σ, 1.5σ, 2σ), each with a range of target distances.

### 8.1 Nominal vs realised reward-to-risk (Figure 6, left)

- **x-axis:** the *nominal* reward-to-risk ratio set on paper (target ÷ stop, e.g. 2 means "1:2")
- **y-axis:** the *realised* ratio, meaning the average winning trade divided by the average losing trade

If trading worked as planned, every point would sit on the dashed "realised = nominal" line. In practice, points that fall **below** the line show that the ratio promised on paper is not delivered.

### 8.2 Gap risk at the stop (Figure 6, right)

For trades closed by the stop, this histogram shows **realised loss ÷ planned stop loss**:

- a value of **1** means the stop filled exactly as planned
- values **above 1** mean the price gapped past the stop, so the loss was bigger than planned

A heavy right tail here is the hidden risk that fixed reward-to-risk rules ignore: the "R" you think you are risking is often not the "R" you actually lose.

---

## 9. Part 4: Is it skill or luck? (Costs and random-entry nulls)

### 9.1 Performance and transaction costs (Figure 5)

- **Left:** cumulative portfolio value (log scale) at **10 bp** round-trip cost for `ALWAYS`, `DIR|DE-t`, `EV|GARCH-t`, `EV|DE-t` and `DE-LCB|DE-t`.
- **Right:** annualised Sharpe ratio at round-trip costs of **0, 10, 25 and 50 bp**.

Strategies that trade more often lose more to costs. A strategy that only looks good at 0 bp is not a real strategy.

### 9.2 Random-entry null distributions (Figure 7)

This is the *Fooled by Randomness* test. For each strategy, many **random portfolios** are built that trade the same number of positions at random. The histogram shows the Sharpe ratios these random portfolios produce, and the coloured line marks the real strategy's Sharpe ratio.

The **rank** in each panel title is the share of random portfolios the strategy beats. A strategy with real skill should sit far in the right tail (e.g. above 95%). One sitting in the middle cannot be told apart from luck.

---

## 10. Figures produced

All figures are shown inline in the notebook and saved as both **PDF** (vector, for the report) and **PNG** to the output folder (`CFG["out_dir"]`). They are sized to IEEE column widths (3.45″ single, 7.1″ double).

| File | Content | Question it answers |
|------|---------|---------------------|
| `fig1_context` | Equal-weight universe growth and VIX, with test period marked | What market conditions were the models tested in? |
| `fig2_pit` | PIT histograms, one per model | Are the predicted distributions calibrated? |
| `fig3_reliability` | Reliability curves for P(up) and P(target before stop) | Can the event probabilities be trusted? |
| `fig4_ev_deciles` | Realised payoff by decile of predicted expected payoff | Does the model rank trades correctly? |
| `fig5_performance` | Cumulative returns at 10 bp; Sharpe vs cost | Does any edge survive transaction costs? |
| `fig6_rr_gap` | Nominal vs realised reward-to-risk; gap risk at the stop | Does the classic reward-to-risk rule deliver? |
| `fig7_random_null` | Strategy Sharpe vs random-entry null distributions | Is the performance skill or luck? |

<!-- Optional: embed key figures once they are pushed, e.g.
![Calibration](figures/fig2_pit.png)
![Performance](figures/fig5_performance.png)
-->

---

## 11. Results summary

> <!-- TODO: fill in with your actual numbers once the final run is complete. Keep claims to what the figures show. -->

| Model | PIT shape | Reliability (P up) | Reliability (P target) | Payoff decile spread (bp) |
|-------|-----------|--------------------|------------------------|---------------------------|
| HS | | | | |
| GARCH-t | | | | |
| LGBM-QR | | | | |
| DE-t | | | | |

| Strategy | Sharpe @ 0 bp | @ 10 bp | @ 25 bp | @ 50 bp | Random-null rank |
|----------|---------------|---------|---------|---------|------------------|
| ALWAYS | | | | | — |
| DIR\|DE-t | | | | | |
| EV\|GARCH-t | | | | | |
| EV\|DE-t | | | | | |
| DE-LCB\|DE-t | | | | | |

**Key findings** <!-- TODO: 3–5 bullet points, e.g. -->
- *Calibration:* …
- *Decision value:* …
- *Reward-to-risk:* …
- *Costs and luck:* …

---

## 12. Repository structure

> Adjust this to match your actual folders.

```
probabilistic-stock-forecasting/
├── README.md                 ← you are here
├── requirements.txt          ← Python dependencies
├── .gitignore                ← excludes data, checkpoints, outputs
├── notebooks/
│   └── main_project.ipynb    ← full pipeline: data → models → evaluation → figures
├── data/                     ← (not tracked) raw and processed data
└── figures/                  ← (optional) saved PDF/PNG figures
```

---

## 13. Getting started

### 13.1 Requirements

- Python 3.10 or later
- Jupyter Notebook or JupyterLab

Main libraries (see `requirements.txt` for exact versions):

```
numpy
pandas
matplotlib
scipy
arch            # GARCH-t
lightgbm        # LGBM-QR
torch           # or tensorflow, whichever the DE-t model uses
yfinance        # if prices are downloaded from Yahoo Finance
```

### 13.2 Installation

```bash
git clone https://github.com/<your-username>/probabilistic-stock-forecasting.git
cd probabilistic-stock-forecasting
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

### 13.3 Running the project

```bash
jupyter notebook notebooks/main_project.ipynb
```

Then run all cells from top to bottom (**Kernel → Restart & Run All**). The notebook will:

1. download and prepare the data
2. train each model on the training period only
3. generate out-of-sample forecasts for the test period
4. run the calibration, decision, bracket and backtest analyses
5. display every figure inline and save it as PDF and PNG

> **Tip:** Training the deep ensemble is the slowest step. To only adjust figures, set `SAVE_FIGS = False` and re-run just the plotting cells.

---

## 14. Configuration

Key settings live in the `CFG` dictionary near the top of the notebook:

| Key | Meaning |
|-----|---------|
| `CFG["test_start"]` | First date of the out-of-sample test period |
| `CFG["out_dir"]` | Folder where figures are saved |
| `KS_GRID` | Stop-loss distances tested, in multiples of σ |
| `g_def` | Default bracket (stop/target pair) used in the main analysis |
| `SAVE_FIGS` / `SHOW_FIGS` | Save figures to disk / display them inline |

---

## 15. Limitations and honest caveats

A project about not being fooled by randomness should be open about its own limits:

- **Survivorship bias:** if the universe is today's index members, stocks that were delisted during the sample are missing. This usually makes results look better than they would have been.
- **Simplified costs:** costs are modelled as a flat round-trip charge. Real costs vary with liquidity, trade size and market conditions.
- **Execution assumptions:** entries and exits use daily data, so moves within the day and the order in which stop and target are hit within a day are approximated.
- **One market, one period:** results come from one asset class and one historical window, and may not carry over to other markets or regimes.
- **Multiple testing:** many rules, models and brackets were compared. The random-entry null tests help, but some apparent edge may still come from trying many combinations.
- **Not investment advice:** this is an academic research project, not a trading system.

---

## 16. Future work

- Add regime-conditional models, e.g. separate behaviour in high- and low-VIX periods
- Apply post-hoc recalibration (e.g. isotonic or conformal methods) to fix any calibration errors found
- Model gap risk directly inside the bracket payoff calculation
- Extend to other asset classes (FX, crypto, ETFs) and to intraday data
- Test portfolio construction that sizes positions by forecast uncertainty instead of equal weighting

---

## 17. References

<!-- Use the same referencing style as your report (not IEEE). Check each entry against the original source. -->

- Blasco, T. *et al.* (2024) 'A survey on uncertainty quantification in deep learning for financial time series prediction', *Neurocomputing*.
- Michańków, J. (2025) 'Forecasting return distributions with CNN and LSTM networks', *arXiv preprint*.
- Salinas, D., Flunkert, V., Gasthaus, J. and Januschowski, T. (2020) 'DeepAR: Probabilistic forecasting with autoregressive recurrent networks', *International Journal of Forecasting*, 36(3), pp. 1181–1191.
- Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017) 'Simple and scalable predictive uncertainty estimation using deep ensembles', *Advances in Neural Information Processing Systems*, 30.
- Bollerslev, T. (1986) 'Generalized autoregressive conditional heteroskedasticity', *Journal of Econometrics*, 31(3), pp. 307–327.
- Ke, G. *et al.* (2017) 'LightGBM: A highly efficient gradient boosting decision tree', *Advances in Neural Information Processing Systems*, 30.
- Gneiting, T., Balabdaoui, F. and Raftery, A.E. (2007) 'Probabilistic forecasts, calibration and sharpness', *Journal of the Royal Statistical Society: Series B*, 69(2), pp. 243–268.
- Taleb, N.N. (2004) *Fooled by Randomness*. 2nd edn. New York: Random House.
- Kahneman, D. (2011) *Thinking, Fast and Slow*. London: Allen Lane.

---

## 18. Acknowledgements and licence

This project was completed as part of the **MSc Data Science** programme at the **University of Wolverhampton**. Thanks to my project supervisor (Julius Odede) and the module team for their guidance.




---

*Built by Mayowa Solomon Adaranijo, data scientist and founder of Bakewells.*
