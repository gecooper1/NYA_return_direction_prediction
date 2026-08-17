# NYSE Composite Index: Next-Day Return Direction Classification Project
#### A project investigating the ability of classical, ensemble and deep-learning ML models to predict the next-day return direction of the NYSE Composite Index (NYA) from price-derived and volume-derived technical features.

## Overview

The aim of this project is to investigate the efficacy of the following machine learning models to predict the next-day return direction (up/down) of the NYSE Composite Index, when trained from stationary price-derived and volume-derived features:

1. A dummy classifier, which always predicts up.
2. K-nearest neighbours (KNN) classifier.
3. Logistic regression classifier.
4. Decision tree classifier.
5. Random forest classifier.
6. XGBoost (XGB) classifier.
7. LightGBM (LGBM) classifier.
8. Multi-layer perceptron (MLP).

The first four models were implemented and trained using the scikit-learn package for Python. The MLP was implemented and trained using PyTorch, using early stopping and learning rate scheduling.

#### Classification vs Regression

The focus of this project is to predict return directions (a binary classification problem), rather than predict the returns themselves (a regression problem). Aside from yielding a simpler prediction problem, a return direction is simpler to interpret, whereas a return magnitude is harder to meaningfully evaluate without a full trading strategy.

#### The Efficient-Market Hypothesis

The (weak) <em>efficient-market hypothesis</em>, originally formulated by E. Fama [[1]](#1), postulates that asset prices reflect all publicly available information. A corollary of the hypothesis is that it is not possible to predict future asset prices from historic data. This project should be viewed as an empirical investigation of the efficient-market hypothesis using data from the NYSE Composite Index, rather than trying to devise a model for a profitable trading strategy.

#### Scope and Simplifications

The following simplifications were made for tractability purposes:

1. Only a single index was considered (NYA), rather than the full range of indices present in the original dataset.

2. Only dates after 1 January 2001 were considered (see below for justification).

3. A binary classification problem (up/down) was considered, as opposed to any multi-class classification problem (e.g. up/flat/down).

4. Only price- and volume-derived technical features are considered; no macroeconomic or sentiment data was included.

## Data

The dataset used in this project was sourced from the [**`Stock Exchange Data`**](https://www.kaggle.com/datasets/mattiuzc/stock-exchange-data/data) Kaggle dataset - the original data for the Kaggle dataset was sourced from Yahoo Finance. This dataset includes data from 14 composite indices, including NYA. The `indexProcessed.csv` file was loaded into the notebook, which has been pre-processed to remove null values.

#### Raw Data Features

| Label | Meaning |
|---|---|
| `index` | Ticker symbol for indices |
| `date` | Date of observation |
| `open` | Opening price in local currency |
| `high` | Highest price during the trading day in local currency |
| `low` | Lowest price during the trading day in local currency |
| `close` | Closing price in local currency |
| `adj_close` | Closing price adjusted for dividends and stock splits |
| `volume` | Number of shares traded during the trading day |
| `closeUSD` | Close price in USD |

#### Data Preparation

The dataset contains data for the NYA index from 1965. The decision was made to restrict to dates after 1 January 2001 for the following two reasons:

1. In order to reduce the size of the dataset to something tractable to work with on a personal laptop.
2. An analysis of the dataset for the NYA index (carried out elsewhere from the notebook) reveals that all dates before 1 January 2001 have volume entries all equal to 0, consistent with a data-availability issue.

Since the local currency for the NYA index is USD, `closeUSD` is redundant. A sanity check also revealed that all adjusted closing prices were equal to the unadjusted closing prices, so `adj_close` is also redundant.

After restricting to the NYA index and dates after 1 January 2001, and removing the two redundant features, a check revealed no missing values in the dataset. 

The `pandas_market_calendars` library was used to check for any valid NYSE trading days not present in the dataset, or days in the dataset which were not valid trading days (neither type of date was found). NYSE close days (such as weekends and US federal holidays) are thus not present in the dataset - as such, "next day" should be interpreted throughout as next trading day, not next calendar day, and so on.

## Feature Engineering

#### Target Feature

The target feature to predict was the sign of the log return of the next trading day relative to the current trading day:

$$ y_t = 1[r_{t+1} \geq 0], \quad r_{t+1} := \log (P_{t+1} / P_t) = \log(P_{t+1}) - \log(P_t). $$

Here $P_t$ denotes the closing price (in USD) at the end of day $t$, and $\log$ denotes the natural logarithm (to base $e$). $y_t = 1$ signifies that the closing price at the end of the next day $t+1$ was greater than or equal to the closing price at the end of day $t$, whereas $y_t = 0$ signifies that the closing price at the end of the next day $t+1$ was strictly less than the closing price at the end of day $t$.

Note that the final entry in the dataset has no valid label, and so was excluded.

#### Engineered Explanatory Features

1. The following calendar features:
    
    - Day of week.
    - Quarter.
    - Whether the day was at the beginning or end of a quarter (with 2 January being the first day of Q1, due to 1 January always being a close day).
    - Whether the day was immediately before or after a NYSE close day. 

2. Log returns relative to the previous day: $r_{t} = \log(P_t/P_{t-1})$.

    Log returns were considered in this project over returns $(P_{t+1} - P_t)/P_t$ due to being additive and due to being stationary in time (as confirmed in EDA via an augmented Dickey-Fuller test).

3. Lagged returns $(r_{t-1}, \dots, r_{t-5})$ for the previous five days.

    This directly captures short-term mean reversion and momentum in the closing prices.

4. For each of the raw features `open`, `volume` and `close`: exponential moving averages (EMAs) over short (12 previous days) and long (26 previous days), using the default smoothing factor $\alpha = 2/(n+1)$ and `adjust = False` (warm-up values were manually set to `NaN`).

5. For each raw feature $\mathrm{feature} \in \{$`open`, `volume`, `close`$\}$ and each window $n \in \{12, 26\}$, the following derived features were computed:

    - The price/volume relative to the EMA (with an error term $\varepsilon = 10^{-10}$ to avoid division by zero or taking the logarithm of zero): $\log((\mathrm{feature}_t + \varepsilon) / (\mathrm{EMA}_n(\mathrm{feature})_t + \varepsilon))$.

        This provides a stationary, scale-free measure of how the series for that feature has deviated from the corresponding EMA.

    - The EMA crossover: $\log((\mathrm{EMA}_{12}(\mathrm{feature})_t + \varepsilon) / (\mathrm{EMA}_{26}(\mathrm{feature})_t + \varepsilon))$, comparing the EMAs over the short and long windows.

6. Rolling volatilities (rolling standard deviations) of the log returns over short (10 days) and long (21 days) windows.

    This captures the current volatility regime, and is motivated by the well-documented phenomenon of <em>volatility clustering</em> [[2]](#2) (informally: large changes in returns are followed by subsequent large changes in returns of either sign, and similarly for small changes). 

7. The (logarithmic) Relative Strength Index (RSI), computed using the EMAs of gains and losses in the log returns, using 14-day rolling windows and Wilder smoothing with constant $\alpha = 1/14$ (following [[3]](#3)). 

    The RSI is an indicator of momentum, comparing the strength of the NYA index on days where returns are positive to days where returns are negative. An RSI above 70 indicates an overbought condition, and an RSI below 30 indicates an undersold condition.

    Log returns were used rather than raw price differences to avoid the non-stationarity that arises from raw price levels drifting over a 20-year sample.

#### Warm-Up/Cool-Down Periods

The warm-up period with the longest window (26 days) determined the warm-up period, and the cool-down period was determined by the target feature (1 day). After removing dates in these periods, the dataset `df_clean` used for model training and evaluation consisted of all trading days between 7 February 2001 and 27 May 2021 inclusive, a period of 5108 trading days.

## Exploratory Data Analysis

<em>NB: EDA was carried out on the full dataset (including the test period), rather than the training dataset only. For feature selection purposes, only the training dataset was considered.</em>

#### Closing Prices

##### Time Series Plot:

![Closing price time series](images/ts_close.png)

The time series plot of the closing prices exhibits three clearly identifiable structural features over the 20 year window:

1. A long-term upward trend, with the index rising from approximately 6,700 at the start of 2001 to a peak above 16,000 in early 2021, an approximate 2.5× increase over the period.

2. Two clear bear-market periods: the collapse of the dot-com bubble of 2001–2003, during which the index fell from approximately 6,800 to a trough near 4,700; and the Global Financial Crisis (GFC) of 2008–2009, which produced a sharper decline from around 10,000 to approximately 4,200, a fall of nearly 60% from the preceding peak.

3. A sharp but short-lived crash during the beginning of 2020, corresponding to the onset of COVID-19. This is visible as a near-vertical drop from approximately 13,500 to 8,900 in Q1 2020, followed by an equally rapid recovery and continuation of the prior upward trend through 2021.

Crucially, the raw closing prices are <em>non-stationary</em> (as confirmed by an augmented Dickey-Fuller test) — it exhibits a clear increasing long-run drift without mean-reverting behaviour. This is the primary motivation for the use of log returns throughout the feature engineering and modelling stages, rather than raw price levels.

##### EMA Crossover Plot:

![Closing price EMA time series](images/ts_close_crossover.png)

The closing price EMA crossover $\log((\mathrm{EMA}_{12}(\mathrm{feature})_t + \varepsilon) / (\mathrm{EMA}_{26}(\mathrm{feature})_t + \varepsilon))$ oscillates around zero (normally taking values between ±0.02), consistent with a stationary, de-trended feature. The series is noticeably more volatile during crisis periods, with distinctive negative peaks corresponding to the GFC (at approximately -0.09) and the onset of COVID-19 (at approximately -0.11).

#### Opening Prices

##### Time Series Plot:

![Opening price time series](images/ts_open.png)

The time series plots for the opening and closing price series are near-identical in shape, as expected; the daily gap between them reflects intraday price movement only. 

#### Volume

##### Time Series Plot:

![Volume time series](images/ts_volume.png)

The time series plot for daily trading volume has a distinct structural pattern from the plots for the opening/closing prices. Volume was relatively low and gradually rising through the early 2000s, spiked sharply to its highest levels during the GFC, and has since settled into a broadly stable range with continued day-to-day variability, albeit with increased spikes correlating to the onset of COVID-19.

The fact that volume is notably elevated during high-volatility crisis periods motivates the inclusion of volume-derived features: volume behaviour provides information about market conditions orthogonal to price-based indicators.

##### EMA Crossover Plot

![Volume EMA time series](images/ts_volume_crossover.png)

The volume EMA crossover time series plot is noisier than the equivalent crossover plot for closing prices, reflecting the higher day-to-day variability of trading activity. The series oscillates around zero without any noticeable trend, again consistent with stationarity. The series does not exhibit the same levels of negative excursions during the GFC that are visible in the closing price crossover; indeed, crisis conditions inflate both short- and long-term volume averages simultaneously, so the crossover does not necessarily show as strong of a directional shift.

#### Log Returns

##### Time Series Plot:

![Log return time series](images/ts_log_return.png)

The daily log return series has a qualitatively different character from the raw closing price: it fluctuates around zero throughout the sample without any visible trend, consistent with stationarity. 

The log return series is visually dominated by volatility clustering fluctuations. Three episodes stand out in particular: scattered elevated volatility during 2001–2002 (dot-com aftermath), a sustained period of extreme volatility during the GFC, and the sharp spike in both positive and negative extremes in Q1 2020 during the COVID-19 crash. The latter two periods saw daily moves in excess of 10%. Outside these episodes, the series is calmer, with typical daily moves of under 1%.

##### Rolling 10-Day Volatility Plot:

![Log returns 10-day rolling volatility time series](images/ts_log_return_volatility.png)

The 10-day rolling volatility in log returns (standard deviation of log returns over the preceding 10 trading days) makes the volatility clustering more directly visible. The baseline level of approximately 0.005–0.015 during calm periods stands in sharp contrast to the crisis spikes: GFC-era volatility reaches approximately 0.066, and COVID-19-era volatility peaks at approximately 0.075. The return to low volatility after each crisis is gradual rather than immediate, consistent with the persistent autocorrelation of squared returns shown below.

##### Distribution Plot:

![Log returns distribution](images/dist_log_return.png)

The distribution plot for the log returns is bell-shaped and centred approximately around zero, albeit with hallmark signs of a leptokurtic distribution (consistent with the results of [[2]](#2)), with a higher peak and heavier tails than expected for a normal distribution. The distribution is slightly asymmetric and negatively skewed, with the left tail extending further than the right.

##### Distribution Summary Statistics:

| Statistic | Value |
|---|---|
| Mean | 0.000174 |
| Variance | 0.000155 |
| Standard deviation | 0.01246 |
| Skewness | −0.595 |
| Excess kurtosis | 12.74 |
| Jarque-Bera statistic | 35,005 |
| Jarque-Bera $p$-value | < 10<sup>-10</sup> |

The mean is positive but very close to zero, consistent with daily returns being dominated by noise (with a standard deviation of 1.25%). The skewness of −0.595 represents an asymmetry between negative and positive extremes: large losses tend to be sharper and more sudden than large gains. The excess kurtosis of 12.74 is large, and signifies that the distribution is heavily leptokurtic: extreme returns occur far more frequently than a normal distribution model would predict. The departure from normality is confirmed with a Jarque-Bera $p$-value essentially indistinguishable from zero.

##### Autocorrelation Function Plots:

![Log returns autocorrelation plots](images/autocorr_log_return.png)

<em>Top panel: autocorrelation function (ACF) plot of log returns over 37 lags.</em>
<em>Middle panel: ACF plot of squared log returns over 37 lags.</em>
<em>Bottom panel: ACF plot of squared log returns over 100 lags.</em>

The values of the ACF in the top panel mostly fall within the highlighted 95% confidence band centred around zero, with a few exceptions (lags 1, 16, 18 and 34). The lag-1 value is statistically significant but economically modest — a −0.10 autocorrelation at lag 1 indicates slight mean reversion at the daily frequency, i.e. an above-average return today is very weakly associated with a below-average return tomorrow, and vice versa (similar stories are true for the other indicated lags). This is consistent with the findings of [[2]](#2), and provides some motivation for the inclusion of lagged returns as features in the classifier. On the other hand, the log return series as a whole has negligible linear autocorrelation. This is consistent both with the efficient-market hypothesis and with the well-documented phenomenon of the absence of linear autocorrelation in asset returns, again as reported in [[2]](#2).

The values of the ACF for the squared log returns in the middle and bottom panels, which records day-to-day variation in the magnitude (but not direction) of the log returns, provide a notable contrast to the ACF plot of the log returns, with large, positive and highly persistent autocorrelations being exhibited. The lag-2 autocorrelation is approximately 0.50, an economically more-significant figure than -0.10, and remains above 0.20 out to lag 23, taking around 40 lags to first reach the 95% confidence band. This persistence in the positivity of the ACF of the square of the log returns is another tell-tale sign of the phenomenon of volatility clustering, and is another well-documented phenomenon [[2]](#2). 

The presence of volatility clustering provides an empirical motivation for the inclusion of rolling volatility as a feature in the classifier.

##### Stationarity

A statistical confirmation of the stationarity of the log return prices is provided by the augmented Dickey-Fuller test, which produced a $p$-value of 6.22 × 10<sup>-30</sup>. For comparison, the $p$-value for the ADF test on the closing prices produced a $p$-value of 0.971, consistent with a non-stationary time series. This stationarity distinction is the primary justification for using log returns as features rather than raw prices, and for excluding raw price-level and volume-level variables from the model.

#### Log RSI

##### Time Series Plot:

![Log RSI time series](images/ts_log_rsi.png)

The (logarithmic) RSI oscillates throughout the sample within its theoretical range of [0, 100], with the conventional oversold (30) and overbought (70) reference lines marked. The series visits the oversold region most frequently and most deeply during the GFC and COVID-19 crashes, with readings as low as approximately 10–15 during the worst drawdown periods, while prolonged readings above 70 occur during sustained bull market phases. Outside of extreme periods the RSI fluctuates between 30 and 70, spending the majority of its time in the 40–65 range. 

The series shows no overall trend and no structural breaks, providing confirmation that computing RSI from log returns yields a stationary feature.

#### Calendar Features

The proportion of "up" (next-day return ≥ 0) vs. "down" days across several calendar groupings is reported below.

##### By Day of Week

| Day | P(up) | P(down) |
|---|---|---|
| Monday | 0.529 | 0.471 |
| Tuesday | 0.544 | 0.456 |
| Wednesday | 0.557 | 0.443 |
| Thursday | 0.550 | 0.450 |
| Friday | 0.519 | 0.480 |

There is a modest day-of-week pattern, with Wednesday and Thursday having the highest proportion of up days (~55–56%) and Friday and Monday the lowest (~52–53%). The overall proportion of up days across all days is approximately 54%, reflecting the long-run upward drift of the index. The differences across days are small, with a spread of approximately 4 percentage points between the highest (Wednesday) and lowest (Friday).

##### By Quarter

| Quarter | P(up) | P(down) |
|---|---|---|
| Q1 (Jan–Mar) | 0.530 | 0.470 |
| Q2 (Apr–Jun) | 0.547 | 0.452 |
| Q3 (Jul–Sep) | 0.524 | 0.476 |
| Q4 (Oct–Dec) | 0.558 | 0.442 |

Q4 has the highest proportion of up days (55.8%), and Q3 the lowest (52.4%). The differences between quarters are again small, with a spread of less than 4 percentage points between Q3 and Q4.

##### By Quarter Start/End Proximity and Market Close Proximity

| Condition | P(up) | P(down) |
|---|---|---|
| Non-quarter-start days | 0.540 | 0.460 |
| Quarter-start days | 0.536 | 0.464 |
| Non-quarter-end days | 0.539 | 0.461 |
| Quarter-end days | 0.625 | 0.375 |
| Non-pre-closure days | 0.545 | 0.455 |
| Pre-closure days | 0.522 | 0.477 |
| Non-post-closure days | 0.544 | 0.456 |
| Post-closure days | 0.526 | 0.474 |

The most notable observation here is the quarter-end day effect: the proportion of up days on the final trading day of each quarter is 62.5%, considerably above the sample average. This likely reflects institutional rebalancing or "window dressing" behaviour at quarter ends. However, there are only around 80 quarter-end days in the full sample, making this estimate subject to wide uncertainty (indeed, this and all other calendar features fail the mutual information test carried out during feature selection). Quarter-start days show essentially no difference from other days (53.6% vs. 54.0%). Pre- and post-closure days are very marginally below average in their up proportion, but the differences are negligible (a fraction of a percentage point).

## Train-Test Split

The cleaned dataset `df_clean` was split chronologically into training and testing datasets, according to an (approximate) 85%/15% split. The date range for the training dataset was calculated to be all dates up to and including 10 May 2018, leading to a training dataset size of 4341 and a testing dataset size of 767. No shuffling was applied at any stage.

#### Class Proportions

| Dataset | P(up) | P(down) |
|---|---|---|
| Training | 0.537 | 0.463 |
| Testing | 0.555 | 0.445 |

Both sets have a mild majority-up class imbalance, consistent with the long-run upward drift of the index observed in the EDA. The test set is slightly more up-skewed than the training set (55.5% vs. 53.7%), which is worth keeping in mind when interpreting the performance of the "always-up" baseline model later on.

## Feature Selection

<em>NB: feature selection analysis was carried out on the training dataset only.</em>

Independently of any data-driven feature selection, the following (non-relative) features were excluded on non-stationarity grounds:

`close`, `open`, `high`, `low`, `volume`, `open_ema_12`, `open_ema_26`, `close_ema_12`, `close_ema_26`, `volume_ema_12`, `volume_ema_26`.

These features drift over the 20-year sample (NYA close ranges from approximately 6,000 to 16,000), meaning that after `StandardScaler`, they effectively encode the era of the market rather than a directional signal.

#### Mutual Information

The mutual information (MI) between each candidate explanatory feature and the response feature (`label`) was computed using `sklearn.feature_selection.mutual_info_classif`, using only the training dataset. The resulting MI table is as follows:

| Feature | MI |
| --- | --- |
| `log_return` | 0.0124 |
| `open_ema_crossover` | 0.00754 |
| `close_rel_ema_26` | 0.00407 |
| `volume_ema_crossover` | 0.00254 |
| `log_rsi` | 0.00253 |
| `close_ema_crossover` | 0.00182 |
| `volume_rel_ema_12` | 0.00131 |
| `log_return_lag_5` | 0.000706 |
| `quarter` | 0.000578 |
| `day_of_week` | 0.000403 |
| `log_return_volatility_21` | 0.000233 |
| `quarter_end` | 0.000175 |
| `before_close` | 0.000165 |
| `after_close` | 0.000127 |
| (all other features) | < 10<sup>-6</sup> |

#### Filtering Rules

A threshold of MI > 10<sup>-3</sup> was applied as a soft filter - this meant that all categorical features (including all calendar-based features) were dropped. 

As a secondary soft filter of the remaining features, if two features shared a correlation $\rho$ with $|\rho| > 0.9$, the feature with the lower MI was dropped. For reference, the correlation heatmap of the numerical features is displayed below:

![Correlation heatmap](images/correlation_heatmap.png)

#### Remarks

We make the following observations from the above MI table correlation heatmap:

1. Every categorical feature has MI at least an order of magnitude smaller than the smallest retained numerical feature. In other words, none of the calendar features carry meaningfully exploitable information about next-day direction once assessed formally on training data alone.

2. Raw price levels (`open`, `high`, `low`, `close`) and their EMAs are highly correlated with each other at, exactly as expected for a set of variables all closely tracking the same non-stationary trend. 

3. The correlation of every candidate feature with `label` is very small: the largest magnitude is 0.04, for `log_return`. This is an early, direct indication, before any model is fit, that the predictive relationship being sought is weak, consistent with the near-zero return autocorrelation established in the EDA.

#### Final Selected Features

The following 13 features were chosen for model training and testing:

| Feature | Description |
|---|---|
| `log_return` | Present day's log return (lag 0 relative to target) |
| `log_return_lag_1` – `log_return_lag_5` | Previous 5 days' log returns |
| `open_ema_crossover` | Log ratio of 12-day to 26-day EMA of opening price |
| `close_rel_ema_26` | Log ratio of closing price to its 26-day EMA |
| `volume_ema_crossover` | Log ratio of 12-day to 26-day EMA of volume |
| `volume_rel_ema_12` | Log ratio of volume to its 12-day EMA |
| `log_rsi` | 14-day RSI computed from log returns |
| `log_return_volatility_10` | 10-day rolling standard deviation of log returns |
| `log_return_volatility_21` | 21-day rolling standard deviation of log returns |

Despite many of these features having almost zero MI, all log return volatilities and log return lags were retained on conceptual grounds, as discussed earlier.

## Model Training and Evaluation

#### Cross-Validation Framework

For model selection (for all models except the dummy classifier and the PyTorch MLP), a walk-forward (expanding-window) cross-validation schema with 5 folds was used, using `sklearn.model_selection.TimeSeriesSplit`. The class proportions in each fold are as follows:

| Fold | P(down) | P(up) |
|---|---|---|
| Fold 1 | 0.437 | 0.563 |
| Fold 2 | 0.473 | 0.527 |
| Fold 3 | 0.469 | 0.531 |
| Fold 4 | 0.452 | 0.548 |
| Fold 5 | 0.456 | 0.544 |

Class balance is broadly stable across folds, with "up" consistently the majority class in every fold (ranging from 52.7% to 56.3%). There is no fold showing a reversal to "down" being the majority.

For the MLP, a single chronological validation split (of the final 15% of entries of the training dataset) for early stopping was used, rather than walk-forward CV.

#### Hyperparameter Selection

Hyperparameter selection (for all models except the dummy classifier and the MLP) uses `RandomizedSearchCV` with (up to) 50 iterations per model (see notebook). Due to class imbalance being sufficiently mild, ROC AUC was chosen as the scoring metric.

#### MLP Setup

0. Device: MPS backend (host system was an Apple Silicon system).

1. Layers: Linear(13→32) → BatchNorm1d → ReLU → Dropout(0.3), then Linear(32→16) → BatchNorm1d → ReLU → Dropout(0.3) → Linear(16→1), producing a raw logit as output.
    - Number of trainable parameters: 1089.

2. Loss: `BCEWithLogitsLoss` with `pos_weight = n_neg / n_pos` computed from the inner training split, analogous to `class_weight='balanced'` in sklearn models.

3. Optimiser: Adam, learning rate 10<sup>-3</sup>, weight decay 10<sup>-4</sup>.

4. Scheduler: `ReduceLROnPlateau` with factor 0.5 and patience 10 epochs.

5. Early stopping: patience of 25 epochs on validation loss, with the best-validation-loss checkpoint restored at the end of training.

A shallow two-layer MLP is used rather than an LSTM or other recurrent architecture. This choice is motivated in part by the fact that the 13 selected features already explicitly encode temporal structure through lagged returns, EMA-derived ratios, RSI, and rolling volatility, so a recurrent architecture would not have access to meaningfully different temporal information than already received in the inputted feature vector. With a training set size in the low thousands after the inner validation split, a recurrent model would additionally carry a higher risk of overfitting.

#### Results Summary

| Model | Best hyperparameters | Best CV ROC AUC | Test ROC AUC |
|---|---|---|---|
| Always-up baseline | — | 0.5000 | 0.5000 |
| KNN classifier | `n_neighbors=20, weights=uniform, p=1` | 0.5093 | 0.4975 |
| Logistic regression classifier | `C=0.01, max_iter=1000, l1_ratio=0, class_weight=balanced, solver=saga` | 0.5128 | 0.4995 |
| Decision tree classifier | `max_depth=5, min_samples_split=10, min_samples_leaf=1, max_features=sqrt, class_weight=balanced` | 0.5186 | 0.4965 |
| Random forest classifier | `n_estimators=10, max_depth=5, min_samples_split=10, min_samples_leaf=1, max_features=None, class_weight=None` | 0.5194 | 0.4701 |
| XGBoost classifier | `n_estimators=500, max_depth=3, learning_rate=0.2, min_child_weight=3, subsample=1, colsample_bytree=1` | 0.5074 | 0.5101 |
| LightGBM classifier | `n_estimators=200, max_depth=8, num_leaves=31, learning_rate=0.1, class_weight=balanced, subsample=1, colsample_bytree=0.8` | 0.5123 | 0.4958 |

| Model | Training ROC AUC | Test ROC AUC | Early stopping epoch | Best val loss |
|---|---|---|---|---|
| MLP | 0.5758 | 0.5089 | 48 | 0.6437 |

No model achieves a test ROC AUC score meaningfully above 0.5. All sklearn models have CV scores sitting in a narrow band of 0.507–0.519, only marginally above the 0.50 baseline that a model guessing at random would be expected to achieve on average. The MLP has a slightly better training ROC AUC of 0.5758, but the training curve displays signs of early over-fitting (see below).

More notably, six of the seven real models achieve a <i>lower</i> ROC AUC on the test set than the trivial always-up baseline, with only the XGBoost (0.5101) and MLP (0.5089) models exceeding it, and only marginally. Random forest is the weakest performer on the test set at 0.4701, meaningfully <i>below</i> random guessing. Interestingly, XGBoost had an improved ROC AUC score on the test set than for any of the CV scores, but this is almost certainly explained more by noise than by any genuine skill in the model.

#### Fold Trajectory Analysis (sklearn Models)

![Per-fold walk-forward CV ROC AUC by model](images/cv_fold_trajectories.png)

This plot provides a key diagnostic for model evaluation, helping to explain the summary table above. 

Rather than showing a smooth trend (whether improving with more training data or declining due to regime drift), the per-fold scores for every real model are highly volatile and cross each other repeatedly across the five folds, with no consistent ordering of models and no consistent trajectory shape. Fold 2 produces a sharp spike for the tree-based models (decision tree, random forest reaching ≈0.56–0.57), while fold 5 produces a spike specifically for the gradient-boosted models (XGBoost, LightGBM reaching ≈0.54–0.55) — but these spikes do not recur in adjacent folds for the same models, and different model families spike in different folds. The always-up baseline, by construction, sits exactly at 0.5 in every fold.

The above patterns are consistent with the primary contribution to the per-fold validation scores being noise, rather than any genuine stable learning. Each fold's validation set contains only a few hundred trading days, and daily direction prediction is inherently high-variance (a handful of correctly or incorrectly classified crisis days can swing a fold's ROC AUC substantially). The absence of any consistent cross-fold trend, either improving or degrading argues against any occurrence of a regime shift concentrated at the train/test boundary. Instead, the picture is one of a very weak and unstable signal being chased by hyperparameter search across noisy folds, with different configurations "winning" by fitting fold-specific noise rather than a genuinely generalisable pattern.

#### Training Curve (MLP)

![MLP training curve](images/training_curve.png)

Training stopped early at epoch 48, after the 25-epoch patience window elapsed without improvement in the validation loss after epoch 23.

The most notable feature of this curve is that training loss and validation loss diverge almost immediately: the training loss decreases (albeit with noticeable noise) over the entire 48-epoch period, from a high of 0.6546 to a low of 0.6367, whereas the validation loss effectively plateaus throughout the entire period, remaining between 0.6437 and 0.6471 with no noticeable improvement. This is a textbook sign of early over-fitting. The implementation of the `ReduceLROnPlateau` scheduler to reduce the learning rate does little to recover improvement in the validation loss. This is consistent with the model never having entered a productive optimisation regime, and instead learning non-generalisable patterns in the restricted testing dataset alone: the test ROC AUC of 0.5089 is only marginally than the always-up baseline classifier and is comparable to the similarly-poor performances of the other models considered.

#### Classification Reports

<i>P denotes precision, R denotes recall.</i>

| Model | Down: P / R / F1 | Up: P / R / F1 | Accuracy |
|---|---|---|---|
| Always-up baseline | 0.00 / 0.00 / 0.00 | 0.56 / 1.00 / 0.71 | 0.56 |
| KNN classifier | 0.44 / 0.45 / 0.45 | 0.55 / 0.54 / 0.54 | 0.50 |
| Logistic regression classifier | 0.44 / 0.53 / 0.48 | 0.55 / 0.46 / 0.50 | 0.49 |
| Decision tree classifier | 0.43 / 0.55 / 0.48 | 0.54 / 0.41 / 0.47 | 0.48 |
| Random forest classifier | 0.42 / 0.22 / 0.29 | 0.55 / 0.76 / 0.63 | 0.52 |
| XGBoost classifier | 0.43 / 0.44 / 0.44 | 0.55 / 0.54 / 0.54 | 0.50 |
| LightGBM classifier | 0.44 / 0.47 / 0.45 | 0.55 / 0.51 / 0.53 | 0.49 |
| MLP | 0.45 / 0.47 / 0.46 | 0.56 / 0.54 / 0.55 | 0.51 |

Support: 341 "down" days, 426 "up" days.

For all genuine models except the random forest classifier, precision and recall for both classes cluster closely around 0.50, i.e. barely better than chance. The random forest classifier stands out for a distinctly imbalanced error pattern, as evidenced by the corresponding confusion matrix below.

#### Confusion Matrices

The full set of confusion matrices (displaying for each true label the proportions of predicted labels for trading days with the given true label) can be found in the notebook. Here we include a couple of notable examples.

##### Random Forest Classifier

![Normalised confusion matrix: random forest](images/cm_random_forest.png)

Random forest predicts "up" for the large majority of days regardless of the true label: 78% of true "down" days and 76% of true "up" days are both classified as "up".

##### LightGBM Classifier

![Normalised confusion matrix: LightGBM classifier](images/cm_lgbm.png)

For comparison, the error profile of the LightGBM classifier is close to evenly split between correct and incorrect predictions across both classes, without directional bias.

#### Calibration Curves

The full set of calibration curve plots (plotting mean predicted probability against the observed proportions of positives within each of 10 probability bins, arranged by increasing predicted probability) can be found in the notebook (for each plot, the default `strategy='uniform'` option was used - below the "perfectly calibrated" line signifies overconfident predictions, above signifies under-confident predictions); again, we discuss a few notable examples. Note that with a test set size of 767 divided into 10 bins, the more extreme bins likely contain only a handful of observations (especially with many models rarely predicting "up" class probabilities near 0 or 1), so erratic behaviour at tails is likely more a small-sample artifact than a strong indication of poor model calibration.

##### Logistic Regression Classifier/MLP

![Calibration curves: logistic regression classifier](images/calib_curve_lr.png)

![Calibration curves: MLP](images/calib_curve_mlp.png)

The calibration curves for the logistic regression and MLP classifiers have their predicted probabilities sit tightly around 0.50, and in this narrow band the model is reasonably well-calibrated. This is the calibration signature expected of a model that has implicitly learned there is very little discriminative signal to work with.

##### Random Forest Classifier

![Calibration curves: random forest classifier](images/calib_curve_rf.png)

Aside from being poorly calibrated, the most striking observation is that every one of the observations in the model's most confident "up" bin were all misclassified. This is consistent with the random forest model predicting "up" most of the time, regardless of the true label, and signifies that the model's most confident "up" predictions carry the same low weight as the least confident "up" predictions.

##### XGBoost Classifier

![Calibration curves: XGBoost classifier](images/calib_curve_xgb.png)

The calibration curves for the XGBoost classifier display reasonable behaviour around 0.50, but the "up" tail shows anomalous behaviour, with the most confident "up" bin having a smaller proportion of correct classifications (≈0.40) than all but the least confident "up" bin. Despite being the model with the highest test ROC AUC score, the classification performance of the XGBoost classifier is worse at the extremes than the logistic regression or MLP models.

## Conclusion

None of the models considered showed any meaningful predictive skill for predicting the direction of the returns of the next trading day, beyond random guessing. All but two of the genuine models (XGBoost, MLP) had a worse test ROC AUC score than the baseline "always up" classifier; for these latter two models, the baseline ROC AUC score of 0.50 was exceeded only marginally. This was despite implementing standard approaches to handling time-series data (strict chronological train-test splitting, not shuffling observations, implementing walk-forward cross-validation, stationarity-motivated feature selection) and engineering features using well-established technical indicators.

#### Further Remarks

1. The outcome is consistent with the (weak) efficient-market hypothesis, that historic asset data cannot be used to meaningfully predict future asset prices. The near-zero linear autocorrelation of the log returns is also consistent with the efficient-market hypothesis and with previously documented findings in the literature.

2. The absence of any consistent trend in the per-fold walk-forward CV trajectories (improving, degrading, or otherwise) for the sklearn models suggests that the small amount of apparent CV skill visible in the results table is most likely explainable as noise from small validation folds being incidentally exploited by hyperparameter search, rather than any stable, generalisable pattern. This is supported by the best CV-configuration models failing to replicate the already-modest performance on the testing dataset.

3. None of the features considered had any significant mutual information with the target feature (next day return direction), with the highest MI being only 0.0124 (for `log_return`), and most features having an MI at least an order of magnitude below this, including all calendar-derived features. This is very likely also a key contributor to the above outcome.

## Limitations and Suggestions for Future Work

1. The scope of the dataset used in the project (only one index, covering a period of only a couple of decades) is limited, leading to small-sample artifacts being present, as well as undersized validation datasets being used in walk-forward cross-validation. Extending to multiple indices would also allow to test whether features transfer across markets and whether multi-market features (e.g. correlations or overnight effects from Asian/European markets) improve prediction. 

2. Only price- and volume-derived features (as well as basic calendar features) are included in the dataset. The inclusion of macroeconomic data (e.g. interest rate spreads, economic surprise indices) or sentiment data could also be carried out to determine whether this leads to improved predictive performance.

3. A formulation using more than two classes (e.g. up/flat/down with a volatility-scaled threshold) would better handle the noise around zero, in order to handle small log return changes that are essentially indistinguishable from zero, but for which in the current binary formulation misclassification carries the same penalty as misclassifying more significant log return changes.

4. A fair comparison between the MLP and the sklearn models requires that the MLP be trained using the same walk-forward cross-validation framework (e.g. using `skorch`), rather than a single fixed validation split.

5. The models considered in this project were restricted to standard classical, ensemble, and basic deep learning approaches. Future work could investigate more specialised architectures better suited to the specific issues this project identified, such as the following: 
    - Meta-labeling approaches, in which a secondary model learns when to trust a primary directional prediction, directly targets the poor probability calibration observed across most models.
    - Regime-switching models (e.g. hidden Markov models) could formally test the volatility-clustering-driven hypothesis that a single global model may be poorly suited to averaging across the qualitatively different market conditions identified in the dataset. 
    - A stacked ensemble of the existing models could be explored to determine whether their differing, seemingly uncorrelated error profiles (e.g. the random forest classifier's bias towards predicting "up", contrasted with the more balanced error profiles of the boosted models) contain complementary information not captured by any single model in isolation.

## References

<a id="1">[1]</a> Fama, E. (1970). *Efficient Capital Markets: A Review of Theory and Empirical Work.* J. Finance **25** (2): 383-417. [`https://doi.org/10.2307/2325486`](https://doi.org/10.2307/2325486)

<a id="2">[2]</a> Cont, R. (2001). *Empirical Properties of Asset Returns:
Stylized Facts and Statistical Issues.* Quant. Finance **1** (2): 223-236. [`https://doi.org/10.1080/713665670`](https://doi.org/10.1080/713665670)

<a id="3">[3]</a> Wilder, J. (1978). *New Concepts in Technical Trading Systems.* Winston-Salem, North Carolina, USA: Hunter Publishing Company. ISBN 0-89459-027-8.