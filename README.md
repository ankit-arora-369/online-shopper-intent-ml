# Shopper Intent Studio — Predicting Online Purchase Intention

**BITS Pilani WILP · M.Tech (AIML) · Machine Learning · Assignment 2**

An end-to-end classification study on the UCI *Online Shoppers Purchasing Intention*
dataset: five classifiers, six evaluation metrics each, and an interactive Streamlit
front-end for exploring the results.

---

## a. Problem Statement

E-commerce sites see a large volume of browsing sessions, but only a small fraction end
in a purchase. Identifying **which sessions are likely to convert** — while the session
is still in progress — lets a retailer target real-time interventions such as discount
prompts, free-shipping offers, or live-chat assistance at the visitors most likely to
respond.

This project frames that as a **binary classification** problem:

> Given behavioural and contextual attributes of a single browsing session, predict
> whether the session ended in a transaction (`Revenue = True`) or not.

The business context makes the problem asymmetric. Only **15.6%** of sessions convert,
so a model that predicts "no purchase" every single time would already be ~84% accurate
while being commercially useless. **Recall** (catching real buyers), **AUC**
(threshold-independent ranking quality) and **MCC** (balanced under class skew) are
therefore far more informative than raw accuracy — a theme that runs through the
results below.

---

## b. Dataset Description

| Property | Value |
|---|---|
| **Name** | Online Shoppers Purchasing Intention Dataset |
| **Source** | UCI Machine Learning Repository — [Dataset ID 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) |
| **DOI** | [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q) |
| **License** | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| **Donated** | 30 August 2018 |
| **Rows (raw)** | 12,330 sessions |
| **Rows (after removing 125 exact duplicates)** | **12,205** |
| **Features** | **17** (10 continuous + 7 categorical) |
| **Target** | `Revenue` — binary (`True` = transaction completed) |
| **Class balance** | 1,908 purchases vs 10,297 non-purchases → **15.63% positive** |
| **Missing values** | None |
| **Train / hold-out split** | 9,764 / 2,441 — stratified 80/20, `random_state=2025` |

Each row is one user session, collected over a one-year period and deliberately
constructed so that no two sessions belong to the same user, campaign or period.

### Continuous features (10) — standardised with `StandardScaler`

| Feature | Meaning |
|---|---|
| `Administrative` | Number of account/admin pages visited |
| `Administrative_Duration` | Seconds spent on those pages |
| `Informational` | Number of informational pages visited |
| `Informational_Duration` | Seconds spent on those pages |
| `ProductRelated` | Number of product pages visited |
| `ProductRelated_Duration` | Seconds spent on product pages |
| `BounceRates` | Google Analytics average bounce rate of pages visited |
| `ExitRates` | Google Analytics average exit rate of pages visited |
| `PageValues` | Google Analytics average page value — the strongest single predictor |
| `SpecialDay` | Closeness to a special occasion (e.g. Valentine's Day), scaled 0–1 |

### Categorical features (7) — one-hot encoded

| Feature | Meaning |
|---|---|
| `Month` | Month of the session (10 distinct values) |
| `OperatingSystems` | Coded operating system identifier |
| `Browser` | Coded browser identifier |
| `Region` | Coded geographic region |
| `TrafficType` | Coded traffic source (20 values) |
| `VisitorType` | `Returning_Visitor` / `New_Visitor` / `Other` |
| `Weekend` | Whether the session fell on a weekend |

> **Note on the attribute count.** The UCI page describes the file as *"10 numerical and
> 8 categorical attributes"* — that count of 8 includes `Revenue`, which is the class
> label rather than an input. Excluding the target leaves **10 continuous + 7 categorical
> = 17 features**, which is exactly the figure UCI reports in its own *"# Features: 17"*
> field and the number used throughout this report. The raw CSV therefore has 18 columns:
> 17 features + 1 target.

### Preprocessing

All preprocessing lives inside a scikit-learn `Pipeline`, so it is fitted on the
training split only and applied identically at inference time — no leakage:

1. Exact duplicate rows dropped (125 removed).
2. `Revenue` and `Weekend` normalised from booleans to 0/1 integers.
3. Continuous block → median imputation → `StandardScaler`.
4. Categorical block → most-frequent imputation → `OneHotEncoder(handle_unknown="ignore")`.
5. Stratified 80/20 split; the 20% hold-out is never seen during fitting or tuning and
   is saved verbatim as `test_data.csv`.

### Assignment compliance

| Requirement (Step 1 of the brief) | Required | This dataset |
|---|---|---|
| Source: public repository (Kaggle or UCI) | Kaggle / UCI | **UCI**, Dataset ID 468 |
| Problem type | binary *or* multi-class | **Binary** (`Revenue`) |
| Minimum feature size | ≥ 12 | **17** ✔ |
| Minimum instance size | ≥ 500 | **12,330** ✔ (24× the minimum) |

### Citation

> Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset].
> UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

Introductory paper: Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019).
*Real-time prediction of online shoppers' purchasing intention using multilayer
perceptron and LSTM recurrent neural networks.* **Neural Computing and Applications**,
31, 6893–6908.

---

## c. GitHub Repository Link

> **Repository:** https://github.com/ankit-arora-369/online-shopper-intent-ml

> **Live Streamlit app:** `https://online-shopper-intent-ml-zpm7mkydsrpcj3hnyhep5m.streamlit.app`

*(Paste the Streamlit Community Cloud URL above once the app is deployed, then commit
the change — both links must be live in the submitted PDF.)*

### Repository structure

```
online-shopper-intent-ml/
├── app.py                        Streamlit front-end
├── requirements.txt              pinned dependencies
├── README.md                     this file
├── test_data.csv                 stratified 20% hold-out split (2,441 rows)
├── DEPLOYMENT_GUIDE.md           build → deploy → submit runbook
├── data/                         raw dataset (gitignored, fetched on demand)
└── model/
    ├── train_models.py           training + tuning + evaluation
    ├── fetch_dataset.py          downloads the raw CSV from UCI
    ├── metrics.json              hold-out metrics + chosen hyper-parameters
    ├── feature_schema.json       column contract used to validate uploads
    └── pipeline_*.joblib         five fitted pipelines
```

### Reproducing the results

```bash
pip install -r requirements.txt
python model/fetch_dataset.py
python model/train_models.py --csv data/online_shoppers_intention.csv
streamlit run app.py
```

---

## d. Models Used

Five classifiers were trained on identical splits. Each was tuned by **5-fold stratified
cross-validation** on the training set, optimising **ROC-AUC** (the appropriate objective
for an imbalanced binary target). Reported figures are on the **untouched 2,441-row
hold-out split** at the default 0.50 decision threshold.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8554 | 0.8942 | 0.5273 | 0.7330 | 0.6134 | 0.5381 |
| Decision Tree | 0.8349 | 0.9101 | 0.4840 | **0.8298** | 0.6114 | 0.5458 |
| kNN | 0.8787 | 0.8573 | **0.8258** | 0.2853 | 0.4241 | 0.4404 |
| Naive Bayes | 0.6506 | 0.7745 | 0.2813 | 0.7932 | 0.4154 | 0.3053 |
| **Random Forest (Ensemble)** | **0.8796** | **0.9153** | 0.5940 | 0.7277 | **0.6541** | **0.5865** |

*Bold = best in column.*

### Selected hyper-parameters

| Model | Chosen configuration | CV ROC-AUC |
|---|---|---|
| Logistic Regression | `C=0.05`, `class_weight='balanced'` | 0.9051 |
| Decision Tree | `max_depth=5`, `min_samples_leaf=40`, `class_weight='balanced'` | 0.9223 |
| kNN | `n_neighbors=45`, `weights='distance'` | 0.8643 |
| Naive Bayes | `var_smoothing=1e-3` | 0.7845 |
| Random Forest | `max_depth=18`, `min_samples_leaf=4`, `class_weight='balanced_subsample'`, `n_estimators=400` | 0.9303 |

> **Important context for reading the accuracy column.** The majority-class baseline on
> this hold-out set is **84.35%** (2,059 of 2,441 sessions do not convert). Decision Tree
> and Naive Bayes actually score *below* that baseline on accuracy, and Logistic
> Regression only just clears it — yet all three are genuinely useful models. This is
> exactly why the assignment's inclusion of AUC and MCC matters.

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| **Logistic Regression** | Remarkably competitive for a linear model — AUC 0.8942 and MCC 0.5381 put it within 0.05 MCC of the winner. Grid search selected strong regularisation (`C=0.05`) together with balanced class weights, which deliberately shifts the decision boundary toward the minority class: recall climbs to 0.7330 while precision settles at 0.5273. The strong result indicates the classes are largely linearly separable once `PageValues`, `ExitRates` and `BounceRates` are standardised. Best choice when interpretable coefficients, tiny model size and millisecond latency matter more than the last few points of F1. |
| **Decision Tree** | Achieves the **highest recall of all five models (0.8298)** — it catches 83% of genuine buyers. The trade-off is the lowest accuracy (0.8349) and weakest precision among the tree-based models (0.4840), because balanced class weights plus a shallow structure make it over-predict the positive class. Tuning deliberately chose a *small* tree (`max_depth=5`, `min_samples_leaf=40`); deeper variants overfitted sharply in cross-validation. That a 5-level tree still reaches AUC 0.9101 shows the predictive signal is concentrated in a handful of splits, dominated by `PageValues`. Most attractive when the cost of missing a buyer far exceeds the cost of a wasted incentive. |
| **kNN** | The precision specialist and the clearest cautionary tale in the table. Precision of **0.8258** is by far the highest — when kNN predicts a purchase it is right 83% of the time — but recall collapses to **0.2853**, missing over 70% of real buyers. The cause is structural: with `n_neighbors=45` and only 15.6% positives, almost every neighbourhood is majority-negative, so few sessions ever cross the 0.50 probability threshold. Its headline accuracy of 0.8787 looks strong but sits barely above the 84.35% majority baseline. Distance-based similarity also degrades in the 73-dimensional space produced by one-hot encoding (curse of dimensionality), giving it the second-lowest AUC (0.8573). A textbook demonstration of why accuracy alone must never decide a model on imbalanced data. |
| **Naive Bayes** | Weakest model on four of six metrics: accuracy 0.6506, AUC 0.7745, F1 0.4154 and MCC 0.3053. Two of its core assumptions are violated on this dataset. First, **conditional independence** clearly fails — `Administrative`/`Administrative_Duration`, `ProductRelated`/`ProductRelated_Duration` and `BounceRates`/`ExitRates` are strongly correlated pairs, so correlated evidence is effectively double-counted and probabilities become overconfident. Second, `GaussianNB` assumes per-class normality, whereas the duration and rate features are heavily right-skewed and zero-inflated. The result is a model that floods the positive class (recall 0.7932) at very poor precision (0.2813), misclassifying roughly a third of all sessions. Still valuable as a near-instant baseline that established the floor the other models had to beat. |
| **Random Forest (Ensemble)** | **Best overall**, leading on accuracy (0.8796), AUC (0.9153), F1 (0.6541) and MCC (0.5865), and also topping the cross-validation leaderboard (CV AUC 0.9303) — so its win is a stable property, not a lucky hold-out split. Bootstrap aggregation with per-split feature subsampling decorrelates the individual trees, which removes the single Decision Tree's variance problem while retaining its ability to model non-linear interactions such as `PageValues` × `VisitorType` × `Month`. Combined with `balanced_subsample` weighting, it strikes the best precision/recall balance in the table (0.5940 / 0.7277) rather than winning one at the expense of the other. Cost is interpretability and a ~9.5 MB artifact versus a few KB for Logistic Regression. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble).** It wins four of the six required metrics outright, and the two it does not win are each claimed by a model that achieves them through a degenerate trade-off — kNN buys precision 0.8258 by sacrificing recall down to 0.2853, and the Decision Tree buys recall 0.8298 by dropping precision to 0.4840. Random Forest is the only model that is strong on both sides simultaneously. Judged by **MCC (0.5865)** — the most trustworthy single number under 15.6% class imbalance because it accounts for all four confusion-matrix quadrants — it leads the field by a clear margin (next best: Decision Tree at 0.5458). **Runner-up worth noting:** Logistic Regression delivers 92% of the winner's MCC from a model thousands of times smaller and fully interpretable, making it the pragmatic choice if the model had to be deployed at the edge or explained to a business stakeholder. |

---

## Streamlit Application

The deployed app exposes the full study interactively:

| Required feature | Where it lives |
|---|---|
| **Dataset upload option (CSV)** | Sidebar → *Test data* → file uploader (with the bundled `test_data.csv` as a fallback) |
| **Model selection dropdown** | Sidebar → *Classifier* → all five models |
| **Display of evaluation metrics** | **📈 Metrics** tab — all six metrics as live cards, plus ROC curve and the values recorded at training time |
| **Confusion matrix / classification report** | **🧮 Confusion Matrix** tab — annotated heatmap, TN/FP/FN/TP breakdown, and the full classification report |

Additional functionality beyond the requirement:

- **📋 Overview** — dataset summary, class-balance chart, sample rows
- **🔮 Predictions** — per-session purchase probabilities, probability histogram, CSV download
- **🏆 Comparison** — all five models re-scored live on the uploaded file, sortable table, grouped metric bar chart, and overlaid ROC curves
- **Decision-threshold slider** — every metric and the confusion matrix recompute live, making the precision/recall trade-off discussed above directly explorable

All metrics shown in the app are computed **live on whatever CSV is loaded**, not read
from a cached file — uploading `test_data.csv` reproduces the comparison table above
exactly.

---

## Tech Stack

`Python` · `scikit-learn 1.7.2` · `pandas` · `NumPy` · `Streamlit` · `Matplotlib` · `seaborn` · `joblib`

---

*Submitted for Machine Learning Assignment 2 — Work Integrated Learning Programmes
Division, BITS Pilani.*
