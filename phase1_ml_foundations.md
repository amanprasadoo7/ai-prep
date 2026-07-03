# Phase 1 — ML Foundations (The Data Layer)

> **Scope:** NumPy/Pandas fluency, EDA, data cleaning, feature engineering, and the leakage-proof end-to-end tabular pipeline. Models themselves are Phase 2 — here we build the layer that decides whether any model can succeed.
>
> **Why this phase matters more than it looks:** In real ML work and in interviews, ~70–80% of the difference between a working and a broken model is in *this* layer. When an interviewer asks "your model overfit — why?" or "your offline metric looked great but production tanked — what happened?", the honest answer is almost always something in Phase 1: leakage, a bad split, an encoding computed on the whole dataset, or a distribution shift you never inspected.
>
> **How to use this doc:** Read a section → do its drills → answer its Q&A out loud (interview simulation) → only then move on. Don't passively read. The cheatsheet at the end is for revision, not first learning.

---

## Table of Contents
1. [NumPy — the compute substrate](#1-numpy--the-compute-substrate)
2. [Pandas — labeled data manipulation](#2-pandas--labeled-data-manipulation)
3. [EDA — a repeatable methodology](#3-eda--a-repeatable-methodology)
4. [Data cleaning](#4-data-cleaning)
5. [Feature engineering](#5-feature-engineering)
6. [Data leakage — the deep dive](#6-data-leakage--the-deep-dive)
7. [Train/val/test discipline & the pipeline pattern](#7-trainvaltest-discipline--the-pipeline-pattern)
8. [The Phase 1 project (your deliverable)](#8-the-phase-1-project-your-deliverable)
9. [Consolidated interview Q&A](#9-consolidated-interview-qa)
10. [Drills](#10-drills)
11. [One-page cheatsheet](#11-one-page-cheatsheet)

---

## 1. NumPy — the compute substrate

### 1.1 Mental model
A NumPy `ndarray` is a **contiguous block of typed memory** plus metadata describing how to interpret it. That single fact explains almost everything: why it's fast (no per-element Python objects, operations run in C over contiguous memory), why `dtype` matters, and why *views* vs *copies* behave the way they do.

Anatomy of an array:
- **`shape`** — tuple of dimension sizes, e.g. `(1000, 20)` = 1000 rows, 20 cols.
- **`dtype`** — element type (`float64`, `int32`, `bool`, ...). One dtype for the whole array.
- **`strides`** — bytes to step in memory to move one element along each axis. You rarely touch this, but it's *why* transposing or slicing can be free.
- **`ndim`**, **`size`** — number of dimensions, total element count.

```python
import numpy as np
a = np.arange(12).reshape(3, 4)
a.shape    # (3, 4)
a.dtype    # dtype('int64')
a.strides  # (32, 8) on a 64-bit int array
```

### 1.2 Vectorization (the whole point)
Vectorization = expressing computation as array operations instead of Python loops. It's faster (C-level loops, SIMD, no Python object overhead) **and** clearer once you internalize it.

```python
# Slow, Pythonic
result = [x**2 for x in data]
# Fast, vectorized
result = data ** 2

# Conditional logic without a loop
np.where(scores > 0.5, 1, 0)          # binary threshold
np.clip(values, 0, 100)               # cap to a range
```

Rule of thumb: **if you're writing a `for` loop over array elements, stop and look for the vectorized form.** Loops in NumPy are a code smell (exceptions exist — irreducibly sequential logic — but they're rare in ML preprocessing).

### 1.3 Broadcasting (the concept most people fumble)
Broadcasting lets NumPy operate on arrays of *different* shapes without copying data. **The rules**, applied by comparing shapes **right-to-left** (trailing dimension first):

1. If the arrays differ in number of dimensions, the smaller one is padded with 1s on the **left**.
2. Two dimensions are compatible if they are **equal**, or **one of them is 1**.
3. A size-1 dimension is stretched to match the other.
4. If any dimension is incompatible → `ValueError`.

```python
X = np.random.rand(1000, 20)     # (1000, 20)
mean = X.mean(axis=0)            # (20,)  -> treated as (1, 20)
Xc = X - mean                    # (1000, 20) - (1, 20) -> OK, subtract column means

col = np.arange(1000).reshape(1000, 1)   # (1000, 1)
X + col                                   # (1000,20)+(1000,1) -> OK, add per-row value

# FAILS: (1000,20) vs (1000,) -> right-aligns to (1000,20) vs (1,1000) -> 20 vs 1000 -> error
X - X.mean(axis=0)  # fine (20,)
X - X.mean(axis=1)  # BREAKS: (1000,) -> need X - X.mean(axis=1, keepdims=True)
```

**The single most common broadcasting bug:** reducing along `axis=1` gives shape `(n,)`, which right-aligns wrong. Use `keepdims=True` to keep it as `(n, 1)`.

### 1.4 Axis semantics (memorize this)
`axis` = *the dimension that gets collapsed*.
- `axis=0` collapses rows → one value **per column** (aggregates down the rows).
- `axis=1` collapses columns → one value **per row** (aggregates across the columns).

```python
X.sum(axis=0)   # column sums, shape (n_cols,)
X.sum(axis=1)   # row sums, shape (n_rows,)
X.mean(axis=0)  # feature means — this is what you standardize with
```
Interview-safe phrasing: *"axis is the axis you eliminate."*

### 1.5 Views vs copies (silent-bug territory)
- **Basic slicing** (`a[1:5]`, `a[:, 2]`) returns a **view** — same memory. Mutating the view mutates the original.
- **Fancy indexing** (integer array `a[[0,2,4]]`) and **boolean masks** (`a[a > 0]`) return **copies**.

```python
a = np.arange(10)
v = a[2:5]      # view
v[0] = 999      # a is now modified!  a[2] == 999

c = a[[2,3,4]]  # copy
c[0] = -1       # a untouched
```
Use `.copy()` when you need to be sure. This bites people who slice a DataFrame's underlying array and mutate it expecting isolation.

### 1.6 Numerical stability (interviewers love this)
Floating point is finite precision. Two things worth knowing cold:
- **Never compare floats with `==`.** Use `np.isclose(a, b)`.
- **Log-sum-exp trick.** `softmax`/log-likelihoods overflow when you exponentiate large numbers. Subtract the max first:
  ```python
  # unstable:  np.exp(x) / np.exp(x).sum()
  # stable:
  z = x - x.max()
  softmax = np.exp(z) / np.exp(z).sum()
  ```
  Same value mathematically, no overflow. You already know this from the transformer work — it's the exact reason attention softmax subtracts the row max.

### 1.7 NumPy pitfalls checklist
- Integer division / dtype surprises: `np.array([1,2,3]) / 2` promotes to float; `//` stays int. Mixed-dtype ops upcast.
- `np.nan` propagates: `np.array([1, np.nan]).mean()` → `nan`. Use `np.nanmean`, `np.nansum`.
- `nan != nan` is `True` — that's *why* `df.isna()` exists instead of `== np.nan`.
- Forgetting `keepdims=True` before broadcasting a reduction back.
- Mutating a view thinking it's a copy.
- Huge arrays: `float64` doubles memory vs `float32`; downcast when precision allows.

---

## 2. Pandas — labeled data manipulation

### 2.1 Mental model
A `Series` is a **1-D NumPy array + a labeled index**. A `DataFrame` is a **dict of Series sharing one index** (think: columns are Series, all aligned on the same row index). The **index is not decoration** — it drives alignment, joins, and grouping. Most "why did my columns fill with NaN?" bugs are silent index misalignment.

### 2.2 Selection: `loc` vs `iloc` vs `[]`
| Accessor | Selects by | Slice endpoint |
|---|---|---|
| `df.loc[...]` | **label** | **inclusive** |
| `df.iloc[...]` | **integer position** | **exclusive** (like Python) |
| `df[col]` | column by name | — |
| `df[bool_mask]` | rows by boolean | — |

```python
df.loc[10:20, ['age', 'income']]   # label 10..20 INCLUSIVE
df.iloc[0:5, 0:3]                   # first 5 rows, first 3 cols, 5/3 EXCLUSIVE
df[df['age'] > 30]                  # boolean row filter
df.loc[df['age'] > 30, 'income']   # filter rows AND pick a column — preferred
```
**Gotcha:** `df.loc` slicing is *inclusive* of the endpoint — different from every other Python slice. Interviewers ask this.

### 2.3 Chained indexing & `SettingWithCopyWarning`
```python
df[df.age > 30]['income'] = 0      # BAD: chained -> may write to a temporary copy, silently no-op
df.loc[df.age > 30, 'income'] = 0  # GOOD: single .loc call
```
The warning means "you might be assigning to a copy, not the original." Always assign via a **single** `.loc`/`.iloc`. When you deliberately want an independent frame, `df2 = df.copy()`.

### 2.4 Dtypes — where memory and correctness live
- **`object`** usually = Python strings (slow, heavy). Convert to `category` for low-cardinality strings → big memory + speed win and enables ordered categoricals.
- **`category`** — stores codes + a lookup; ideal for repeated string labels.
- **Nullable dtypes** (`Int64`, `boolean`, `string`) support `pd.NA` — integers can hold missing values (classic `int64` cannot, which is why a column with one NaN silently becomes `float64`).
- **`datetime64[ns]`** — parse with `pd.to_datetime`; unlocks `.dt` accessors and time-based operations.

```python
df['city'] = df['city'].astype('category')
df['date'] = pd.to_datetime(df['date'])
df.memory_usage(deep=True)   # see the real cost of object columns
```

### 2.5 `groupby` = split → apply → combine
```python
# aggregate
df.groupby('category')['sales'].agg(['mean', 'sum', 'count'])
# multiple aggregations, renamed (named aggregation)
df.groupby('category').agg(
    avg_sales=('sales', 'mean'),
    n=('sales', 'size'),
)
# transform: returns SAME-shape output aligned to original rows (great for features)
df['sales_vs_group_mean'] = df['sales'] - df.groupby('cat')['sales'].transform('mean')
```
`agg` reduces (one row per group). `transform` broadcasts back to original shape (perfect for group-relative features). `apply` is the flexible-but-slow fallback.

### 2.6 Merging & joining
```python
pd.merge(left, right, on='user_id', how='left')   # keep all left rows
# how: 'inner' | 'left' | 'right' | 'outer'
```
**Traps:**
- **Many-to-many explosion:** if the join key repeats on both sides, output row count multiplies. Always `assert` expected row counts or check key uniqueness (`df['key'].is_unique`) before a merge you assume is 1:1.
- **Key dtype mismatch:** `int` key vs `str` key silently produces zero matches. Align dtypes first.
- **Unintended row loss:** `inner` drops non-matching rows. Use `how='left'` + `indicator=True` to audit match rates.

```python
m = pd.merge(a, b, on='id', how='left', indicator=True)
m['_merge'].value_counts()   # how many matched vs left_only
```

### 2.7 Reshaping
- **`pivot` / `pivot_table`** — long → wide (rows become columns). `pivot_table` also aggregates duplicates.
- **`melt`** — wide → long (columns become rows). The inverse.
- **`stack` / `unstack`** — move levels between index and columns (MultiIndex).

### 2.8 Performance: `apply` is a last resort
Order of preference: **vectorized column ops > built-in `groupby`/`str`/`dt` methods > `map` > `apply` > `iterrows` (almost never)**.
```python
# slow
df['bmi'] = df.apply(lambda r: r['w'] / r['h']**2, axis=1)
# fast (vectorized)
df['bmi'] = df['w'] / df['h']**2
```
`df.iterrows()` is O(slow) — avoid in anything but tiny loops. If you *must* iterate, `itertuples()` is faster.

### 2.9 Pandas pitfalls checklist
- Chained assignment → use single `.loc`.
- Silent index misalignment producing NaN after arithmetic between two Series.
- `object` dtype eating memory; forgetting to parse dates/categoricals.
- Many-to-many merges silently multiplying rows.
- Using `inplace=True` (being deprecated in spirit; prefer reassignment for clarity and chaining).
- `df.append` is removed in modern pandas — use `pd.concat`.
- Aggregating without checking for NaNs (they're skipped by default in `mean`/`sum`, which can mislead).

---

## 3. EDA — a repeatable methodology

EDA isn't "make some plots." It's a **hypothesis-generating, problem-finding** process with three jobs: (1) understand the target and features, (2) surface data-quality problems, (3) generate feature-engineering ideas. Do it as a checklist so you never skip a step under pressure.

### 3.1 The EDA checklist
1. **Shape & schema:** `df.shape`, `df.dtypes`, `df.info()`. How many rows/cols? Right types?
2. **The target first:** distribution, class balance (classification), skew (regression). *This decides your metric and your split strategy.*
3. **Missingness map:** `df.isna().mean().sort_values(ascending=False)`. Which columns, how much, and is missingness itself informative?
4. **Univariate:** per-column distributions (`describe()`, histograms for numeric, `value_counts()` for categorical). Spot constants, near-constants, absurd ranges.
5. **Cardinality:** `df.nunique()`. High-cardinality categoricals need special encoding; ID-like columns should usually be dropped as features.
6. **Bivariate vs target:** how each feature relates to the target (grouped means, boxplots, correlation). Ranks feature promise.
7. **Multivariate / redundancy:** correlation matrix; spot collinear features.
8. **Leakage sniff test:** any feature suspiciously predictive of the target? Any feature that couldn't exist at prediction time? (See §6.)
9. **Duplicates & consistency:** `df.duplicated().sum()`, inconsistent category spellings.

```python
df.describe(include='all').T          # numeric + categorical summary
df.isna().mean().sort_values(ascending=False).head(20)
df.nunique().sort_values()
df.corr(numeric_only=True)['target'].sort_values()   # feature/target linear signal
```

### 3.2 Correlation — and its limits
- **Pearson** measures *linear* correlation. **Spearman** measures *monotonic* (rank) correlation — use it when relationships are nonlinear or you have outliers/ordinal data.
- Correlation ≠ causation, and **zero correlation ≠ independence** (a perfect parabola has ~0 Pearson correlation).
- High feature-feature correlation flags redundancy/collinearity (matters for linear models, less for trees).

### 3.3 Distribution awareness
Note **skew** (long tails → consider log transform), **outliers** (real signal vs data error?), and **multimodality** (may indicate a hidden subgroup / mixture — a feature-engineering hint). For the *target* in regression, heavy right-skew (prices, counts) often justifies `log1p` transforming the target and inverting predictions.

---

## 4. Data cleaning

**Golden rule that governs this entire section:** any parameter you *learn* from data (a mean for imputation, a category list, a scaler's min/max, an outlier threshold) must be computed on the **training set only**, then applied to validation/test. Learning it on the full dataset is leakage (§6).

### 4.1 Missing data
Categorize the mechanism — it drives your strategy:
- **MCAR** (Missing Completely At Random): missingness independent of everything. Dropping rows is unbiased but wasteful.
- **MAR** (Missing At Random): missingness depends on *observed* data (e.g., income missing more often for a certain job type you *can* see). Impute conditioning on observed features.
- **MNAR** (Missing Not At Random): missingness depends on the *unobserved* value itself (e.g., high earners refuse to report income). Hardest; the fact of missingness is informative — encode it.

**Strategies & trade-offs:**
| Strategy | When | Cost |
|---|---|---|
| Drop rows | MCAR, few missing | Loses data; biased if not MCAR |
| Drop column | >~50% missing, low value | Loses a possibly-useful signal |
| Mean/median impute | Numeric, MCAR-ish | Shrinks variance, distorts correlations; median robust to skew |
| Mode/constant impute | Categorical | Can inflate a category |
| Model-based (KNN, iterative) | MAR, worth the effort | Slower, risk of leakage if careless |
| **Missingness indicator** | MNAR / informative | Adds a `col_was_missing` flag — often the most valuable move |

Practical default: **median-impute numerics, add a `_missing` indicator flag, mode/"Unknown"-impute categoricals** — and always fit the imputer on train only (`sklearn.impute.SimpleImputer` inside a Pipeline).

### 4.2 Duplicates
`df.duplicated().sum()` then `df.drop_duplicates()`. But ask *why* they exist — true duplicates vs legitimately repeated events (two identical transactions can be valid). Dedupe on a business key, not blindly on all columns.

### 4.3 Outliers
Detection: **IQR rule** (outside `Q1 − 1.5·IQR` … `Q3 + 1.5·IQR`), **z-score** (|z| > 3, assumes ~normal), or model-based (isolation forest). **Decision** matters more than detection:
- **Keep** if it's a real, meaningful extreme (fraud, a genuine whale customer) — removing it destroys the signal.
- **Cap/winsorize** to a percentile if it's real but destabilizing for the model.
- **Remove** only if it's clearly a data-entry error (age = 500).
Tree models are largely robust to outliers; linear models and distance-based models are not.

### 4.4 Types, parsing, and consistency
- Parse dates (`pd.to_datetime`), numerics stored as strings (`"1,234"` → strip commas → `float`), booleans stored as `"Yes"/"No"`.
- Standardize categorical spellings: strip whitespace, unify case, map synonyms (`"USA"/"U.S."/"United States"` → one label). `df['x'].str.strip().str.lower()`.
- Validate ranges after parsing (no negative ages, dates in the future where impossible).

---

## 5. Feature engineering

This is where domain thinking beats brute force. Good features can make a simple model beat a fancy model on bad features.

### 5.1 Numerical transforms
- **Scaling** — put features on comparable ranges (matters for linear/SVM/KNN/NN; irrelevant for trees):
  - `StandardScaler` → mean 0, std 1. Default choice.
  - `MinMaxScaler` → [0, 1]. Use when you need bounded input (some NNs).
  - `RobustScaler` → centers on median, scales by IQR. Use when outliers are present.
- **Skew fixes:** `log1p` (handles zeros), Box-Cox/Yeo-Johnson (learns the best power transform). Helps linear models and any assumption of symmetry.
- **Binning/discretization:** turn a continuous feature into buckets (age → age bands). Can capture nonlinearity for linear models and reduce overfitting; loses granularity.

### 5.2 Categorical encoding (know the trade-offs cold)
| Encoding | Best for | Watch out |
|---|---|---|
| **One-hot** | Low cardinality, linear models | Explodes dimensionality at high cardinality |
| **Ordinal / label** | Ordered categories, tree models | Imposes a false order for nominal categories in linear models |
| **Frequency / count** | High cardinality | Collisions (two categories same frequency) |
| **Target/mean encoding** | High cardinality, strong category-target signal | **Leakage magnet** — must be done out-of-fold or with smoothing (§6) |
| **Hashing** | Very high cardinality, streaming | Hash collisions, not interpretable |
| **Embeddings** | Very high cardinality + NN | Needs a model to learn them |

Rule: **trees are fine with ordinal/label encoding; linear models need one-hot** (so the model doesn't read arbitrary integer codes as magnitudes). For high-cardinality, target encoding is powerful *if* you defend against leakage.

### 5.3 Datetime features
From one timestamp, derive: year, month, day, day-of-week, hour, is_weekend, is_holiday, days-since-event, and **cyclical encodings** for periodic features (`sin`/`cos` of hour or month so 23:00 and 00:00 are "close"):
```python
df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)
```

### 5.4 Interaction, aggregation & ratio features
- **Interactions/ratios:** `price_per_sqft = price / area`, `debt_to_income`. Often the strongest single features because they encode domain relationships.
- **Aggregation (group) features:** per-user mean transaction, per-category count. Built with `groupby(...).transform(...)`. **Compute these carefully to avoid temporal leakage** (don't let a row's own future contribute to its aggregate).
- **Polynomial features:** `PolynomialFeatures` for explicit nonlinearity in linear models (use sparingly — combinatorial blowup).

### 5.5 Feature selection (intro; depth in Phase 2)
Reasons to prune: reduce overfitting, cut cost, improve interpretability. Families:
- **Filter** — univariate stats (correlation, mutual information, χ²). Fast, model-agnostic.
- **Wrapper** — recursive feature elimination; retrain repeatedly. Powerful, expensive.
- **Embedded** — the model does it (L1/Lasso zeroes coefficients; tree feature importances). Best default.
Drop near-constant columns and near-duplicate (highly collinear) columns early.

---

## 6. Data leakage — the deep dive

> **This is the highest-leverage concept in Phase 1 and the #1 reason for the "great offline, terrible online" story.** If you master one thing here, make it this.

**Definition:** leakage is when information available during training *would not be available at prediction time*, giving a falsely optimistic evaluation. The model "cheats," you ship it, and it collapses in production.

### 6.1 The three flavors
1. **Target leakage (feature leakage):** a feature encodes the target or something that only exists *after* the target is known. Classic example: predicting whether a customer will churn, and including `account_closed_date` — which only exists *because* they churned. Or a `total_payments` field that's only populated for completed loans when predicting default. **Sniff test:** "At the moment I need to predict, would this value actually be known yet?" If no → drop it.
2. **Train–test contamination (preprocessing leakage):** fitting *any* transform on the full dataset before splitting. Scaling with the global mean/std, imputing with the global median, target-encoding with the global target mean, fitting PCA on all data — all leak test statistics into training. Even "just" computing the mean over train+test contaminates.
3. **Temporal leakage:** in time-ordered data, using future information to predict the past. Random k-fold on time series leaks the future into training folds. Aggregate features that peek ahead ("customer's *lifetime* average" computed with future transactions) leak too.

### 6.2 How to prevent it (the discipline)
- **Split first, then fit everything on train only.** Non-negotiable.
- **Wrap all preprocessing in an sklearn `Pipeline` / `ColumnTransformer`** so `fit` sees only training data and `transform` is reapplied consistently. This is the mechanical guarantee against contamination.
- **For target encoding:** compute encodings **out-of-fold** (encode each fold using the *other* folds' target means) or use smoothing + cross-fitting. Libraries: `category_encoders.TargetEncoder` with CV, or sklearn's `TargetEncoder` (which cross-fits internally).
- **For time series:** use **time-based splits** (`TimeSeriesSplit`), never random shuffling. Ensure every feature is computable using only data up to the prediction timestamp.
- **Audit suspiciously good features:** if one feature gives near-perfect performance, be suspicious *before* being happy. Investigate whether it's leaking.

### 6.3 The tell in interviews
When asked "your validation accuracy was 0.99 but production is 0.70 — what happened?", the leakage answer is gold: *"Most likely leakage — either a feature that isn't available at inference time, or preprocessing fit on the full dataset before splitting, or a random split on temporal data. I'd re-split first, move all fitting into a pipeline fit on train only, and re-examine top features for post-outcome information."*

---

## 7. Train/val/test discipline & the pipeline pattern

### 7.1 Why three splits
- **Train** — fit model parameters.
- **Validation** — tune hyperparameters / select models. You *look* at this repeatedly, so it slowly leaks into your decisions.
- **Test** — touched **once**, at the very end, for an honest final estimate. If you tune on it, it's no longer an honest estimate.

### 7.2 Splitting correctly
- **Stratify** for classification so class ratios are preserved: `train_test_split(..., stratify=y)`. Essential for imbalanced targets.
- **Group splits** when rows aren't independent (multiple rows per user) — keep a user entirely in one split (`GroupKFold`) or the model memorizes users.
- **Time splits** for temporal data — train on past, validate on future (`TimeSeriesSplit`). Never random-shuffle time series.
- Cross-validation (k-fold) gives a more stable estimate than a single split — full treatment in Phase 2, but know it exists and that **all preprocessing must live inside the CV loop.**

### 7.3 The pipeline pattern (memorize this skeleton)
```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

num_cols = ['age', 'income']
cat_cols = ['city', 'plan']

numeric = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale',  StandardScaler()),
])
categorical = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore')),
])
pre = ColumnTransformer([
    ('num', numeric, num_cols),
    ('cat', categorical, cat_cols),
])

# split FIRST
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = Pipeline([('pre', pre), ('clf', SomeEstimator())])
model.fit(X_tr, y_tr)          # every transform fits on train only — leakage-proof
model.score(X_te, y_te)
```
This single pattern is what makes your cleaning/encoding leakage-safe *by construction*. In interviews, drawing this is a strong signal you've built real pipelines.

---

## 8. The Phase 1 project (your deliverable)

**Goal (from your roadmap):** an end-to-end tabular ML pipeline — EDA → features → model → evaluation — on a **real, messy** dataset. The point isn't a great model; it's demonstrating clean, leakage-free process end to end.

### 8.1 Pick a genuinely messy dataset
Good options: a Kaggle dataset with mixed types + missing values + high-cardinality categoricals (e.g., a used-car price dataset, a loan-default dataset, a rental-listings dataset). Avoid squeaky-clean toy sets (Iris, Titanic-lite) — messiness is the learning.

### 8.2 Repo skeleton
```
project/
├── README.md              # problem, data, findings, how to run
├── data/                  # raw/ (gitignored), processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── src/
│   ├── clean.py           # cleaning functions
│   ├── features.py        # feature engineering
│   └── pipeline.py        # the sklearn Pipeline definition
├── tests/                 # a few unit tests on cleaning/features
└── requirements.txt
```

### 8.3 Step-by-step
1. **Frame the problem & metric.** Regression vs classification? Which metric fits the business cost (§ evaluation below)? Decide *before* modeling.
2. **Split immediately.** Hold out a test set (and set up CV on the rest) before touching statistics. This is your leakage firewall.
3. **EDA** (train only): run the §3 checklist. Write down 3–5 concrete hypotheses and data problems found.
4. **Cleaning** (§4): imputation + indicators + type/consistency fixes, all as functions/pipeline steps fit on train.
5. **Feature engineering** (§5): create ratio/aggregation/datetime features; encode categoricals appropriately for your model family.
6. **Assemble the Pipeline** (§7.3): `ColumnTransformer` + estimator, so preprocessing is reproducible and leakage-safe.
7. **Baseline first.** A trivial baseline (predict the mean / majority class, or a plain logistic/linear regression) — every later model must beat it, or it isn't earning its complexity.
8. **Evaluate honestly** (below), then a short **trade-off write-up**.

### 8.4 Evaluation — just enough to close the loop
Pick the metric to match the problem (deep dive is Phase 2):
- **Regression:** MAE (robust, interpretable), RMSE (penalizes big errors), R² (variance explained). Report on the held-out test set.
- **Classification:** accuracy is misleading under imbalance — prefer **precision/recall/F1**, **ROC-AUC** (ranking quality), and **PR-AUC** (better than ROC-AUC when positives are rare). Always look at the **confusion matrix**.
- Compare against the baseline and state the delta.

### 8.5 What "done well" looks like (your differentiator)
- Split happens **before** any fitting; preprocessing lives in a pipeline. (Say this explicitly in the README.)
- A stated baseline and a measured improvement over it.
- A short **"trade-offs I made"** section: why this imputation, why this encoding, what leakage risks you guarded against, what you'd do with more time. This narrative is what turns a project into a **STAR interview story** later (Phase 9).

---

## 9. Consolidated interview Q&A

**Q1. Difference between a view and a copy in NumPy? Why care?**
Basic slicing returns a view (shared memory — mutations propagate); fancy/boolean indexing returns a copy. It matters because accidentally mutating a view corrupts the original array — a silent bug. Use `.copy()` when isolation is needed.

**Q2. Explain broadcasting and one common bug.**
NumPy aligns shapes right-to-left; dimensions are compatible if equal or one is 1, and size-1 dims stretch. Common bug: `X - X.mean(axis=1)` fails because the reduction gives shape `(n,)` which right-aligns incorrectly — fix with `keepdims=True` to get `(n,1)`.

**Q3. `loc` vs `iloc`?**
`loc` is label-based with **inclusive** slice endpoints; `iloc` is integer-position-based with **exclusive** endpoints. Mixing them up either off-by-ones or grabs the wrong rows.

**Q4. What causes `SettingWithCopyWarning` and how do you fix it?**
Chained indexing (`df[mask]['col'] = ...`) may assign to a temporary copy. Fix by using a single `.loc`: `df.loc[mask, 'col'] = ...`.

**Q5. MCAR vs MAR vs MNAR — and why it changes your imputation?**
MCAR: missingness unrelated to anything (dropping is unbiased). MAR: depends on observed features (impute conditionally). MNAR: depends on the missing value itself (the missingness is informative — add an indicator, imputation alone biases you).

**Q6. How do you handle high-cardinality categoricals?**
Options: frequency encoding, hashing, embeddings, or target encoding. Target encoding is strongest but leaks unless done out-of-fold with smoothing. One-hot is a non-starter at high cardinality (dimensionality explosion).

**Q7. When does feature scaling matter?**
For distance- and gradient-based models (KNN, SVM, linear/logistic regression, neural nets). Tree-based models are scale-invariant, so it doesn't matter for them.

**Q8. What is data leakage? Give three types.**
Using information at train time that won't exist at prediction time. (1) Target leakage — a feature that encodes/postdates the outcome. (2) Preprocessing contamination — fitting transforms on train+test. (3) Temporal leakage — using the future to predict the past / random-splitting time series.

**Q9. Your validation score is excellent but production is poor. Diagnose.**
Prime suspect: leakage. Check for post-outcome features, preprocessing fit before splitting, and random splits on temporal data. Also consider train/serve skew and distribution shift. Fix: split first, put all fitting in a pipeline, re-audit top features, use time-based CV if temporal.

**Q10. Why fit preprocessing only on the training set?**
Because scalers, imputers, and encoders *learn parameters from data*. Learning them from test data leaks test information into training and inflates your estimate. A `Pipeline` enforces train-only fitting mechanically.

**Q11. ROC-AUC vs PR-AUC — when do you prefer PR-AUC?**
When the positive class is rare (imbalanced). ROC-AUC can look deceptively high because true negatives dominate; PR-AUC focuses on performance on the positive class, which is what you usually care about.

**Q12. Pearson vs Spearman correlation?**
Pearson captures linear association; Spearman captures monotonic (rank) association and is robust to outliers and nonlinearity. Use Spearman for ordinal or nonlinear relationships.

**Q13. When would you keep vs remove an outlier?**
Keep if it's a genuine, meaningful extreme (removing destroys signal). Cap/winsorize if real but destabilizing. Remove only if it's a clear data-entry error. Note tree models tolerate outliers; linear/distance models don't.

**Q14. Why is `apply` slow and what's better?**
`apply(axis=1)` runs a Python function per row (no vectorization). Prefer vectorized column arithmetic, built-in `str`/`dt`/`groupby` methods, or `map`. Reserve `apply` for logic that truly can't be vectorized.

**Q15. How do you split data when rows aren't independent (e.g., many rows per user)?**
Use grouped splitting (`GroupKFold`/group-aware split) so a user appears in only one split. Otherwise the model memorizes user identity and validation is optimistic.

---

## 10. Drills

Do these hands-on; don't just read them.

**NumPy**
1. Standardize a `(1000, 20)` matrix column-wise using only vectorized ops (no loops), using `keepdims`.
2. Implement a numerically stable softmax over the rows of a 2-D array.
3. Given a 1-D array, replace all values above the 95th percentile with the 95th percentile value (winsorize), vectorized.
4. Explain, then demonstrate, a case where a slice mutation changes the original array and a case where it doesn't.

**Pandas**
5. Load a messy CSV; produce the §3 EDA checklist output (shape, dtypes, missingness map, cardinality, target distribution) in under 15 lines.
6. Build a per-group feature: each row's value minus its group mean, using `groupby(...).transform`.
7. Do a `left` merge and audit match rate with `indicator=True`; deliberately create a many-to-many merge and observe the row explosion.
8. Convert an object column to `category` and a string-date column to datetime; report memory saved with `memory_usage(deep=True)`.

**Cleaning / features / leakage**
9. Write a `ColumnTransformer` pipeline that median-imputes + scales numerics and mode-imputes + one-hot-encodes categoricals, fit on train only.
10. Take a dataset, deliberately introduce target leakage (e.g., a post-outcome column), show inflated CV score, then remove it and show the honest score. Write two sentences explaining the drop.
11. Implement out-of-fold target encoding for one high-cardinality column and compare model score vs naive (whole-data) target encoding — quantify the leakage gap.

---

## 11. One-page cheatsheet

**NumPy**
- `ndarray` = typed contiguous memory + shape/dtype/strides. Vectorize; avoid loops.
- Broadcasting: align right-to-left; dims compatible if equal or one is 1.
- `axis` = the dimension collapsed. `axis=0` → per-column; `axis=1` → per-row.
- Basic slice = **view** (shared memory); fancy/boolean index = **copy**.
- Reductions before broadcasting back → `keepdims=True`.
- Floats: `np.isclose`, never `==`; stabilize softmax with log-sum-exp; `np.nanmean` for NaNs.

**Pandas**
- Series/DataFrame = NumPy + labeled index; index drives alignment.
- `loc` = labels, **inclusive** slices; `iloc` = positions, **exclusive**.
- Assign with a single `.loc`; never chained indexing.
- Dtypes: `category` for repeated strings, nullable `Int64`/`string` for missing, parse dates.
- `groupby.agg` reduces; `groupby.transform` broadcasts back (feature building).
- Merge: check key uniqueness (avoid m:m explosion), align key dtypes, audit with `indicator=True`.
- Performance: vectorized > built-in methods > `map` > `apply` > `iterrows`.

**Cleaning**
- Fit every learned parameter on **train only**.
- Missing: MCAR/MAR/MNAR → drop / conditional impute / indicator flag. Median-impute + `_missing` flag is a strong default.
- Outliers: IQR or z-score; keep (real) / cap (destabilizing) / remove (error). Trees tolerate them.

**Feature engineering**
- Scale for linear/KNN/SVM/NN; not for trees. Robust scaler if outliers.
- Categorical: one-hot (linear, low card), ordinal (trees), target (high card, out-of-fold only), hashing/frequency (very high card).
- Datetime → parts + cyclical sin/cos. Ratios/interactions/group-aggregates are often the strongest features.

**Leakage (the big one)**
- Split **before** any fitting. Wrap preprocessing in a `Pipeline`/`ColumnTransformer`.
- Three types: target (post-outcome feature), preprocessing contamination (fit on all data), temporal (future→past / random split on time series).
- Target encoding must be out-of-fold. Time series → `TimeSeriesSplit`.
- Suspiciously perfect feature → suspect leakage before celebrating.

**Splitting & evaluation**
- Stratify for classification; group-split for repeated entities; time-split for temporal.
- Test set touched **once**. Always set a baseline first.
- Regression: MAE/RMSE/R². Classification: precision/recall/F1, ROC-AUC, PR-AUC (imbalance), confusion matrix.

---

*End of Phase 1. Next up (Phase 2): classical ML — regression, trees, ensembles (XGBoost/LightGBM), the metrics-that-matter deep dive, bias-variance, cross-validation done right, and the leakage traps that show up specifically during model selection.*
