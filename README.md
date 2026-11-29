# Tenant-ive Plans

**Team Carrier Pigeon:** Abbie Terhoeve, Matthew Stafford, Peter Vo

Predicting the probability that a Gated Rentals tenant moves out in a given week, from tenant features such as income, family size, and commute. Full proposal: [docs/project-proposal-initial.md](docs/project-proposal-initial.md).

- **Data:** anonymized extract covering two properties (Willis Lakes, Crosby Heights). The original delivery (`Gated_Rentals_Dataset.zip`) has 455 households; the client's 2026-11-15 snapshot, which we now model from, has 572 residents, 563 households with weekly data, and 176 move-outs.
- **Model:** a feed-forward neural network that outputs, for each household-week, the probability the household leaves that week (a discrete-time hazard model). A time-delay neural network (TDNN) that also sees the last few weeks of payment history.
- **Baselines:** a Kaplan-Meier survival curve (no tenant features) and a logistic regression on the same inputs as the neural network.
- **Evaluation:** calibration and Brier score at 26 and 52 weeks, scored with bootstrap sampling and grouped k-fold cross-validation; an ablation with and without commute features; a rerun on the highest-confidence subset of the data; and fairness checks.

## Setup

We use [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. The Python version is pinned in `.python-version` (3.13), dependencies in `pyproject.toml`, and exact versions in `uv.lock`.

### 1. Install uv

**macOS:** `brew install uv` · **macOS / Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh` · **Windows (PowerShell):** `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

Check it with `uv --version`.

### 2. Install Python and the dependencies

From the repo root:

```bash
uv sync
```

This downloads Python 3.13 if you don't have it, creates `.venv/`, and installs the exact versions in `uv.lock`. You don't need to activate the venv: run scripts with `uv run`, which always uses the project environment.

**Linux only:** the default `torch` wheel bundles CUDA and is several GB. We don't need a GPU; if the download is a problem, ask before changing the torch source in `pyproject.toml`.

### 3. Unpack the data

**Original dataset** (used for the midterm results):

```bash
uv run python scripts/set-up-repo.py
```

This reads `Gated_Rentals_Dataset.zip`, checks every file against the provider's checksums, and copies the files we use into `data/raw/`, `data/reference/`, and `data/provider-docs/`.

**2026-11-15 snapshot** (the data we model from going forward): the client sent `willis-crosby-resident-data-20261115.zip` separately, and it is not committed. Unzip it into `data/snapshots/2026-11-15/` and check the files:

```bash
mkdir -p data/snapshots/2026-11-15
unzip willis-crosby-resident-data-20261115.zip -d data/snapshots/2026-11-15
cd data/snapshots/2026-11-15 && shasum -a 256 -c SHA256SUMS && cd -
```

All three CSVs should print `OK`.

```
data/
├── raw/              residents.csv, weekly_panel.csv          # original zip, never edit by hand
├── snapshots/
│   └── 2026-11-15/   residents.csv, weekly_panel.csv, invoice_cycles.csv, docs
├── processed/        model_table.parquet, splits/             # output of src/preprocess.py
├── reference/        km_survival.csv, sensitivity_checks.csv  # provider's results, for sanity checks
└── provider-docs/    DATA_DICTIONARY.md, README.md
```

`data/` is gitignored. Never edit the raw CSVs. If one gets changed, unzip it again.

### 4. Run the pipeline

**All reported results come from these three commands** (2026-11-15 snapshot in `data/snapshots/2026-11-15/`):

```bash
uv run python src/preprocess_tdnn.py   # checks + model table + folds -> data/processed/tdnn/
uv run python src/tdnn.py              # all 7 models x 25 folds, ~7 min -> results/
uv run python src/plot_tdnn.py         # TDNN figures -> results/tdnn/
```

`src/tdnn.py` trains **every model** in the final comparison, not just the TDNN. All seven share one pipeline: the same data, the same 25 household folds (seed 42), the same 15% validation households for early stopping, the same training-only median fill and scaling, and the same training settings (unweighted BCE, Adam lr 0.001, weight decay 1e-4, batch 64, patience 20). Each one is an entry in `EXPERIMENTS`:

| Experiment | Model | Inputs | Results folder |
| --- | --- | --- | --- |
| `logistic` | Logistic regression (no hidden layer) | 12: the 10 data-dictionary features + `delinquent_missing` (site = 2 inputs) | `results/baseline/` |
| `ffnn` | Feed-forward network, 16 → 8 | the same 12 | `results/ffnn/` |
| `logistic_k1` | Logistic regression with the TDNN's k = 1 inputs | 15 | `results/baseline/` |
| `logistic_k4` | Logistic regression with the TDNN's k = 4 inputs | 27 | `results/baseline/` |
| `k1` | TDNN, 1 week of billing history | 15: + `paid`/`billed` lag 1, `history_weeks` | `results/tdnn/` |
| `k4` | TDNN, 4 weeks of billing history | 27 | `results/tdnn/` |
| `k4_no_commute` | TDNN k = 4 without `work_drive_min` | 26 | `results/tdnn/` |

Each results folder holds `fold_metrics.csv` (one row per fold), `summary.csv` (mean and std over the 25 folds), and `test_predictions.parquet` (every held-out household-week). `results/comparisons/` holds the fold-by-fold paired comparisons and one summary table for all seven models.

**Older scripts.** `src/preprocess.py`, `src/baseline_logistic_regression_torch.py`, and `src/ffnn.py` are the midterm pipeline: the original 444-household zip, class-weighted loss, no validation set. They still run, but they are **not** used for the final results, and their old outputs have been removed from `results/`. `src/preprocess_tdnn.py` imports its checks and fold builder from `src/preprocess.py`, so keep that file.

```bash
uv run python src/preprocess.py                         # midterm only: original zip -> data/processed/
```

## Repo layout

```
Gated_Rentals_Dataset.zip   # the original dataset, as delivered by the provider
pyproject.toml, uv.lock     # dependencies (managed by uv)
scripts/set-up-repo.py      # unpacks the original zip into data/
src/
├── preprocess.py           # midterm pipeline (original zip); its checks + fold builder are reused by preprocess_tdnn.py
├── baseline_logistic_regression_torch.py   # midterm logistic regression (not used for final results)
├── ffnn.py                 # midterm FFNN (not used for final results)
├── preprocess_tdnn.py      # 2026-11-15 snapshot -> data/processed/tdnn (lag windows + splits)
├── tdnn.py                 # trains all 7 final models (LR, FFNN, LR with lags k=1/k=4, TDNN k=1/k=4/no-commute), 25 folds
└── plot_tdnn.py            # TDNN figures: qualitative examples + calibration
results/
├── baseline/               # logistic regression
├── ffnn/                   # feed-forward network
├── tdnn/                   # TDNN experiments + figures
└── comparisons/            # paired fold-by-fold comparisons, summary of all models
docs/
├── README.md               # proposed architecture and experiment flow
├── OPEN-ISSUES.md          # open questions and decisions to make
├── team/                   # proposal, midterm report, course project guidelines
└── architecture/
    └── data-dictionary.md  # which columns we use, which we don't, and why
```

## Adding a dependency

```bash
uv add <package>==<version>
```

This updates `pyproject.toml` and `uv.lock` together. Commit both. Don't `pip install` into `.venv` by hand, because the next `uv sync` will remove it.

`requirements.txt` is kept only for anyone not using uv. If you add a package, add the same `<package>==<version>` line there too.
