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

```bash
uv run python src/preprocess.py                         # data -> data/processed/
uv run python src/baseline_logistic_regression_torch.py # logistic regression baseline
uv run python src/ffnn.py --repeat 0 --fold 0           # feed-forward network, one fold

# time-delay network (2026-11-15 snapshot)
uv run python src/preprocess_tdnn.py                    # -> data/processed/tdnn/
uv run python src/tdnn.py                               # 25 folds x 3 experiments, ~2 min -> results/tdnn/
uv run python src/plot_tdnn.py                          # figures -> results/tdnn/
```

## Repo layout

```
Gated_Rentals_Dataset.zip   # the original dataset, as delivered by the provider
pyproject.toml, uv.lock     # dependencies (managed by uv)
scripts/set-up-repo.py      # unpacks the original zip into data/
src/
├── preprocess.py           # data -> data/processed (model table + k-fold/bootstrap splits)
├── baseline_logistic_regression_torch.py
├── ffnn.py
├── preprocess_tdnn.py      # 2026-11-15 snapshot -> data/processed/tdnn (lag windows + splits)
├── tdnn.py                 # time-delay network: k=1 vs k=4 and the commute ablation, 25 folds
└── plot_tdnn.py            # TDNN figures: qualitative examples + calibration
results/                    # model outputs per repeat/fold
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
