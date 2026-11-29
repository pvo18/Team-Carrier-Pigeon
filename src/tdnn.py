"""
Time Delay Neural Network for Team Carrier Pigeon Deep Learning Project

"""

# imports
import pandas as pd
import numpy as np
import torch
import copy
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from preprocess_tdnn import MAX_LAG, TIME_VARYING, PROCESSED_TDNN # get the max lag, columns that vary on the lag, and the path for the processed data for the TDNN
from preprocess import SEED, N_REPEATS, N_SPLITS, REPO_ROOT # use the same seed so these runs are reproducible

# Constants
LABEL_COLUMN = "churned_this_week" # the target label
ID_COLUMN = "resident_id" # used to group households but the resident ID, not an input to the model

# Features that are static and known at sign up
STATIC_NUMERIC = [
    "week_index",
    "history_weeks",
    "rent_to_income_ratio",
    "work_drive_min",
    "prior_home_distance_mi",
    "n_fobs",
    "n_pets",
    "income_monthly_est"
]
CATEGORICAL = ["site"]

# how much of the training households to use for the validation split
VALIDATION_SHARE = .15

# batch size for batches
BATCH_SIZE = 64

# hyperparameters
LEARNING_RATE = .001
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 200
PATIENCE = 20 # stop after 20 epochs with no validation improvement


# billing signals the original logistic regression and FFNN used (lag 1 only)
BASE_SIGNALS = ["outstanding", "delinquent"]

# each experiment = window size k, which billing signals get delay lines, static columns to leave out,
# hidden layers (() = no hidden layer = logistic regression), and the results folder it writes to
EXPERIMENTS = {
    "logistic": {"k": 1, "signals": BASE_SIGNALS, "drop": ["history_weeks"], "hidden": (), "folder": "baseline"},
    "ffnn": {"k": 1, "signals": BASE_SIGNALS, "drop": ["history_weeks"], "hidden": (16, 8), "folder": "ffnn"},
    # logistic regression with the TDNN's delay-line inputs: separates the inputs from the hidden layers
    "logistic_k1": {"k": 1, "signals": TIME_VARYING, "drop": [], "hidden": (), "folder": "baseline"},
    "logistic_k4": {"k": 4, "signals": TIME_VARYING, "drop": [], "hidden": (), "folder": "baseline"},
    "k1": {"k": 1, "signals": TIME_VARYING, "drop": [], "hidden": (16, 8), "folder": "tdnn"},
    "k4": {"k": 4, "signals": TIME_VARYING, "drop": [], "hidden": (16, 8), "folder": "tdnn"},
    "k4_no_commute": {"k": 4, "signals": TIME_VARYING, "drop": ["work_drive_min"], "hidden": (16, 8), "folder": "tdnn"},  # the proposal's commute ablation
}
# (candidate, reference): each pair is compared fold by fold; each step changes one thing
COMPARISONS = [
    ("ffnn", "logistic"),        # does a nonlinear network help?
    ("k1", "ffnn"),              # do the paid/billed signals (+ history_weeks) help?
    ("k4", "k1"),                # does 4 weeks of history help?
    ("k4_no_commute", "k4"),     # does commute time help?
    # same inputs, linear vs network: do the hidden layers matter once payment data is in?
    ("logistic_k1", "logistic"),  # do the paid/billed signals help a linear model?
    ("logistic_k4", "logistic_k1"),  # does 4 weeks of history help a linear model?
    ("k1", "logistic_k1"),       # hidden layers, 15 inputs
    ("k4", "logistic_k4"),       # hidden layers, 27 inputs
]
RESULTS = REPO_ROOT / "results"

# grab a list of the time delayed columns from the past k weeks that we will be using for this model
def delay_columns(k):
    if not 1 <= k <= MAX_LAG:
        raise ValueError(f"K must be between 1 and {MAX_LAG}, k was {k}")
    return [f"{signal}_lag{j}" for signal in TIME_VARYING for j in range(1, k + 1)]

# return all the features that the model will use for lag = k
def feature_columns(k):
    return delay_columns(k) + STATIC_NUMERIC + CATEGORICAL

# grab the data from the preocessed data folders and return the model table and then kfold splits of data
def load_tdnn_data():
    model_table = pd.read_parquet(PROCESSED_TDNN / "model_table.parquet")
    kfold = pd.read_parquet(PROCESSED_TDNN / "splits/kfold.parquet")
    return model_table, kfold

# get the splits for the training, validation, testing for the model
def split_fold(model_table, kfold, repeat, fold, seed=SEED):
    # testing split -> the households kfold.parquet lists for this (repeat, fold)
    in_fold = (kfold["repeat"] == repeat) & (kfold["fold"] == fold)
    test_ids = kfold.loc[in_fold, ID_COLUMN]

    # grab only the residents from the model table that are in the testing split in this kfold
    is_test = model_table[ID_COLUMN].isin(test_ids)

    # split the data for testing and the rest (training + validation)
    test_df = model_table[is_test]
    rest = model_table[~is_test]

    # validation set (VALIDATION_SHARE constant)
    households = rest.groupby(ID_COLUMN)[LABEL_COLUMN].max()
    train_ids, val_ids = train_test_split(
        households.index,
        test_size=VALIDATION_SHARE,
        stratify=households.values,
        random_state=seed
    )
    train_df = rest[rest[ID_COLUMN].isin(train_ids)]
    val_df = rest[rest[ID_COLUMN].isin(val_ids)]

    # ensure that no household appears in two splits
    sets = [set(d[ID_COLUMN]) for d in (train_df, val_df, test_df)]

    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "A household is in more than one split"
    assert len(train_df) + len(val_df) + len(test_df) == len(model_table), "Some rows were lost in the splits"

    return train_df, val_df, test_df

def make_loader(X, df, shuffle, batch_size=BATCH_SIZE, seed=SEED):
    # make our target feature set
    y = df[LABEL_COLUMN].to_numpy(dtype=np.float32)

    # pairs our features with output target
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))

    # if we are shuffling the data then generator ensures the shuffles are the same for reproducible runs
    generator = torch.Generator().manual_seed(seed) if shuffle else None

    # hands out data in batches of 64
    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

# Preprocessor creation to fill the blank values with the mean or median
class TDNNPreprocessor:
    """ Fills blanks and standardizes the inputs. Fit on training households only to prevent leakage"""

    def __init__(self, k, static=STATIC_NUMERIC, signals=TIME_VARYING):
        self.k = k
        self.static = static  # the static columns this experiment uses
        self.signals = signals  # the billing signals that get delay lines

    def fit(self, train_df):
        self.stats = {}

        # for delay columns use one mean, median, std per feature, from lag1 since this keeps trends in the data
        for feature in self.signals:
            self.stats[feature] = self._fit_column(train_df[f"{feature}_lag1"])

        # static columns just need median, mean, std
        for feature in self.static:
            self.stats[feature] = self._fit_column(train_df[feature])

        # Sites -> one hot encoding
        self.onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.onehot.fit(train_df[CATEGORICAL])
        return self

    @staticmethod
    def _fit_column(col):
        # get the median and fill the columns with N/A with the median of the lag1 feature
        median = col.median()
        filled = col.fillna(median)
        std = filled.std(ddof=0)
        return median, filled.mean(), std if std >0 else 1.0 # make sure we do not divide by 0 for scaling

    def _scale(self, feat, key):
        median, mean, std = self.stats[key]
        return ((feat.fillna(median) - mean) / std).to_numpy()

    def transform(self, df):
        parts = []
        for feature in self.signals:
            for j in range(1, self.k + 1):
                # each lag uses lag1's stats
                parts.append(self._scale(df[f"{feature}_lag{j}"], feature))

        for feature in self.static:
            parts.append(self._scale(df[feature], feature))

        parts.append(df["delinquent_lag1"].isna().to_numpy())
        X = np.column_stack(parts + [self.onehot.transform(df[CATEGORICAL])])

        return X.astype(np.float32)

# Model Creation
class TDNN(nn.Module):
    """ Lag lines + static features -> hidden layers -> one weekly move out logit"""

    def __init__(self, n_inputs, hidden_dims=(16,8), dropout=.2):
        super().__init__()
        layers = []
        # allows this netowrk to be flexible with K passed in, since k moves the number on input parameters
        width = n_inputs

        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # [batch(64), 1] -> [batch,] so it can line up the target labels
        return self.network(x).squeeze(-1)


@torch.no_grad()
def average_loss(model, loader, loss_fn):
    model.eval()
    total = sum(loss_fn(model(xb), yb).item() * len(yb) for xb, yb in loader)
    return total / len(loader.dataset)
    
def train_tdnn(model, train_loader, val_loader, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, max_epochs=MAX_EPOCHS, patience=PATIENCE, pos_weight=None):
    # pos_weight = None since weighting the moveouts inflates the probabilities
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val, best_epoch, best_state = float("inf"), 0, None
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        train_loss = average_loss(model, train_loader, loss_fn)
        val_loss = average_loss(model, val_loader, loss_fn)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            # after the patience epochs
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch

@torch.no_grad()
def predict_proba(model, loader):
    # sigmoid turns logits into probabilites
    model.eval()
    return torch.cat([torch.sigmoid(model(xb)) for xb, _ in loader]).numpy()

def weekly_metrics(y, prob, base_rate):
    # base_rate is the move out rate in the training rows, or the constant guess to beat 
    brier = brier_score_loss(y, prob)
    constant_brier = brier_score_loss(y, np.full_like(prob, base_rate))
    return {
        "brier": brier,
        "brier_skill": 1 - brier / constant_brier,
        "log_loss": log_loss(y, prob, labels=[0,1]),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "mean_pred": prob.mean(),
        "actual_rate": y.mean()
    }

def calibration_table(y, prob, n_bins=10):
    # sort predicitions into 10 bins, compare prediction to what happened
    bins = pd.qcut(prob, q=n_bins, labels=False, duplicates="drop")
    return (
        pd.DataFrame({"bin": bins, "pred": prob, "actual": y}).groupby("bin")
        .agg(n=("actual", "size"), mean_pred=("pred", "mean"), actual_rate=("actual", "mean"))
    )

def run_fold(model_table, kfold, repeat, fold, name):
    config = EXPERIMENTS[name]
    k = config["k"]
    static = [c for c in STATIC_NUMERIC if c not in config["drop"]]
    train_df, val_df, test_df = split_fold(model_table=model_table, kfold=kfold, repeat=repeat, fold=fold)
    preprocessor = TDNNPreprocessor(k, static, config["signals"]).fit(train_df=train_df)
    X_train = preprocessor.transform(train_df)
    train_loader = make_loader(X_train, train_df, shuffle=True)
    val_loader = make_loader(preprocessor.transform(val_df), val_df, shuffle=False)
    test_loader = make_loader(preprocessor.transform(test_df), test_df, shuffle=False)

    torch.manual_seed(SEED)
    model = TDNN(n_inputs=X_train.shape[1], hidden_dims=config["hidden"])
    model, history, best_epoch = train_tdnn(model=model, train_loader=train_loader, val_loader=val_loader)

    prob = predict_proba(model, test_loader)
    y = test_df[LABEL_COLUMN].to_numpy()
    metrics = weekly_metrics(y, prob, train_df[LABEL_COLUMN].mean())
    metrics.update({"experiment": name, "repeat": repeat, "fold": fold, "k": k,
                    "n_inputs": X_train.shape[1], "best_epoch": best_epoch})

    predictions = test_df[[ID_COLUMN, "week_index", LABEL_COLUMN]].copy()
    predictions['prob'] = prob
    predictions[['experiment', 'repeat', 'fold', 'k']] = name, repeat, fold, k
    return metrics, predictions

def summarize(fold_metrics):
    cols = ['brier', 'brier_skill', 'log_loss', 'roc_auc', 'pr_auc']

    # mean and std across the 25 folds, for each experiment
    summary = fold_metrics.groupby('experiment')[cols].agg(['mean', 'std'])

    # one row per (repeat, fold), one column per (metric, experiment)
    wide = fold_metrics.pivot_table(index=['repeat', 'fold'], columns="experiment", values=cols)
    rows = []
    for candidate, reference in COMPARISONS:
        for c in cols:
            diff = wide[c][candidate] - wide[c][reference]
            # lower is better for brier/log_loss, higher is better for the rest
            better = (diff < 0) if c in ("brier", "log_loss") else (diff > 0)
            rows.append({"comparison": f"{candidate} vs {reference}", "metric": c,
                         "mean_diff": diff.mean(), "folds_candidate_better": int(better.sum())})
    paired = pd.DataFrame(rows)
    return summary, paired

def main():
    model_table, kfold = load_tdnn_data()
    all_metrics, all_predictions = [], []
    for repeat in range(N_REPEATS):
        for fold in range(N_SPLITS):
            for name in EXPERIMENTS:
                metrics, predictions = run_fold(model_table, kfold, repeat, fold, name)
                all_metrics.append(metrics)
                all_predictions.append(predictions)
                print(f"repeat {repeat} fold {fold} {name}: brier {metrics['brier']:.4f} "
                    f"skill {metrics['brier_skill']:+.4f} auc {metrics['roc_auc']:.3f} "
                    f"epoch {metrics['best_epoch']}")

    fold_metrics = pd.DataFrame(all_metrics)
    summary, paired = summarize(fold_metrics)
    print(summary.round(4))
    print(paired.round(4))

    # each model's results go to its own folder: results/baseline, results/ffnn, results/tdnn
    predictions = pd.concat(all_predictions, ignore_index=True)
    for folder in dict.fromkeys(c["folder"] for c in EXPERIMENTS.values()):
        names = [n for n, c in EXPERIMENTS.items() if c["folder"] == folder]
        out = RESULTS / folder
        out.mkdir(parents=True, exist_ok=True)
        fold_metrics[fold_metrics["experiment"].isin(names)].to_csv(out / "fold_metrics.csv", index=False)
        summary.loc[names].to_csv(out / "summary.csv")
        predictions[predictions["experiment"].isin(names)].to_parquet(out / "test_predictions.parquet", index=False)

    # comparisons span models, so they get their own folder
    (RESULTS / "comparisons").mkdir(parents=True, exist_ok=True)
    paired.to_csv(RESULTS / "comparisons/paired_comparisons.csv", index=False)
    summary.to_csv(RESULTS / "comparisons/summary_all_models.csv")
    

if __name__ == "__main__":
    main()

