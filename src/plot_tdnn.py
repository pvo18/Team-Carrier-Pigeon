"""
Figures for the TDNN:
  1. qualitative_examples.png: predicted weekly move-out risk vs payments
     for one flagged mover, one false alarm, and one missed mover.
  2. calibration.png: predicted vs actual move-out rate in 10 bins, k=1 vs k=4.

Run after tdnn.py:  uv run python src/plot_tdnn.py
"""

import matplotlib
matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from preprocess_tdnn import SNAPSHOT
from preprocess import REPO_ROOT
from tdnn import calibration_table

RESULTS = REPO_ROOT / "results/tdnn"
EXPERIMENT = "k4"      # the main model
REPEAT = 0             # in one repeat, every household is tested exactly once
FLAG_QUANTILE = 0.90   # flagged means in the top 10% of all predicted weekly risks


def load_predictions():
    preds = pd.read_parquet(RESULTS / "test_predictions.parquet")
    preds = preds[(preds["experiment"] == EXPERIMENT) & (preds["repeat"] == REPEAT)]
    # same-week payments are fine for a PLOT (never a model input)
    payments = pd.read_csv(SNAPSHOT / "weekly_panel.csv", usecols=["resident_id", "week_index", "paid_this_week"])
    return preds.merge(payments, on=["resident_id", "week_index"], how="left", validate="one_to_one")


def pick_examples(preds):
    flag_cutoff = preds["prob"].quantile(FLAG_QUANTILE)
    median = preds["prob"].median()

    # one row per household
    households = preds.groupby("resident_id").agg(
        moved_out=("churned_this_week", "max"),
        max_prob=("prob", "max"),
        weeks=("week_index", "size"),
    )
    households["moveout_week_prob"] = preds[preds["churned_this_week"] == 1].set_index("resident_id")["prob"]

    long_enough = households["weeks"] >= 8   # enough weeks to see a trend
    movers = households[(households["moved_out"] == 1) & long_enough]
    stayers = households[(households["moved_out"] == 0) & long_enough]

    flagged = movers[movers["moveout_week_prob"] >= flag_cutoff].sort_values("moveout_week_prob").index
    missed = movers[movers["moveout_week_prob"] < median].sort_values("moveout_week_prob").index
    false_alarm = stayers[stayers["max_prob"] >= flag_cutoff].sort_values("max_prob").index

    print(f"cutoff (top {1 - FLAG_QUANTILE:.0%}) = {flag_cutoff:.4f}, median = {median:.4f}")
    print(f"{len(flagged)} flagged movers, {len(missed)} missed movers, {len(false_alarm)} false-alarm stayers")
    examples = {
        "Flagged mover": flagged[-1],          # highest move-out-week risk
        "False alarm (stayed)": false_alarm[-1],  # highest risk among stayers
        "Missed mover": missed[0],             # lowest move-out-week risk
    }
    return examples, flag_cutoff


def plot_examples(preds, examples, flag_cutoff):
    fig, axes = plt.subplots(len(examples), 1, figsize=(9, 9))
    for ax, (title, resident) in zip(axes, examples.items()):
        h = preds[preds["resident_id"] == resident].sort_values("week_index")

        # left axis: predicted risk
        ax.plot(h["week_index"], h["prob"] * 100, marker="o", color="tab:red", label="Predicted move-out risk")
        ax.axhline(flag_cutoff * 100, color="tab:red", linestyle="--", linewidth=1, label="Top-10% cutoff")
        ax.set_ylabel("Weekly risk (%)")
        ax.set_title(f"{title}: {resident}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # whole weeks only

        # right axis: what they actually paid
        pay = ax.twinx()
        pay.bar(h["week_index"], h["paid_this_week"], color="tab:blue", alpha=0.25)
        pay.set_ylabel("Paid ($)")
        pay.set_ylim(0, max(h["paid_this_week"].max(), 1) * 1.1)   # sane axis even if they paid $0 every week

        # black line = the week they moved out
        moved = h[h["churned_this_week"] == 1]
        if len(moved):
            ax.axvline(moved["week_index"].iloc[0], color="black", linewidth=1)

    axes[-1].set_xlabel("Week since move-in")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    out = RESULTS / "qualitative_examples.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out.relative_to(REPO_ROOT)}")


def plot_calibration(experiments=("k1", "k4")):
    preds = pd.read_parquet(RESULTS / "test_predictions.parquet")
    preds = preds[preds["repeat"] == REPEAT]   # one prediction per household-week

    fig, ax = plt.subplots(figsize=(6, 6))
    top = 0
    for name in experiments:
        p = preds[preds["experiment"] == name]
        table = calibration_table(p["churned_this_week"].to_numpy(), p["prob"].to_numpy())
        ax.plot(table["mean_pred"] * 100, table["actual_rate"] * 100, marker="o", label=name)
        top = max(top, table["mean_pred"].max(), table["actual_rate"].max())

    # the diagonal: predicted == actual (below it = over-predicting, above it = under-predicting)
    limit = top * 100 * 1.1
    ax.plot([0, limit], [0, limit], color="gray", linestyle="--", label="Perfect calibration")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Average predicted weekly risk in bin (%)")
    ax.set_ylabel("Actual move-out rate in bin (%)")
    ax.set_title("TDNN calibration (10 equal-size bins, repeat 0)")
    ax.legend()
    fig.tight_layout()
    out = RESULTS / "calibration.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out.relative_to(REPO_ROOT)}")


def main():
    preds = load_predictions()
    examples, flag_cutoff = pick_examples(preds)
    plot_examples(preds, examples, flag_cutoff)
    plot_calibration()


if __name__ == "__main__":
    main()