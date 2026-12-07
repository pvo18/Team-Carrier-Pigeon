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

def plot_household_imbalance():
    panel = pd.read_csv(SNAPSHOT / "weekly_panel.csv", usecols=["resident_id", "churned_this_week"])
    households = panel.groupby("resident_id")["churned_this_week"].max()
  
    total = len(households)
    moved_out = int((households == 1).sum())
    not_moved_out = int((households == 0).sum())
  
    labels = ["Total Households", "Not Moved Out", "Moved Out"]                                                               
    counts = [total, not_moved_out, moved_out]
    colors = ["tab:blue", "tab:green", "tab:red"]
                                                                                                                                  
    fig, ax = plt.subplots(figsize=(5.5, 3.8))                                                                                
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="black", linewidth=0.8)
  
    for bar, count in zip(bars, counts):                                                                                      
        pct = (count / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,                                                                                
            bar.get_height() + total * 0.02,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
  
    ax.set_ylabel("Number of Households")
    ax.set_title("Household Move-Out Class Imbalance")
    ax.set_ylim(0, total * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)                                                                                                    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
                                                                                                                                  
    fig.tight_layout()                                                                                                        
    out = RESULTS / "household_imbalance.pdf"                                                                                 
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)                                                                                                            
    print(f"Saved {out.relative_to(REPO_ROOT)}") 


def plot_weekly_imbalance():
    panel = pd.read_csv(SNAPSHOT / "weekly_panel.csv", usecols=["churned_this_week"])
  
    total = len(panel)                                                                                                        
    move_out_weeks = int((panel["churned_this_week"] == 1).sum())
    non_move_out_weeks = int((panel["churned_this_week"] == 0).sum())
  
    labels = ["Total Weeks", "Non-Move-Out\nWeeks", "Move-Out\nWeeks"]                                                        
    counts = [total, non_move_out_weeks, move_out_weeks]
    colors = ["tab:blue", "tab:green", "tab:red"]
  
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="black", linewidth=0.8)
  
    for bar, count in zip(bars, counts):
        pct = (count / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.02,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",                                                                                                
        )                                                                                                                     
  
    ax.set_ylabel("Number of Household-Weeks")                                                                                
    ax.set_title("Weekly Row Move-Out Class Imbalance")
    ax.set_ylim(0, total * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
  
    fig.tight_layout()
    out = RESULTS / "weekly_imbalance.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.relative_to(REPO_ROOT)}")

def plot_payment_drop(weeks_back=6):
    panel = pd.read_csv(
        SNAPSHOT / "weekly_panel.csv",
        usecols=["resident_id", "week_index", "churned_this_week", "paid_this_week"],
    )

    # Split households into movers vs. stayers
    is_mover = panel.groupby("resident_id")["churned_this_week"].transform("max") == 1
    movers = panel[is_mover].copy()
    stayer_mean = panel.loc[~is_mover, "paid_this_week"].mean()

    # Align every mover to their move-out week (rel_week = 0)
    last_week = movers.groupby("resident_id")["week_index"].transform("max")
    movers["rel_week"] = movers["week_index"] - last_week

    trend = (
        movers[movers["rel_week"].between(-weeks_back, 0)]
        .groupby("rel_week")["paid_this_week"]
        .mean()
        .reset_index(name="mean")
    )

    fig, ax = plt.subplots(figsize=(6.0, 3.8))

    # Highlight the 4-week lookback window visible to TDNN (k=4) before move-out
    ax.axvspan(-4, -1, color="tab:orange", alpha=0.14, label="TDNN lookback window (k=4: t-4 to t-1)")

    # Stayers' average weekly payment as baseline
    ax.axhline(
        stayer_mean,
        color="tab:blue",
        linestyle="--",
        linewidth=1.3,
        label=f"Stayers' avg weekly payment (${stayer_mean:.0f})",
    )

    # Movers' mean payment
    ax.plot(
        trend["rel_week"],
        trend["mean"],
        marker="o",
        color="tab:red",
        linewidth=2,
        label="Movers' avg weekly payment",
    )

    # Annotate key points ($249 at t-4, $161 at t-1, $43 at t=0)
    for w, offset in [(-4, (0, -16)), (-1, (0, 10)), (0, (4, 10))]:
        val = trend.loc[trend["rel_week"] == w, "mean"].iloc[0]
        ax.annotate(
            f"${val:.0f}",
            xy=(w, val),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="tab:red",
        )

    ax.set_xticks(range(-weeks_back, 1))
    ax.set_xticklabels([f"t{w}" if w < 0 else "Move-out\n(t=0)" for w in range(-weeks_back, 1)])
    ax.set_xlabel("Weeks Relative to Move-Out")
    ax.set_ylabel("Mean Weekly Payment ($)")
    ax.set_title("Movers' Weekly Payments Decline Before Move-Out")
    ax.set_ylim(0, max(stayer_mean, trend["mean"].max()) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    out = RESULTS / "payment_drop_before_moveout.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.relative_to(REPO_ROOT)}")


def main():
    preds = load_predictions()
    examples, flag_cutoff = pick_examples(preds)
    plot_examples(preds, examples, flag_cutoff)
    plot_calibration()
    plot_household_imbalance()
    plot_weekly_imbalance()
    plot_payment_drop()


if __name__ == "__main__":
    main()