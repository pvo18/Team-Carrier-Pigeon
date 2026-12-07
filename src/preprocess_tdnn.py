import pandas as pd
from preprocess import (
    REPO_ROOT,
    RESIDENT_COLS,
    WEEKLY_COLS,
    N_SPLITS,
    N_REPEATS,
    load_csv_as_pd,
    check_resident_ids,
    check_at_most_one_move_out,
    check_for_dup_household_weeks,
    check_is_move_out_on_last_week,
    check_shape,
    clean_rent_income_ratio_renters,
    sort_weekly,
    merge_weekly_resdients,
    get_k_fold,
  )

SNAPSHOT = REPO_ROOT / "data/snapshots/2026-11-15"
PROCESSED_TDNN = REPO_ROOT / "data/processed/tdnn"

# residents and weekly rows: provider DATA_DICTIONARY.md for the 2026-11-15 snapshot
# households and move-outs: counted from weekly_panel.csv
EXPECTED_RESIDENTS = 572
EXPECTED_WEEKLY_ROWS = 9628
EXPECTED_HOUSEHOLDS = 563
EXPECTED_MOVE_OUTS = 176

# how many past weeks the TDNN can see; the model picks k <= MAX_LAG
MAX_LAG = 4

# weekly signals that change over time; only their lags go in the model table
TIME_VARYING = ["outstanding", "delinquent", "paid_this_week", "billed_this_week"]
MONEY_COLS = ["outstanding", "paid_this_week", "billed_this_week"]

# preprocess.py's weekly columns plus the two billing columns the TDNN needs
WEEKLY_COLS_TDNN = WEEKLY_COLS + ["paid_this_week", "billed_this_week"]


def define_lag_windows(df):
    # same idea as define_lags in preprocess.py, but for lags 1..MAX_LAG and four signals.
    # lag j at week t = the value from week t-j, so it is known at the start of week t (no leakage)
    df = sort_weekly(df)
    grouped = df.groupby("resident_id")

    for col in TIME_VARYING:
        for j in range(1, MAX_LAG + 1):
            df[f"{col}_lag{j}"] = grouped[col].shift(j)

    for j in range(1, MAX_LAG + 1):
        before_move_in = df["week_index"] < j
        # nothing was billed, paid, or owed before move-in
        for col in MONEY_COLS:
            df.loc[before_move_in, f"{col}_lag{j}"] = 0
        # delinquent stays blank for households with no rent (same rule as preprocess.py)
        df.loc[before_move_in & df["delinquent"].notna(), f"delinquent_lag{j}"] = 0

    # how many real past weeks the window holds, so the model can tell "no history yet" from "paid $0"
    df["history_weeks"] = df["week_index"].clip(upper=MAX_LAG)

    # same-week values are never model inputs
    df = df.drop(columns=TIME_VARYING)
    return df


def check_households_table(df):
    assert len(df) == EXPECTED_HOUSEHOLDS and df["moved_out"].sum() == EXPECTED_MOVE_OUTS, \
        f"Expected {EXPECTED_HOUSEHOLDS} households and {EXPECTED_MOVE_OUTS} move-outs, got {len(df)} and {df['moved_out'].sum()}"
    print(f"{EXPECTED_HOUSEHOLDS} households, {EXPECTED_MOVE_OUTS} move-outs :)")


def check_no_lag_gaps(df):
    # every lag is filled except delinquent for the no-rent households
    lag_cols = [f"{c}_lag{j}" for c in MONEY_COLS for j in range(1, MAX_LAG + 1)]
    assert df[lag_cols].notna().all().all(), "A money lag column has blanks"
    print("Money lag columns have no blanks :)")


def check_kfold(kfold, households):
    per_fold = kfold.merge(households, on="resident_id").groupby(["repeat", "fold"])["moved_out"].agg(["size", "sum"])
    print(per_fold)

    n_hh, n_mo = EXPECTED_HOUSEHOLDS, EXPECTED_MOVE_OUTS

    assert len(kfold) == n_hh * N_REPEATS, f"k-fold has {len(kfold)} rows, expected {n_hh * N_REPEATS}"
    assert per_fold["size"].between(n_hh // N_SPLITS, n_hh // N_SPLITS + 1).all(), f"A fold does not hold {n_hh // N_SPLITS}-{n_hh // N_SPLITS + 1} households"

    # 176 / 5 is not whole, so stratified folds hold 35 or 36 move-outs
    assert per_fold["sum"].between(n_mo // N_SPLITS, n_mo // N_SPLITS + 1).all(), f"A fold does not hold {n_mo // N_SPLITS}-{n_mo // N_SPLITS + 1} move-outs"

    assert kfold.groupby("repeat")["resident_id"].agg(lambda s: s.is_unique and len(s) == len(households)).all(), "A household is missing or repeated within a k-fold repeat"
    print("k-fold splits check out :)")


def dataset_stats(residents, weekly):
    # the descriptive numbers the paper reports; weekly is the raw panel, before the lags drop same-week columns
    print("\nDataset stats for the paper:")
    ids = weekly["resident_id"].unique()
    print(f"Residents: {len(residents)}, households with weekly rows: {len(ids)}, "
          f"excluded (no weekly rows): {(~residents['resident_id'].isin(ids)).sum()}")

    sites = weekly.drop_duplicates("resident_id")["site"].value_counts()
    print("Households per site: " + ", ".join(f"{site} {n}" for site, n in sites.items()))

    # week_start is not in WEEKLY_COLS_TDNN, so read just the move-in weeks here
    starts = pd.read_csv(SNAPSHOT / "weekly_panel.csv", usecols=["week_index", "week_start"])
    move_ins = starts.loc[starts["week_index"] == 0, "week_start"]
    print(f"Weekly rows: {len(weekly):,}, move-in weeks {move_ins.min()} to {move_ins.max()}")

    moved_out = weekly.groupby("resident_id")["churned_this_week"].max()
    n_mo = moved_out.sum()
    print(f"Move-outs: {n_mo}, censored: {len(ids) - n_mo} ({(len(ids) - n_mo) / len(ids):.1%}), "
          f"weekly move-out rate: {weekly['churned_this_week'].mean():.2%}")

    # week_index starts at 0, so weeks observed is the last index + 1
    weeks_seen = weekly.groupby("resident_id")["week_index"].max() + 1
    print(f"Weeks observed per household: median {weeks_seen.median():.0f}, max {weeks_seen.max()}")

    # only the households that make it into the model table count here
    modeled = residents[residents["resident_id"].isin(ids)]
    print(f"Missing values among the {len(modeled)} modeled households:\n{modeled.isna().sum()[lambda s: s > 0]}")

    no_rent = weekly["delinquent"].isna()
    print(f"No rent on file: {weekly.loc[no_rent, 'resident_id'].nunique()} households, {no_rent.sum():,} weekly rows")

    # line movers up on their move-out week (their last week) so 0 = move-out week, 1 = the week before, ...
    movers = weekly[weekly["resident_id"].map(moved_out) == 1]
    weeks_before = movers.groupby("resident_id")["week_index"].transform("max") - movers["week_index"]
    paid = movers.groupby(weeks_before)["paid_this_week"].mean()
    print("Movers' mean paid_this_week: " + ", ".join(f"{k} before ${paid[k]:.0f}" for k in range(MAX_LAG, 0, -1))
          + f", move-out week ${paid[0]:.0f}")


def main():
    residents = load_csv_as_pd(SNAPSHOT / "residents.csv", RESIDENT_COLS)
    weekly_panel = load_csv_as_pd(SNAPSHOT / "weekly_panel.csv", WEEKLY_COLS_TDNN)

    check_resident_ids(residents)
    check_at_most_one_move_out(weekly_panel)
    check_for_dup_household_weeks(weekly_panel)
    check_is_move_out_on_last_week(weekly_panel)
    check_shape(residents, (EXPECTED_RESIDENTS, len(RESIDENT_COLS)), "residents")
    check_shape(weekly_panel, (EXPECTED_WEEKLY_ROWS, len(WEEKLY_COLS_TDNN)), "weekly_panel")

    clean_rent_income_ratio_renters(residents)
    # before define_lag_windows, which drops the same-week columns the stats need
    dataset_stats(residents, weekly_panel)
    weekly_panel = define_lag_windows(weekly_panel)
    model_table = merge_weekly_resdients(weekly=weekly_panel, residents=residents)

    # weekly cols - raw time-varying + their lags + history_weeks + resident cols - shared resident_id
    n_cols = len(WEEKLY_COLS_TDNN) - len(TIME_VARYING) + len(TIME_VARYING) * MAX_LAG + 1 + len(RESIDENT_COLS) - 1
    check_shape(model_table, (EXPECTED_WEEKLY_ROWS, n_cols), "model_table")
    check_no_lag_gaps(model_table)
    print(f"Number of nans:\n{model_table.isna().sum()[lambda s: s > 0]}")

    households = model_table.groupby("resident_id")["churned_this_week"].max().reset_index(name="moved_out")
    check_households_table(households)

    path = PROCESSED_TDNN / "model_table.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    model_table.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(model_table.reset_index(drop=True), pd.read_parquet(path))
    print("model_table.parquet round-trips exactly :)")

    kfold = get_k_fold(households)
    check_kfold(kfold, households)
    split_path = PROCESSED_TDNN / "splits/kfold.parquet"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    kfold.to_parquet(split_path, index=False)
    print(f"Wrote {path.relative_to(REPO_ROOT)} and {split_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()