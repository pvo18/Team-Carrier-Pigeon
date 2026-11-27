# Survival fold assignments | November 15, 2026 snapshot

This is a companion to the November 22 survival hyperparameter study (not the
weekly classification study). It contains only study identifiers, assignments,
code, and aggregate checks. Keep the identifier tables with the private study
data.

- `survival_fold_assignments.csv`: held-out test fold for each eligible
  `resident_id`, prediction origin, and repeat.
- `survival_split_membership.csv`: training, inner validation, and held-out
  test roles for every origin, repeat, and outer fold.
- `survival_fold_census.csv`: aggregate checks, including the 12-week test
  case, control, and unknown counts used for historical reconciliation.
- `reproduction_manifest.json`: source hashes, package code and results
  hashes, versions, seeds, and checks.
- `export_survival_folds.py`: the regeneration script. It imports the original
  study's split logic; it does not train models.

Origins are 0 (entry; 563 tenancies) and 4 (Week 4; 492 tenancies). Repeat
and fold are both zero-based (0–4). The original runner makes a single outer
fold assignment per repeat from the master data, then restricts it to each
origin's eligible cohort. Validation is recalculated within each origin and
outer fold from the outer training set. The three roles are disjoint and
every eligible tenancy is held out once per repeat.

## Use the correct data snapshot

The November 24 standalone survival ZIP and the combined ZIP contain the older
September input files. Those inputs fail the November 15 run's strict cohort
validation and do not reproduce these results. Take the inner archive
`willis-crosby-resident-data-20261115.zip` from the private Library file
[Willis_Crosby_Refreshed_Snapshots_2026-11-18.zip](https://chatgpt.com/library?file_id=libfile_16950ff2c28c8191b4fbea19664f427d&account_id=personal).
In a working copy of the unzipped standalone study, replace only the three
CSV inputs in `data/` with the same-named files from inside that snapshot:
`residents.csv`, `weekly_panel.csv`, and `invoice_cycles.csv`. All three
hashes must match the historical trial manifest. Keep the original ZIP intact.

With the study's pinned dependencies, run:

    python export_survival_folds.py path/to/working-study path/to/output

The regenerated test counts and observed censor-weighted risk matched the
historical results for all 50 origin/repeat/fold groups (900 trial rows).
Historical results did not store tenant-level keys; the membership here is
deterministically regenerated from the exact hash-matched inputs and code, not
compared key by key with a saved historical membership list. No model was
refitted and no performance result was changed.
