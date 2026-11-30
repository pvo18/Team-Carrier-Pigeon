"""Reproduce the Nov. 15 survival trial splits without fitting models.

Pass the folder containing the unzipped standalone survival study, then the
output folder. Uses the pinned functions from that package, not a new splitter.
"""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("study", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
study = args.study.resolve()
sys.path.insert(0, str(study))

import numpy as np
import pandas as pd
from run_survival_hyperparameter_trials import prepare_analysis_data, landmark, split_ids, horizon_metrics

# Match the input identity and the preparation settings from the completed run.
manifest = json.loads((study / "results/trial_manifest.json").read_text())
master, endpoints, features, folds, meta = prepare_analysis_data()
for field, val in meta.items():
    if val != manifest[field]:
        raise ValueError(f"Historical manifest mismatch: {field}")
cfg = meta["config"]
versions = {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "PyYAML")}
expected = dict(line.split("==", 1) for line in (study / "requirements.txt").read_text().splitlines() if "==" in line)
if any(expected[k] != v for k, v in versions.items()):
    raise ValueError("Installed preparation dependencies differ from pinned versions")

metrics = pd.read_csv(study / "results/trial_metrics_by_fold.csv")
rows, census, sizes, tests = [], [], {}, {}
columns = ["n_cases", "n_controls", "n_unknown"]
expected_trials = len(manifest["classical_trials"]) + len(manifest["neural_trials"])
for origin in cfg["landmarks"]:
    frame = landmark(master, endpoints, origin)
    assert frame.resident_id.is_unique
    eligible = set(frame.resident_id)
    sizes[str(origin)] = {"eligible_tenancies": len(eligible), "observed_events_after_origin": int(frame.event.sum())}
    for repeat in range(cfg["repeats"]):
        picked = Counter()
        for fold in range(cfg["folds"]):
            train, val, test = split_ids(frame, folds, repeat, fold, cfg)
            assert not (train & val or train & test or val & test)
            assert train | val | test == eligible
            picked.update(test)
            for role, keys in (("train", train), ("validation", val), ("test", test)):
                rows.extend((origin, repeat, fold, k, role) for k in sorted(keys))
            a, b = (frame[frame.resident_id.isin(keys)] for keys in (train, test))
            # Test counts and observed risk depend on the split, not the risk vector.
            support = horizon_metrics(a, b, np.full(len(b), 0.5), 12,
                                      cfg["minimum_censor_survival"], cfg["minimum_cases"])
            lookup = metrics.query("origin == @origin and repeat == @repeat and fold == @fold and horizon == 12")
            assert len(lookup) == expected_trials and lookup.trial_id.is_unique and lookup.status.eq("ok").all()
            count = {k: int(support[k]) for k in columns}
            for k, n in count.items():
                assert lookup[k].eq(n).all()
            np.testing.assert_allclose(lookup.observed_risk_ipcw, support["observed_risk_ipcw"], rtol=1e-12, atol=1e-14)
            assert sum(count.values()) == len(test)
            tests[(origin, repeat, fold)] = test
            census.append(dict(origin=origin, repeat=repeat, outer_fold=fold, n_train=len(train),
                               n_validation=len(val), n_test=len(test), **count,
                               observed_risk_ipcw=support["observed_risk_ipcw"]))
        assert set(picked) == eligible and set(picked.values()) == {1}

args.output.mkdir(exist_ok=True, parents=True)
output = pd.DataFrame(rows, columns=["origin", "repeat", "outer_fold", "resident_id", "role"])
output.to_csv(args.output / "survival_split_membership.csv", index=False)
outer = output[output.role.eq("test")].drop(columns="role").rename(columns={"outer_fold": "test_fold"})
outer.to_csv(args.output / "survival_fold_assignments.csv", index=False)
pd.DataFrame(census).to_csv(args.output / "survival_fold_census.csv", index=False)
for (origin, repeat, fold), keys in tests.items():
    if origin == 4:
        assert keys <= tests[(0, repeat, fold)]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

record = {
    "verification": "Deterministically regenerated; historical results contain no tenant-level keys for direct comparison.",
    "original_inputs": meta["source_hashes"],
    "runner_sha256": digest(study / "run_survival_hyperparameter_trials.py"),
    "split_source_sha256": digest(study / "source/weekly_moveout/src/moveout/data.py"),
    "configuration_sha256": digest(study / "config/20261115.yaml"),
    "historical_metrics_sha256": digest(study / "results/trial_metrics_by_fold.csv"),
    "versions": versions,
    "python_version": sys.version.split()[0],
    "outer_seed": cfg["seed"],
    "validation_fraction": cfg["validation_fraction"],
    "inner_seed_formula": "42 + 100 * repeat + outer_fold (zero-based)",
    "origin_censuses": sizes,
    "origin_repeat_fold_groups_checked": len(census),
    "historical_result_rows_checked": len(census) * expected_trials,
    "outer_assignment_rows": len(outer),
    "split_membership_rows": len(output),
    "models_fit": 0,
}
(args.output / "reproduction_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
