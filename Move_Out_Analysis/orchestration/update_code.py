"""Move-out study source summary.
Purpose: Apply the documented snapshot-cutoff and sparse-discrimination safeguards to the shared modeling source.
Inputs: Performs exact text substitutions in data, metrics, and pipeline modules used by the revised study.
Outputs: Adds post-cutoff validation and suppresses AUC/concordance when case/control support is inadequate.
Workflow: This historical migration script is retained for provenance; the patched files are already present in the package.
Method note: Exact anchors make the transformation auditable, though it should not be rerun on already patched code.
"""

from pathlib import Path
p=Path(__file__).parent/'code/weekly_moveout/src/moveout/data.py'
s=p.read_text();s=s.replace('    errors = []\n    if not residents.resident_id.is_unique:', '''    errors = []
    cutoff = pd.Timestamp(cfg["censor_date"])
    if pd.to_datetime(weekly.week_start, errors="coerce").gt(cutoff).any():
        errors.append("weekly_row_after_cutoff")
    if pd.to_datetime(residents.move_in_week, errors="coerce").gt(cutoff).any():
        errors.append("move_in_after_cutoff")
    if not residents.resident_id.is_unique:''')
s=s.replace('    ep = make_endpoints(r, w, cfg, overrides)', '''    if invoices is not None and cfg.get("require_snapshot_cutoff", False):
        cutoff = pd.Timestamp(cfg["censor_date"])
        if pd.to_datetime(invoices.billing_start_week, errors="coerce").gt(cutoff).any():
            raise ValueError("Billing cycles after snapshot cutoff")
        paid_after = pd.to_datetime(invoices.paid_week, errors="coerce").gt(cutoff)
        if (paid_after & invoices.amount_paid.fillna(0).ne(0)).any():
            raise ValueError("Post-cutoff payments must be rewound by provider")
    r.loc[~r.resident_id.isin(w.resident_id)].to_csv(output / "residents_without_panel.csv", index=False)
    ep = make_endpoints(r, w, cfg, overrides)''')
p.write_text(s)
p=Path(__file__).parent/'code/weekly_moveout/src/moveout/metrics.py';s=p.read_text()
s=s.replace('def horizon_metrics(train, test, risk, horizon, minimum_g=0.05):','def horizon_metrics(train, test, risk, horizon, minimum_g=0.05, minimum_cases=5):')
s=s.replace('auc = float(roc_auc_score(y[w > 0], p[w > 0], sample_weight=w[w > 0])) if cases.any() and controls.any() else None','support = cases.sum() >= minimum_cases and controls.sum() >= minimum_cases\n    auc = float(roc_auc_score(y[w > 0], p[w > 0], sample_weight=w[w > 0])) if support else None')
s=s.replace('concordance_ipcw=numerator/denominator if denominator else None,','discrimination_status="ok" if support else "insufficient_cases_or_controls",\n                concordance_ipcw=numerator/denominator if denominator and support else None,')
p.write_text(s)
p=Path(__file__).parent/'code/weekly_moveout/src/moveout/pipeline.py';s=p.read_text().replace('risk, horizon, cfg["minimum_censor_survival"])','risk, horizon, cfg["minimum_censor_survival"], cfg["minimum_cases"])');p.write_text(s)
