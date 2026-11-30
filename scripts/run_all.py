"""Run available project workflows with isolated logs and a resumable manifest."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'Move_Out_Analysis'
PACKAGE = STUDY / 'weekly_moveout'


def child(task, output, extra):
    """Dispatch a study while retaining its original settings and source imports."""
    if task == 'classification':
        location = STUDY / 'hyperparameter_studies/classification'
        sys.path.insert(0, str(location))
        module = importlib.import_module('run_classification_hyperparameter_trial')
        module.OUTPUT_ROOT = output / 'classification'
        module.PREPARED = output / 'november_prepared'
        sys.argv = [str(location), extra[0]]
        status = module.main()
        failures = json.loads((module.OUTPUT_ROOT / extra[0] / 'failures.json').read_text())
        return status or int(bool(failures))
    if task == 'survival-study':
        location = STUDY / 'hyperparameter_studies/survival'
        sys.path.insert(0, str(location))
        module = importlib.import_module('run_survival_hyperparameter_trials')
        module.OUTPUT_DIR = output / 'survival_study'
        def saved_preparation():
            import pandas as pd
            prepared = output / 'november_prepared'
            metadata = json.loads((prepared / 'preparation.json').read_text())
            master = pd.read_parquet(prepared / 'weekly_master.parquet')
            endpoints = pd.read_csv(prepared / 'cohort_ledger.csv')
            features = json.loads((prepared / 'features.json').read_text())
            folds = pd.read_csv(prepared / 'fold_assignments.csv')
            validation = json.loads((prepared / 'validation_report.json').read_text())
            if not validation['passed'] or master.resident_id.nunique() != 563 or len(master) != 9628:
                raise ValueError('Saved November preparation does not match the study cohort')
            return master, endpoints, features, folds, dict(
                config=module.load_config(location / 'config/20261115.yaml'),
                source_hashes=metadata['source_hashes'], validation=validation,
                qualified_households=int(endpoints.qualified.sum()),
                qualified_events=int(endpoints.loc[endpoints.qualified, 'event'].sum()),
                feature_count=len(features), input_mode='archived_prepared_cohort',
                prepared_path=str(prepared))
        module.prepare_analysis_data = saved_preparation
        sys.argv = [str(location), '--workers', '2']
        module.main()
        metrics = __import__('pandas').read_csv(module.OUTPUT_DIR / 'trial_metrics_by_fold.csv')
        return int(not metrics.status.eq('ok').all() or len(metrics) != 900)
    if task == 'ffnn':
        sys.path.insert(0, str(ROOT / 'src'))
        module = importlib.import_module('ffnn')
        module.REPO_ROOT = output / 'legacy'
        sys.argv = ['ffnn.py', '--repeat', extra[0], '--fold', extra[1], '--save-predictions']
        module.main()
        return 0
    raise ValueError(task)


def run_all(output, workers, skip_legacy=False):
    """Run preparation, tests, complete training grids, and downstream checks."""
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MPLBACKEND='Agg', PYTHONUNBUFFERED='1',
               PYTHONUTF8='1', PYTHONPATH=str(PACKAGE / 'src'))
    records = {}
    status_lock = threading.Lock()
    manifest = output / 'run_status.json'
    if manifest.exists():
        records = json.loads(manifest.read_text())

    def save_status():
        with status_lock:
            manifest.write_text(json.dumps(dict(list(records.items())), indent=2))

    def execute(name, args, cwd=ROOT, timeout=None):
        if records.get(name, {}).get('status') == 'completed':
            return True
        started = time.time()
        record = dict(status='running', command=[sys.executable, *map(str, args)],
                      started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), log=f'logs/{name}.log')
        records[name] = record
        save_status()
        # Individual status files remain useful even if the parent is interrupted.
        status_path = output / 'logs' / f'{name}.status.json'
        status_path.write_text(json.dumps(record, indent=2))
        save_status()
        print(f'START {name}', flush=True)
        try:
            with (output / record['log']).open('w', encoding='utf-8') as log:
                result = subprocess.run(record['command'], cwd=cwd, env=env,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            record.update(returncode=result.returncode,
                          status='completed' if result.returncode == 0 else 'failed')
        except Exception as error:
            record.update(status='failed', error=str(error))
        record['seconds'] = round(time.time() - started, 2)
        status_path.write_text(json.dumps(record, indent=2))
        print(f"{record['status'].upper()} {name} ({record['seconds']}s)", flush=True)
        return record['status'] == 'completed'

    execute('dataset_setup', [ROOT / 'scripts/set-up-repo.py'])
    execute('preprocess', [ROOT / 'src/preprocess.py'])
    for label, package in [('main', PACKAGE), ('classification', STUDY / 'hyperparameter_studies/classification/source/weekly_moveout'),
                           ('survival', STUDY / 'hyperparameter_studies/survival/source/weekly_moveout')]:
        execute(f'tests_{label}', ['-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--tb=short',
                                  '--basetemp', output / f'test_temp_{label}_batch', package / 'tests'], cwd=package, timeout=600)
    execute('pip_check', ['-m', 'pip', 'check'])
    execute('compile_sources', ['-m', 'compileall', '-q', ROOT / 'src', ROOT / 'scripts', STUDY], timeout=180)
    import importlib.metadata
    (output / 'environment.json').write_text(json.dumps({d.metadata['Name']: d.version for d in importlib.metadata.distributions()}, indent=2))
    cli = ['-m', 'moveout.cli']
    sep_cfg = PACKAGE / 'configs/expanded.yaml'
    nov_cfg = STUDY / 'hyperparameter_studies/classification/config/20261115.yaml'
    available = []
    for label, data, config in [('september', PACKAGE / 'data/provider', sep_cfg),
                                ('november', STUDY / 'hyperparameter_studies/survival/data', nov_cfg)]:
        prepared = output / f'{label}_prepared'
        if execute(f'prepare_{label}', [*cli, 'prepare', '--data', data, '--config', config, '--out', prepared]):
            available.append((label, prepared, config))
        elif label == 'november':
            archived = STUDY / 'hyperparameter_studies/classification/prepared'
            validation = json.loads((archived / 'validation_report.json').read_text())
            if validation['passed'] and validation['counts']['households'] == 563:
                for source in archived.iterdir():
                    if source.is_file():
                        shutil.copy2(source, prepared / source.name)
                records['reuse_november_prepared'] = dict(status='completed', source=str(archived),
                    reason='Bundled raw CSVs fail November counts; using the original validated 563-household, 9628-row prepared cohort. No raw-data reconstruction is claimed.')
                available.append((label, prepared, config))
    jobs = []
    if not skip_legacy:
        jobs.append(('legacy_baseline', [ROOT / 'src/baseline_logistic_regression_torch.py']))
        for repeat in range(5):
            for fold in range(5):
                jobs.append((f'legacy_ffnn_r{repeat}_f{fold}', [Path(__file__), '--output', output, '--task', 'ffnn', str(repeat), str(fold)]))
    for label, prepared, config in available:
        for kind in ['weekly', 'survival']:
            jobs.append((f'{label}_{kind}', [*cli, 'run-' + kind, '--prepared', prepared, '--config', config, '--out', output / label / kind]))
    if any(label == 'november' for label, _, _ in available):
        catalog = ast.parse((STUDY / 'hyperparameter_studies/classification/run_classification_hyperparameter_trial.py').read_text(encoding='utf-8'))
        variants = next(ast.literal_eval(n.value) for n in catalog.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'VARIANTS' for t in n.targets))
        jobs.append(('survival_hyperparameters', [Path(__file__), '--output', output, '--task', 'survival-study']))
        for variant in variants:
            jobs.append((f'classification_{variant}', [Path(__file__), '--output', output, '--task', 'classification', variant]))
    (output / 'planned_jobs.json').write_text(json.dumps([{'name': name, 'arguments': list(map(str, command))} for name, command in jobs], indent=2))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(execute, name, args) for name, args in jobs]
        for future in as_completed(futures):
            future.result()
            save_status()
    for label, prepared, config in available:
        for kind in ['weekly', 'survival']:
            run_dir = output / label / kind
            execute(f'report_{label}_{kind}', [*cli, 'report', '--run-dir', run_dir])
        execute(f'gate_{label}', [*cli, 'assess-logistic-hazard', '--run-dir', output / label / 'survival', '--out', output / label / 'logistic_hazard_gate.json'])
        execute(f'predict_{label}', [*cli, 'predict', '--model', output / label / 'weekly/repeat_0/fold_0/ffnn', '--input', prepared / 'weekly_master.parquet', '--out', output / label / 'predictions.csv'])
    execute('reconcile_midterm', [*cli, 'reconcile-midterm', '--midterm-path', ROOT, '--data', PACKAGE / 'data/provider', '--out', output / 'reconciliation'])
    execute('final_analysis', [STUDY / 'analysis/complete_analysis.py'], timeout=180)
    execute('survival_fold_export', [STUDY / 'Survival_Fold_Assignments_2026-11-15/export_survival_folds.py', STUDY / 'hyperparameter_studies/survival', output / 'survival_folds'], timeout=180)
    # These are archived workspace-maintenance scripts, not independent models.
    # Running them without their original workspace can mutate sources or wait forever.
    for source in (STUDY / 'orchestration').glob('*.py'):
        records[f'archive_{source.stem}'] = dict(status='blocked', source=str(source.relative_to(ROOT)),
            reason='Original orchestration workspace is absent: code/weekly_moveout, configs, results, and ../snapshots. Recovery/packaging scripts require those original artifacts.')
    manifest.write_text(json.dumps(records, indent=2))
    counts = {state: sum(r['status'] == state for r in records.values()) for state in ['completed', 'failed', 'blocked']}
    (output / 'summary.json').write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts), flush=True)
    return int(bool(counts['failed'] or counts['blocked']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--skip-legacy', action='store_true')
    parser.add_argument('--task', choices=['classification', 'survival-study', 'ffnn'])
    parser.add_argument('extra', nargs='*')
    args = parser.parse_args()
    raise SystemExit(child(args.task, args.output.resolve(), args.extra) if args.task else run_all(args.output.resolve(), args.workers, args.skip_legacy))
