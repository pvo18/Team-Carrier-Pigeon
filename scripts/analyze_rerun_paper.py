"""Recompute the November 28 hyperparameter paper evidence and figures."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/full_studies_20261128'
OUT = ROOT / 'outputs/reports/hyperparameter_rerun_20261128'
FIG = OUT / 'figures'
TABLE = OUT / 'tables'
for folder in [FIG, TABLE, OUT / 'qa']:
    folder.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, RED = '#2F5597', '#ED7D31', '#C00000'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                     'axes.spines.right':False, 'savefig.facecolor':'white'})


def short(name):
    changes = {
        'log_lr_00003':'Learning rate 0.0003', 'log_lr_0003':'Learning rate 0.003',
        'log_wd_0':'Weight decay 0', 'log_wd_000001':'Weight decay 0.00001', 'log_wd_0001':'Weight decay 0.001',
        'nn_arch_16':'Layers [16]', 'nn_arch_8_4':'Layers [8, 4]', 'nn_arch_16_8':'Layers [16, 8]',
        'nn_dropout_0':'Dropout 0', 'nn_dropout_01':'Dropout 0.1', 'nn_dropout_04':'Dropout 0.4',
        'nn_lr_00003':'Learning rate 0.0003', 'nn_lr_0003':'Learning rate 0.003',
        'nn_wd_0':'Weight decay 0', 'nn_wd_000001':'Weight decay 0.00001', 'nn_wd_0001':'Weight decay 0.001',
    }
    if name in changes:
        return changes[name]
    for token, label in [('batch','Batch size'), ('patience','Patience'), ('ensemble','Ensemble seeds'), ('weight','Class weight')]:
        if f'_{token}_' in name:
            return label + ' ' + name.rsplit('_', 1)[1]
    return name


def save(fig, filename):
    for ax in fig.axes:
        for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            if tick.get_text().strip().startswith(('-', '\u2212')):
                tick.set_color(RED)
    fig.savefig(FIG / filename, dpi=210, bbox_inches='tight')
    plt.close(fig)


sources = []
def source(path):
    sources.append({'path':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})


base_path = RUN / 'november/weekly/metrics_by_fold.csv'
source(base_path)
base_all = pd.read_csv(base_path).query("task == 'weekly' and split == 'test'")
base = base_all.groupby('model')[['brier','log_loss','roc_auc']].mean()
assert all(len(group) == 25 for _, group in base_all.groupby('model'))
rows = []
class_fold = {}
for folder in sorted((RUN / 'classification').iterdir()):
    if not folder.is_dir():
        continue
    assert json.loads((folder / 'failures.json').read_text()) == [], folder
    file = folder / 'metrics_by_fold.csv'
    source(file)
    frame = pd.read_csv(file).query("task == 'weekly' and split == 'test'")
    assert len(frame) == 25 and not frame.duplicated(['repeat','fold']).any(), folder
    variant = folder.name
    family = 'logistic' if variant.startswith('log_') else 'ffnn'
    values = frame[['brier','log_loss','roc_auc']].mean().to_dict()
    row = dict(variant=variant, family=family, setting=short(variant), evaluations=25, **values)
    for metric in ['brier','log_loss','roc_auc']:
        row['delta_' + metric] = values[metric] - base.loc[family, metric]
    rows.append(row)
    class_fold[variant] = frame
classification = pd.DataFrame(rows)
assert len(classification) == 30
classification.to_csv(TABLE / 'classification_trial_summary.csv', index=False)
base.to_csv(TABLE / 'classification_controls.csv')

survival_path = RUN / 'survival_study/trial_metrics_by_fold.csv'
source(survival_path)
surv = pd.read_csv(survival_path)
assert len(surv) == 900 and surv.status.eq('ok').all()
assert not surv.duplicated(['origin','model','trial_id','repeat','fold']).any()
group_keys = ['origin','model','trial_id']
summary = surv.groupby(group_keys).agg(evaluations=('brier','size'), brier_mean=('brier','mean'),
           log_loss_mean=('log_loss','mean'), auc_mean=('roc_auc','mean')).reset_index()
assert summary.evaluations.eq(25).all() and len(summary) == 36
saved = pd.read_csv(RUN / 'survival_study/trial_summary.csv')
check = summary.merge(saved, on=group_keys, suffixes=('_calc','_saved'))
for metric in ['brier_mean','log_loss_mean','auc_mean']:
    np.testing.assert_allclose(check[metric+'_calc'], check[metric+'_saved'], rtol=1e-12, atol=1e-14)
summary = summary.merge(saved[group_keys+['factor','value','is_baseline']], on=group_keys, validate='one_to_one')
paired = []
for (origin, model), group in summary.groupby(['origin','model']):
    control = group[group.is_baseline].iloc[0]
    raw_control = surv[(surv.origin == origin) & (surv.model == model) & (surv.trial_id == control.trial_id)]
    for _, row in group.iterrows():
        frame = surv[(surv.origin == origin) & (surv.model == model) & (surv.trial_id == row.trial_id)]
        joined = frame.merge(raw_control, on=['repeat','fold'], suffixes=('_trial','_control'), validate='one_to_one')
        record = dict(origin=int(origin), model=model, trial_id=row.trial_id,
                      brier_improvement_pct=100*(control.brier_mean-row.brier_mean)/control.brier_mean,
                      log_loss_improvement_pct=100*(control.log_loss_mean-row.log_loss_mean)/control.log_loss_mean,
                      auc_change=row.auc_mean-control.auc_mean)
        for metric in ['brier','log_loss','roc_auc']:
            gain = joined[metric+'_control']-joined[metric+'_trial'] if metric != 'roc_auc' else joined[metric+'_trial']-joined[metric+'_control']
            record[metric+'_fold_wins'] = int((gain > 0).sum())
        paired.append(record)
paired = pd.DataFrame(paired)
summary = summary.merge(paired, on=group_keys)
best = summary.sort_values('brier_mean').groupby(['origin','model'], as_index=False).first()
summary.to_csv(TABLE / 'survival_trial_summary.csv', index=False)
best.to_csv(TABLE / 'survival_best_settings.csv', index=False)
paired.to_csv(TABLE / 'survival_paired_fold_comparisons.csv', index=False)

oldc = pd.read_csv(ROOT / 'Move_Out_Analysis/hyperparameter_studies/classification/results/hyperparameter_trial_results.csv')
oldmatch = classification.merge(oldc, on='variant', suffixes=('_rerun','_previous'))
oldcompare = oldmatch[['variant']].copy()
for metric in ['brier','log_loss','roc_auc']:
    oldcompare[metric+'_rerun_minus_previous'] = oldmatch[metric+'_rerun']-oldmatch[metric+'_previous']
oldcompare.to_csv(TABLE / 'classification_change_from_previous_paper.csv', index=False)
olds = pd.read_csv(ROOT / 'Move_Out_Analysis/hyperparameter_studies/survival/results/trial_summary.csv')
oldsmatch = summary.merge(olds, on=group_keys, suffixes=('_rerun','_previous'))
oldsurvcompare = oldsmatch[group_keys].copy()
for metric in ['brier_mean','log_loss_mean','auc_mean']:
    oldsurvcompare[metric+'_rerun_minus_previous'] = oldsmatch[metric+'_rerun']-oldsmatch[metric+'_previous']
oldsurvcompare.to_csv(TABLE / 'survival_change_from_previous_paper.csv', index=False)

# Figure 1 retains the paper's change-versus-control interpretation. Four
# weighting trials are shown on the absolute-scale figures and in the tables.
fig, axes = plt.subplots(2, 1, figsize=(8.6, 8.8))
for ax, family, title, color in zip(axes, ['logistic','ffnn'], ['Logistic regression', 'Feed forward neural network'], [BLUE,ORANGE]):
    frame = classification[(classification.family == family) & ~classification.variant.str.contains('_weight_')]
    ax.scatter(frame.delta_brier, frame.delta_roc_auc, color=color, s=52, alpha=.8)
    ax.axhline(0, color='#777777', lw=.8)
    ax.axvline(0, color='#777777', lw=.8)
    selected = ['log_wd_0001'] if family == 'logistic' else ['nn_wd_0001','nn_arch_16_8','nn_patience_50']
    for name in selected:
        row = frame[frame.variant == name].iloc[0]
        ax.annotate(short(name), (row.delta_brier,row.delta_roc_auc), xytext=(7,8), textcoords='offset points', fontsize=9)
    ax.set(title=title, xlabel='Brier score change from control   lower is better', ylabel='AUC change   higher is better')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:.5f}'))
    ax.margins(.22)
    ax.grid(alpha=.15)
fig.tight_layout(h_pad=2.3)
save(fig,'classification_controlled_trials_word.png')

def selected_figure(family, names, filename):
    frame = pd.DataFrame([dict(setting='Control', **base.loc[family].to_dict())] +
                         [classification[classification.variant == name].iloc[0].to_dict() for name in names])
    fig, axes = plt.subplots(1,3,figsize=(11,4.4), sharey=True)
    positions = np.arange(len(frame))
    for ax, metric, label in zip(axes,['brier','log_loss','roc_auc'],['Brier score\nlower is better','Log loss\nlower is better','AUC\nhigher is better']):
        ax.scatter(frame[metric], positions, color=[BLUE]+[ORANGE]*len(names), s=48)
        ax.axvline(base.loc[family,metric],color=BLUE,lw=.9,ls='--')
        ax.set_yticks(positions, frame.setting)
        if metric != 'roc_auc':
            ax.set_xscale('log')
            ticks = [.02,.05,.1] if metric == 'brier' else ([.1,.2,.5] if family == 'logistic' else [.08,.15,.3])
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FixedFormatter([str(x) for x in ticks]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlabel(label+'\nlog scale')
        else:
            ax.set_xlabel(label)
        ax.grid(alpha=.2)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, filename)

selected_figure('logistic',['log_wd_0001','log_lr_00003','log_batch_128','log_weight_sqrt','log_weight_full'], 'classification_logistic_selected_metrics.png')
selected_figure('ffnn',['nn_wd_0001','nn_arch_16_8','nn_patience_50','nn_weight_sqrt','nn_weight_full'], 'classification_ffnn_selected_metrics.png')

fig, axes = plt.subplots(1,3,figsize=(12,3.65))
for origin,color in [(0,BLUE),(4,ORANGE)]:
    frame = summary[(summary.model == 'Classical Cox') & (summary.origin == origin)].copy()
    frame['penalty'] = frame.value.astype(float)
    frame = frame.sort_values('penalty')
    for ax,metric,label in zip(axes,['brier_mean','log_loss_mean','auc_mean'],['Brier score','Log loss','AUC']):
        ax.plot(frame.penalty,frame[metric],marker='o',color=color,label='Entry' if origin == 0 else 'Week 4')
        ax.set_xscale('log')
        ax.set(xlabel='L2 penalizer   log scale',ylabel=label)
        ax.grid(alpha=.2)
axes[-1].legend()
fig.tight_layout()
save(fig,'survival_classical_cox_penalty_trials.png')

neural_labels = {'neural_baseline':'Control','neural_lr_0.0003':'Learning rate 0.0003','neural_lr_0.003':'Learning rate 0.003',
 'neural_hidden_4':'Layers [4]','neural_hidden_16':'Layers [16]','neural_hidden_16_8':'Layers [16, 8]',
 'neural_dropout_0':'Dropout 0','neural_dropout_0.4':'Dropout 0.4','neural_weight_decay_0':'Weight decay 0',
 'neural_weight_decay_0.001':'Weight decay 0.001','neural_weight_decay_0.01':'Weight decay 0.01',
 'neural_patience_10':'Patience 10','neural_patience_50':'Patience 50'}
for origin,filename in [(0,'survival_neural_trials_entry.png'),(4,'survival_neural_trials_week4.png')]:
    frame = summary[(summary.origin == origin)&(summary.model == 'Neural CoxPH')].sort_values('brier_mean').copy()
    fig,axes = plt.subplots(1,3,figsize=(11,6.6),sharey=True)
    for ax,metric,label in zip(axes,['brier_improvement_pct','log_loss_improvement_pct','auc_change'],
           ['Brier improvement (%)','Log loss improvement (%)','AUC change']):
        positions = np.arange(len(frame))
        ax.barh(positions,frame[metric],color=[BLUE if x >= 0 else RED for x in frame[metric]])
        ax.axvline(0,color='#777777',lw=.7)
        ax.set_yticks(positions,frame.trial_id.map(neural_labels))
        ax.set_xlabel(label+'\nhigher is better')
        ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig,filename)

fig,axes = plt.subplots(1,2,figsize=(11,4.15),sharey=True)
for ax, origin, trial in zip(axes,[0,4],['neural_dropout_0.4','neural_hidden_16_8']):
    a = surv[(surv.origin == origin)&(surv.model == 'Neural CoxPH')&(surv.trial_id == 'neural_baseline')]
    b = surv[(surv.origin == origin)&(surv.model == 'Neural CoxPH')&(surv.trial_id == trial)]
    pairs = a.merge(b,on=['repeat','fold'],suffixes=('_control','_trial')).sort_values(['repeat','fold'])
    gain = pairs.brier_control-pairs.brier_trial
    ax.bar(np.arange(1,26),gain,color=[BLUE if x > 0 else RED for x in gain])
    ax.axhline(0,color='#777777',lw=.7)
    ax.set(title=f"{'Entry dropout 0.4' if origin == 0 else 'Week 4 layers [16, 8]'}",xlabel='Matched evaluation   repeat then fold',ylabel='Brier improvement   control minus trial')
    ax.set_xticks([1,5,10,15,20,25])
    ax.grid(axis='y',alpha=.15)
fig.tight_layout()
save(fig,'survival_selected_settings_fold_consistency.png')

payload = dict(classification=classification.to_dict('records'), controls=base.reset_index().to_dict('records'),
               survival=summary.to_dict('records'), survival_best=best.to_dict('records'),
               neural_labels=neural_labels, sources=sources,
               validation={'classification_trials':30,'classification_evaluations':750,'survival_evaluations':900,
                           'survival_failed':0,'equal_weight_fold_means':True,'saved_survival_means_recomputed':True})
(OUT / 'paper_evidence.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
print(json.dumps(payload['validation']))
print('OUTPUT',OUT)
