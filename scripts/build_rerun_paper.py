"""Update both retained hyperparameter papers and assemble the rerun paper."""
from pathlib import Path
from copy import deepcopy
from io import BytesIO
import hashlib
import json
import re
import shutil
import zipfile
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/reports/hyperparameter_rerun_20261128'
QA = OUT / 'qa'
E = json.loads((OUT / 'paper_evidence.json').read_text())
C = {r['variant']:r for r in E['classification']}
B = {r['model']:r for r in E['controls']}
S = {(r['origin'],r['model'],r['trial_id']):r for r in E['survival']}
BLACK = RGBColor.from_string('000000')
RED = RGBColor.from_string('C00000')


def metric(row, survival=False):
    keys = ['brier_mean','log_loss_mean','auc_mean'] if survival else ['brier','log_loss','roc_auc']
    return [f'{row[key]:.6f}' for key in keys]


def replace_text(paragraph, text):
    """Preserve paragraph geometry and the first run's character formatting."""
    prototype = deepcopy(paragraph.runs[0]._r.rPr) if paragraph.runs and paragraph.runs[0]._r.rPr is not None else None
    paragraph.clear()
    run = paragraph.add_run(text)
    if prototype is not None:
        run._r.insert(0, prototype)


def substitute(doc, prefix, text):
    found = [p for p in doc.paragraphs if p.text.startswith(prefix)]
    assert len(found) == 1, (prefix, len(found))
    replace_text(found[0], text)


def table_row(table, index, values):
    for cell, text in zip(table.rows[index].cells, values):
        p = cell.paragraphs[0]
        replace_text(p, str(text))
        for other in cell.paragraphs[1:]:
            other._element.getparent().remove(other._element)


def replace_figures(doc, filenames):
    assert len(doc.inline_shapes) == len(filenames)
    for shape, filename in zip(doc.inline_shapes, filenames):
        path = OUT / 'figures' / filename
        relation = shape._inline.graphic.graphicData.pic.blipFill.blip.embed
        doc.part.related_parts[relation]._blob = path.read_bytes()
        with Image.open(path) as image:
            shape.height = int(shape.width*image.height/image.width)
        shape._inline.docPr.set('descr', filename.replace('_',' ').replace('.png','')+' from the November 28 rerun')


def style_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    borders = OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        item = OxmlElement('w:'+edge)
        for key,value in [('val','single'),('sz','4'),('color','D9D9D9')]:
            item.set(qn('w:'+key),value)
        borders.append(item)
    props = table._tbl.tblPr
    for old in props.findall(qn('w:tblBorders')):
        props.remove(old)
    props.append(borders)
    for i,row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            margins = OxmlElement('w:tcMar')
            for edge,value in [('top','65'),('bottom','65'),('left','85'),('right','85')]:
                node=OxmlElement('w:'+edge); node.set(qn('w:w'),value); node.set(qn('w:type'),'dxa'); margins.append(node)
            cell._tc.get_or_add_tcPr().append(margins)
            shade = OxmlElement('w:shd'); shade.set(qn('w:fill'), 'DCE6F1' if i == 0 else ('F5F7F9' if i%2 == 0 else 'FFFFFF'))
            cell._tc.get_or_add_tcPr().append(shade)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1
                for run in p.runs:
                    run.font.size = Pt(8.5)
                    run.font.color.rgb = BLACK
                    run.bold = i == 0
        # Repeat column names on any continued table page.
        if i == 0:
            flag=OxmlElement('w:tblHeader'); row._tr.get_or_add_trPr().append(flag)
        no_split=OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(no_split)


def add_results_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    for cell,text in zip(table.rows[0].cells,headers):
        cell.text = text
    for values in rows:
        for cell,text in zip(table.add_row().cells,values):
            cell.text = str(text)
    for column,width in zip(table.columns,widths):
        column.width = Inches(width)
        for cell in column.cells:
            cell.width = Inches(width)
    style_table(table)
    return table


def negative_numbers(doc):
    paragraphs=list(doc.paragraphs)+[p for t in doc.tables for row in t.rows for cell in row.cells for p in cell.paragraphs]
    pattern=re.compile(r'(?<![A-Za-z0-9])[-\u2212]\d+(?:\.\d+)?(?:[eE][-+]\d+)?')
    for p in paragraphs:
        for run in list(p.runs):
            if not pattern.search(run.text):
                continue
            start=0
            for match in pattern.finditer(run.text):
                for text,color in [(run.text[start:match.start()],None),(match.group(),RED)]:
                    if text:
                        new=OxmlElement('w:r')
                        if run._r.rPr is not None:
                            new.append(deepcopy(run._r.rPr))
                        t=OxmlElement('w:t'); t.text=text; t.set(qn('xml:space'),'preserve'); new.append(t)
                        run._r.addprevious(new)
                        if color is not None:
                            from docx.text.run import Run
                            Run(new,p).font.color.rgb=color
                start=match.end()
            if start < len(run.text):
                new=deepcopy(run._r)
                for t in new.findall(qn('w:t')):
                    new.remove(t)
                t=OxmlElement('w:t'); t.text=run.text[start:]; t.set(qn('xml:space'),'preserve'); new.append(t)
                run._r.addprevious(new)
            p._p.remove(run._r)


def source_section(doc, kind):
    doc.add_page_break()
    doc.add_heading('Sources and rerun provenance',level=1)
    doc.add_paragraph('Execution date November 28 2026. Data snapshot November 15 2026. Document revision November 29 2026. The execution date does not represent new tenant follow up.')
    doc.add_paragraph('The frozen prepared cohort contains 563 tenancies, 176 observed move outs and 9628 weekly rows. The rerun reused the archived master panel, endpoint ledger, predictor list and fold assignments. Rebuilding from the bundled raw CSVs failed the expected counts; those files contain 444 households, 125 events and 6731 rows. Consequently, this is a rerun from saved preparation, not a verified end to end reconstruction from raw data.')
    doc.add_paragraph('Scores are equally weighted means of 25 outer fold metrics. They are not pooled prediction metrics. The same tenancies recur across repeats; fold wins are descriptive and are not independent replications. Choosing a preferred setting after examining these outer test results can produce selection optimism. Confirmation requires a new period or a separate nested comparison.')
    if kind == 'classification':
        paths = [('C1','outputs/full_studies_20261128/november/weekly/metrics_by_fold.csv'),
                 ('C2','outputs/full_studies_20261128/classification/<trial>/metrics_by_fold.csv'),
                 ('C3','outputs/reports/hyperparameter_rerun_20261128/tables/classification_trial_summary.csv')]
    else:
        doc.add_paragraph('The survival tables use the standalone controlled study, with 900 successful evaluations and zero failures. They do not combine results from the separate November survival comparison pipeline, which recorded failures. Neural survival fits use one deterministic seed per fold, rather than the five seed ensembles used by the main classification control.')
        paths = [('S1','outputs/full_studies_20261128/survival_study/trial_metrics_by_fold.csv'),
                 ('S2','outputs/full_studies_20261128/survival_study/trial_summary.csv'),
                 ('S3','outputs/reports/hyperparameter_rerun_20261128/tables/survival_paired_fold_comparisons.csv')]
    for code,path in paths:
        doc.add_paragraph(f'[{code}] {path}')
    doc.add_paragraph('The report tables were recomputed from fold level scores, and the survival means were checked against the runner summary. A machine readable evidence file records input hashes and the values used for every regenerated figure. Differences from the earlier paper are recorded in the two change_from_previous_paper CSV tables beside this document.')


refs={}
audits={}
for kind,label in [('classification','Classification'),('survival','Survival')]:
    original=ROOT / f'Move_Out_Analysis/hyperparameter_studies/{kind}/docs/{label}_Hyperparameter_Study_Explanation.docx'
    retained=QA / original.name
    shutil.copy2(original,retained)
    refs[kind]=retained
    d=Document(retained)
    with zipfile.ZipFile(retained) as z:
        parts={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    audits[kind]={'reference':str(retained),'sha256':hashlib.sha256(retained.read_bytes()).hexdigest(),
        'parts':parts,'sections':[{'page_width':s.page_width,'page_height':s.page_height,'top':s.top_margin,'bottom':s.bottom_margin,'left':s.left_margin,'right':s.right_margin} for s in d.sections],
        'styles':{n:{'font':d.styles[n].font.name,'size':d.styles[n].font.size.pt if d.styles[n].font.size else None} for n in ['Normal','Title','Heading 1','Heading 2']},
        'tables':len(d.tables),'images':len(d.inline_shapes),
        'slots':[{'index':i,'style':p.style.name,'prefix':p.text[:75]} for i,p in enumerate(d.paragraphs) if p.text]}
(QA / 'reference_inventory.json').write_text(json.dumps(audits,indent=2))
(QA / 'artifact.md').write_text('# Retained hyperparameter paper contract\n\nReferences and hashes are recorded in reference_inventory.json.\n\nBoth sources use US Letter portrait pages, top and bottom margins 0.65 inches and side margins 0.720139 inches. Normal is Aptos 10.5 pt, Title Aptos Display 24 pt, Heading 1 16 pt and Heading 2 12.5 pt. Original paragraph properties, page breaks, list styles, section geometry, settings explanations and headers are retained. Editable slots are the conclusions, metric paragraphs, result tables, image payloads and captions. New complete result tables and rerun provenance are appended using source typography. The combined paper joins the revised classification and survival parts and adds a shared title and rerun context. Every original numeric result slot must be rewritten from paper_evidence.json. Source files remain unchanged. Image relationships and unchanged package parts are audited after editing.\n',encoding='utf-8')

classification=Document(refs['classification'])
lc,fc=B['logistic'],B['ffnn']
lw,fw,fp,fa=C['log_wd_0001'],C['nn_wd_0001'],C['nn_patience_50'],C['nn_arch_16_8']
substitute(classification,'Controlled experiments for','Controlled experiments for logistic regression and the feed forward neural network\nNovember 28 2026 rerun of the November 15 snapshot')
substitute(classification,'Main conclusion.', 'Main conclusion. Weight decay 0.001 remains a useful balanced classification setting. In the rerun it improved all three reported metrics for logistic regression and the FFNN. The FFNN with layers [16, 8] had the lowest mean Brier score among the tested classification settings, but its log loss and AUC were worse than the FFNN control. Aggressive class weighting substantially worsened probability error.')
substitute(classification,'The study varied one hyperparameter', 'The study varied one hyperparameter at a time while retaining the prepared data, household fold assignments and the remaining training settings. The comparison describes these controlled model runs; it does not establish a causal effect on tenant decisions.') if any(p.text.startswith('The study varied one hyperparameter') for p in classification.paragraphs) else None
substitute(classification,'For logistic regression, weight decay',f'For logistic regression, weight decay 0.001 reduced mean Brier score from {lc["brier"]:.6f} to {lw["brier"]:.6f}, reduced log loss from {lc["log_loss"]:.6f} to {lw["log_loss"]:.6f}, and increased AUC from {lc["roc_auc"]:.6f} to {lw["roc_auc"]:.6f}. These are modest average gains on the same 25 outer fold assignments. [C1 C2]')
substitute(classification,'For the FFNN, weight decay',f'For the FFNN, weight decay 0.001 reduced mean Brier score from {fc["brier"]:.6f} to {fw["brier"]:.6f}, reduced log loss from {fc["log_loss"]:.6f} to {fw["log_loss"]:.6f}, and increased AUC from {fc["roc_auc"]:.6f} to {fw["roc_auc"]:.6f}. Patience 50 produced Brier {fp["brier"]:.6f}, log loss {fp["log_loss"]:.6f} and AUC {fp["roc_auc"]:.6f}. Layers [16, 8] gave the lowest Brier score, {fa["brier"]:.6f}, while log loss {fa["log_loss"]:.6f} and AUC {fa["roc_auc"]:.6f} show why the Brier winner is not the strongest result on every metric. [C1 C2]')
substitute(classification,'The vertical and horizontal zero lines', 'The zero lines represent no change from each model control. Points to the left have lower Brier score; points above zero have higher AUC. The upper left quadrant improves both measures. Figure 1 shows the 26 unweighted trials; the four class weighting trials appear in Figures 2 and 3 and in the complete table because their much larger Brier errors would compress the other points.')
substitute(classification,'Interpretation here.', 'Interpretation here. Patience 50 remained competitive for the FFNN, but weight decay 0.001 gave lower Brier score and log loss and higher AUC. This does not establish that every fold benefited or that the same ordering will hold on a new snapshot.')
substitute(classification,'The study supports weight decay', 'The rerun supports weight decay 0.001 as a balanced classification choice among the settings tested. Gains over the controls are small. The architecture trial has a lower mean Brier score, while weight decay offers the stronger combination of probability error, log loss and ranking. These descriptive comparisons require independent confirmation.')
substitute(classification,'Thirty controlled one-factor-at-a-time', f'Thirty controlled classification trials were evaluated on the same five repeats of five folds. Weight decay 0.001 improved all three metrics for both model families. The FFNN result was Brier {fw["brier"]:.6f}, log loss {fw["log_loss"]:.6f} and AUC {fw["roc_auc"]:.6f}. Layers [16, 8] had the lowest Brier score but worse log loss and AUC than the control. Class weighting worsened probability quality despite retaining much of the ranking ability. These results describe the November 28 rerun of the frozen November 15 cohort.')
for p in classification.paragraphs:
    if p.style.name == 'Caption' or p.text.startswith('Figure '):
        replace_text(p,p.text+'  November 28 rerun [C1 C2]')
        if p.text.startswith(('Figure 2','Figure 3')):
            replace_text(p,p.text.replace('on the original metric scales','with logarithmic Brier and log loss axes'))
selected=classification.tables[1]
for i,(name,row,note) in enumerate([('Logistic control',lc,'Reference settings'),('Logistic weight decay 0.001',lw,'Balanced improvement'),('FFNN control',fc,'Reference settings'),('FFNN weight decay 0.001',fw,'Balanced improvement'),('FFNN patience 50',fp,'Competitive alternative')],1):
    table_row(selected,i,[name,*metric(row),note])
new=selected.add_row()
table_row(selected,len(selected.rows)-1,['FFNN layers [16, 8]',*metric(fa),'Lowest Brier with tradeoffs'])
replace_figures(classification,['classification_controlled_trials_word.png','classification_logistic_selected_metrics.png','classification_ffnn_selected_metrics.png'])
classification.add_page_break()
classification.add_heading('Complete classification trial results',level=1)
classification.add_paragraph('Every row is a mean of 25 test fold evaluations. Delta Brier equals trial minus its family control; a negative value indicates lower error. The unweighted control means are given in the selected settings table. [C1 C2 C3]')
rows=[]
for family in ['logistic','ffnn']:
    for row in sorted([r for r in E['classification'] if r['family']==family],key=lambda r:r['brier']):
        rows.append([('Logistic ' if family=='logistic' else 'FFNN ')+row['setting'],*metric(row),f'{row["delta_brier"]:+.6f}'])
add_results_table(classification,['Model and changed setting','Brier','Log loss','AUC','Delta Brier'],rows,[3.05,.85,.85,.85,1.0])
source_section(classification,'classification')

survival=Document(refs['survival'])
ce=S[(0,'Classical Cox','cox_penalty_0.1')]; cw=S[(4,'Classical Cox','cox_penalty_0.1')]
ne=S[(0,'Neural CoxPH','neural_dropout_0.4')]; nw=S[(4,'Neural CoxPH','neural_hidden_16_8')]
be=S[(0,'Neural CoxPH','neural_baseline')]; bw=S[(4,'Neural CoxPH','neural_baseline')]
pat=S[(4,'Neural CoxPH','neural_patience_50')]
substitute(survival,'Controlled experiments for','Controlled experiments for Classical Cox and Neural CoxPH move out models\nNovember 28 2026 rerun of the November 15 snapshot')
substitute(survival,'Main conclusion.', 'Main conclusion. Classical Cox with penalizer 0.1 retained the lowest entry Brier score and higher entry AUC than the tuned neural model. After four weeks, Neural CoxPH with layers [16, 8] had better mean Brier score and log loss and a slightly higher AUC than Classical Cox. The preferred tested setting depends on the prediction origin; the differences still require confirmation on new data.')
substitute(survival,'At entry, raising dropout',f'At entry, raising dropout from 0.2 to 0.4 was the best Neural CoxPH trial by mean Brier score. Relative to the neural control, Brier score improved by {ne["brier_improvement_pct"]:.2f} percent, log loss improved by {ne["log_loss_improvement_pct"]:.2f} percent and AUC increased by {ne["auc_change"]:.6f}. It improved Brier score in {ne["brier_fold_wins"]} of 25 matched folds and AUC in {ne["roc_auc_fold_wins"]} of 25. [S1 S2 S3]')
substitute(survival,'Despite improving over',f'The tuned neural model did not surpass Classical Cox on entry Brier score or AUC. Classical Cox had Brier {ce["brier_mean"]:.6f} and AUC {ce["auc_mean"]:.6f}, compared with neural Brier {ne["brier_mean"]:.6f} and AUC {ne["auc_mean"]:.6f}. Neural log loss, {ne["log_loss_mean"]:.6f}, was marginally lower than Cox log loss, {ce["log_loss_mean"]:.6f}. The Cox setting remains the preferred entry result under the stated Brier selection rule.')
substitute(survival,'At Week 4, replacing',f'At Week 4, replacing the single [8] hidden layer with [16, 8] produced the best neural Brier score. Relative to the neural control, Brier score improved by {nw["brier_improvement_pct"]:.2f} percent, log loss improved by {nw["log_loss_improvement_pct"]:.2f} percent and AUC increased by {nw["auc_change"]:.6f}. Brier and log loss each improved in {nw["brier_fold_wins"]} of 25 matched folds; AUC improved in {nw["roc_auc_fold_wins"]} of 25. [S1 S2 S3]')
substitute(survival,'This tuned neural setting',f'The tuned Week 4 neural result was Brier {nw["brier_mean"]:.6f}, log loss {nw["log_loss_mean"]:.6f} and AUC {nw["auc_mean"]:.6f}. Classical Cox produced {cw["brier_mean"]:.6f}, {cw["log_loss_mean"]:.6f} and {cw["auc_mean"]:.6f}, respectively. Neural CoxPH [16, 8] therefore had better mean probability error and a small AUC advantage on these same outer folds.')
substitute(survival,'The fold plot shows',f'The fold plot shows that the mean improvements were not universal. Dropout 0.4 improved entry Brier score in {ne["brier_fold_wins"]} of 25 folds; layers [16, 8] improved Week 4 Brier score in {nw["brier_fold_wins"]} of 25. Repeated folds share tenancies, so these counts are descriptive evidence of consistency rather than 25 independent confirmations.')
substitute(survival,'Observed result.',f'Observed result. Patience 50 was not the best entry setting. At Week 4 it improved Brier score by {pat["brier_improvement_pct"]:.2f} percent over the neural control, less than the {nw["brier_improvement_pct"]:.2f} percent improvement from layers [16, 8].')
substitute(survival,'Timing changes the preferred model.', 'Timing changes the preferred tested model under the Brier rule. Classical Cox penalty 0.1 is preferred at entry; Neural CoxPH [16, 8] is preferred after four weeks. These choices are exploratory because selection and comparison used the same outer folds.')
for p in survival.paragraphs:
    if p.text.startswith('Figure '):
        replace_text(p,p.text+'  November 28 rerun [S1 S2 S3]')
table_row(survival.tables[1],1,['Entry','Penalty 0.1',*metric(ce,True)])
table_row(survival.tables[1],2,['Week 4','Penalty 0.1',*metric(cw,True)])
for table,control,tuned,name in [(survival.tables[2],be,ne,'Dropout 0.4'),(survival.tables[3],bw,nw,'Layers [16, 8]')]:
    table_row(table,1,['Control',*metric(control,True),'Reference'])
    table_row(table,2,[name,*metric(tuned,True),f'{tuned["brier_improvement_pct"]:.2f}% lower'])
replace_figures(survival,['survival_classical_cox_penalty_trials.png','survival_neural_trials_entry.png','survival_neural_trials_week4.png','survival_selected_settings_fold_consistency.png'])
for origin in [0,4]:
    survival.add_page_break()
    survival.add_heading('Complete survival results at '+('entry' if origin==0 else 'week four'),level=1)
    survival.add_paragraph('Every setting has 25 matched fold evaluations at a 12 week horizon. Brier improvement is measured relative to the control for the same model family and prediction origin. Positive percentages indicate lower probability error. [S1 S2]')
    rows=[]
    for model in ['Classical Cox','Neural CoxPH']:
        for row in sorted([r for r in E['survival'] if r['origin']==origin and r['model']==model],key=lambda r:r['brier_mean']):
            name=('Cox penalty '+str(row['value'])) if model=='Classical Cox' else 'Neural '+E['neural_labels'][row['trial_id']]
            rows.append([name,*metric(row,True),f'{row["brier_improvement_pct"]:+.2f}%'])
    add_results_table(survival,['Model and setting','Brier','Log loss','AUC','Brier gain'],rows,[3.05,.85,.85,.85,1.0])
source_section(survival,'survival')

paths={}
for kind,doc in [('classification',classification),('survival',survival)]:
    for name in ['Title','Subtitle','Heading 1','Heading 2']:
        doc.styles[name].font.color.rgb=BLACK
        for border in list(doc.styles[name].element.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
    for table in doc.tables:
        style_table(table)
    negative_numbers(doc)
    doc.core_properties.subject='November 28 2026 rerun of the November 15 2026 tenant snapshot'
    target=OUT / f'{kind.capitalize()}_Hyperparameter_Study_Nov28_Rerun.docx'
    doc.save(target)
    paths[kind]=target

# Join both revised papers using their source typography and real image parts.
combined=Document(paths['classification'])
first=combined.paragraphs[0]
replace_text(first,'Move Out Hyperparameter Study')
intro=combined.paragraphs[1]
replace_text(intro,'Classification and survival results from the November 28 2026 rerun\nNovember 15 2026 tenant snapshot   Revised November 29 2026')
first_content=combined.paragraphs[2]
part=first_content.insert_paragraph_before('Classification experiments',style='Heading 1')
combined.add_page_break()
other=Document(paths['survival'])
for element in other.element.body:
    if element.tag == qn('w:sectPr'):
        continue
    copied=deepcopy(element)
    for node in copied.iter():
        for attribute in [qn('r:embed'),qn('r:link'),qn('r:id')]:
            old_id=node.get(attribute)
            if not old_id or old_id not in other.part.rels:
                continue
            rel=other.part.rels[old_id]
            if 'image' in rel.reltype:
                new_id,_=combined.part.get_or_add_image(BytesIO(rel.target_part.blob))
            elif rel.is_external:
                new_id=combined.part.relate_to(rel.target_ref,rel.reltype,is_external=True)
            else:
                continue
            node.set(attribute,new_id)
    combined.element.body.insert(len(combined.element.body)-1,copied)
for i,p in enumerate(combined.paragraphs):
    if p.text=='Survival Hyperparameter Study':
        replace_text(p,'Survival experiments')
        p.style='Heading 1'
    if p.text.startswith('Figure ') and '[S1' in p.text:
        replace_text(p,re.sub(r'^Figure (\d+)',lambda m:'Figure '+str(int(m.group(1))+3),p.text))
for i,prop in enumerate(combined.element.body.iter(qn('wp:docPr')),1):
    prop.set('id',str(i))
combined.core_properties.title='Move Out Hyperparameter Study November 28 Rerun'
final=OUT / 'Hyperparameter_Study_Nov28_Rerun.docx'
combined.save(final)

# Retained sources are immutable. Unedited styles, settings and page furniture
# are kept in the individual revisions; changes are limited to documented slots.
fidelity={}
for kind,path in paths.items():
    original=zipfile.ZipFile(refs[kind]); revised=zipfile.ZipFile(path)
    changed=[n for n in original.namelist() if n in revised.namelist() and original.read(n)!=revised.read(n)]
    fidelity[kind]={'changed_parts':changed,'retained_reference_unchanged':hashlib.sha256(refs[kind].read_bytes()).hexdigest()==audits[kind]['sha256']}
    assert fidelity[kind]['retained_reference_unchanged']
    assert len(Document(path).sections)==len(Document(refs[kind]).sections)
(QA / 'package_fidelity.json').write_text(json.dumps(fidelity,indent=2))
print(final)
