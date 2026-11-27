"""Move-out study source summary.
Purpose: Package the revised code, results, inputs, documentation, and figures into reproducible ZIP archives.
Inputs: Collects project-owned artifacts while excluding caches, transient work directories, duplicate verification data, and renders.
Outputs: Writes one full code/results package and one source-snapshot package.
Workflow: Archive paths preserve the study directory structure so manifests and relative references remain understandable.
Method note: This script packages existing files and does not recompute results.
"""

from pathlib import Path
import zipfile,json
root=Path(__file__).resolve().parent;base=root.parent;out=root/'deliverables';out.mkdir(exist_ok=True)
final=out/'Willis_Crosby_Revised_Code_and_Results_2026-11-18.zip'
with zipfile.ZipFile(final,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in root.rglob('*'):
  rel=p.relative_to(root)
  if not p.is_file() or 'deliverables' in rel.parts or 'checkpoints' in rel.parts or any(part.startswith('rendered') for part in rel.parts) or 'workdirs' in rel.parts or '__pycache__' in rel.parts or '.pytest_cache' in rel.parts or p.suffix=='.png':continue
  if 'verification' in rel.parts or 'verification_status.md'==p.name:continue
  z.write(p,'revised/'+str(rel))
 for p in (base/'snapshots').rglob('*'):
  if p.is_file():z.write(p,str(p.relative_to(base)))
 for p in (base/'incoming').glob('*.zip'):z.write(p,'inputs/'+p.name)
 prior=base/'work/Weekly_Move_Out_Full_Study_Results_2026-11-17'
 for folder in ['code/weekly_moveout/data/provider','results/prepared','results/combined_weekly','results/combined_survival']:
  for p in (prior/folder).rglob('*'):
   if p.is_file():z.write(p,str(p.relative_to(base)))
 z.write(prior/'RESULTS.md',str((prior/'RESULTS.md').relative_to(base)))
 for p in out.glob('*.docx'):z.write(p,'revised/deliverables/'+p.name)
 for p in out.glob('*.md'):z.write(p,'revised/deliverables/'+p.name)
 for p in (root/'figures').glob('*.png'):z.write(p,'revised/figures/'+p.name)
with zipfile.ZipFile(out/'Willis_Crosby_Refreshed_Snapshots_2026-11-18.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in (base/'incoming').glob('*.zip'):z.write(p,p.name)
print(final,final.stat().st_size)
