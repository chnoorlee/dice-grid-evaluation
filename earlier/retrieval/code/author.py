"""Build new review files without modifying earlier deliverables."""
import json,platform,sys,shutil,zipfile,importlib.metadata as meta
from pathlib import Path
from docx import Document
import pandas as pd
D=Path(__file__).resolve().parents[1]
old=D.parent/'revision_20261208'
A=D/'author'
A.mkdir(exist_ok=True)
R=D/'results'
for p in [*old.glob('Supplementary*'),*old.glob('Graphical_Abstract_WORKING.*')]:shutil.copy2(p,A/p.name)
for i,name in enumerate(['primary','budget','frontier','completion_summary'],8):
    shutil.copy2(R/(name+'.csv'),A/f'Supplementary_Table_S{i}.csv')
nine=pd.read_csv(R/'nine.csv',float_precision='round_trip')
y=pd.read_csv(R/'completion_nine.csv',float_precision='round_trip')
joined=nine[['uid','case','label','gap','mixed','need','queried','lo','hi','decision','total','native']].merge(
    y[['uid','stage','decision','mixed','queried','total','tiled','best']],on='uid',suffixes=('_quarter4','_completion8'),validate='one_to_one')
assert len(joined)==9 and joined.decision_quarter4.eq(0).all() and joined.stage.eq('full').all()
joined.to_csv(A/'Supplementary_Table_S12.csv',index=False)
fig='Figure 9. Selective access to the native reference. (A) Proportion of the 351 reversed AMOS22 units with a certified geometric preference. Separate priority uses paired endpoints. Separate bounds use the same order with independent endpoints. The dashed vertical line marks the primary budget. Lines connect tested batches. (B) Aggregate bytes divided by the cost of full compressed crops for the reversed units in each panel. The index includes region metadata and counts. All bars use paired width and the primary block sizes. The dashed line marks equal cost.'
caps=(old/'Figure_Captions.txt').read_text(encoding='utf-8-sig')
(A/'Figure_Captions.txt').write_text(caps.replace('Supplementary Figure S1.',fig+'\n\nSupplementary Figure S1.'),encoding='utf-8')
cover=(old/'Cover_Letter_WORKING.txt').read_text(encoding='utf-8-sig')
addition="""We asked which details an evaluator should request when a benchmark retains the annotation. Under a fixed block budget, selecting blocks by paired interval width minimizes the remaining uncertainty in the Dice margin. With a quarter of mixed blocks available, the rule certified the geometric direction in 66 of 351 distinct AMOS22 comparisons that sampling had reversed, compared with 16 under random ordering and 55 under occupancy disagreement. None of the nine annotation-grid reversals was certified at that budget.

An exploratory completion strategy reproduced the three-way decisions in 7,584 comparisons. Relative to the smaller complete encoding per comparison, it reduced AMOS22 transfer by 46.9% overall but only 1.1% for reversed comparisons. It increased the payload by 7.1% in hippocampal MRI. The study used retrospective data and measured serialized bytes. It did not evaluate a clinical intervention or a deployed server.

"""
(A/'Cover_Letter_WORKING.txt').write_text(cover.replace('These results identify',addition+'These results identify'),encoding='utf-8')
h=Document(old/'Highlights_WORKING.docx')
for i,s in enumerate(['Paired width ranks reference blocks by how much uncertainty they remove.',
                       'A quarter of mixed blocks settled 66 of 351 reversed CT comparisons.',
                       'Random selection settled 16 and occupancy disagreement settled 55.',
                       'Completing every decision reduced CT payloads but cost more in MRI.'],4):
    assert len(s)<=85
    h.paragraphs[i].text=s
h.save(A/'Highlights_WORKING.docx')
d=Document(old/'Statement_of_Significance_WORKING.docx')
for i,t in [(39,' A second result selects reference blocks that minimize residual interval width at equal block cost.'),
            (42,' In a subsequent retrospective experiment, paired selection at a quarter of mixed blocks certified the geometric direction in 66 of 351 distinct reversed AMOS22 units. Random order certified 16 and disagreement priority 55. An exploratory completion protocol saved 46.9% of bytes across AMOS22 compared with the smaller complete encoding per unit. The saving was 1.1% among reversed units. MRI payloads increased by 7.1%.'),
            (51,' Figure 9 reports aggregate retrieval outcomes and compressed sizes.'),
            (86,' The selective reference experiments are reported under “Retrospective test of selective reference access” and “Can a partial reference settle a reversed comparison?” with Figure 9, Table 8 and Supplementary Tables S8–S12. They reused the available predictions. The completion rule was developed after seeing the budget curves.'),
            (91,' Codex also assisted with the selective retrieval protocol and proof, server execution, verification, analysis, plotting and preparation of the revised files.'),
            (97,' Check the unit identifiers and access permissions in the retrieval analyses, including Supplementary Table S12.')]:
    d.paragraphs[i].add_run(t)
d.save(A/'Statement_of_Significance_WORKING.docx')
(D/'environment.json').write_text(json.dumps(dict(workstation=sys.version,platform=platform.platform(),
    packages={m:meta.version(m) for m in ['numpy','pandas','scipy','nibabel','pillow','matplotlib','python-docx','pymupdf']}),indent=2))
with zipfile.ZipFile(D/'Manuscript_LaTeX.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted((D/'source').rglob('*')):
        if f.is_file():z.write(f,f.relative_to(D/'source'))
print(len(list(A.iterdir())),'review attachments')

