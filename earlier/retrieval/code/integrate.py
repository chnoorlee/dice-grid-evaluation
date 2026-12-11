"""Apply the utility study to a fresh copy of the preceding TeX revision."""
from pathlib import Path
S=Path(__file__).resolve().parents[1]/'source'
def change(file,old,new):
    p=S/(file+'.tex')
    s=p.read_text(encoding='utf-8')
    assert s.count(old)==1,old
    p.write_text(s.replace(old,new),encoding='utf-8')
def add(file,line):
    p=S/(file+'.tex')
    assert line not in p.read_text(encoding='utf-8')
    with p.open('a',encoding='utf-8') as f:f.write('\n'+line+'\n')
add('methods',r'\input{retrieval_methods}')
change('experiments',r'\input{extension_design}',r'''\input{extension_design}
\input{retrieval_design}''')
add('results',r'\input{retrieval_results}')
change('media_submission',r'\input{methods}',r'''Finally, consider a benchmark that keeps its native reference at a separate site. An evaluator with the two predictions can first ask how many positive voxels fall in each block of the annotation. Which blocks should it request in full? We derive a rule that minimizes the remaining interval width for a fixed number of blocks. We test it on the very comparisons whose order changed under sampling and charge for the index, requests and responses.

\input{methods}''')
change('media_submission','For the multi-model extension, Codex also', 'For the reference-access study, it assisted with the protocol, discrete bounds, software, server runs, verification, interpretation and writing. For the multi-model extension, Codex also')
change('media_submission','Obtain the original AMOS22 CT','The retrieval supplement includes both local plans, input digests, batch records, the binary request and response implementation, and verification scripts. Obtain the original AMOS22 CT')
change('experiments',r'\subsection{Research software and AI assistance}',r'''For the retrieval study, we checked the sorted endpoints by enumerating all feasible subsets in 780 small tests with signed coefficients and padding. We replayed the serialized requests and replies for all 351 reversed AMOS22 units at the quarter and full budgets. The evaluator used only the counts, geometry, predictions and requested bits. Decisions and byte counts matched the batch study. The largest endpoint difference in these 702 checks was below $5.3\times10^{-16}$.

\subsection{Research software and AI assistance}''')
add('experiments',r'The retrieval experiments used 22 CPU worker processes, Python 3.12, NumPy 2.2.6 and SciPy 1.15.3. OpenAI Codex assisted with the retrieval study design, implementation, execution, numerical checks, interpretation, plotting and manuscript text.')
change('media_submission',r'\subsection{Scope and limitations}',r'''\input{retrieval_discussion}

\subsection{Scope and limitations}''')
change('media_submission','For close decisions, retain native masks and their geometry where possible.',r'With native predictions and a queryable reference, prioritizing blocks by paired width recovered more reversed comparisons than random ordering at a fixed block budget. Most remained open at the quarter budget. Retain native masks and their geometry for close decisions.')

