"""Typeset stored test aggregates; no predictions or experiments are run."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
d=json.loads((ROOT/'tables/test_aggregates.json').read_text(encoding='utf8'))
assert d['progress']['completed']==140
lookup={(r['predictor'],r['arm']):r for r in d['test_aggregates']}
models=[('pyramidal_cnn','Pyramidal CNN'),('sf_raw','SF-Raw'),('tcnet_no_tcn','TCNet without TCN'),('population_readout','Population readout')]
panels=[
('A. Full-budget training and continuation',['real_only_r100','synthetic_g8_memory_epoch032','g8_memory_epoch032_head5_to_real','real_head5_to_real'],
r'Regressor & Full real & Synthetic only & Synthetic $\rightarrow$ real & Real $\rightarrow$ real \\'),
('B. Limited real data, with or without synthetic supplementation',['real_only_r10','mixed_r10_g8_memory_epoch032','real_only_r20','mixed_r20_g8_memory_epoch032'],
r'Regressor & 10\% real & 10\% real + synthetic & 20\% real & 20\% real + synthetic \\')]
out=[r'\begin{table*}[t]',r'\caption{Test coordinate RMSE (mm), mean $\pm$ sample SD over three predictor seeds on all 2,779 windows. Mixtures fill the remaining budget with synthetic samples. Continuation uses five head-only epochs then full fine-tuning. Lower is better.}',r'\label{tab:main}',r'\centering',r'\begin{tabular}{lcccc}',r'\toprule']
selected=[]
for pi,(title,arms,heading) in enumerate(panels):
 if pi:out+=[r'\midrule']
 out+=[r'\multicolumn{5}{l}{\textit{'+title+r'}} \\',heading,r'\midrule']
 for model,name in models:
  cells=[]
  for arm in arms:
   row=lookup[model,arm];assert row['n_seeds']==3
   cells.append('$'+f"{row['mean']:.2f} \\pm {row['sample_sd']:.2f}"+'$')
   selected.append(row)
  out.append(name+' & '+' & '.join(cells)+r' \\')
out += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
(ROOT/'tables/main_results.tex').write_text('\n'.join(out)+'\n',encoding='utf8')
(ROOT/'tables/main_results_values.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
print('Wrote two-panel result table with',len(selected),'audited aggregates')
