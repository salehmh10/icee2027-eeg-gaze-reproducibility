"""Publication figures from previously saved audit metrics; no experiments."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'],
                     'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': .6})

def utility():
    d = json.loads((ROOT/'tables/test_aggregates.json').read_text(encoding='utf8'))
    assert d['progress']['completed'] == 140, 'Refuse to plot incomplete final test audit'
    rows = {(x['predictor'], x['arm']): x for x in d['test_aggregates']}
    models = [('pyramidal_cnn','Pyramidal CNN'), ('sf_raw','SF-Raw'),
              ('tcnet_no_tcn','TCNet without TCN'), ('population_readout','Population readout')]
    fig, axs = plt.subplots(2,2,figsize=(7.16,3.5))
    for idx, (ax,(key,title)) in enumerate(zip(axs.flat,models)):
        real=[rows[key,f'real_only_r{x}'] for x in [10,20,30,50,100]]
        mix=[rows[key,f'mixed_r{x}_g8_memory_epoch032'] for x in [10,20,30]]
        syn=rows[key,'synthetic_g8_memory_epoch032']
        ax.errorbar([10,20,30,50,100],[x['mean'] for x in real],
                    yerr=[x['sample_sd'] for x in real],color='#1f5a99',marker='o',
                    markersize=3,linewidth=1,capsize=2,label='Real subset only')
        ax.errorbar([10,20,30],[x['mean'] for x in mix],
                    yerr=[x['sample_sd'] for x in mix],color='#c45124',marker='s',
                    markersize=3,linewidth=1,capsize=2,label='Real + synthetic')
        ax.errorbar([0],[syn['mean']],yerr=[syn['sample_sd']],color='#77539a',
                    marker='D',markersize=3.5,linewidth=1,capsize=2,label='Synthetic only')
        ax.set_title(f'({chr(97+idx)}) {title}',loc='left',pad=4)
        ax.set_xticks([0,10,20,30,50,100]);ax.set_xlim(-4,104)
        ax.grid(axis='y',alpha=.22,linewidth=.5)
        ax.set_ylabel('Test coordinate RMSE (mm)')
        if idx>=2:ax.set_xlabel('Real training fraction (%)')
    handles,labels=axs.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.53,.99),
               frameon=False,fontsize=8,handlelength=1.7,columnspacing=2.5)
    fig.subplots_adjust(left=.08,right=.99,bottom=.13,top=.87,wspace=.22,hspace=.42)
    for ext in ['pdf','png']:fig.savefig(ROOT/f'figures/data_efficiency.{ext}',dpi=240)
    plt.close(fig)

def architecture():
    import runpy
    with plt.rc_context():
        runpy.run_path(str(ROOT/'make_architecture.py'),run_name='__main__')

if __name__=='__main__':
    architecture()
    utility()
