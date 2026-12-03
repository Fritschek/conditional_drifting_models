"""All declared sampling endpoints in the phase-structured development panel."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Journal_version/evidence/ofdm_phase_20261014'
METHODS=[('analytic','Physical training','#333333'),
    ('structural_gaussian','Structural Gaussian','#af7828'),
    ('structural_mixture','Structural mixture','#af7828'),
    ('multiplicative_sinkhorn','Multiplicative Sinkhorn (saved)','#188572'),
    ('sinkhorn_1','Phase Sinkhorn, 1 evaluation','#188572')]
METHODS += [(f'flow_{n}',f'Phase flow, {n} evaluations','#327daf') for n in (4,8,16,32)]
METHODS += [(f'diffusion_{n}',f'Phase DDIM, {n} evaluations','#b44358') for n in (5,10,20,50)]
METHODS += [('teacher','Phase EDM teacher, 79 evaluations','#777777')]
METHODS += [(f'consistency_{n}',f'Phase consistency, {n} evaluation'+('s' if n>1 else ''),'#825d9d') for n in (1,2)]


def main():
    records={c:json.loads((OUT/c/'audit.json').read_text())['summary'] for c in ('clean','interference')}
    methods=[row for row in METHODS if any(row[0] in d for d in records.values())]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(12,7.2),sharey=True,sharex=True,constrained_layout=True)
    for ax,condition in zip(axes,records):
        for i,(name,label,color) in enumerate(methods):
            if name not in records[condition]:
                continue
            v=records[condition][name]
            ax.errorbar(v['mean'],i,xerr=v['sd'],color=color,marker='o',capsize=3)
        ax.set(yticks=range(len(methods)),yticklabels=[m[1] for m in methods],
               xlabel='Physical-test BER at 10 dB',
               title='Clean fading' if condition=='clean' else 'Intermittent interference')
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle('One generator seed per condition; error bars show receiver-seed SD',fontsize=11)
    for extension in ('png','svg'):
        fig.savefig(OUT/f'nominal_ber.{extension}',dpi=180)
    plt.close(fig)
    print(OUT/'nominal_ber.png')


if __name__=='__main__':
    main()
