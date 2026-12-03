"""Plot the completed bounded trajectories; no model fitting or result selection."""

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'Journal_version/evidence/ofdm_budget_20261013'


def main():
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'svg.fonttype':'none'})
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for column, condition in enumerate(('clean','interference')):
        folder = ROOT/f'results/ofdm_budget_{condition}_20261013'
        manifest, result = [json.loads((folder/name).read_text()) for name in ('manifest.json','results.json')]
        settings = manifest['settings']
        rows = next(c for c in result['curves'] if c['esno_db']==10)['rows']
        reference = [rows[f'analytic_seed{seed}']['all']['ber'] for seed in settings['receiver_seeds']]
        ax, tail = axes[:, column]
        ax.axhline(statistics.mean(reference), color='#555555', linestyle='--', label='Physical training')
        ax.axhspan(statistics.mean(reference)-statistics.stdev(reference),
                   statistics.mean(reference)+statistics.stdev(reference), color='#555555', alpha=.12)
        for family, color, marker in (('sinkhorn','#147d92','o'),('flow','#b44358','s')):
            means, sds, exceedance = [], [], []
            for update in settings['targets']:
                name = f'{family}_update{update}'
                values = [rows[f'{name}_seed{seed}']['all']['ber'] for seed in settings['receiver_seeds']]
                means.append(statistics.mean(values))
                sds.append(statistics.stdev(values))
                p = result['energy'][name]['learned']['pooled']
                exceedance.append(p['exceedance_counts'][0]/p['count'])
            x = [u/1000 for u in settings['targets']]
            label = 'Sinkhorn' if family=='sinkhorn' else 'Flow-32'
            ax.errorbar(x, means, yerr=sds, color=color, marker=marker, capsize=3, label=label)
            tail.plot(x, exceedance, color=color, marker=marker, label=label)
        physical = result['energy']['analytic']['analytic_floor']['pooled']
        tail.axhline(physical['exceedance_counts'][0]/physical['count'], color='#555555', linestyle='--', label='Physical floor')
        ax.set(title='Clean fading' if condition=='clean' else 'Intermittent interference', ylabel='Physical BER at 10 dB')
        tail.set(ylabel='Above physical 90th-energy threshold', ylim=(0, None))
        for panel in (ax, tail):
            panel.set(xlabel='Generator updates (thousands)', xticks=[10,20,40])
            panel.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8)
        tail.legend(frameon=False, fontsize=8)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/'trajectories.png', dpi=180)
    fig.savefig(OUT/'trajectories.svg')
    plt.close(fig)
    print(OUT/'trajectories.png')


if __name__ == '__main__':
    main()
