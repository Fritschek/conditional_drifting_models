"""Physical receiver transfer for the bounded WGAN-GP comparison."""

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'Journal_version/evidence/ofdm_gp_20261014'


def main():
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'svg.fonttype':'none'})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, condition in zip(axes, ('clean', 'interference')):
        folder = OUT/condition
        result = json.loads((folder/'results.json').read_text())
        settings = json.loads((folder/'manifest.json').read_text())['settings']
        selected = result['selection']['selected']
        methods = [('analytic', 'Physical training', '#333333', 'o'),
                   ('sinkhorn', 'Multiplicative Sinkhorn', '#188572', 's'),
                   (selected, f'WGAN-GP ({selected.replace("_", " ")})', '#b44358', '^'),
                   ('structural_gaussian', 'Structural Gaussian', '#af7828', 'D')]
        if condition == 'interference':
            methods.append(('structural_mixture', 'Structural mixture', '#825d9d', 'v'))
        for name, label, color, marker in methods:
            means, deviations = [], []
            for row in result['curves']:
                values = [row['rows'][f'{name}_seed{s}']['all']['ber']
                          for s in settings['receiver_seeds']]
                means.append(statistics.mean(values))
                deviations.append(statistics.stdev(values))
            ax.errorbar(settings['esnos'], means, yerr=deviations,
                        color=color, marker=marker, label=label, capsize=2)
        ax.set(title='Clean fading' if condition=='clean' else 'Intermittent interference',
               xlabel='Es/N0 (dB)', ylabel='Physical-test BER', yscale='log',
               xticks=settings['esnos'])
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Development comparison: one generator seed, three receiver seeds', fontsize=11)
    for extension in ('png', 'svg'):
        fig.savefig(OUT/f'receiver_curves.{extension}', dpi=180)
    plt.close(fig)
    print(OUT/'receiver_curves.png')


if __name__=='__main__':
    main()
