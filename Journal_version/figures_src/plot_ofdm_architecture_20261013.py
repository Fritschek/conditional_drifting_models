"""Architecture/reuse comparison from compact evidence, without selecting runs."""

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'Journal_version/evidence/ofdm_architecture_20261013'
METHODS = [
    ('analytic', 'Physical channel', '#333333'),
    ('generic128_fresh', 'Generic, latent 128', '#627d96'),
    ('generic256_fresh', 'Generic, latent 256', '#b44358'),
    ('multiplicative256_fresh', 'Multiplicative, latent 256', '#188572'),
    ('generic256_bank1024', 'Generic, 1024-anchor bank', '#b44358'),
    ('multiplicative256_bank1024', 'Multiplicative, 1024-anchor bank', '#188572'),
    ('structural_gaussian', 'Structural Gaussian', '#af7828'),
    ('structural_mixture', 'Structural mixture', '#825d9d'),
]


def main():
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'svg.fonttype':'none'})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    curves, curve_axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for column, condition in enumerate(('clean','interference')):
        folder = OUT/condition
        audit = json.loads((folder/'audit.json').read_text())
        result = json.loads((folder/'results.json').read_text())
        settings = json.loads((folder/'manifest.json').read_text())['settings']
        ax, curve_ax = axes[column], curve_axes[column]
        names, positions = [], []
        for name, label, color in METHODS:
            if name not in audit['summary']:
                continue
            values = audit['summary'][name]
            i = len(names)
            names.append(label)
            positions.append(i)
            ax.errorbar(values['ber_mean'], i, xerr=values['receiver_seed_sd'],
                        color=color, marker='s' if 'bank' in name else 'o', capsize=3,
                        markerfacecolor='white' if 'bank' in name else color)
            if 'bank' in name or (condition == 'interference' and name == 'structural_gaussian'):
                continue
            means, deviations = [], []
            for row in result['curves']:
                v = [row['rows'][f'{name}_seed{seed}']['all']['ber'] for seed in settings['receiver_seeds']]
                means.append(statistics.mean(v))
                deviations.append(statistics.stdev(v))
            curve_ax.errorbar(settings['esnos'], means, yerr=deviations, color=color,
                              marker='o', capsize=2, label=label)
        ax.set(yticks=positions, yticklabels=names, xlabel='Physical-test BER at 10 dB', xlim=(.05,.15))
        ax.invert_yaxis()
        title = 'Clean fading' if condition == 'clean' else 'Intermittent interference'
        ax.set_title(title)
        ax.grid(axis='x', alpha=.18)
        curve_ax.set(title=title, xlabel='Es/N0 (dB)', ylabel='Physical-test BER', yscale='log',
                     xticks=settings['esnos'])
        curve_ax.grid(alpha=.18)
        curve_ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Matched-budget architecture screen: one generator seed, three receiver seeds', fontsize=11)
    curves.suptitle('Fixed trained receivers; error bars show receiver-seed SD', fontsize=11)
    for figure, name in ((fig,'architecture'),(curves,'receiver_curves')):
        for extension in ('png','svg'):
            figure.savefig(OUT/f'{name}.{extension}', dpi=180)
        plt.close(figure)
    print(OUT/'architecture.png')


if __name__ == '__main__':
    main()
