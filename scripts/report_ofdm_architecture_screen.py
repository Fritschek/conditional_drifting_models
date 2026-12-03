"""Audit and export the bounded OFDM architecture/reuse screen (stdlib only)."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import statistics

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def run(folder, export=None):
    m, r = [json.loads((folder/name).read_text()) for name in ('manifest.json','results.json')]
    s = m['settings']
    require(r['manifest_sha256'] == digest(folder/'manifest.json'), 'Result/manifest mismatch')
    for name, value in m['sources'].items():
        require(digest(ROOT/name) == value, f'Source changed: {name}')
    for name, value in r['checkpoints'].items():
        require(digest(folder/name) == value, f'Checkpoint changed: {name}')
    require(set(r['checkpoints']) == {str(p.relative_to(folder)) for p in folder.rglob('*.pt')},
            'Checkpoint inventory mismatch')
    for name, record in m['structural'].items():
        require(digest(ROOT/record['path']) == record['sha256'], f'Structural control changed: {name}')
    arms = {architecture+('_fresh' if not bank else f'_bank{bank}'):bank for architecture, bank in m['arms']}
    require(set(r['generators']) == set(arms), 'Generator inventory mismatch')
    for name, bank in arms.items():
        info = r['generators'][name]
        require(info['update'] == s['updates'], f'Incomplete generator: {name}')
        require(info['counts']['oracle_outputs'] == s['updates']*s['batch'], f'Output budget: {name}')
        visits = s['updates']*s['batch']//64
        require(info['counts']['input_anchors'] == visits, f'Anchor visits: {name}')
        require(info['distinct_anchor_draws'] == (min(visits, bank) if bank else visits), f'Anchor draws: {name}')
        require(info['counts']['generator_updates'] == s['updates'], f'Optimizer budget: {name}')
        require(info['counts']['training_generated_outputs'] == 2*s['updates']*s['batch'], f'Generated budget: {name}')
        require(abs(info['parameters']/s['parameters']-1) < .1, f'Capacity target: {name}')
    hashes = [v['anchor_bank_sha256'] for v in r['generators'].values() if v['anchor_bank_sha256']]
    require(len(set(hashes)) == 1, 'Bank arms did not share anchors')
    methods = ['analytic']+list(arms)+list(m['structural'])
    keys = [f'{name}_seed{seed}' for seed in s['receiver_seeds'] for name in methods]
    require(set(r['receiver_costs']) == set(keys), 'Receiver inventory mismatch')
    require(set(r['energy']) == set(methods), 'Energy inventory mismatch')
    require([c['esno_db'] for c in r['curves']] == s['esnos'], 'Curve grid mismatch')
    for name, info in r['receiver_costs'].items():
        require(info['trace'][-1]['update'] == s['receiver_updates'], f'Incomplete receiver: {name}')
    for name, e in r['energy'].items():
        require(e['anchors'] == s['anchors'] and e['samples'] == s['samples'], f'Energy panel: {name}')
        for group in ('true','learned','analytic_floor'):
            require(e[group]['pooled']['count'] == s['anchors']*s['samples'], f'Energy count: {name}')
    for curve in r['curves']:
        require(set(curve['rows']) == set(keys), 'Missing receiver curve')
        require(curve['stream'] == dict(seed=s['test_seed'], batch=512, blocks=s['test_blocks']), 'Test stream changed')
        for key, groups in curve['rows'].items():
            require(groups['all']['blocks'] == s['test_blocks'], f'Block count: {key}')
            for field in ('blocks','bit_errors','symbol_errors','block_errors','sum_squared_block_bit_errors'):
                require(groups['all'][field] == groups['active'][field]+groups['inactive'][field], f'Activity accounting: {key}')
            for group in groups.values():
                n = group['blocks']
                if not n:
                    require(group['ber'] is None and group['ber_mc_se'] is None, 'Empty group statistics')
                    continue
                total, squares = group['bit_errors'], group['sum_squared_block_bit_errors']
                require(close(group['ber'], total/(112*n)), f'BER arithmetic: {key}')
                require(close(group['ser'], group['symbol_errors']/(56*n)), f'SER arithmetic: {key}')
                se = math.sqrt(max(0., squares-total*total/n)/(n*(n-1)))/112 if n > 1 else None
                require(se is None or close(group['ber_mc_se'], se), f'BER MC SE: {key}')
        expected = {frozenset(pair) for pair in itertools.combinations(keys, 2)}
        require({frozenset((p['a'],p['b'])) for p in curve['pairs']} == expected, 'Paired inventory mismatch')
        require(len(curve['pairs']) == len(expected), 'Duplicate receiver pairs')
        for pair in curve['pairs']:
            for group, values in pair['groups'].items():
                a, b = [curve['rows'][key][group] for key in (pair['a'],pair['b'])]
                n, total, squares = [values[k] for k in ('blocks','sum_bit_error_difference','sum_squared_bit_error_difference')]
                require(n == a['blocks'] == b['blocks'], 'Pair count mismatch')
                require(total == a['bit_errors']-b['bit_errors'], 'Pair difference mismatch')
                if n:
                    require(close(values['ber_difference'], total/(112*n)), 'Paired BER mismatch')
                    se = math.sqrt(max(0., squares-total*total/n)/(n*(n-1)))/112 if n > 1 else None
                    require(se is None or close(values['paired_mc_se'], se), 'Paired MC SE mismatch')
    rows = next(c['rows'] for c in r['curves'] if c['esno_db'] == 10.)
    summary = {}
    for name in methods:
        values = [rows[f'{name}_seed{seed}']['all']['ber'] for seed in s['receiver_seeds']]
        e = r['energy'][name]
        summary[name] = dict(ber_mean=statistics.mean(values),
            receiver_seed_sd=statistics.stdev(values) if len(values) > 1 else None,
            ber_per_seed=values, energy_mean=e['learned']['pooled']['mean'],
            energy_variance=e['learned']['pooled']['variance'],
            exceedance_counts=e['learned']['pooled']['exceedance_counts'],
            conditional_swd=statistics.mean(e['per_anchor_swd']),
            conditional_floor=statistics.mean(e['per_anchor_floor']))
    contrasts = {}
    for a, b in [('generic256_fresh','generic128_fresh'),
                 ('multiplicative256_fresh','generic256_fresh'),
                 ('generic256_bank1024','generic256_fresh'),
                 ('multiplicative256_bank1024','multiplicative256_fresh')]:
        values = [x-y for x,y in zip(summary[a]['ber_per_seed'], summary[b]['ber_per_seed'])]
        contrasts[f'{a} minus {b}'] = dict(mean=statistics.mean(values), per_receiver_seed=values,
            receiver_seed_sd=statistics.stdev(values) if len(values) > 1 else None)
    audit = dict(manifest_sha256=digest(folder/'manifest.json'), result_sha256=digest(folder/'results.json'),
        reporter_sha256=digest(Path(__file__)), checked_sources=len(m['sources']),
        checked_checkpoints=len(r['checkpoints']), receiver_curve_points=len(keys)*len(s['esnos']),
        summary=summary, contrasts=contrasts,
        scope='One generator seed; SD across receiver initializations, not generator-seed uncertainty')
    (folder/'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    lines = ['# OFDM architecture/reuse screen', '', audit['scope']+'.', '',
             'Fixed final EMA, 10 dB physical test. No checkpoint selection.', '',
             '| Receiver training source | Mean BER | Receiver-seed SD | Energy mean | Energy variance | p90/p99 counts |',
             '|---|---:|---:|---:|---:|---:|']
    for name, v in summary.items():
        sd = f"{v['receiver_seed_sd']:.6f}" if v['receiver_seed_sd'] is not None else 'n/a'
        lines.append(f"| {name} | {v['ber_mean']:.6f} | {sd} | {v['energy_mean']:.4f} | "
                     f"{v['energy_variance']:.4f} | {'/'.join(map(str,v['exceedance_counts']))} |")
    lines += ['', '## Paired architecture/reuse contrasts', '',
              'Negative differences mean lower BER for the first named arm.', '']
    for name, v in contrasts.items():
        lines.append(f"- {name}: {v['mean']:+.6f} mean paired BER difference.")
    lines += ['', 'Anchor reuse restricts diversity at a fixed observation budget. It does not',
              'test diversity above the fresh-input recipe or training from fixed observations.',
              'The multiplicative architecture supplies physical structure. Its comparison to',
              'the generic MLP is an inductive-bias intervention, not a new loss comparison.', '']
    (folder/'report.md').write_text('\n'.join(lines))
    if export:
        export.mkdir(parents=True, exist_ok=True)
        names = ('manifest.json','results.json','audit.json','report.md')
        for name in names:
            target = export/name
            require(not target.exists() or digest(target) == digest(folder/name), f'Refusing changed export: {target}')
            if not target.exists():
                shutil.copy2(folder/name, target)
        checksums = {name:digest(export/name) for name in names}
        (export/'checksums.json').write_text(json.dumps(checksums, indent=2)+'\n')
    print('\n'.join(lines))
    print(f"Verified {audit['checked_sources']} sources, {audit['checked_checkpoints']} checkpoints, "
          f"{audit['receiver_curve_points']} receiver curve points.")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-dir', type=Path, required=True)
    p.add_argument('--export-dir', type=Path)
    a = p.parse_args()
    run(a.suite_dir, a.export_dir)
