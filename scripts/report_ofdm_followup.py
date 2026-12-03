"""Audit and export compact structural-control or continuation results."""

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


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f'Inconsistent values: {a}, {b}')


def audit_curves(curves, methods, blocks):
    count = 0
    for curve in curves:
        if set(curve['rows']) != methods:
            raise ValueError('Receiver panel incomplete')
        if len(curve['pairs']) != len(methods)*(len(methods)-1)//2:
            raise ValueError('Pair panel incomplete')
        expected_pairs = {frozenset(p) for p in itertools.combinations(methods, 2)}
        actual_pairs = {frozenset((p['a'],p['b'])) for p in curve['pairs']}
        if expected_pairs != actual_pairs:
            raise ValueError('Missing or duplicate pair')
        for groups in curve['rows'].values():
            if groups['all']['blocks'] != blocks:
                raise ValueError('Wrong block budget')
            for key in ('blocks','bit_errors','symbol_errors','block_errors','sum_squared_block_bit_errors'):
                close(groups['all'][key], groups['active'][key]+groups['inactive'][key])
            for g in groups.values():
                n = g['blocks']
                if n:
                    close(g['ber'], g['bit_errors']/(112*n))
                    close(g['ser'], g['symbol_errors']/(56*n))
                    if abs(g['bler']-g['block_errors']/n) > 1e-7:
                        raise ValueError('BLER count mismatch')
                if not (0 <= g['block_errors'] <= n and 0 <= g['bit_errors'] <= 112*n
                        and 0 <= g['symbol_errors'] <= 56*n):
                    raise ValueError('Invalid error counts')
                if n > 1:
                    close(g['ber_mc_se'], math.sqrt(max(0.,g['sum_squared_block_bit_errors']-g['bit_errors']**2/n)/(n*(n-1)))/112)
            count += 1
        for pair in curve['pairs']:
            for name, g in pair['groups'].items():
                a, b = [curve['rows'][key][name] for key in (pair['a'],pair['b'])]
                n = g['blocks']
                if n != a['blocks'] or n != b['blocks']:
                    raise ValueError('Pair blocks differ')
                close(g['sum_bit_error_difference'], a['bit_errors']-b['bit_errors'])
                if n:
                    close(g['ber_difference'], (a['bit_errors']-b['bit_errors'])/(112*n))
                if n > 1:
                    close(g['paired_mc_se'], math.sqrt(max(0.,g['sum_squared_bit_error_difference']-
                        g['sum_bit_error_difference']**2/n)/(n*(n-1)))/112)
    return count


def run(args):
    root = args.suite_dir
    m, r = [json.loads((root/name).read_text()) for name in ('manifest.json','results.json')]
    assert r['manifest_sha256'] == digest(root/'manifest.json')
    for name, sha in m['sources'].items():
        assert digest(ROOT/name) == sha, name
    for name, sha in r['checkpoints'].items():
        assert digest(root/name) == sha, name
    s = m['settings']
    methods = set(r['receiver_costs'])
    bases = set(r['fits'])|{'analytic'} if 'fits' in r else set(r['generators'])|{'analytic'}
    expected = {f'{name}_seed{seed}' for name in bases for seed in s['receiver_seeds']}
    assert methods == expected
    assert [c['esno_db'] for c in r['curves']] == s['esnos']
    points = audit_curves(r['curves'], methods, s.get('evaluation_blocks',s.get('test_blocks')))
    if 'validation' in r:
        assert [c['esno_db'] for c in r['validation']] == [10.]
        audit_curves(r['validation'], methods, s['validation_blocks'])
        for name, cost in r['generators'].items():
            assert cost['counts']['oracle_outputs'] == cost['update']*256
            assert cost['counts']['input_anchors'] == cost['update']*(4 if name.startswith('sinkhorn') else 256)
    else:
        for fit in r['fits'].values():
            assert fit['training_outputs'] == s['initialization_outputs']+s['fit_updates']*s['fit_batch']
            best = min(fit['trace'], key=lambda row:row['validation_nll_per_complex'])
            assert best['update'] == fit['selected_update']
        assert [c['esno_db'] for c in r['conventional']] == s['esnos']
        audit_curves(r['conventional'], {'pilot_LMMSE'}, s['evaluation_blocks'])
    lines = ['# OFDM follow-up', '', 'One fitted-model seed/trajectory; receiver-seed SD is not generator-seed uncertainty.', '',
        '| Training source | Mean physical BER at 10 dB | Receiver-seed SD |', '|---|---:|---:|']
    nominal = next(c for c in r['curves'] if c['esno_db']==10)['rows']
    for base in sorted(bases):
        values = [nominal[f'{base}_seed{seed}']['all']['ber'] for seed in s['receiver_seeds']]
        lines.append(f'| {base} | {statistics.mean(values):.7f} | {statistics.stdev(values) if len(values)>1 else 0:.7f} |')
    lines += ['', '| Source | Mean energy | Energy variance | Above physical 90th threshold | Above physical 99th threshold |',
              '|---|---:|---:|---:|---:|']
    for name, e in r['energy'].items():
        for suffix, panel in (('',e['learned']['pooled']), (' (physical floor)',e['analytic_floor']['pooled'])):
            n = panel['count']
            assert n == e['anchors']*e['samples']
            assert all(0 <= v <= n for v in panel['exceedance_counts'])
            lines.append(f'| {name}{suffix} | {panel["mean"]:.5f} | {panel["variance"]:.5f} | {panel["exceedance_counts"][0]}/{n} | {panel["exceedance_counts"][1]}/{n} |')
    if 'selection' in r:
        lines += ['', 'Validation selection: `'+json.dumps(r['selection'])+'`. All test endpoints are retained.']
    audit = dict(curve_points=points, sources_verified=len(m['sources']), checkpoints_verified=len(r['checkpoints']),
                 manifest_sha256=digest(root/'manifest.json'), results_sha256=digest(root/'results.json'),
                 reporter_sha256=digest(Path(__file__)))
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    (root/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    if args.export_dir:
        names = ('manifest.json','results.json','report.md','audit.json')
        for name in names:
            dest = args.export_dir/name
            if dest.exists() and digest(dest)!=digest(root/name):
                raise FileExistsError(dest)
        args.export_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(root/name, args.export_dir/name)
        (args.export_dir/'checksums.json').write_text(json.dumps({n:digest(root/n) for n in names},indent=2)+'\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-dir', type=Path, required=True)
    p.add_argument('--export-dir', type=Path)
    run(p.parse_args())
