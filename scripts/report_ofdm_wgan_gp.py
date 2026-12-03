"""Audit and export the same-generator WGAN-GP development comparison."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import statistics

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(a,b):
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12)


def run(folder, export):
    m,r = [json.loads((folder/name).read_text()) for name in ('manifest.json','results.json')]
    s=m['settings']
    check(r['manifest_sha256']==sha(folder/'manifest.json'),'Manifest mismatch')
    for name,digest in m['sources'].items():
        check(sha(ROOT/name)==digest,f'Source changed: {name}')
    for name,digest in r['checkpoints'].items():
        check(sha(folder/name)==digest,f'Checkpoint changed: {name}')
    check(set(r['checkpoints'])=={str(p.relative_to(folder)) for p in folder.rglob('*.pt')},'Checkpoint inventory')
    for name,record in m['parents'].items():
        check(sha(ROOT/record['path'])==record['sha256'],f'Parent changed: {name}')
    check(set(r['generators'])=={f'critic{k}' for k in s['critic_steps']},'Generator inventory')
    for k in s['critic_steps']:
        v=r['generators'][f'critic{k}']
        u,b=s['updates'],s['batch']
        expected=dict(oracle_outputs=u*b,input_anchors=u*b//64,critic_updates=u,
            generator_updates=u//k,generator_anchor_visits=u//k*b//64,
            training_generated_outputs=u*b+u//k*b)
        check(v['counts']==expected,f'Budget mismatch: critic{k}')
        check(v['config']['critic_steps']==k and v['history'][-1]['update']==u,'Schedule mismatch')
        check(abs(v['parameters']/s['parameters']-1)<.1,'Generator capacity')
        check(abs(v['critic_parameters']/s['critic_parameters']-1)<.1,'Critic capacity')
    candidates=[f'critic{k}_{w}' for k in s['critic_steps'] for w in ('raw','ema')]
    methods=['analytic']+candidates+list(m['parents'])
    keys=[f'{name}_seed{seed}' for name in methods for seed in s['receiver_seeds']]
    check(set(r['receiver_costs'])==set(keys),'Receiver inventory')
    for v in r['receiver_costs'].values():
        check(v['trace'][-1]['update']==s['receiver_updates'],'Incomplete receiver')
    check(set(r['energy'])==set(methods) and set(r['timings'])==set(methods),'Metric inventory')
    for e in r['energy'].values():
        check(e['anchors']==s['anchors'] and e['samples']==s['samples'],'Energy grid')
        check(e['learned']['pooled']['count']==s['anchors']*s['samples'],'Energy count')
    for rows in r['timings'].values():
        check({(v['batch'],v['operation']) for v in rows} ==
              set(itertools.product((1,256),('sampling','forward_and_input_backward'))),'Timing grid')
        for v in rows:
            values=v['milliseconds_per_batch']
            check(len(values)==s['timing_repeats'] and all(t>0 for t in values),'Timing repetitions')
            check(near(statistics.mean(values),v['mean_ms']),'Timing mean')
            check(near(v['mean_ms']/v['batch'],v['amortized_ms_per_sample']),'Timing units')
    for kind,seed,blocks,esnos in [('validation',s['validation_seed'],s['validation_blocks'],[10.]),
                                  ('curves',s['test_seed'],s['test_blocks'],s['esnos'])]:
        check([c['esno_db'] for c in r[kind]]==esnos,'SNR grid')
        for curve in r[kind]:
            check(curve['stream']==dict(seed=seed,batch=512,blocks=blocks),'Physical stream')
            check(set(curve['rows'])==set(keys),'Missing receiver row')
            for groups in curve['rows'].values():
                check(groups['all']['blocks']==blocks,'Block count')
                for field in ('blocks','bit_errors','symbol_errors','block_errors','sum_squared_block_bit_errors'):
                    check(groups['all'][field]==groups['active'][field]+groups['inactive'][field],'Activity decomposition')
                for g in groups.values():
                    n,total,squares=g['blocks'],g['bit_errors'],g['sum_squared_block_bit_errors']
                    if n:
                        check(near(g['ber'],total/(112*n)),'BER arithmetic')
                        check(near(g['ser'],g['symbol_errors']/(56*n)),'SER arithmetic')
                        if n>1:
                            se=math.sqrt(max(0.,squares-total*total/n)/(n*(n-1)))/112
                            check(near(g['ber_mc_se'],se),'BER MC uncertainty')
            expected={frozenset(p) for p in itertools.combinations(keys,2)}
            check(len(curve['pairs'])==len(expected) and
                  {frozenset((p['a'],p['b'])) for p in curve['pairs']}==expected,'Paired grid')
            for pair in curve['pairs']:
                for group,v in pair['groups'].items():
                    a,b=[curve['rows'][key][group] for key in (pair['a'],pair['b'])]
                    n,total,squares=v['blocks'],v['sum_bit_error_difference'],v['sum_squared_bit_error_difference']
                    check(n==a['blocks']==b['blocks'] and total==a['bit_errors']-b['bit_errors'],'Paired accounting')
                    if n:
                        check(near(v['ber_difference'],total/(112*n)),'Paired BER')
                        if n>1:
                            check(near(v['paired_mc_se'],math.sqrt(max(0.,squares-total*total/n)/(n*(n-1)))/112),'Paired uncertainty')
    scores={name:statistics.mean(r['validation'][0]['rows'][f'{name}_seed{seed}']['all']['ber']
                                  for seed in s['receiver_seeds']) for name in methods}
    selection=r['selection']
    check(sha(folder/'selection.json')==r['selection_sha256'],'Selection hash')
    check(json.loads((folder/'selection.json').read_text())==selection,'Selection content')
    check(all(near(scores[k],v) for k,v in selection['validation_means'].items()),'Selection scores')
    check(selection['selected']==min(candidates,key=scores.get),'Validation selection rule')
    check(selection['adequate']==(scores[selection['selected']]-scores['analytic']<=.02),'Adequacy gate')
    nominal=next(c for c in r['curves'] if c['esno_db']==10.)
    summary={}
    for name in methods:
        values=[nominal['rows'][f'{name}_seed{seed}']['all']['ber'] for seed in s['receiver_seeds']]
        summary[name]=dict(mean=statistics.mean(values),sd=statistics.stdev(values) if len(values)>1 else None,
                          per_seed=values,validation=scores[name])
    audit=dict(manifest_sha256=sha(folder/'manifest.json'),result_sha256=sha(folder/'results.json'),
        reporter_sha256=sha(Path(__file__)),sources_verified=len(m['sources']),checkpoints_verified=len(r['checkpoints']),
        test_points=len(keys)*len(s['esnos']),validation_points=len(keys),summary=summary,selection=selection)
    lines=['# Same-generator WGAN-GP comparison','',
        'One generator seed per schedule; uncertainty below is receiver-seed SD.',
        f"Validation-selected endpoint: **{selection['selected']}**. Adequacy gate: {selection['adequate']}.",'',
        '| Receiver training source | Physical BER, 10 dB | Receiver-seed SD | Validation BER |',
        '|---|---:|---:|---:|']
    for name,v in summary.items():
        sd=f"{v['sd']:.6f}" if v['sd'] is not None else 'n/a'
        lines.append(f"| {name} | {v['mean']:.6f} | {sd} | {v['validation']:.6f} |")
    lines += ['', '## Training accounting', '']
    for name,v in r['generators'].items():
        c=v['counts']
        lines.append(f"- {name}: {c['oracle_outputs']} observations; {c['critic_updates']} critic and "
                     f"{c['generator_updates']} generator updates; {v['seconds']:.2f} measured update seconds.")
    lines += ['', 'All endpoints are retained. Observation exposure is matched; optimizer counts',
              'and total compute are not. This is a bounded adequacy screen, not a final',
              'generator-seed comparison or evidence against all WGAN configurations.', '']
    (folder/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    (folder/'report.md').write_text('\n'.join(lines))
    if export:
        export.mkdir(parents=True,exist_ok=True)
        names=('manifest.json','results.json','selection.json','audit.json','report.md')
        for name in names:
            dest=export/name
            check(not dest.exists() or sha(dest)==sha(folder/name),f'Changed export: {dest}')
            if not dest.exists():
                shutil.copy2(folder/name,dest)
        (export/'checksums.json').write_text(json.dumps({n:sha(export/n) for n in names},indent=2)+'\n')
    print('\n'.join(lines))
    print(f"Verified {audit['sources_verified']} sources, {audit['checkpoints_verified']} checkpoints, "
          f"{audit['test_points']} test and {audit['validation_points']} validation rows.")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-dir',type=Path,required=True)
    p.add_argument('--export-dir',type=Path)
    a=p.parse_args()
    run(a.suite_dir,a.export_dir)
