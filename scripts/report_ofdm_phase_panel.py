"""Strict local audit and compact export of the phase-structured model panel."""

import argparse
import itertools
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_ofdm_wgan_gp import sha,check,near


def run(folder,export=None):
    m,r=[json.loads((folder/name).read_text()) for name in ('manifest.json','results.json')]
    s=m['settings']
    check(r['manifest_sha256']==sha(folder/'manifest.json'),'Manifest hash')
    for name,digest in m['sources'].items():
        check(sha(ROOT/name)==digest,f'Source changed: {name}')
    for name,record in m['official'].items():
        for file,digest in record['files'].items():
            check(sha(ROOT/'results/official_fast_sources_20261012'/name/file)==digest,'Upstream source changed')
    check(sha(ROOT/'results/official_sources_20261010/W-Flow/drift_loss_ot.py')==m['wflow']['sha256'],'W-Flow source')
    for name,record in m['parents'].items():
        check(sha(ROOT/record['path'])==record['sha256'],f'Parent changed: {name}')
    check(set(r['checkpoints'])=={str(p.relative_to(folder)) for p in folder.rglob('*.pt')},'Checkpoint inventory')
    for name,digest in r['checkpoints'].items():
        check(sha(folder/name)==digest,f'Checkpoint changed: {name}')
    g=r['gate']
    check(g==json.loads((folder/'teacher_gate.json').read_text()) and
          r['gate_sha256']==sha(folder/'teacher_gate.json'),'Teacher gate hash/content')
    check(g['manifest_sha256']==r['manifest_sha256'],'Gate identity')
    check(g['adequate']==(g['means']['teacher']-g['means']['analytic']<=.02),'Teacher gate threshold')
    check(g['smoke_override']==(s['profile']=='smoke') and
          g['student_run']==(g['adequate'] or g['smoke_override']),'Teacher gate execution')
    names={'sinkhorn','flow','diffusion','teacher'}|({'consistency'} if g['student_run'] else set())
    check(set(r['generators'])==names,'Generator inventory')
    u,b=s['updates'],s['batch']
    for name,v in r['generators'].items():
        check(v['config']['updates']==u and v['config']['batch_size']==b,'Training configuration')
        check(v['config']['seed']==s['seed']+(10000 if name=='consistency' else 0),'Generator seed')
        expected=dict(oracle_outputs=u*b,input_anchors=u*b//64,generator_updates=u,critic_updates=0,
                      training_generated_outputs=2*u*b if name=='sinkhorn' else 0,
                      target_network_outputs=u*b if name=='consistency' else 0)
        if name=='consistency':
            expected['teacher_network_outputs']=2*u*b
            total=v['including_teacher']
            check(total['oracle_outputs']==2*u*b and near(total['seconds'],v['seconds']+r['generators']['teacher']['seconds']),
                  'Teacher/student total cost')
        check(v['counts']==expected,f'Training counts: {name}')
        check(v['checkpoint_sha256']==r['checkpoints'][f'{name}/generator.pt'],'Generator checkpoint')
        check(abs(v['parameters']/s['parameters']-1)<.1 and v['seconds']>0,'Capacity/time')
    baseline_energy=r['generators']['sinkhorn']['input_energy_sum']
    for name in ('flow','diffusion','teacher'):
        check(math.isclose(r['generators'][name]['input_energy_sum'],baseline_energy,rel_tol=1e-5),'Shared input energy')
    nfe=dict(analytic=None,sinkhorn_1=1,teacher=2*s['teacher_levels']-1)
    nfe.update({f'flow_{n}':n for n in s['flow_steps']})
    nfe.update({f'diffusion_{n}':n for n in s['ddim_steps']})
    nfe.update({name:1 if name=='multiplicative_sinkhorn' else None for name in m['parents']})
    if g['student_run']:
        nfe.update(consistency_1=1,consistency_2=2)
    check(r['nfe']==nfe,'NFE and endpoint inventory')
    keys={f'{name}_seed{seed}' for name in nfe for seed in s['receiver_seeds']}
    check(set(r['receiver_costs'])==keys,'Receiver inventory')
    for v in r['receiver_costs'].values():
        check(v['trace'][-1]['update']==s['receiver_updates'],'Receiver budget')
    panels=[(r['validation'],s['validation_seed'],s['validation_blocks'],[10.],keys),
            (r['curves'],s['test_seed'],s['test_blocks'],s['esnos'],keys),
            (g['validation'],s['validation_seed'],s['validation_blocks'],[10.],
             {f'{name}_seed{seed}' for name in ('analytic','teacher') for seed in s['receiver_seeds']})]
    for panel,seed,blocks,esnos,expected_keys in panels:
        check([c['esno_db'] for c in panel]==esnos,'SNR grid')
        for c in panel:
            check(set(c['rows'])==expected_keys and c['stream']==dict(seed=seed,batch=512,blocks=blocks),'Physical stream/rows')
            for groups in c['rows'].values():
                check(groups['all']['blocks']==blocks,'Physical blocks')
                for field in ('blocks','bit_errors','symbol_errors','block_errors','sum_squared_block_bit_errors'):
                    check(groups['all'][field]==groups['active'][field]+groups['inactive'][field],'Activity accounting')
                for v in groups.values():
                    n,total,sq=v['blocks'],v['bit_errors'],v['sum_squared_block_bit_errors']
                    if n:
                        check(near(v['ber'],total/(112*n)) and near(v['ser'],v['symbol_errors']/(56*n)),'Error rates')
                        check(math.isclose(v['bler'],v['block_errors']/n,abs_tol=1e-7),'Block error rate')
                    if n>1:
                        check(near(v['ber_mc_se'],math.sqrt(max(0.,sq-total*total/n)/(n*(n-1)))/112),'BER MC uncertainty')
            pairs={frozenset(p) for p in itertools.combinations(expected_keys,2)}
            check(len(c['pairs'])==len(pairs) and {frozenset((p['a'],p['b'])) for p in c['pairs']}==pairs,'Pair grid')
            for p in c['pairs']:
                for group,v in p['groups'].items():
                    a,brow=[c['rows'][key][group] for key in (p['a'],p['b'])]
                    n,total,sq=v['blocks'],v['sum_bit_error_difference'],v['sum_squared_bit_error_difference']
                    check(n==a['blocks']==brow['blocks'] and total==a['bit_errors']-brow['bit_errors'],'Paired counts')
                    if n:
                        check(near(v['ber_difference'],total/(112*n)),'Paired mean')
                    if n>1:
                        check(near(v['paired_mc_se'],math.sqrt(max(0.,sq-total*total/n)/(n*(n-1)))/112),'Paired SE')
    for name,mean in g['means'].items():
        check(near(mean,statistics.mean(r['validation'][0]['rows'][f'{name}_seed{seed}']['all']['ber']
                                       for seed in s['receiver_seeds'])),'Gate validation mismatch')
    check(set(r['energy'])==set(nfe)==set(r['timings']),'Auxiliary grid')
    for v in r['energy'].values():
        check(v['anchors']==s['anchors'] and v['samples']==s['samples'],'Anchor settings')
        check(v['learned']['pooled']['count']==s['anchors']*s['samples'],'Anchor count')
    for rows in r['timings'].values():
        check({(t['batch'],t['operation']) for t in rows}==
              set(itertools.product((1,256),('sampling','forward_and_input_backward'))),'Timing grid')
        for t in rows:
            values=t['milliseconds_per_batch']
            check(len(values)==s['timing_repeats'] and all(v>0 for v in values),'Timing repetitions')
            check(near(t['mean_ms'],statistics.mean(values)) and
                  near(t['amortized_ms_per_sample'],t['mean_ms']/t['batch']),'Timing units')
    nominal=next(c for c in r['curves'] if c['esno_db']==10.)
    summary={}
    for name in nfe:
        values=[nominal['rows'][f'{name}_seed{seed}']['all']['ber'] for seed in s['receiver_seeds']]
        summary[name]=dict(mean=statistics.mean(values),sd=statistics.stdev(values) if len(values)>1 else None,
            per_seed=values,nfe=nfe[name],validation=statistics.mean(
                r['validation'][0]['rows'][f'{name}_seed{seed}']['all']['ber'] for seed in s['receiver_seeds']))
    audit=dict(manifest_sha256=sha(folder/'manifest.json'),result_sha256=sha(folder/'results.json'),
        reporter_sha256=sha(Path(__file__)),summary=summary,sources_verified=len(m['sources']),
        checkpoints_verified=len(r['checkpoints']),test_points=len(keys)*len(s['esnos']),validation_points=len(keys))
    lines=['# Phase-structured development panel','',f"Teacher adequate: {g['adequate']}; student run: {g['student_run']}.",'',
           'One generator seed; SD is over receiver seeds only.','',
           '| Method | NFE | Physical BER at 10 dB | SD | Validation BER |','|---|---:|---:|---:|---:|']
    for name,v in summary.items():
        sd=f"{v['sd']:.6f}" if v['sd'] is not None else 'n/a'
        lines.append(f"| {name} | {v['nfe']} | {v['mean']:.6f} | {sd} | {v['validation']:.6f} |")
    (folder/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    (folder/'report.md').write_text('\n'.join(lines)+'\n')
    if export:
        export.mkdir(parents=True,exist_ok=True)
        names=('manifest.json','results.json','teacher_gate.json','audit.json','report.md')
        for name in names:
            dest=export/name
            check(not dest.exists() or sha(dest)==sha(folder/name),f'Changed export: {dest}')
            if not dest.exists():
                shutil.copy2(folder/name,dest)
        (export/'checksums.json').write_text(json.dumps({n:sha(export/n) for n in names},indent=2)+'\n')
    print('\n'.join(lines))
    print(f"Verified {audit['sources_verified']} sources, {audit['checkpoints_verified']} checkpoints, {audit['test_points']} test rows.")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-dir',type=Path,required=True)
    p.add_argument('--export-dir',type=Path)
    a=p.parse_args()
    run(a.suite_dir,a.export_dir)
