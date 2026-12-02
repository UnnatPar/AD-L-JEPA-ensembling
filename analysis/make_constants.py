"""Refresh the derived keys of data/constants.json from the script-generated JSONs (2026-11-12). Hand-entered keys
(paper_reported, claimed_gains, authors_ckpt_our_eval, sigma_run, *_v1, teacher/pv6/midfusion values) are left alone.
Sources: singles.json (pool mean/best/n), paper_stats.json arms (per-seed mAP and per-class), paper_extra.json R/E2
(AD-L-JEPA seeds, K=8 blocks, 8-family member means), null_arms_base.json. Usage: python make_constants.py"""
import json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
J = lambda f: json.load(open(os.path.join(D, f)))
C, S, X, SG, NB = J('constants.json'), J('paper_stats.json'), J('paper_extra.json'), J('singles.json'), J('null_arms_base.json')
C.update(mean_single=SG['mean'], best_single=SG['best'], n_detectors=SG['n'])
for k in list(C['arms']):
    if k in S['arms']: C['arms'][k] = S['arms'][k]['mAP']
for k in S['arms']:
    if k.startswith('rel: '): C['arms'][k] = S['arms'][k]['mAP']   # every released-init q44/q46 arm
C['arms_per_class'] = {k: S['arms'][k]['per_class'] for k in C['arms'] if k in S['arms'] and 'per_class' in S['arms'][k]}
B = X['R']['ens8_blocks']
C.update(orig8_seeds=[round(v, 4) for v in X['R']['seeds']], orig8_ens=B['s1-8']['avg']['mAP'], orig8_ens_rescore=B['s1-8']['rescore']['mAP'],
         orig8_blocks={k: dict(avg=v['avg']['mAP'], rescore=v['rescore']['mAP'], member_mean=v['member_mean']) for k, v in B.items()},
         fam8_member_means=[round(v, 2) for v in X['E2']['fam8_member_means']],
         null_arms=dict(n=[int(v) for v in NB['n']], seed_sd=NB['seed_sd'], drive_sd=NB['drive_sd']))
json.dump(C, open(os.path.join(D, 'constants.json'), 'w'), indent=1)
print('mean %.2f best %.2f n %d | arms %s | blocks %s' % (C['mean_single'], C['best_single'], C['n_detectors'],
      {k: len(v) for k, v in C['arms'].items()}, {k: round(v['avg'], 2) for k, v in C['orig8_blocks'].items()}))
