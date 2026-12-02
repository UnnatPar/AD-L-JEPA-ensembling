"""Calibrate seed-averaging on null arms: two DISJOINT n-seed sets from one recipe (sigreg base grid, 9 seeds; true diff 0).
For n = 1..4: seed-split sd of the val diff, drive-bootstrap sd of the diff (mean over splits), and their combination.
Usage: python null_arms.py [base|theirenv]   (theirenv = original AD-L-JEPA, released ckpt, 8 seeds; writes null_arms_<g>.json)"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_deep import ap_r40, CLS, gt_annos
from paper_stats_lib import healthy
D = '/mnt/sda1/up2093/deep'; rng = np.random.default_rng(0)
GRP = sys.argv[1] if len(sys.argv) > 1 else 'base'
if GRP == 'base': _, REC = healthy(); G = REC['sigreg.second.base']
else: G = sorted({l.split()[0] for l in open(D + '/runs.txt') if l.startswith('pristine.second.theirenv_ft_s')}, key=lambda k: int(k.rsplit('_s', 1)[1]))
infos, gts = gt_annos(); NF = len(gts)
RUNS = dict(l.split() for l in open(D + '/runs.txt'))
for k in G:
    if not os.path.exists(D + '/ext/%s.pkl' % k):
        from kitti_deep import extract
        pickle.dump(extract(gts, pickle.load(open(RUNS[k], 'rb'))), open(D + '/ext/%s.pkl' % k, 'wb')); print('extracted', k, flush=True)
E = {k: pickle.load(open(D + '/ext/%s.pkl' % k, 'rb')) for k in G}
rand = [int(x) for x in open(D + '/train_rand.txt').read().strip().split(',')]
mapping = open(D + '/train_mapping.txt').read().strip().split('\n')
drive = np.array([mapping[rand[int(i['point_cloud']['lidar_idx'])] - 1].split()[1] for i in infos])
DRV = sorted(set(drive)); di = np.array([DRV.index(d) for d in drive])
WS = [np.ones(NF, np.int64)] + [np.bincount(rng.integers(0, len(DRV), len(DRV)), minlength=len(DRV))[di] for _ in range(200)]
AP = {k: np.array([np.mean([ap_r40(E[k][c], w) for c in CLS]) for w in WS]) for k in G}   # [0] = full val
print('full-val mAP:', {k: round(float(AP[k][0]), 2) for k in G})
OUT = dict(group=GRP, n=[], seed_sd=[], drive_sd=[], combined_sd=[])
NMAX = min(12, len(G) // 2)
for n in range(1, NMAX + 1):
    obs, drv, tot = [], [], []
    for _ in range(300):
        p = rng.permutation(len(G)); a = [G[i] for i in p[:n]]; b = [G[i] for i in p[n:2 * n]]
        d = np.mean([AP[k] for k in a], 0) - np.mean([AP[k] for k in b], 0)
        obs.append(d[0]); drv.append(d[1:].std()); tot.append(d[1:])
    print('n=%d  seed-split sd of diff %.2f | drive-bootstrap sd (fixed split) %.2f | combined sd %.2f' % (
        n, np.std(obs), np.mean(drv), np.std(np.concatenate(tot))), flush=True)
    for key, v in (('n', n), ('seed_sd', np.std(obs)), ('drive_sd', np.mean(drv)), ('combined_sd', np.std(np.concatenate(tot)))): OUT[key].append(round(float(v), 3))
OUT['n_seeds'] = len(G); OUT['splits_per_n'] = 300
json.dump(OUT, open(D + '/null_arms_%s%s.json' % (GRP, '24' if GRP == 'theirenv' and len(G) >= 24 else ''), 'w'))
