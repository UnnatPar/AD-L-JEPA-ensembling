"""Register + extract new val runs into deep/ext and check each reproduces its official mAP (2026-11-08).
Covers theirenv_ft_s1-s24 (pristine), released_s1-s8 (sigreg) and every finished q44 student (variant, second_k*_rel). For each run: ext mAP
(per-frame decomposition, kitti_deep.ap_r40) vs the official KITTI eval in that run's log_eval (3D R40 moderate).
Usage: python refresh_ext.py   (GPU for the numba IoU kernel)"""
import glob, os, pickle, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_deep import extract, ap_r40, CLS, gt_annos
R = '/mnt/sda1/up2093'; D = R + '/deep'
runs = dict(l.split() for l in open(D + '/runs.txt'))
cand = {'pristine.second.theirenv_ft_s%d' % s: R + '/adljepa-pristine/output/kitti_models/second/theirenv_ft_s%d/eval/epoch_80/val/default' % s
        for s in range(1, 25)}
cand.update({'sigreg.second.released_s%d' % s: R + '/adljepa-sigreg/output/kitti_models/second/released_s%d/eval/epoch_80/val/default' % s
             for s in range(1, 9)})
for d in sorted(glob.glob(R + '/adljepa-variant/output/kitti_models/second_k*_rel/*/eval/epoch_80/val/default')):
    cfg, tag = d.split('/')[-6], d.split('/')[-5]; cand['variant.%s.%s' % (cfg, tag)] = d
def official(d):
    f = sorted(glob.glob(d + '/log_eval_*.txt'))[-1]; t = open(f, errors='ignore').read()
    def g(h): i = t.rfind(h); return float(re.search(r'3d   AP:[\d.]+, ([\d.]+)', t[i:]).group(1))
    return [g('Car AP_R40@0.70, 0.70, 0.70'), g('Pedestrian AP_R40@0.50, 0.50, 0.50'), g('Cyclist AP_R40@0.50, 0.50, 0.50')]
infos, gts = gt_annos(); W = np.ones(len(gts), np.int64); new = []
for k, d in sorted(cand.items()):
    if not os.path.exists(d + '/result.pkl'): continue
    if k not in runs: runs[k] = d + '/result.pkl'; new.append('%s %s' % (k, runs[k]))
    p = D + '/ext/%s.pkl' % k
    if not os.path.exists(p): pickle.dump(extract(gts, pickle.load(open(runs[k], 'rb'))), open(p, 'wb'))
    e = pickle.load(open(p, 'rb')); mine = [ap_r40(e[c], W) for c in CLS]; off = official(d)
    err = max(abs(a - b) for a, b in zip(mine, off))
    print('%-45s ext %.4f official %.4f | max class err %.1e %s' % (k, np.mean(mine), np.mean(off), err, 'OK' if err < 1e-3 else 'MISMATCH'), flush=True)
if new: open(D + '/runs.txt', 'a').write('\n'.join(new) + '\n')
print('registered %d new runs' % len(new))
