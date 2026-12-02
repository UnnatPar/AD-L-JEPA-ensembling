"""If detectors are near-independent coin flips, averaging several should raise the find rate of contested objects.
Fuse K detectors' val result.pkl per frame and class: greedy clusters by BEV IoU (>= --iou), fused score = sum over
detectors of each detector's best score in the cluster / K (agreement rewarded, a lone box loses), box = top member
(mode 'rescore') or score-weighted mean centre / size with the top member's yaw (mode 'avg'). Scored with the official
KITTI eval (3D AP R40 moderate). Usage: python kitti_ensemble.py"""
import copy, json, pickle, sys
import numpy as np
import torch
sys.path.insert(0, '/mnt/sda1/up2093/adljepa-variant')
from pcdet.datasets.kitti.kitti_object_eval_python import eval as ke
from pcdet.ops.iou3d_nms import iou3d_nms_utils

CLS = ['Car', 'Pedestrian', 'Cyclist']
RUNS = dict(l.split() for l in open('/mnt/sda1/up2093/deep/runs.txt'))
infos = pickle.load(open('/mnt/sda1/up2093/adljepa-variant/data/kitti/kitti_infos_val.pkl', 'rb'))
gts = [copy.deepcopy(i['annos']) for i in infos]
CACHE = {}
def load(n):
    if n not in CACHE: CACHE[n] = pickle.load(open(RUNS[n], 'rb'))
    return CACHE[n]

def score(dts):
    _, d = ke.get_official_eval_result(gts, dts, CLS)
    v = [d['%s_3d/moderate_R40' % c] for c in CLS]
    return dict(mAP=float(np.mean(v)), **{c: float(x) for c, x in zip(CLS, v)})

KEYS = ['name', 'truncated', 'occluded', 'alpha', 'bbox', 'dimensions', 'location', 'rotation_y', 'score', 'boxes_lidar']
def fuse(names, iou=0.55, mode='rescore'):
    R = [load(n) for n in names]; K = len(R); out = []
    for f in range(len(gts)):
        recs = []
        for k, r in enumerate(R):
            a = r[f]
            for j in range(len(a['name'])):
                recs.append((k, {key: a[key][j] for key in KEYS if key in a}))
        fr = {key: [] for key in KEYS}
        for c in CLS:
            cr = [x for x in recs if x[1]['name'] == c]
            if not cr: continue
            cr.sort(key=lambda x: -x[1]['score'])
            bl = torch.tensor(np.array([x[1]['boxes_lidar'] for x in cr]), dtype=torch.float32)
            M = iou3d_nms_utils.boxes_bev_iou_cpu(bl, bl).numpy()
            used = np.zeros(len(cr), bool)
            for i in range(len(cr)):
                if used[i]: continue
                mem = [j for j in range(len(cr)) if not used[j] and M[i, j] >= iou]
                used[mem] = True
                best = {}
                for j in mem:
                    k = cr[j][0]
                    if k not in best or cr[j][1]['score'] > cr[best[k]][1]['score']: best[k] = j
                s = sum(cr[j][1]['score'] for j in best.values()) / K
                top = dict(cr[i][1]); top['score'] = s
                if mode == 'avg' and len(best) > 1:
                    w = np.array([cr[j][1]['score'] for j in best.values()]); w = w / w.sum()
                    for key in ('location', 'dimensions', 'bbox'):
                        top[key] = (w[:, None] * np.array([cr[j][1][key] for j in best.values()])).sum(0)
                for key in KEYS:
                    if key in top: fr[key].append(top[key])
        a0 = R[0][f]
        d = {key: (np.array(fr[key]) if fr[key] else np.zeros((0,) + np.shape(a0[key])[1:])) for key in KEYS if key in a0}
        d['frame_id'] = a0.get('frame_id')
        out.append(d)
    return out

if __name__ == '__main__':
    G = ['sigreg.second.base_s1', 'sigreg.second.nest_c1_f2', 'sigreg.second.nest_c1_f3', 'sigreg.second.base_s2', 'sigreg.second.nest_c2_f2',
         'sigreg.second.nest_c2_f3', 'sigreg.second.base_s3', 'sigreg.second.nest_c3_f2', 'sigreg.second.nest_c3_f3']
    MIX = ['sigreg.second.base_s1', 'sigreg.second.scratch_s1', 'variant.second.varft_s1', 'pristine.second.psigft_s1', 'pristine.second.rmaefull_s1_ft_second',
           'variant.second.varradial_s1_ft_second', 'variant.second.cw30_s1_ft_second', 'sigreg.second.released_s1', 'variant.second.varsigft_s1']
    res = {}
    single = {n: score([load(n)[f] for f in range(len(gts))]) for n in G + MIX}
    for n, v in single.items(): print('single %-45s mAP %.2f  Car %.2f Ped %.2f Cyc %.2f' % (n, v['mAP'], v['Car'], v['Pedestrian'], v['Cyclist']), flush=True)
    res['single'] = single
    # self-fusion sanity: fusing a detector with itself must reproduce its own AP (scores unchanged, same boxes)
    sf = score(fuse([G[0], G[0]])); print('sanity: base_s1 fused with itself mAP %.2f (single %.2f)' % (sf['mAP'], single[G[0]]['mAP']), flush=True)
    res['sanity_self'] = sf
    for mode in ('rescore', 'avg'):
        for tag, grp in [('grid triplet A (same SSL ckpt c1)', G[:3]), ('grid triplet B (c2)', G[3:6]), ('grid triplet C (c3)', G[6:9]),
                         ('grid 9', G), ('mixed-recipe triplet', MIX[:3]), ('mixed-recipe triplet 2', MIX[3:6]), ('mixed-recipe 9', MIX)]:
            v = score(fuse(grp, mode=mode)); m1 = np.mean([single[n]['mAP'] for n in grp]); b1 = max(single[n]['mAP'] for n in grp)
            print('%-8s %-36s K=%d  ensemble mAP %.2f (Car %.2f Ped %.2f Cyc %.2f) | members mean %.2f best %.2f | gain vs mean %+.2f' % (
                mode, tag, len(grp), v['mAP'], v['Car'], v['Pedestrian'], v['Cyclist'], m1, b1, v['mAP'] - m1), flush=True)
            res['%s|%s' % (mode, tag)] = dict(ens=v, members_mean=m1, members_best=b1, K=len(grp))
    json.dump(res, open('/mnt/sda1/up2093/deep/ensemble.json', 'w'), indent=1)
