"""Why is KITTI val so hard to move? Stage 1: extract, per detector result.pkl, everything needed to recompute the
official KITTI 3D AP R40 (moderate) under any re-weighting of val frames, plus one record per GT object.

Exactness: at a score threshold t, each frame's (tp, fp, fn) in the official eval (compute_statistics_jit with
compute_fp=True, metric 3D, no DontCare term) depends only on that frame's detections with score >= t, so it is a
step function of t with breaks at the frame's own detection scores. We store the increments; the total at any t for
frame weights w is sum_f w_f * stats_f(t). Thresholds come from the official get_thresholds on the weighted TP-score
multiset. --check compares w = 1 against get_official_eval_result.

Per-object record (valid moderate GT only, ignored_gt == 0): score of the detection the official matcher assigns
(highest-scoring same-class det with IoU > min overlap; 0 if none), its IoU, and the best IoU of any same-class det.

Usage: python kitti_deep.py extract --runs runs.txt --out DIR   |   python kitti_deep.py check --pkl result.pkl
"""
import argparse, copy, os, pickle, sys
import numpy as np

A = '/mnt/sda1/up2093/adljepa-variant'
sys.path.insert(0, A)
from pcdet.datasets.kitti.kitti_object_eval_python import eval as ke

CLS = ['Car', 'Pedestrian', 'Cyclist']
MINOV = {0: 0.7, 1: 0.5, 2: 0.5}   # official R40 3D overlaps (overlap_0_7 row) for Car / Ped / Cyc
DIFF = 1                           # moderate
METRIC = 2                         # 3D


def gt_annos():
    infos = pickle.load(open(A + '/data/kitti/kitti_infos_val.pkl', 'rb'))
    return infos, [copy.deepcopy(i['annos']) for i in infos]


def extract(gts, dts):
    rets = ke.calculate_iou_partly(dts, gts, METRIC, 50)
    overlaps = rets[0]
    out = {}
    for c in range(3):
        g_list, d_list, ign_g, ign_d, dcs, _, nvalid = ke._prepare_data(gts, dts, c, DIFF)
        mo = MINOV[c]
        brk = []          # (score, frame, dtp, dfp, dfn)
        base = []         # per frame stats at t = +inf
        tps = []          # (score, frame) TP scores at thresh 0, compute_fp False -> thresholds
        nv = np.zeros(len(gts), np.int64)
        objs = []
        for f in range(len(gts)):
            ov, gd, dd, ig, idt, dc = overlaps[f], g_list[f], d_list[f], ign_g[f], ign_d[f], dcs[f]
            nv[f] = int((ig == 0).sum())
            _, _, _, _, th = ke.compute_statistics_jit(ov, gd, dd, ig, idt, dc, METRIC, min_overlap=mo, thresh=0.0, compute_fp=False)
            tps += [(float(s), f) for s in th]
            def st(t):
                tp, fp, fn, _, _ = ke.compute_statistics_jit(ov, gd, dd, ig, idt, dc, METRIC, min_overlap=mo, thresh=t, compute_fp=True)
                return np.array([tp, fp, fn], np.int64)
            prev = st(np.inf)
            base.append(prev)
            for s in sorted(set(dd[:, -1].tolist()), reverse=True):
                cur = st(s)
                if (cur != prev).any():
                    brk.append((s, f, *(cur - prev)))
                prev = cur
            # objects: replicate the compute_fp=False assignment to get the matched det index
            sc = dd[:, -1] if len(dd) else np.zeros(0)
            assigned = np.zeros(len(dd), bool)
            for i in range(len(gd)):
                if ig[i] == -1:
                    continue
                best, bj = -1e9, -1
                for j in range(len(dd)):
                    if idt[j] == -1 or assigned[j]:
                        continue
                    if ov[j, i] > mo and sc[j] > best:
                        best, bj = sc[j], j
                if bj >= 0:
                    assigned[bj] = True
                if ig[i] == 0:
                    cand = [ov[j, i] for j in range(len(dd)) if idt[j] != -1]
                    objs.append((f, i, float(sc[bj]) if bj >= 0 else 0.0, float(ov[bj, i]) if bj >= 0 else 0.0,
                                 float(max(cand)) if cand else 0.0))
        out[CLS[c]] = dict(brk=np.array(brk, np.float64).reshape(-1, 5), base=np.array(base), tps=np.array(tps).reshape(-1, 2),
                           nv=nv, objs=np.array(objs, np.float64).reshape(-1, 5))
    return out


def ap_r40(e, w):
    """exact official AP R40 for frame weights w (int array over val frames)."""
    tps = e['tps']
    sc = np.repeat(tps[:, 0], w[tps[:, 1].astype(int)])
    nvg = int((w * e['nv']).sum())
    if nvg == 0 or len(sc) == 0:
        return 0.0
    th = np.array(ke.get_thresholds(sc.copy(), nvg))
    b = e['brk']; wb = w[b[:, 1].astype(int)]
    o = np.argsort(-b[:, 0], kind='stable')
    s_sorted = b[o, 0]
    cum = np.cumsum(b[o, 2:5] * wb[o, None], 0)
    tot0 = (e['base'] * w[:, None]).sum(0)
    pr = np.zeros((41, 3))
    for i, t in enumerate(th):
        k = np.searchsorted(-s_sorted, -t, side='right')   # number of breaks with score >= t
        pr[i] = tot0 + (cum[k - 1] if k > 0 else 0)
    prec = np.zeros(41)
    n = len(th)
    prec[:n] = pr[:n, 0] / np.maximum(pr[:n, 0] + pr[:n, 1], 1e-12)
    for i in range(n):
        prec[i] = prec[i:n].max()
    return float(prec[1:].sum() / 40 * 100)


def official(gts, dts):
    _, d = ke.get_official_eval_result(gts, dts, CLS)
    return {c: d['%s_3d/moderate_R40' % c] for c in CLS}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['extract', 'check'])
    p.add_argument('--runs', default='')
    p.add_argument('--pkl', default='')
    p.add_argument('--out', default='/mnt/sda1/up2093/deep/ext')
    a = p.parse_args()
    infos, gts = gt_annos()
    if a.mode == 'check':
        dts = pickle.load(open(a.pkl, 'rb'))
        e = extract(gts, dts)
        w = np.ones(len(gts), np.int64)
        mine = {c: ap_r40(e[c], w) for c in CLS}
        off = official(gts, dts)
        for c in CLS:
            print('%-10s mine %.4f  official %.4f  diff %.2e' % (c, mine[c], off[c], mine[c] - off[c]))
        assert all(abs(mine[c] - off[c]) < 1e-3 for c in CLS), 'fast AP does not reproduce the official eval'
        print('CHECK OK')
    else:
        os.makedirs(a.out, exist_ok=True)
        for line in open(a.runs):
            name, pkl = line.split()
            dst = '%s/%s.pkl' % (a.out, name)
            if os.path.exists(dst):
                continue
            e = extract(gts, pickle.load(open(pkl, 'rb')))
            pickle.dump(e, open(dst, 'wb'))
            print('extracted', name, {c: round(ap_r40(e[c], np.ones(len(gts), np.int64)), 2) for c in CLS}, flush=True)
