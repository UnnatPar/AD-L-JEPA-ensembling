"""Pairwise object disagreement among the 8 members of each 8-family teacher (seed sets 1-3), on val and on the train
split, plus each member's AP per class on both splits (2026-11-09). CPU only.

found      : paper_stats rule (paper_stats_lib.f1_found): an object is found if its matched detection's score is >= the
             detector's F1-optimal score threshold, computed per class on the same split (official matcher, moderate).
             Secondary: train objects judged at the VAL F1 threshold (found_valthr), so the threshold is not refit.
disagreement: % of objects whose found status differs between the two members, all classes pooled (as paper_stats S2),
             and per class. 28 pairs per set.
members    : 8-family set k = the 8 selected configurations at seed index k (same lists as q39/q44/q46 teachers).
val        : deep/ext/<key>.pkl (already extracted, checked against official). train: result.pkl from
             .../eval/epoch_80/train/train_split, extracted here to deep/ext_train/<key>.pkl against kitti_infos_train.
CPU        : the KITTI eval's rotated-box overlap is a numba-CUDA kernel. It is replaced by a numba-CPU port with the same
             corner convention and criterion (rotate_iou.rbbox_to_corners / devRotateIoUEval). `--check KEY` re-extracts
             one val run on CPU and compares it with the stored GPU extract and the official AP.
Sets whose train inference does not exist yet (seed sets 2/3 are inferred in q46) are written with status 'pending'.
Usage: python teacher_disagreement.py [--check KEY] [--workers 8]   -> deep/teacher_disagreement.json"""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', ''); os.environ.setdefault('NUMBA_ENABLE_CUDASIM', '1')
import argparse, copy, itertools, json, math, pickle, sys, time
import numpy as np, numba
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitti_deep as kd
from kitti_deep import CLS, extract, ap_r40
from paper_stats_lib import f1_thr
R = '/mnt/sda1/up2093'; D = R + '/deep'; A = R + '/adljepa-variant'
FAM = [('sigreg', 'scratch_s%d', 'sigreg.second.scratch_s%d'), ('pristine', 'theirenv_ft_s%d', 'pristine.second.theirenv_ft_s%d'),
       ('variant', 'varft_s%d', 'variant.second.varft_s%d'), ('variant', 'varsigft_s%d', 'variant.second.varsigft_s%d'),
       ('variant', 'varradialmy_s%d_ft_second', 'variant.second.varradialmy_s%d_ft_second'),
       ('pristine', 'rmaefull_s%d_ft_second', 'pristine.second.rmaefull_s%d_ft_second'),
       ('variant', 'cw30_s%d_ft_second', 'variant.second.cw30_s%d_ft_second'),
       ('variant', 'segft_cw30_s%d_ft_second', 'variant.second.segft_cw30_s%d_ft_second')]
REPO = dict(sigreg='adljepa-sigreg', pristine='adljepa-pristine', variant='adljepa-variant')

# ---------------- CPU rotated-box overlap (port of rotate_iou.py, float32 inputs as the GPU kernel) ----------------
@numba.njit(cache=True)
def _corners(b):
    c, s = math.cos(b[4]), math.sin(b[4]); xd, yd = b[2], b[3]
    lx = np.array([-xd / 2, -xd / 2, xd / 2, xd / 2]); ly = np.array([-yd / 2, yd / 2, yd / 2, -yd / 2])
    return c * lx + s * ly + b[0], -s * lx + c * ly + b[1]
@numba.njit(cache=True)
def _area(px, py, n):
    a = 0.0
    for i in range(n):
        j = (i + 1) % n; a += px[i] * py[j] - px[j] * py[i]
    return a / 2
@numba.njit(cache=True)
def _inter(b1, b2):
    px, py = _corners(b1); qx, qy = _corners(b2)
    sq = 1.0 if _area(qx, qy, 4) > 0 else -1.0
    cx = np.empty(16); cy = np.empty(16); cx[:4] = px; cy[:4] = py; n = 4
    nx = np.empty(16); ny = np.empty(16)
    for e in range(4):
        ax, ay, bx, by = qx[e], qy[e], qx[(e + 1) % 4], qy[(e + 1) % 4]; m = 0
        for i in range(n):
            x1, y1, x2, y2 = cx[i], cy[i], cx[(i + 1) % n], cy[(i + 1) % n]
            d1 = sq * ((bx - ax) * (y1 - ay) - (by - ay) * (x1 - ax)); d2 = sq * ((bx - ax) * (y2 - ay) - (by - ay) * (x2 - ax))
            if d1 >= 0:
                nx[m] = x1; ny[m] = y1; m += 1
            if (d1 >= 0) != (d2 >= 0):
                t = d1 / (d1 - d2); nx[m] = x1 + t * (x2 - x1); ny[m] = y1 + t * (y2 - y1); m += 1
        n = m
        if n == 0: return 0.0
        cx[:n] = nx[:n]; cy[:n] = ny[:n]
    return abs(_area(cx, cy, n))
@numba.njit(cache=True)
def _riou(boxes, q, criterion):
    N, K = boxes.shape[0], q.shape[0]; out = np.zeros((N, K), np.float32)
    for i in range(N):
        ri = 0.5 * math.hypot(boxes[i, 2], boxes[i, 3]); a1 = boxes[i, 2] * boxes[i, 3]
        for j in range(K):
            rj = 0.5 * math.hypot(q[j, 2], q[j, 3])
            if math.hypot(boxes[i, 0] - q[j, 0], boxes[i, 1] - q[j, 1]) > ri + rj: continue
            it = _inter(boxes[i].astype(np.float64), q[j].astype(np.float64)); a2 = q[j, 2] * q[j, 3]
            if criterion == -1: out[i, j] = it / (a1 + a2 - it)
            elif criterion == 0: out[i, j] = it / a1
            elif criterion == 1: out[i, j] = it / a2
            else: out[i, j] = it
    return out
def rotate_iou_cpu(boxes, query_boxes, criterion=-1, device_id=0):
    dt = boxes.dtype; b = boxes.astype(np.float32); q = query_boxes.astype(np.float32)
    if b.shape[0] == 0 or q.shape[0] == 0: return np.zeros((b.shape[0], q.shape[0]), dt)
    return _riou(b, q, criterion).astype(dt)
kd.ke.rotate_iou_gpu_eval = rotate_iou_cpu    # d3_box_overlap / bev_box_overlap look the name up in the eval module

# ---------------- helpers ----------------
def gts(split):
    return [copy.deepcopy(i['annos']) for i in pickle.load(open(A + '/data/kitti/kitti_infos_%s.pkl' % split, 'rb'))]
def train_pkl(repo, tag): return '%s/%s/output/kitti_models/second/%s/eval/epoch_80/train/train_split/result.pkl' % (R, REPO[repo], tag)
_G = {}
def _ext_train(job):
    key, src = job; out = D + '/ext_train/%s.pkl' % key
    if not os.path.exists(out):
        if 'train' not in _G: _G['train'] = gts('train')
        t = time.time(); e = extract(_G['train'], pickle.load(open(src, 'rb'))); pickle.dump(e, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out)
        print('  extracted %s in %.0fs' % (key, time.time() - t), flush=True)
    return key
def found(e, thr=None):
    th = {c: (f1_thr(e[c]) if thr is None else thr[c]) for c in CLS}
    return {c: e[c]['objs'][:, 2] >= th[c] for c in CLS}, th
def pairs(F):
    ks = list(F); res = []
    for a, b in itertools.combinations(ks, 2):
        pc = {c: float(100 * np.mean(F[a][c] != F[b][c])) for c in CLS}
        al = float(100 * np.mean(np.concatenate([F[a][c] for c in CLS]) != np.concatenate([F[b][c] for c in CLS])))
        res.append(dict(a=a, b=b, all=al, **pc))
    return res
def summ(pr):
    return {f: dict(mean=float(np.mean([p[f] for p in pr])), sd=float(np.std([p[f] for p in pr], ddof=1)),
                    min=float(min(p[f] for p in pr)), max=float(max(p[f] for p in pr))) for f in ['all'] + CLS}
def aps(e, n):
    w = np.ones(n, np.int64); v = {c: ap_r40(e[c], w) for c in CLS}; v['mAP'] = float(np.mean([v[c] for c in CLS])); return v

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--check', default=''); p.add_argument('--workers', type=int, default=8); a = p.parse_args()
    if a.check:   # CPU re-extraction of one val run vs the stored GPU extract and the official log
        runs = dict(l.split() for l in open(D + '/runs.txt')); g = gts('val'); t = time.time()
        e = extract(g, pickle.load(open(runs[a.check], 'rb'))); old = pickle.load(open(D + '/ext/%s.pkl' % a.check, 'rb'))
        print('cpu extract %.0fs' % (time.time() - t))
        ok = True
        for c in CLS:
            same = all(np.array_equal(e[c][k], old[c][k]) for k in ('nv', 'base')) and e[c]['objs'].shape == old[c]['objs'].shape
            dob = np.abs(e[c]['objs'] - old[c]['objs']).max() if same else np.inf
            fo = np.mean((e[c]['objs'][:, 2] >= f1_thr(e[c])) != (old[c]['objs'][:, 2] >= f1_thr(old[c]))) if same else 1
            ap1, ap0 = ap_r40(e[c], np.ones(len(g), np.int64)), ap_r40(old[c], np.ones(len(g), np.int64))
            print('%-10s shapes/base equal %s | max |objs diff| %.2e | found flips %.4f%% | AP cpu %.4f gpu %.4f' % (c, same, dob, 100 * fo, ap1, ap0))
            ok &= same and abs(ap1 - ap0) < 1e-3 and fo == 0
        print('CHECK', 'OK' if ok else 'FAIL'); sys.exit(0 if ok else 1)
    os.makedirs(D + '/ext_train', exist_ok=True)
    nval, ntrain = len(gts('val')), len(gts('train'))
    jobs = [(k % s, train_pkl(r, t % s)) for s in (1, 2, 3) for r, t, k in FAM if os.path.exists(train_pkl(r, t % s))]
    print('train extracts needed: %d (%d cached)' % (len(jobs), sum(os.path.exists(D + '/ext_train/%s.pkl' % k) for k, _ in jobs)), flush=True)
    import multiprocessing as mp
    with mp.get_context('fork').Pool(a.workers) as pl: list(pl.imap_unordered(_ext_train, jobs))
    OUT = dict(rule='found = matched det score >= F1-optimal threshold (paper_stats_lib.f1_found), per class, fit on the same split',
               n_objects={}, sets={})
    for s in (1, 2, 3):
        keys = [k % s for _, _, k in FAM]; S = dict(members=keys, members_ap={}, val={}, train={})
        EV = {k: pickle.load(open(D + '/ext/%s.pkl' % k, 'rb')) for k in keys}
        FV, TV = {}, {}
        for k in keys: FV[k], TV[k] = found(EV[k]); S['members_ap'][k] = dict(val=aps(EV[k], nval))
        OUT['n_objects']['val'] = {c: int(len(EV[keys[0]][c]['objs'])) for c in CLS}
        pv = pairs(FV); S['val'] = dict(status='done', summary=summ(pv), pairs=pv, f1_thr={k: {c: float(TV[k][c]) for c in CLS} for k in keys})
        have = [k for k in keys if os.path.exists(D + '/ext_train/%s.pkl' % k)]
        if len(have) < 8:
            S['train'] = dict(status='pending', have=have, missing=[k for k in keys if k not in have])
        else:
            ET = {k: pickle.load(open(D + '/ext_train/%s.pkl' % k, 'rb')) for k in keys}
            FT, TT, FTv = {}, {}, {}
            for k in keys:
                FT[k], TT[k] = found(ET[k]); FTv[k], _ = found(ET[k], TV[k]); S['members_ap'][k]['train'] = aps(ET[k], ntrain)
            OUT['n_objects']['train'] = {c: int(len(ET[keys[0]][c]['objs'])) for c in CLS}
            pt, ptv = pairs(FT), pairs(FTv)
            S['train'] = dict(status='done', summary=summ(pt), pairs=pt, f1_thr={k: {c: float(TT[k][c]) for c in CLS} for k in keys},
                              summary_valthr=summ(ptv))
            S['train_minus_val_all'] = S['train']['summary']['all']['mean'] - S['val']['summary']['all']['mean']
        OUT['sets']['set%d' % s] = S
        for sp in ('val', 'train'):
            if S[sp]['status'] == 'done':
                m = S[sp]['summary']
                print('set%d %-5s disagreement %%: all %.2f +- %.2f [%.2f-%.2f] | Car %.2f Ped %.2f Cyc %.2f' % (
                    s, sp, m['all']['mean'], m['all']['sd'], m['all']['min'], m['all']['max'], m['Car']['mean'], m['Pedestrian']['mean'], m['Cyclist']['mean']), flush=True)
            else: print('set%d %-5s pending (missing %d train inferences)' % (s, sp, len(S[sp]['missing'])), flush=True)
        if S['train']['status'] == 'done':
            print('set%d train @val thr: all %.2f' % (s, S['train']['summary_valthr']['all']['mean']))
            for k in keys:
                t_, v_ = S['members_ap'][k]['train'], S['members_ap'][k]['val']
                print('   %-45s train Car %.2f Ped %.2f Cyc %.2f mAP %.2f | val mAP %.2f' % (k, t_['Car'], t_['Pedestrian'], t_['Cyclist'], t_['mAP'], v_['mAP']))
    json.dump(OUT, open(D + '/teacher_disagreement.json', 'w'), indent=1)
    print('wrote', D + '/teacher_disagreement.json')
