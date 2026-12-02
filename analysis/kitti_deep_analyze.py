"""Stage 2 of kitti_deep.py: where does KITTI val's run-to-run noise come from, and how much headroom is there?

A  size     valid moderate GT per class; objects per AP point
B  noise    drive-level paired bootstrap of AP differences (finite test set) vs the 3x3 seed grid (training noise)
C  objects  per GT object, fraction of SECOND detectors that find it (matched score >= that detector's F1-optimal
            threshold); pools always / contested / never; what distinguishes them; are contested flips localisation
            (best IoU near the threshold) or detection misses
D  churn    object-level disagreement between pairs: same SSL init + other FT seed, other SSL seed, pretrained vs scratch,
            vs collapsed-SSL init, vs released checkpoint
E  headroom union recall over detectors, never-found share by points
"""
import glob, json, os, pickle, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_deep import ap_r40, CLS, MINOV, gt_annos

D = '/mnt/sda1/up2093/deep'
E = {os.path.basename(f)[:-4]: pickle.load(open(f, 'rb')) for f in sorted(glob.glob(D + '/ext/*.pkl'))}
infos, gts = gt_annos()
NF = len(gts)
W1 = np.ones(NF, np.int64)
rng = np.random.default_rng(0)
R = {}

# drives of val frames (devkit mapping)
rand = [int(x) for x in open(D + '/train_rand.txt').read().strip().split(',')]
mapping = open(D + '/train_mapping.txt').read().strip().split('\n')
drive = np.array([mapping[rand[int(i['point_cloud']['lidar_idx'])] - 1].split()[1] for i in infos])
DRV = sorted(set(drive)); di = np.array([DRV.index(d) for d in drive])
print('val frames %d from %d drives (frames per drive: median %d, max %d)' % (NF, len(DRV), np.median(np.bincount(di)), np.bincount(di).max()))

def mAP(e, w=W1): return np.mean([ap_r40(e[c], w) for c in CLS])
SEC = [k for k in E if '.pv_rcnn.' not in k and '.second_k' not in k]   # KD students excluded (2026-11-08)
GRID = ['sigreg.second.base_s1', 'sigreg.second.base_s2', 'sigreg.second.base_s3'] + \
       ['sigreg.second.nest_c%d_f%d' % (c, f) for c in (1, 2, 3) for f in (2, 3)]
GRID = [g for g in GRID if g in E]

# ---- A: size
A = {c: int(E[GRID[0]][c]['nv'].sum()) for c in CLS}
print('\nA. valid moderate GT: %s' % A)
for c in CLS:
    print('   %s: 1 recall point = %.1f objects; one extra TP at top score moves AP R40 by ~%.2f' % (c, A[c] / 100, 100 / A[c]))
R['A'] = A

# ---- B: noise decomposition
grid_ap = {g: {c: ap_r40(E[g][c], W1) for c in CLS} for g in GRID}
gm = np.array([[grid_ap[g][c] for c in CLS] for g in GRID]); gmap = gm.mean(1)
print('\nB. 3x3 grid (n=%d): mAP sd %.2f; per class sd Car %.2f Ped %.2f Cyc %.2f' % (len(GRID), gmap.std(ddof=1), *gm.std(0, ddof=1)))
def boot_w(level):
    if level == 'drive':
        cnt = np.bincount(rng.integers(0, len(DRV), len(DRV)), minlength=len(DRV)); return cnt[di]
    return np.bincount(rng.integers(0, NF, NF), minlength=NF)
NB = 300
pairs = [('seed pair (same SSL, other FT seed)', 'sigreg.second.base_s1', 'sigreg.second.nest_c1_f2'),
         ('seed pair (other SSL seed)', 'sigreg.second.base_s1', 'sigreg.second.base_s2'),
         ('pretrained vs scratch', 'sigreg.second.base_s1', 'sigreg.second.scratch_s1'),
         ('pretrained vs collapsed SSL', 'sigreg.second.base_s1', 'sigreg.second.g5_s1')]
B = {}
for level in ('drive', 'frame'):
    ws = [boot_w(level) for _ in range(NB)]
    one = np.array([[ap_r40(E['sigreg.second.base_s1'][c], w) for c in CLS] for w in ws])
    print('   %s bootstrap (B=%d), single model sd: mAP %.2f | Car %.2f Ped %.2f Cyc %.2f' % (level, NB, one.mean(1).std(), *one.std(0)))
    B[level] = dict(single_sd_map=float(one.mean(1).std()), single_sd=one.std(0).tolist(), pairs={})
    for name, a, b in pairs:
        if a not in E or b not in E: continue
        d = np.array([[ap_r40(E[a][c], w) - ap_r40(E[b][c], w) for c in CLS] for w in ws])
        obs = np.array([ap_r40(E[a][c], W1) - ap_r40(E[b][c], W1) for c in CLS])
        print('   %-38s observed dmAP %+.2f | paired-bootstrap sd of dmAP %.2f (Car %.2f Ped %.2f Cyc %.2f)' % (
            name, obs.mean(), d.mean(1).std(), *d.std(0)))
        B[level]['pairs'][name] = dict(obs=obs.tolist(), sd_map=float(d.mean(1).std()), sd=d.std(0).tolist())
R['B'] = dict(grid_sd_map=float(gmap.std(ddof=1)), grid_sd=gm.std(0, ddof=1).tolist(), boot=B)

# ---- C: objects
def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf, 0.0
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return s[np.argmax(f1)], f1.max()
meta = {}
for c in CLS:
    o0 = E[GRID[0]][c]['objs']
    rows = []
    for f, i, *_ in o0:
        a = infos[int(f)]['annos']; i = int(i)
        loc = a['location'][i]
        rows.append((a['num_points_in_gt'][i], np.hypot(loc[0], loc[2]), a['occluded'][i], a['truncated'][i], a['bbox'][i][3] - a['bbox'][i][1]))
    meta[c] = np.array(rows, np.float64)
found = {c: [] for c in CLS}; ious = {c: [] for c in CLS}; names = []
for k in SEC:
    ok = True
    for c in CLS:
        if len(E[k][c]['objs']) != len(meta[c]) or not np.array_equal(E[k][c]['objs'][:, :2], E[GRID[0]][c]['objs'][:, :2]):
            ok = False
    if not ok: print('skip (object list mismatch)', k); continue
    names.append(k)
    for c in CLS:
        t, _ = f1_thr(E[k][c]); ob = E[k][c]['objs']
        found[c].append(ob[:, 2] >= t); ious[c].append(ob[:, 4])
for c in CLS:
    found[c] = np.array(found[c]); ious[c] = np.array(ious[c])
print('\nC. %d SECOND detectors, per object fraction that find it (F1-optimal threshold per detector and class)' % len(names))
C = {}
bins_p = [(0, 9), (10, 49), (50, 199), (200, 10**9)]
for c in CLS:
    k = found[c].mean(0); m = meta[c]
    pools = {'never (<5%)': k < 0.05, 'contested': (k >= 0.05) & (k <= 0.95), 'always (>95%)': k > 0.95}
    print('  %s: n=%d  never %.1f%%  contested %.1f%%  always %.1f%%  | mean single recall %.1f%%  union recall %.1f%%' % (
        c, len(k), 100 * pools['never (<5%)'].mean(), 100 * pools['contested'].mean(), 100 * pools['always (>95%)'].mean(),
        100 * found[c].mean(), 100 * found[c].any(0).mean()))
    C[c] = dict(n=len(k), hist=np.histogram(k, bins=20, range=(0, 1))[0].tolist(),
                pools={p: float(v.mean()) for p, v in pools.items()}, mean_recall=float(found[c].mean()), union_recall=float(found[c].any(0).mean()))
    for p, v in pools.items():
        if v.sum() == 0: continue
        print('     %-14s n %4d | pts median %5.0f | dist median %4.1f m | occluded>=1 %4.0f%% | trunc>0.15 %4.0f%% | 2D h median %4.0f px' % (
            p, v.sum(), np.median(m[v, 0]), np.median(m[v, 1]), 100 * (m[v, 2] >= 1).mean(), 100 * (m[v, 3] > 0.15).mean(), np.median(m[v, 4])))
    # contested: localisation vs detection
    cv = pools['contested']
    if cv.sum():
        mo = MINOV[CLS.index(c)]
        miss = ~found[c][:, cv]; bi = ious[c][:, cv]
        near = (bi >= mo - 0.15) & (bi <= mo)
        loc = (miss & near).sum() / max(miss.sum(), 1); det0 = (miss & (bi < 0.1)).sum() / max(miss.sum(), 1)
        print('     contested misses: best IoU in [%.2f, %.2f] (box there, localisation just short) %.0f%% | best IoU < 0.1 (nothing there) %.0f%%' % (
            mo - 0.15, mo, 100 * loc, 100 * det0))
        C[c]['contested_miss_localisation'] = float(loc); C[c]['contested_miss_nodet'] = float(det0)
    # by points
    for lo, hi in bins_p:
        v = (m[:, 0] >= lo) & (m[:, 0] <= hi)
        if v.sum():
            print('     pts %4d-%-6s n %4d: never %4.0f%%  contested %4.0f%%  always %4.0f%%' % (
                lo, hi if hi < 10**9 else 'inf', v.sum(), 100 * (k[v] < 0.05).mean(), 100 * ((k[v] >= 0.05) & (k[v] <= 0.95)).mean(), 100 * (k[v] > 0.95).mean()))
R['C'] = C

# ---- D: churn
print('\nD. object-level disagreement (share of valid GT whose found/missed status differs), all 3 classes pooled')
idx = {n: j for j, n in enumerate(names)}
def churn(a, b):
    if a not in idx or b not in idx: return None
    d = sum((found[c][idx[a]] != found[c][idx[b]]).sum() for c in CLS); n = sum(found[c].shape[1] for c in CLS)
    g = [(found[c][idx[a]] & ~found[c][idx[b]]).sum() - (found[c][idx[b]] & ~found[c][idx[a]]).sum() for c in CLS]
    return d / n, d, g
groups = {
    'same SSL ckpt, other FT seed': [('sigreg.second.base_s1', 'sigreg.second.nest_c1_f2'), ('sigreg.second.base_s1', 'sigreg.second.nest_c1_f3'),
                                     ('sigreg.second.nest_c1_f2', 'sigreg.second.nest_c1_f3'), ('sigreg.second.base_s2', 'sigreg.second.nest_c2_f2'),
                                     ('sigreg.second.base_s3', 'sigreg.second.nest_c3_f3')],
    'other SSL seed, same FT seed': [('sigreg.second.base_s1', 'sigreg.second.base_s2'), ('sigreg.second.base_s2', 'sigreg.second.base_s3'),
                                     ('sigreg.second.nest_c1_f2', 'sigreg.second.nest_c2_f2')],
    'pretrained vs scratch': [('sigreg.second.base_s%d' % s, 'sigreg.second.scratch_s%d' % s) for s in (1, 2, 3)],
    'scratch vs scratch': [('sigreg.second.scratch_s1', 'sigreg.second.scratch_s2'), ('sigreg.second.scratch_s2', 'sigreg.second.scratch_s3')],
    'pretrained vs collapsed SSL (g5)': [('sigreg.second.base_s%d' % s, 'sigreg.second.g5_s%d' % s) for s in (1, 2, 3)],
    'pretrained vs released ckpt': [('sigreg.second.base_s%d' % s, 'sigreg.second.released_s%d' % s) for s in (1, 2, 3)],
    'variant vs variant+SIGReg': [('variant.second.varbaseft_s%d' % s, 'variant.second.varsigft_s%d' % s) for s in (1, 2, 3)],
}
Dd = {}
for g, prs in groups.items():
    v = [churn(a, b) for a, b in prs]; v = [x for x in v if x]
    if not v: continue
    print('  %-34s n=%d  disagree %.1f%% of objects (%d objects); net found diff (Car/Ped/Cyc) %s' % (
        g, len(v), 100 * np.mean([x[0] for x in v]), np.mean([x[1] for x in v]), [list(map(int, x[2])) for x in v]))
    Dd[g] = dict(disagree=float(np.mean([x[0] for x in v])), n_obj=float(np.mean([x[1] for x in v])))
R['D'] = Dd
R['detectors'] = names
json.dump(R, open(D + '/analysis.json', 'w'), indent=1, default=float)
np.savez_compressed(D + '/found.npz', names=np.array(names), **{'found_' + c: found[c] for c in CLS}, **{'iou_' + c: ious[c] for c in CLS},
                    **{'meta_' + c: meta[c] for c in CLS})
print('\nsaved', D + '/analysis.json')
