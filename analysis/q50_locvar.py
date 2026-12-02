"""Item 5 (2026-11-30): are box errors seed-specific? (premise of the localization channel / box averaging)
For each 8-seed block (4 methods x s1-8 / s9-16 / s17-24, the same 12 blocks as q48_ens3 / q48_mech_v2) and each valid
moderate GT object, take each member's box: highest-scoring same-class detection with score >= that member's F1-optimal
threshold (the detections that enter fusion) and BEV IoU >= 0.5 (Car) / 0.25 (Ped, Cyc) with the GT. Objects matched by
>= 2 members are kept. Residual r = box - GT in the GT frame: along/across-heading centre offset, dz, log size ratios,
yaw error (wrapped to +-pi/2, footprint-equivalent).
Decomposition per object over its m matched members (unbiased): seed-specific var = sum (r - rbar)^2 / (m - 1);
shared = mean r^2 - seed-specific. Seed-specific share = specific / total, pooled over objects.
IoU check: 3D IoU of each member box vs GT and of the plain mean box of the matched members vs GT.
Controls: (a) duplicate block (one detector x8) must give seed-specific 0; (b) mixed block (2 seeds from each method)
shows whether different methods' errors differ more than seeds' errors.
Usage: python q50_locvar.py ROOT OUT_JSON"""
import json, os, pickle, sys, time
import numpy as np, shapely
ROOT, OUT = sys.argv[1], sys.argv[2]
CLS = ['Car', 'Pedestrian', 'Cyclist']; TAU = {'Car': 0.5, 'Pedestrian': 0.25, 'Cyclist': 0.25}
KEY = {'scratch': 'q48.scratch_te_s%d', 'also': 'q48.also_te_s%d', 'occmae': 'q48.occmae_te_s%d', 'adljepa': 'pristine.second.theirenv_ft_s%d'}
TAG = {'scratch': 'scratch_te_s%d', 'also': 'also_te_s%d', 'occmae': 'occmae_te_s%d', 'adljepa': 'theirenv_ft_s%d'}
RES = ROOT + '/adljepa-pristine/output/kitti_models/second/%s/eval/epoch_80/val/default/result.pkl'
infos = pickle.load(open(ROOT + '/data/kitti/kitti_infos_val.pkl', 'rb'))
GTB = [i['annos']['gt_boxes_lidar'] for i in infos]

def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]

def polys(B):
    c, s = np.cos(B[:, 6]), np.sin(B[:, 6]); hx, hy = B[:, 3] / 2, B[:, 4] / 2
    lx = np.stack([hx, -hx, -hx, hx], 1); ly = np.stack([hy, hy, -hy, -hy], 1)
    X = B[:, :1] + c[:, None] * lx - s[:, None] * ly; Y = B[:, 1:2] + s[:, None] * lx + c[:, None] * ly
    return shapely.polygons(np.stack([X, Y], 2))

def iou(A, B, bev=False):
    """pairwise-aligned IoU of rows of A and B (n,7)."""
    inter = shapely.area(shapely.intersection(polys(A), polys(B)))
    if bev: return inter / np.maximum(A[:, 3] * A[:, 4] + B[:, 3] * B[:, 4] - inter, 1e-9)
    zo = np.clip(np.minimum(A[:, 2] + A[:, 5] / 2, B[:, 2] + B[:, 5] / 2) - np.maximum(A[:, 2] - A[:, 5] / 2, B[:, 2] - B[:, 5] / 2), 0, None)
    v = inter * zo; return v / np.maximum(np.prod(A[:, 3:6], 1) + np.prod(B[:, 3:6], 1) - v, 1e-9)

ref = pickle.load(open('%s/deep/ext/%s.pkl' % (ROOT, KEY['adljepa'] % 1), 'rb'))
OBJ = {c: ref[c]['objs'][:, :2].astype(int) for c in CLS}                     # (frame, gt index) of valid moderate GT
GTO = {c: np.array([GTB[f][i] for f, i in OBJ[c]]) for c in CLS}

def member_boxes(m, s):
    """per class: (n_obj, 7) matched box (nan if none) for detector m seed s."""
    e = pickle.load(open('%s/deep/ext/%s.pkl' % (ROOT, KEY[m] % s), 'rb')); dts = pickle.load(open(RES % (TAG[m] % s), 'rb'))
    for c in CLS: assert np.array_equal(e[c]['objs'][:, :2].astype(int), OBJ[c])
    out = {}
    for c in CLS:
        t = f1_thr(e[c]); M = np.full((len(OBJ[c]), 7), np.nan); byf = {}
        for j, (f, i) in enumerate(OBJ[c]): byf.setdefault(f, []).append(j)
        for f, js in byf.items():
            d = dts[f]; k = (np.asarray(d['name']).astype(str) == c) & (np.asarray(d['score']) >= t) if len(d['name']) else np.zeros(0, bool)
            if not k.any(): continue
            db, ds = d['boxes_lidar'][k], d['score'][k]
            for j in js:
                g = GTO[c][j]; near = np.hypot(db[:, 0] - g[0], db[:, 1] - g[1]) < 4.0
                if not near.any(): continue
                cand = np.where(near)[0]; ov = iou(db[cand], np.repeat(g[None], len(cand), 0), bev=True)
                ok = cand[ov >= TAU[c]]
                if len(ok): M[j] = db[ok[np.argmax(ds[ok])]]
        out[c] = M
    return out

def resid(B, G):
    d = B[..., :2] - G[..., :2]; c, s = np.cos(G[..., 6]), np.sin(G[..., 6])
    along = c * d[..., 0] + s * d[..., 1]; across = -s * d[..., 0] + c * d[..., 1]
    yaw = (B[..., 6] - G[..., 6] + np.pi / 2) % np.pi - np.pi / 2
    return np.stack([along, across, B[..., 2] - G[..., 2], np.log(B[..., 3] / G[..., 3]), np.log(B[..., 4] / G[..., 4]), np.log(B[..., 5] / G[..., 5]), yaw], -1)
COMP = ['along', 'across', 'dz', 'log_l', 'log_w', 'log_h', 'yaw']

def block_stats(boxes, c):
    """boxes: (K, n_obj, 7) with nan for unmatched members."""
    ok = ~np.isnan(boxes[..., 0]); m = ok.sum(0); keep = m >= 2
    Bk = boxes[:, keep]; okk = ok[:, keep]; mk = m[keep]; G = GTO[c][keep]
    R = resid(np.where(okk[..., None], Bk, G[None]), np.broadcast_to(G, Bk.shape)); R[~okk] = np.nan
    rbar = np.nanmean(R, 0); spec = np.nansum((R - rbar) ** 2, 0) / (mk[:, None] - 1); tot = np.nanmean(R ** 2, 0)
    w = mk / mk.sum(); S = {}
    for q, n in enumerate(COMP):
        t, sp = (w * tot[:, q]).sum(), (w * spec[:, q]).sum(); S[n] = dict(total=float(t), seed_specific=float(sp), share=float(sp / t) if t > 0 else 0.0)
    # all-component share weighted by each component's variance in its own units is unit-dependent -> report centre (m^2) and the 7 separately
    mean_box = np.nanmean(np.where(okk[..., None], Bk, np.nan), 0)
    mean_box[:, 6] = G[:, 6] + np.nanmean(R[..., 6], 0)                   # average yaw via residuals (no wrap artefacts)
    mi = np.full(okk.shape, np.nan)
    for k in range(len(Bk)):
        if okk[k].any(): mi[k, okk[k]] = iou(Bk[k, okk[k]], G[okk[k]])
    ai = iou(mean_box, G); thr = 0.7 if c == 'Car' else 0.5
    S['objects'] = int(keep.sum()); S['mean_members'] = float(mk.mean())
    S['iou_member_mean'] = float(np.nanmean(mi)); S['iou_meanbox'] = float(ai.mean())
    S['hit_member'] = float((mi >= thr).sum() / okk.sum()); S['hit_meanbox'] = float((ai >= thr).mean())
    S['hit_thr'] = thr
    return S

t0 = time.time(); MB = {}
for m in KEY:
    for s in range(1, 25):
        MB[(m, s)] = member_boxes(m, s); print('boxes %s s%d %.0fs' % (m, s, time.time() - t0), flush=True)
blocks = {'%s_s%d-%d' % (m, a, a + 7): [(m, s) for s in range(a, a + 8)] for m in KEY for a in (1, 9, 17)}
blocks['CONTROL_duplicate_adljepa_s1x8'] = [('adljepa', 1)] * 8
blocks['CONTROL_mixed_s1-2_each_method'] = [(m, s) for m in KEY for s in (1, 2)]
blocks['CONTROL_mixed_s9-10_each_method'] = [(m, s) for m in KEY for s in (9, 10)]
OUTD = {}
for bn, mem in blocks.items():
    OUTD[bn] = {}
    for c in CLS:
        S = block_stats(np.stack([MB[x][c] for x in mem]), c); OUTD[bn][c] = S
        print('%-34s %-10s n %5d m %.1f | seed-specific share: along %.2f across %.2f dz %.2f l %.2f w %.2f h %.2f yaw %.2f | IoU member %.3f meanbox %.3f | hit@%.1f %.3f -> %.3f' % (
            bn, c, S['objects'], S['mean_members'], *[S[n]['share'] for n in COMP], S['iou_member_mean'], S['iou_meanbox'], S['hit_thr'], S['hit_member'], S['hit_meanbox']), flush=True)
dup = OUTD['CONTROL_duplicate_adljepa_s1x8']; assert all(dup[c][n]['seed_specific'] < 1e-12 for c in CLS for n in COMP), 'duplicate control failed'
print('duplicate control: seed-specific == 0 OK')
# summary over the 12 real blocks
summ = {}
for c in CLS:
    rb = [OUTD[b][c] for b in OUTD if not b.startswith('CONTROL')]
    summ[c] = {n: [float(min(r[n]['share'] for r in rb)), float(np.mean([r[n]['share'] for r in rb])), float(max(r[n]['share'] for r in rb))] for n in COMP}
    for k in ('iou_member_mean', 'iou_meanbox', 'hit_member', 'hit_meanbox'): summ[c][k] = [float(min(r[k] for r in rb)), float(max(r[k] for r in rb))]
    mx = [OUTD[b][c] for b in OUTD if b.startswith('CONTROL_mixed')]
    summ[c]['mixed_control_share_mean'] = {n: float(np.mean([r[n]['share'] for r in mx])) for n in COMP}
    print('SUMMARY %-10s seed-specific share [min mean max]: ' % c + ' '.join('%s %.2f/%.2f/%.2f' % (n, *summ[c][n]) for n in COMP))
    print('        %-10s mixed-method control mean: ' % c + ' '.join('%s %.2f' % (n, summ[c]['mixed_control_share_mean'][n]) for n in COMP))
json.dump(dict(blocks={k: [list(x) for x in v] for k, v in blocks.items()}, stats=OUTD, summary=summ, components=COMP), open(OUT, 'w'), indent=1)
print('done %.0fs' % (time.time() - t0))
