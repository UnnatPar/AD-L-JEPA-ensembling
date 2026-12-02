"""Coin / Rasch analysis refit on the ESTABLISHED pool only (2026-11-21): scratch, ALSO, Occ-MAE (q48 *_te_s1-8) and
AD-L-JEPA theirenv_ft_s1-8 = 32 SECOND detectors, same FT recipe. Same definitions as kitti_deep_analyze.py (C) and
kitti_deep_proof.py (T1-T3): found = matched score >= detector's own F1-optimal threshold per class; contested = found by
5-95% of detectors. Adds a held-out Rasch calibration (b_o fit on half A; a_d of half-B detectors fit given b_o).
Step 0 extracts the 24 q48 runs into ext/q48.<tag>.pkl and checks ext mAP == official log_eval.
Usage: CUDA_VISIBLE_DEVICES=0 python q48_coin.py > q48_coin.log ; writes q48_coin.json
2026-11-28: --seeds N (default 8, unchanged behaviour) uses s1-N per method and writes q48_coin_n<N>.json; adds object-level ICC
rho = 1 - D / (2 pbar (1 - pbar)) for same- and different-method pairs (D = mean pairwise disagreement, pbar = pool mean find rate)."""
import argparse, glob, json, os, pickle, re, sys, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_deep import extract, ap_r40, CLS, gt_annos
R = '/mnt/sda1/up2093'; D = R + '/deep'; SEC = R + '/adljepa-pristine/output/kitti_models/second/%s/eval/epoch_80/val/default'
rng = np.random.default_rng(0)
_ap = argparse.ArgumentParser(); _ap.add_argument('--seeds', type=int, default=8); NSEED = _ap.parse_args().seeds
OUTF = D + ('/q48_coin.json' if NSEED == 8 else '/q48_coin_n%d.json' % NSEED)
METH = {'scratch': ['q48.scratch_te_s%d' % s for s in range(1, NSEED + 1)], 'also': ['q48.also_te_s%d' % s for s in range(1, NSEED + 1)],
        'occmae': ['q48.occmae_te_s%d' % s for s in range(1, NSEED + 1)], 'adljepa': ['pristine.second.theirenv_ft_s%d' % s for s in range(1, NSEED + 1)]}
def official(d):
    f = sorted(glob.glob(d + '/log_eval_*.txt'))[-1]; t = open(f, errors='ignore').read()
    def g(h): i = t.rfind(h); return float(re.search(r'3d   AP:[\d.]+, ([\d.]+)', t[i:]).group(1))
    return [g('Car AP_R40@0.70, 0.70, 0.70'), g('Pedestrian AP_R40@0.50, 0.50, 0.50'), g('Cyclist AP_R40@0.50, 0.50, 0.50')]
infos, gts = gt_annos(); W = np.ones(len(gts), np.int64)
E, MAP = {}, {}
for m, ks in METH.items():
    for k in ks:
        p = D + '/ext/%s.pkl' % k
        d = SEC % k.split('.')[-1]
        if not os.path.exists(p): pickle.dump(extract(gts, pickle.load(open(d + '/result.pkl', 'rb'))), open(p, 'wb'))
        E[k] = pickle.load(open(p, 'rb')); mine = [ap_r40(E[k][c], W) for c in CLS]; off = official(d)
        err = max(abs(a - b) for a, b in zip(mine, off)); MAP[k] = float(np.mean(mine))
        print('%-36s ext %.4f official %.4f err %.1e %s' % (k, np.mean(mine), np.mean(off), err, 'OK' if err < 1e-3 else 'MISMATCH'), flush=True)
        assert err < 1e-3, k
def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]
names = [k for ks in METH.values() for k in ks]; meth = [m for m, ks in METH.items() for _ in ks]
ref = names[0]
for k in names:
    for c in CLS: assert np.array_equal(E[k][c]['objs'][:, :2], E[ref][c]['objs'][:, :2]), (k, c)
F = {c: np.array([E[k][c]['objs'][:, 2] >= f1_thr(E[k][c]) for k in names]) for c in CLS}
X = np.concatenate([F[c] for c in CLS], 1).astype(np.float64); cls = np.concatenate([np.full(F[c].shape[1], i) for i, c in enumerate(CLS)])
print('detectors %d, objects %d (Car %d Ped %d Cyc %d)' % (X.shape[0], X.shape[1], *[F[c].shape[1] for c in CLS]))
OUT = dict(detectors=names, mAP=MAP)
# ---- C contested shares
k_all = X.mean(0); con = (k_all >= 0.05) & (k_all <= 0.95)
C = {}
for i, c in enumerate(CLS):
    v = cls == i; kk = k_all[v]
    C[c] = dict(n=int(v.sum()), always=float((kk > 0.95).mean()), contested=float(((kk >= 0.05) & (kk <= 0.95)).mean()),
                never=float((kk < 0.05).mean()), contested_count=int(((kk >= 0.05) & (kk <= 0.95)).sum()))
    print('C %-10s n %5d always %.1f%% contested %.1f%% never %.1f%% (contested count %d)' % (c, v.sum(), 100 * C[c]['always'], 100 * C[c]['contested'], 100 * C[c]['never'], C[c]['contested_count']))
C['all'] = dict(n=int(len(k_all)), contested=float(con.mean()), always=float((k_all > 0.95).mean()), never=float((k_all < 0.05).mean()))
print('C all        n %5d always %.1f%% contested %.1f%% never %.1f%%' % (len(k_all), 100 * C['all']['always'], 100 * C['all']['contested'], 100 * C['all']['never']))
OUT['C'] = C
# ---- Rasch fit
def fit(Y, iters=60, lam=0.05):
    nd, no = Y.shape; a = np.zeros(nd); b = np.zeros(no)
    for _ in range(iters):
        P = 1 / (1 + np.exp(-(a[:, None] + b[None]))); Wt = P * (1 - P)
        b += ((Y - P).sum(0) - lam * b) / (Wt.sum(0) + lam)
        P = 1 / (1 + np.exp(-(a[:, None] + b[None]))); a += (Y - P).sum(1) / (P * (1 - P)).sum(1)
    return a, b
def fit_a(Y, b, iters=200):
    a = np.zeros(len(Y))
    for _ in range(iters):
        P = 1 / (1 + np.exp(-(a[:, None] + b[None]))); a += np.clip((Y - P).sum(1) / np.maximum((P * (1 - P)).sum(1), 1e-6), -1, 1)
    return a
a, b = fit(X); P = 1 / (1 + np.exp(-(a[:, None] + b[None])))
# ---- T1 held-out calibration: simple coin and Rasch, 20 random 16/16 splits, 10 bins of predicted p
bins = np.linspace(0, 1, 11); NS = 20
def calib(pred, obs, mask, keep=None):
    r = []
    for q in range(10):
        m = mask & (pred >= bins[q]) & ((pred < bins[q + 1]) if q < 9 else (pred <= 1))
        if m.sum(): r.append((pred[m].mean(), obs[m].mean(), m.sum()))
    r = np.array(r); w = r[:, 2] / r[:, 2].sum()
    if keep is not None: keep.append(r.tolist())
    return float(np.abs(r[:, 0] - r[:, 1]).max()), float((w * np.abs(r[:, 0] - r[:, 1])).sum())
res = {'coin_all': [], 'rasch_all': [], 'coin_contested': [], 'rasch_contested': [], 'rasch_brier_con': [], 'base_brier_con': []}
BINS = {'coin_contested': [], 'rasch_contested': []}  # per split: [pred mean, obs mean, n] per bin (for the calibration figure)
for _ in range(NS):
    perm = rng.permutation(len(names)); A, B = perm[:len(names) // 2], perm[len(names) // 2:]
    pA = X[A].mean(0); conA = (pA >= 0.05) & (pA <= 0.95)
    aA, bA = fit(X[A]); aB = fit_a(X[B], bA); PB = 1 / (1 + np.exp(-(aB[:, None] + bA[None])))
    pc = np.broadcast_to(pA, X[B].shape).ravel(); pr = PB.ravel(); ob = X[B].ravel(); mk_all = np.ones_like(ob, bool); mk_con = np.broadcast_to(conA, X[B].shape).ravel()
    res['coin_all'].append(calib(pc, ob, mk_all)); res['rasch_all'].append(calib(pr, ob, mk_all))
    res['coin_contested'].append(calib(pc, ob, mk_con, BINS['coin_contested'])); res['rasch_contested'].append(calib(pr, ob, mk_con, BINS['rasch_contested']))
    res['rasch_brier_con'].append(float(((pr - ob)[mk_con] ** 2).mean())); res['base_brier_con'].append(float(((ob[mk_con].mean() - ob[mk_con]) ** 2).mean()))
T1 = {}
for k, v in res.items():
    v = np.array(v); T1[k] = dict(mean=v.mean(0).tolist(), sd=v.std(0).tolist())
    print('T1 %-16s %s' % (k, ('max|obs-pred| %.2f pp, weighted mean %.2f pp' % (100 * v[:, 0].mean(), 100 * v[:, 1].mean())) if v.ndim == 2 else ('%.4f' % v.mean())))
OUT['T1'] = T1; OUT['T1_bins'] = BINS
# ---- T2/T3 pairwise disagreement: same method vs different method; observed vs Rasch-predicted
rows = []
for i, j in itertools.combinations(range(len(names)), 2):
    obs = (X[i] != X[j]).sum(); pr = (P[i] * (1 - P[j]) + P[j] * (1 - P[i])).sum()
    rows.append((meth[i] == meth[j], obs / X.shape[1], obs / pr, abs(MAP[names[i]] - MAP[names[j]]), meth[i], meth[j]))
T2 = {}
for same, lab in ((True, 'same method (seed twins)'), (False, 'different methods')):
    r = np.array([x[1:4] for x in rows if x[0] == same], np.float64)
    T2[lab] = dict(n=len(r), disagree=float(r[:, 0].mean()), ratio=float(r[:, 1].mean()), dmap=float(r[:, 2].mean()))
    print('T2 %-26s pairs %3d disagreement %.2f%% obs/pred %.3f mean|dmAP| %.2f' % (lab, len(r), 100 * r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean()))
sc = np.array([x[0] for x in rows]); dis = np.array([x[1] for x in rows]); rat = np.array([x[2] for x in rows]); dm = np.array([x[3] for x in rows])
obs_d = dis[~sc].mean() - dis[sc].mean(); obs_r = rat[~sc].mean() - rat[sc].mean(); obs_m = dm[~sc].mean() - dm[sc].mean()
cd = cr = cm = 0; NP = 20000; mlab = np.array(meth)
pairs = list(itertools.combinations(range(len(names)), 2)); pi = np.array([p[0] for p in pairs]); pj = np.array([p[1] for p in pairs])
for _ in range(NP):
    ml = rng.permutation(mlab); s2 = ml[pi] == ml[pj]
    cd += dis[~s2].mean() - dis[s2].mean() >= obs_d; cr += rat[~s2].mean() - rat[s2].mean() >= obs_r; cm += dm[~s2].mean() - dm[s2].mean() >= obs_m
T3 = dict(diff_minus_same_disagree=float(obs_d), p_disagree=(cd + 1) / (NP + 1), diff_minus_same_ratio=float(obs_r), p_ratio=(cr + 1) / (NP + 1),
          diff_minus_same_dmap=float(obs_m), p_dmap=(cm + 1) / (NP + 1))
print('T3 permutation (method labels shuffled, one-sided diff>same): disagreement +%.3f pp p %.4f | obs/pred +%.4f p %.4f | |dmAP| +%.3f p %.4f' % (
    100 * obs_d, T3['p_disagree'], obs_r, T3['p_ratio'], obs_m, T3['p_dmap']))
OUT['T2'] = T2; OUT['T3'] = T3
# ---- object-level ICC per pair type: rho = 1 - D / (2 pbar (1 - pbar)), on an object subset
same_pair = mlab[pi] == mlab[pj]
def icc(mask):
    Xs = X[:, mask]; pbar = Xs.mean(); D_ = (Xs[pi] != Xs[pj]).mean(1); e = 2 * pbar * (1 - pbar)
    return dict(objects=int(mask.sum()), pbar=float(pbar), D_same=float(D_[same_pair].mean()), D_diff=float(D_[~same_pair].mean()),
                rho_same=float(1 - D_[same_pair].mean() / e), rho_diff=float(1 - D_[~same_pair].mean() / e))
ICC = {'all': icc(np.ones(X.shape[1], bool)), 'contested': icc(con)}
for i, c in enumerate(CLS): ICC[c] = icc(cls == i); ICC['contested_' + c] = icc(con & (cls == i))
for k, v in ICC.items(): print('ICC %-20s n %5d pbar %.3f D same %.4f diff %.4f | rho same %.3f diff %.3f' % (k, v['objects'], v['pbar'], v['D_same'], v['D_diff'], v['rho_same'], v['rho_diff']))
OUT['ICC'] = ICC; OUT['n_seeds'] = NSEED
json.dump(OUT, open(OUTF, 'w'), indent=1)
print('done')
