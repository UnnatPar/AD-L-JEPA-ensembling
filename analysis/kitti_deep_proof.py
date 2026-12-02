"""Definitive test of the coin-flip model of KITTI detectors, with positive controls, and chart data for slides.

Model ("coin flip"): detector d finds object o with probability P_do = sigmoid(a_d + b_o), independently across
detectors. b_o = how findable the object is (shared by every detector); a_d = how permissive the detector is overall
(its operating point). Nothing else: no recipe-specific preference for particular objects.

Tests
 T1 held-out calibration: coin p_o estimated on half of the healthy SECOND detectors predicts the find rate of each
    object in the other half (reliability per p bin).
 T2 pairwise disagreement: observed vs predicted by the model for every detector pair. If a recipe changed WHICH
    objects get found, its seed twins would disagree LESS than predicted and different recipes MORE. Positive controls,
    which must break the model: frozen-encoder SECOND (head-only training) and PV-RCNN (different architecture).
 T3 permutation test of recipe structure: mean obs/pred ratio for same-recipe vs different-recipe pairs, null by
    shuffling recipe labels across detectors.
 T4 recall vs distance for every detector, vs the spread independent coin flips produce (simulated from the model).
 T5 gross vs net flips per pair type.
Found = matched score >= the detector's own F1-optimal threshold (per class), as in kitti_deep_analyze.py.
"""
import glob, json, pickle, re
import numpy as np

D = '/mnt/sda1/up2093/deep'
rng = np.random.default_rng(0)
CL = ['Car', 'Pedestrian', 'Cyclist']
z = np.load(D + '/found.npz'); names = list(z['names'])


def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]


# ---- detectors x objects (classes pooled)
X = np.concatenate([z['found_' + c] for c in CL], 1).astype(np.float64)
cls = np.concatenate([np.full(z['found_' + c].shape[1], i) for i, c in enumerate(CL)])
meta = np.concatenate([z['meta_' + c] for c in CL], 0)   # pts, dist, occluded, truncated, 2D height
pv_files = sorted(glob.glob(D + '/ext/*pv_rcnn*.pkl'))
PV = []
for f in pv_files:
    e = pickle.load(open(f, 'rb'))
    PV.append(np.concatenate([e[c]['objs'][:, 2] >= f1_thr(e[c]) for c in CL]))
PV = np.array(PV, np.float64)
pv_names = [f.split('/')[-1][:-4] for f in pv_files]

DUP = ('pristine.second.hzenv_ftfinal', 'pristine.second.hzenv_gpu0', 'pristine.second.pristine_ftfinal')  # = sigreg.second.their_ft_final, 0 disagreements
LINEAGE = ('sigreg.second.their_ft_final', 'sigreg.second.theirs_resume80', 'pristine.second.newckpt_adjepa')  # authors' FT checkpoint lineage
def kind(n):
    if n in DUP: return 'dup'
    if 'frozen' in n: return 'frozen'
    if any(b in n for b in ('ft200', 'ft1000', 'iso', 'anchor')): return 'degraded'
    return 'healthy'
def recipe(n):
    if n in LINEAGE: return 'authors_ft_lineage'
    r = n.split('.', 2)[-1]
    r = re.sub(r'nest_c\d_f\d', 'base_s', r)
    return n.split('.')[0] + '.' + re.sub(r'_s\d', '', r)
K = np.array([kind(n) for n in names]); REC = [recipe(n) for n in names]
H = np.nonzero(K == 'healthy')[0]; FZ = np.nonzero(K == 'frozen')[0]
print('detectors: healthy SECOND %d, frozen-encoder SECOND %d, PV-RCNN %d; objects %d' % (len(H), len(FZ), len(PV), X.shape[1]))


# ---- Rasch fit: logit P_do = a_d + b_o (small ridge on b so all-0 / all-1 objects stay finite)
def fit(Y, iters=60, lam=0.05):
    nd, no = Y.shape
    a = np.zeros(nd); b = np.zeros(no)
    for _ in range(iters):
        P = 1 / (1 + np.exp(-(a[:, None] + b[None])))
        W = P * (1 - P)
        b += ((Y - P).sum(0) - lam * b) / (W.sum(0) + lam)
        P = 1 / (1 + np.exp(-(a[:, None] + b[None])))
        a += (Y - P).sum(1) / (P * (1 - P)).sum(1)
    return a, b
def fit_a(Y, b, iters=200):
    a = np.zeros(len(Y))
    for _ in range(iters):
        P = 1 / (1 + np.exp(-(a[:, None] + b[None])))
        a += np.clip((Y - P).sum(1) / np.maximum((P * (1 - P)).sum(1), 1e-6), -1, 1)
    return a
a_h, b = fit(X[H])
a_fz = fit_a(X[FZ], b); a_pv = fit_a(PV, b)
P_h = 1 / (1 + np.exp(-(a_h[:, None] + b[None])))
ll = (X[H] * np.log(P_h + 1e-12) + (1 - X[H]) * np.log(1 - P_h + 1e-12)).mean()
print('Rasch fit on healthy SECOND: mean log-lik per cell %.4f' % ll)
OUT = {}

# ---- T1 held-out calibration (simple coin: p_o = share of half A that finds o)
bins = np.linspace(0, 1, 11)
rel = np.zeros((10, 3))
NS = 20
for _ in range(NS):
    perm = rng.permutation(H); A, B = perm[:len(H) // 2], perm[len(H) // 2:]
    pA = X[A].mean(0); fB = X[B]
    for k in range(10):
        m = (pA >= bins[k]) & (pA < bins[k + 1] if k < 9 else pA <= 1)
        if m.sum():
            rel[k] += (pA[m].mean(), fB[:, m].mean(), m.sum())
rel /= NS
print('\nT1 held-out calibration (coin p from half A -> find rate in half B, %d random splits)' % NS)
for k in range(10):
    print('   p in [%.1f, %.1f): predicted %.3f  observed %.3f  (objects %d)' % (bins[k], bins[k + 1], rel[k, 0], rel[k, 1], rel[k, 2]))
print('   max |obs - pred| = %.3f' % np.abs(rel[:, 0] - rel[:, 1]).max())
OUT['T1'] = dict(pred=rel[:, 0].tolist(), obs=rel[:, 1].tolist(), n=rel[:, 2].tolist())


# ---- T2 pairwise disagreement observed vs model-predicted
def pred_dis(Pa, Pb): return (Pa * (1 - Pb) + Pb * (1 - Pa)).sum()
rows = []
allY = {('s', i): X[i] for i in range(len(names))}
allP = {}
for j, i in enumerate(H): allP[('s', i)] = P_h[j]
for j, i in enumerate(FZ): allP[('s', i)] = 1 / (1 + np.exp(-(a_fz[j] + b)))
for j in range(len(PV)):
    allY[('p', j)] = PV[j]; allP[('p', j)] = 1 / (1 + np.exp(-(a_pv[j] + b)))
keys = list(allP)
def ptype(k1, k2):
    t1 = 'pv' if k1[0] == 'p' else K[k1[1]]; t2 = 'pv' if k2[0] == 'p' else K[k2[1]]
    s = {t1, t2}
    if s == {'healthy'}: return 'same recipe (seed twins)' if REC[k1[1]] == REC[k2[1]] else 'different recipes'
    if s == {'healthy', 'frozen'}: return 'frozen encoder vs full fine-tune'
    if s == {'healthy', 'pv'}: return 'PV-RCNN vs SECOND'
    if s == {'pv'}: return 'PV-RCNN vs PV-RCNN'
    return None
for i1 in range(len(keys)):
    for i2 in range(i1 + 1, len(keys)):
        t = ptype(keys[i1], keys[i2])
        if t is None: continue
        y1, y2 = allY[keys[i1]], allY[keys[i2]]
        obs = (y1 != y2).sum(); pr = pred_dis(allP[keys[i1]], allP[keys[i2]])
        gained = (y1 > y2).sum(); lost = (y2 > y1).sum()
        rows.append((t, obs, pr, gained, lost))
types = ['same recipe (seed twins)', 'different recipes', 'frozen encoder vs full fine-tune', 'PV-RCNN vs SECOND', 'PV-RCNN vs PV-RCNN']
print('\nT2 pairwise disagreement: observed vs coin-model prediction (objects, all classes)')
T2 = {}
for t in types:
    r = np.array([x[1:] for x in rows if x[0] == t], np.float64)
    if not len(r): continue
    ratio = r[:, 0] / r[:, 1]
    net = np.abs(r[:, 2] - r[:, 3])
    print('   %-34s pairs %4d | observed %5.0f  predicted %5.0f | ratio %.3f (5-95%%: %.3f-%.3f) | gross flips %4.0f  net %3.0f' % (
        t, len(r), r[:, 0].mean(), r[:, 1].mean(), ratio.mean(), *np.percentile(ratio, [5, 95]), r[:, 0].mean(), net.mean()))
    sel = rng.choice(len(r), min(len(r), 400), replace=False)
    T2[t] = dict(n=len(r), obs=float(r[:, 0].mean()), pred=float(r[:, 1].mean()), ratio=float(ratio.mean()),
                 ratio_p5=float(np.percentile(ratio, 5)), ratio_p95=float(np.percentile(ratio, 95)),
                 gross=float(r[:, 0].mean()), net=float(net.mean()), sample=r[sel, :2].round(1).tolist())
OUT['T2'] = T2

# ---- T3 permutation test of recipe structure among healthy SECOND
Hi = list(H); HY = X[H]; HP = P_h
O = np.array([[(HY[i] != HY[j]).sum() for j in range(len(H))] for i in range(len(H))], np.float64)
Pm = np.array([[pred_dis(HP[i], HP[j]) for j in range(len(H))] for i in range(len(H))])
Rr = O / np.where(Pm > 0, Pm, 1)
recs = np.array([REC[i] for i in Hi]); iu = np.triu_indices(len(H), 1)
def stat(rl):
    same = (rl[:, None] == rl[None])[iu]
    return Rr[iu][same].mean() - Rr[iu][~same].mean(), same.sum()
obs_s, nsame = stat(recs)
null = np.array([stat(rng.permutation(recs))[0] for _ in range(2000)])
pval = (np.sum(null <= obs_s) + 1) / (len(null) + 1)
print('\nT3 recipe structure: mean ratio(same recipe) - mean ratio(different recipe) = %+.4f over %d twin pairs; '
      'permutation null %+.4f +/- %.4f; one-sided p = %.3f' % (obs_s, nsame, null.mean(), null.std(), pval))
OUT['T3'] = dict(diff=float(obs_s), n_twin_pairs=int(nsame), null_mean=float(null.mean()), null_sd=float(null.std()), p=float(pval))

# ---- T4 recall vs distance, every detector, vs coin-flip spread (simulate healthy detectors from the model)
DB = {0: [0, 10, 20, 30, 40, 50, 60, 70], 1: [0, 10, 20, 30, 40, 50], 2: [0, 10, 20, 30, 40, 50]}
T4 = {}
print('\nT4 recall by distance: spread across healthy SECOND detectors (observed sd) vs independent coin flips (simulated sd)')
for c in range(3):
    edges = DB[c]; T4[CL[c]] = dict(edges=edges, bins=[])
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (cls == c) & (meta[:, 1] >= lo) & (meta[:, 1] < hi)
        if m.sum() < 15: continue
        rec_h = X[H][:, m].mean(1); rec_fz = X[FZ][:, m].mean(1); rec_pv = PV[:, m].mean(1)
        sims = np.array([(rng.random(P_h[:, m].shape) < P_h[:, m]).mean(1) for _ in range(200)])  # 200 x nH
        sim_sd = sims.std(1, ddof=1).mean()
        # coin-only (no operating-point term): every detector uses the mean p_o
        p0 = X[H][:, m].mean(0)
        sims0 = (rng.random((200, len(H), m.sum())) < p0[None, None]).mean(2)
        sd0 = sims0.std(1, ddof=1).mean()
        T4[CL[c]]['bins'].append(dict(lo=lo, hi=hi, n=int(m.sum()), healthy=rec_h.round(4).tolist(), frozen=rec_fz.round(4).tolist(),
                                      pv=rec_pv.round(4).tolist(), obs_sd=float(rec_h.std(ddof=1)), sim_sd=float(sim_sd), coin_only_sd=float(sd0),
                                      mean=float(rec_h.mean())))
        print('   %-10s %2d-%2d m  n %4d | healthy recall %.3f, sd %.4f | model-simulated sd %.4f | pure coin (same p for all) sd %.4f | frozen %.3f | PV %.3f' % (
            CL[c], lo, hi, m.sum(), rec_h.mean(), rec_h.std(ddof=1), sim_sd, sd0, rec_fz.mean(), rec_pv.mean()))
OUT['T4'] = T4
print('\nT4b extra spread by distance: is a detector\'s residual recall (observed - model) shared by its seed twins?')
recH = np.array([REC[i] for i in H]); multi = [r for r in set(recH) if (recH == r).sum() >= 2]
keep = np.isin(recH, multi)
T4b = {}
for c in range(3):
    for bb in T4[CL[c]]['bins']:
        m = (cls == c) & (meta[:, 1] >= bb['lo']) & (meta[:, 1] < bb['hi'])
        res = X[H][:, m].mean(1) - P_h[:, m].mean(1)
        rr, lab = res[keep], recH[keep]
        def F(l):
            g = [rr[l == r] for r in multi]; gm = rr.mean()
            sb = sum(len(x) * (x.mean() - gm) ** 2 for x in g) / (len(g) - 1)
            sw = sum(((x - x.mean()) ** 2).sum() for x in g) / (len(rr) - len(g))
            return sb / sw
        f0 = F(lab); nul = np.array([F(rng.permutation(lab)) for _ in range(2000)])
        p = (np.sum(nul >= f0) + 1) / 2001
        sd_res = res.std(ddof=1)
        T4b['%s %d-%d' % (CL[c], bb['lo'], bb['hi'])] = dict(F=float(f0), p=float(p), resid_sd=float(sd_res))
        print('   %-10s %2d-%2d m: residual sd %.4f | between-recipe F %.2f, permutation p %.3f' % (CL[c], bb['lo'], bb['hi'], sd_res, f0, p))
OUT['T4b'] = T4b

# ---- p_o histogram (healthy), per class
OUT['hist'] = {CL[c]: np.histogram(X[H][:, cls == c].mean(0), bins=20, range=(0, 1))[0].tolist() for c in range(3)}
OUT['meta'] = dict(n_healthy=int(len(H)), n_frozen=int(len(FZ)), n_pv=int(len(PV)), n_objects=int(X.shape[1]),
                   healthy=[names[i] for i in H], frozen=[names[i] for i in FZ], pv=pv_names)
json.dump(OUT, open(D + '/proof.json', 'w'))
print('\nsaved', D + '/proof.json')
