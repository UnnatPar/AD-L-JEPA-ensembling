"""Paper statistics for the seed-noise / coin-flip claims (2026-11-07). Reads deep/ext/*.pkl (exact per-frame AP
decomposition, kitti_deep.py) and deep/found.npz is NOT used: found matrices are rebuilt here so new runs (KD) enter.

S1  recipes are within seed noise: one-way random-effects ANOVA over healthy SECOND recipes with >= 3 seeds
    (sigma_recipe vs sigma_seed, ICC, F test) + permutation test of the observed range of recipe means.
S2  pair deltas by pair type: |dmAP| and object-level disagreement for (a) same init, other FT seed, (b) same recipe,
    other SSL seed, (c) different recipe. Permutation test that (c) is not larger than (a)+(b).
S3  hierarchical bootstrap (seeds within arm x val drives) of arm-mean differences; one-sided exact permutation p over
    seeds; power: seeds per arm needed to detect delta at 80% power given sigma_seed and drive noise.
Usage: python paper_stats.py > paper_stats.log ; writes paper_stats.json"""
import glob, itertools, json, os, pickle, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_deep import ap_r40, CLS, gt_annos

D = '/mnt/sda1/up2093/deep'
rng = np.random.default_rng(0)
E = {os.path.basename(f)[:-4]: pickle.load(open(f, 'rb')) for f in sorted(glob.glob(D + '/ext/*.pkl'))}
infos, gts = gt_annos(); NF = len(gts); W1 = np.ones(NF, np.int64)
rand = [int(x) for x in open(D + '/train_rand.txt').read().strip().split(',')]
mapping = open(D + '/train_mapping.txt').read().strip().split('\n')
drive = np.array([mapping[rand[int(i['point_cloud']['lidar_idx'])] - 1].split()[1] for i in infos])
DRV = sorted(set(drive)); di = np.array([DRV.index(d) for d in drive])
def mAP(k, w=W1): return float(np.mean([ap_r40(E[k][c], w) for c in CLS]))
OUT = {}

# ---------------- recipe / init bookkeeping
BAD = ('frozen', 'ftctl', 'ft200', 'ft1000', 'kd8', 'kd0', 'kdpv', 'kdorig', 'paper_repro', 'sigreg_n', 'hzenv', 'ftfinal',
       'their_ft_final', 'theirs_resume', 'newckpt', 'ftpp001', 'ftpp01')
SAME_INIT_RECIPES = ('theirenv_ft', 'released', 'scratch')     # every seed starts from the same weights (or random)
def parse(k):
    a, arch, r = k.split('.', 2)
    m = re.match(r'nest_c(\d)_f(\d)', r)
    if m: return a + '.' + arch + '.base', 'c' + m.group(1)
    m = re.match(r'base_s(\d)$', r)
    if m and a == 'sigreg': return a + '.' + arch + '.base', 'c' + m.group(1)
    rec = re.sub(r'_s\d+', '', r); s = re.search(r'_s(\d+)', r)
    init = 'same' if any(x == rec for x in SAME_INIT_RECIPES) else ('s' + s.group(1) if s else k)
    return a + '.' + arch + '.' + rec, init
SEC = [k for k in E if '.second.' in k and not any(b in k for b in BAD)]
rec = {};
for k in SEC: rec.setdefault(parse(k)[0], []).append(k)
rec = {r: v for r, v in rec.items() if len(v) >= 3}
KS = sorted(k for v in rec.values() for k in v)
M = {k: mAP(k) for k in KS}
print('S0. %d healthy SECOND detectors in %d recipes (>= 3 seeds each)' % (len(KS), len(rec)))
for r, v in sorted(rec.items(), key=lambda x: -np.mean([M[k] for k in x[1]])):
    x = np.array([M[k] for k in v]); print('   %-44s n=%d mean %.2f sd %.2f best %.2f' % (r, len(x), x.mean(), x.std(ddof=1), x.max()))

# ---------------- S1 random-effects ANOVA + permutation of recipe-mean range
groups = [np.array([M[k] for k in v]) for v in rec.values()]
def anova(gs):
    N = sum(len(g) for g in gs); a = len(gs); gm = np.concatenate(gs).mean()
    ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in gs); ssw = sum(((g - g.mean()) ** 2).sum() for g in gs)
    msb, msw = ssb / (a - 1), ssw / (N - a); n0 = (N - sum(len(g) ** 2 for g in gs) / N) / (a - 1)
    s2r = max(0.0, (msb - msw) / n0); return msb, msw, msb / msw, s2r, msw, n0, a - 1, N - a
from scipy import stats
msb, msw, F, s2r, s2s, n0, d1, d2 = anova(groups)
p = 1 - stats.f.cdf(F, d1, d2)
allv = np.concatenate(groups); sizes = [len(g) for g in groups]
def rng_means(v):
    o, i = [], 0
    for s in sizes: o.append(v[i:i + s].mean()); i += s
    return max(o) - min(o)
obs_range = rng_means(allv); perm = np.array([rng_means(rng.permutation(allv)) for _ in range(20000)])
p_range = float((perm >= obs_range).mean())
# parametric bootstrap CI for sigma_recipe
bs = []
for _ in range(4000):
    gs = [rng.choice(g, len(g)) for g in [groups[j] for j in rng.integers(0, len(groups), len(groups))]]
    bs.append(np.sqrt(anova(gs)[3]))
print('\nS1. seed sd %.2f mAP; recipe sd %.2f (95%% boot CI %.2f-%.2f); ICC %.2f; F(%d,%d)=%.2f p=%.3f' % (
    np.sqrt(s2s), np.sqrt(s2r), *np.percentile(bs, [2.5, 97.5]), s2r / (s2r + s2s), d1, d2, F, p))
print('    range of recipe means %.2f; permutation p (shuffled recipe labels) = %.3f' % (obs_range, p_range))
OUT['S1'] = dict(seed_sd=float(np.sqrt(s2s)), recipe_sd=float(np.sqrt(s2r)), recipe_sd_ci=np.percentile(bs, [2.5, 97.5]).tolist(),
                 icc=float(s2r / (s2r + s2s)), F=float(F), df=[d1, d2], p=float(p), range=float(obs_range), p_range=p_range,
                 recipes={r: [M[k] for k in v] for r, v in rec.items()})

# ---------------- found matrices (F1-optimal threshold per detector and class, as kitti_deep_analyze.py)
def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]
def found(k): return np.concatenate([E[k][c]['objs'][:, 2] >= f1_thr(E[k][c]) for c in CLS])
FD = {k: found(k) for k in KS}

# ---------------- S2 pair types
def ptype(a, b):
    ra, ia = parse(a); rb, ib = parse(b)
    if ra != rb: return 'c different recipe'
    return 'a same init, other FT seed' if (ia == ib) else 'b same recipe, other SSL seed'
P = {}
for a, b in itertools.combinations(KS, 2):
    P.setdefault(ptype(a, b), []).append((abs(M[a] - M[b]), float((FD[a] != FD[b]).mean() * 100)))
print('\nS2. pair deltas by type (|dmAP|, object disagreement %)')
for t in sorted(P):
    x = np.array(P[t]); print('   %-32s pairs %4d | |dmAP| mean %.2f median %.2f p90 %.2f | disagree %.2f%% (sd %.2f)' % (
        t, len(x), x[:, 0].mean(), np.median(x[:, 0]), np.percentile(x[:, 0], 90), x[:, 1].mean(), x[:, 1].std()))
# permutation: shuffle recipe labels over detectors, statistic = mean |dmAP| (and disagreement) across vs within recipe
lab = np.array([parse(k)[0] for k in KS]); mv = np.array([M[k] for k in KS]); Fm = np.array([FD[k] for k in KS], float)
DIS = np.array([[(Fm[i] != Fm[j]).mean() * 100 for j in range(len(KS))] for i in range(len(KS))])
DM = np.abs(mv[:, None] - mv[None])
iu = np.triu_indices(len(KS), 1)
def stat(l):
    same = (l[:, None] == l[None])[iu]; return DM[iu][~same].mean() - DM[iu][same].mean(), DIS[iu][~same].mean() - DIS[iu][same].mean()
o = stat(lab); pr = np.array([stat(rng.permutation(lab)) for _ in range(5000)])
print('   across - within recipe: |dmAP| %+.3f (perm p %.3f) | disagreement %+.3f pts (perm p %.3f)' % (
    o[0], (pr[:, 0] >= o[0]).mean(), o[1], (pr[:, 1] >= o[1]).mean()))
OUT['S2'] = dict(types={t: dict(n=len(x), dmap_mean=float(np.mean([y[0] for y in x])), dis_mean=float(np.mean([y[1] for y in x])),
                                dmap=[y[0] for y in x]) for t, x in P.items()},
                 across_minus_within=dict(dmap=o[0], dmap_p=float((pr[:, 0] >= o[0]).mean()), dis=o[1], dis_p=float((pr[:, 1] >= o[1]).mean())))

# ---------------- S3 arm comparisons: hierarchical bootstrap, exact permutation, power
ARMS = {'AD-L-JEPA (original recipe)': sorted(rec.get('pristine.second.theirenv_ft', [])),
        'released ckpt, our code': sorted(rec.get('sigreg.second.released', [])),
        'zero-token variant (varft)': sorted(rec.get('variant.second.varft', [])),
        # q39-q42: varft student (kept for reference)
        'KD loss off (control)': sorted(k for k in E if 'kd0_s' in k), 'KD 8-family teacher': sorted(k for k in E if 'kd8_s' in k),
        'KD PV-RCNN teacher': sorted(k for k in E if 'kdpv_s' in k), 'KD same-recipe teacher': sorted(k for k in E if 'kdorig_s' in k),
        # q44: released AD-L-JEPA student
        'rel: KD loss off (control)': sorted(k for k in E if 'kd0_rel_s' in k), 'rel: KD 8-family teacher': sorted(k for k in E if 'kd8_rel_s' in k),
        'rel: KD PV-RCNN teacher': sorted(k for k in E if 'kdpv_rel_s' in k), 'rel: KD same-recipe teacher': sorted(k for k in E if 'kdorig_rel_s' in k)}
ARMS = {a: v for a, v in ARMS.items() if v}
for v in ARMS.values():
    for k in v: M.setdefault(k, mAP(k))
def boot_diff(A, B, nb=2000):
    out = []
    for _ in range(nb):
        cnt = np.bincount(rng.integers(0, len(DRV), len(DRV)), minlength=len(DRV)); w = cnt[di]
        a = rng.choice(A, len(A)); b = rng.choice(B, len(B))
        out.append(np.mean([mAP(k, w) for k in a]) - np.mean([mAP(k, w) for k in b]))
    return np.array(out)
def perm_p(x, y):   # exact one-sided: P(mean diff >= observed) over all relabelings
    z = np.array(x + y); n = len(x); obs = np.mean(x) - np.mean(y); c = t = 0
    for idx in itertools.combinations(range(len(z)), n):
        m = np.zeros(len(z), bool); m[list(idx)] = True; t += 1; c += (z[m].mean() - z[~m].mean()) >= obs - 1e-12
    return c / t
print('\nS3. arms (mAP per seed; per class Car/Ped/Cyc means)')
OUT['arms'] = {}
for a, v in ARMS.items():
    pc = np.array([[ap_r40(E[k][c], W1) for c in CLS] for k in v])
    print('   %-30s %s mean %.2f sd %.2f | per class %s' % (a, ' '.join('%.2f' % M[k] for k in v), np.mean([M[k] for k in v]),
          np.std([M[k] for k in v], ddof=1) if len(v) > 1 else 0, ' / '.join('%.2f' % x for x in pc.mean(0))))
    OUT['arms'][a] = dict(keys=v, mAP=[M[k] for k in v], per_class=pc.tolist())
CMP = [('KD 8-family teacher', 'KD loss off (control)'), ('KD 8-family teacher', 'AD-L-JEPA (original recipe)'),
       ('KD 8-family teacher', 'zero-token variant (varft)'), ('AD-L-JEPA (original recipe)', 'zero-token variant (varft)'),
       ('AD-L-JEPA (original recipe)', 'released ckpt, our code')]
for a in ('rel: KD PV-RCNN teacher', 'rel: KD 8-family teacher', 'rel: KD same-recipe teacher', 'rel: KD loss off (control)'):
    CMP += [(a, 'released ckpt, our code'), (a, 'AD-L-JEPA (original recipe)')]
    if a != 'rel: KD loss off (control)': CMP.append((a, 'rel: KD loss off (control)'))
OUT['S3'] = {}
for a, b in CMP:
    if a not in ARMS or b not in ARMS: continue
    x = [M[k] for k in ARMS[a]]; y = [M[k] for k in ARMS[b]]
    d = boot_diff(ARMS[a], ARMS[b], 1000); pp = perm_p(x, y); w = stats.ttest_ind(x, y, equal_var=False)
    print('   %-26s - %-28s d %+.2f | boot 95%% CI %+.2f..%+.2f, P(d<=0) %.3f | exact perm p %.3f | Welch t %.2f' % (
        a, b, np.mean(x) - np.mean(y), *np.percentile(d, [2.5, 97.5]), (d <= 0).mean(), pp, w.statistic))
    OUT['S3'][a + ' vs ' + b] = dict(d=float(np.mean(x) - np.mean(y)), ci=np.percentile(d, [2.5, 97.5]).tolist(), p_boot=float((d <= 0).mean()),
                                    p_perm=pp, welch_t=float(w.statistic))
# power: var of an arm-mean difference = 2 sigma_seed^2 / n + drive-noise of a seed-averaged difference (measured on
# the two 3-seed arms with the most seeds, scaled as sampled); report n for delta 0.5 / 1.0 at alpha .05 one-sided, 80%
s = np.sqrt(s2s); A0, B0 = ARMS.get('AD-L-JEPA (original recipe)', []), ARMS.get('zero-token variant (varft)', [])
dn = []
for _ in range(300):
    cnt = np.bincount(rng.integers(0, len(DRV), len(DRV)), minlength=len(DRV)); w = cnt[di]
    dn.append(np.mean([mAP(k, w) for k in A0]) - np.mean([mAP(k, w) for k in B0]))
sd_drive = float(np.std(dn))
print('\n   power: seed sd %.2f, drive-noise sd of a seed-averaged difference %.2f' % (s, sd_drive))
OUT['power'] = dict(seed_sd=float(s), drive_sd=sd_drive, n={})
for delta in (0.3, 0.5, 0.75, 1.0):
    for n in range(1, 41):
        se = np.sqrt(2 * s ** 2 / n + sd_drive ** 2)
        if delta / se >= 1.645 + 0.842: break
    else: n = None
    print('   delta %.2f mAP -> %s seeds per arm' % (delta, n if n else '> 40 (drive noise floor)')); OUT['power']['n'][str(delta)] = n
json.dump(OUT, open(D + '/paper_stats.json', 'w'), indent=1, default=float)
