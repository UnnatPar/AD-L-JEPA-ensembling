"""Paper numbers not produced by paper_stats / proof / struct / paper_ens (2026-11-08). Writes paper_extra.json.
Every number the paper quotes that is not in another pipeline JSON comes from here (no hand-typed values).
 R   reproduction: theirenv_ft (authors' ckpt) mean/sd/range over all seeds present; expected best-of-3 (mu + 0.8463 sd)
     with its own sd and with the pooled seed sd (paper_stats S1); P(best of 3 >= 67.92); empirical best-of-3 over all
     triples; fused 8-seed ensembles (avg + rescore) for every disjoint 8-seed block present (s1-8, s9-16, s17-24).
 P   object pools from found.npz restricted to healthy SECOND (proof.py kind): always (>95%) / contested / never (<5%)
     per class; share of expected pairwise disagreement sum 2p(1-p) from 0.1 <= p_o < 0.9; contested Car misses whose
     best IoU is in [0.55, 0.70).
 D   pair disagreement (found-status, F1-optimal threshold) on the paper_stats pool: pretrained vs scratch, pretrained vs
     collapsed SSL encoder (g5), SIGReg vs non-SIGReg pretrained, and the different-configuration baseline.
 V   share of SECOND-never objects (healthy p_o < 5%) that PV-RCNN finds: mean PV find rate, and share found by > 50%
     of PV runs.
 K   draws per K in paper_ens.json (K-curve).
 S   kitti_deep_struct components: detector scores ~ code base + pretraining objective, two-way ANOVA, type II F, each
     factor's p by permuting its labels within strata of the other factor (5000 perms).
 A   variance audit three ways: full pool; theirenv subsampled to n=3 (all C(n,3) subsets; distribution of F, p, seed
     sd, configuration sd); every configuration with n > 3 subsampled to n=3 (2000 random balanced draws).
 E   §6 selection symmetry: 8-family member means for the selected sets 1-3 and the pre-specified NON-selected
     membership (alphabetically first configuration per class, ledger 2026-11-08), fused (avg) for sets 1-3.
Usage: python paper_extra.py > paper_extra.log   (GPU for fusion)"""
import itertools, json, os, pickle, re, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_deep import ap_r40, CLS
from paper_stats_lib import healthy, parse, f1_found
D = '/mnt/sda1/up2093/deep'; rng = np.random.default_rng(0); OUT = {}
ST = json.load(open(D + '/paper_stats.json')); POOLED_SD = ST['S1']['seed_sd']
KS, REC = healthy()
E = {k: pickle.load(open(D + '/ext/%s.pkl' % k, 'rb')) for k in KS}
W1 = np.ones(3769, np.int64)   # KITTI val frames
def mAP(e): return float(np.mean([ap_r40(e[c], W1) for c in CLS]))
M = {k: mAP(E[k]) for k in KS}
FD = {k: f1_found(E[k]) for k in KS}

# ---- R reproduction
TE = sorted(REC['pristine.second.theirenv_ft'], key=lambda k: int(k.rsplit('_s', 1)[1]))
x = np.array([M[k] for k in TE]); mu, sd = float(x.mean()), float(x.std(ddof=1))
R = dict(n=len(x), seeds=x.round(4).tolist(), mean=mu, sd=sd, range=[float(x.min()), float(x.max())], best_of_3={})
for lab, s in (('own_sd', sd), ('pooled_sd', POOLED_SD)):
    R['best_of_3'][lab] = dict(sd=s, expected=mu + 0.8463 * s, p_ge_67_92=float(1 - stats.norm.cdf((67.92 - mu) / s) ** 3))
tri = np.array([max(c) for c in itertools.combinations(x, 3)])
R['best_of_3']['empirical'] = dict(n_triples=len(tri), mean=float(tri.mean()), share_ge_67_92=float((tri >= 67.92).mean()), max=float(tri.max()))
import kitti_ensemble as ke
R['ens8_blocks'] = {}
for b in range(len(TE) // 8):
    blk = TE[8 * b:8 * b + 8]
    R['ens8_blocks']['s%d-%d' % (8 * b + 1, 8 * b + 8)] = dict(members=blk, member_mean=float(np.mean([M[k] for k in blk])),
        avg=ke.score(ke.fuse(blk, mode='avg')), rescore=ke.score(ke.fuse(blk, mode='rescore')))
OUT['R'] = R; print('R', json.dumps(R)[:600], flush=True)

# ---- P object pools (healthy only)
z = np.load(D + '/found.npz'); names = list(z['names'])
DUP = ('pristine.second.hzenv_ftfinal', 'pristine.second.hzenv_gpu0', 'pristine.second.pristine_ftfinal')
def kind(n):
    if n in DUP: return 'dup'
    if 'frozen' in n: return 'frozen'
    if any(b in n for b in ('ft200', 'ft1000', 'iso', 'anchor')): return 'degraded'
    return 'healthy'
H = [i for i, n in enumerate(names) if kind(n) == 'healthy']
P = dict(n_detectors=len(H), classes={})
allp = []
for c in CLS:
    F = z['found_' + c][H].astype(float); p = F.mean(0); allp.append(p); I = z['iou_' + c][H]
    d = dict(n=int(len(p)), always=float((p > 0.95).mean()), contested=float(((p >= 0.05) & (p <= 0.95)).mean()), never=float((p < 0.05).mean()))
    if c == 'Car':
        cont = (p >= 0.05) & (p <= 0.95); miss = (F[:, cont] == 0); iou = I[:, cont]
        d['contested_miss_box_iou_055_070'] = float(((iou >= 0.55) & (iou <= 0.70))[miss].mean())   # same interval as kitti_deep_analyze.py
        d['contested_miss_no_box_iou_lt_01'] = float((iou < 0.1)[miss].mean())
    P['classes'][c] = d
p = np.concatenate(allp); ed = 2 * p * (1 - p); m = (p >= 0.1) & (p < 0.9)
P['expected_disagreement_share_01_09'] = float(ed[m].sum() / ed.sum()); P['objects_share_01_09'] = float(m.mean())
OUT['P'] = P; print('P', json.dumps(P), flush=True)

# ---- D pair disagreement on the paper_stats pool
SIG = {'pristine.second.psigft', 'pristine.second.psiglj2ft', 'pristine.second.psigljft', 'pristine.second.psigplft',
       'sigreg.second.ftpp005', 'variant.second.mysigft', 'variant.second.varsigft'}
cfg = {k: parse(k)[0] for k in KS}
scr = [k for k in KS if cfg[k] == 'sigreg.second.scratch']; col = [k for k in KS if cfg[k] == 'sigreg.second.g5']
pre = [k for k in KS if k not in scr and k not in col]; sg = [k for k in pre if cfg[k] in SIG]; nsg = [k for k in pre if cfg[k] not in SIG]
def dis(a, b): return float((FD[a] != FD[b]).mean() * 100)
def cross(A, B): v = [dis(a, b) for a in A for b in B if a != b]; return dict(pairs=len(v), mean=float(np.mean(v)), sd=float(np.std(v)))
base = [dis(a, b) for a, b in itertools.combinations(pre, 2) if cfg[a] != cfg[b]]
OUT['D'] = {'pretrained vs scratch': cross(pre, scr), 'pretrained vs collapsed encoder (g5)': cross(pre, col),
            'SIGReg vs non-SIGReg (pretrained)': cross(sg, nsg),
            'different configuration, pretrained only (baseline)': dict(pairs=len(base), mean=float(np.mean(base)), sd=float(np.std(base))),
            'n': dict(pretrained=len(pre), scratch=len(scr), collapsed=len(col), sigreg=len(sg), non_sigreg=len(nsg))}
print('D', json.dumps(OUT['D']), flush=True)

# ---- V PV-RCNN on SECOND-never objects
import glob
pvf = sorted(glob.glob(D + '/ext/*pv_rcnn*.pkl')); V = dict(n_pv=len(pvf), classes={})
from paper_stats_lib import f1_thr
for ci, c in enumerate(CLS):
    pc = allp[ci]; never = pc < 0.05
    PF = np.array([pickle.load(open(f, 'rb'))[c]['objs'][:, 2] >= f1_thr(pickle.load(open(f, 'rb'))[c]) for f in pvf], float)
    V['classes'][c] = dict(n_never=int(never.sum()), pv_mean_find_rate=float(PF[:, never].mean()), share_found_by_majority_pv=float((PF[:, never].mean(0) > 0.5).mean()))
OUT['V'] = V; print('V', json.dumps(V), flush=True)

# ---- K draws per K
EN = json.load(open(D + '/paper_ens.json'))
OUT['K'] = {K: sum(1 for t in EN['R'] if t.startswith('curve_K%02d_' % K)) for K in (2, 3, 4, 6, 8, 12, 16, 24)}
OUT['K'][1] = len(KS); print('K', OUT['K'])

# ---- S struct components ~ code base + objective
SJ = json.load(open(D + '/struct_perclass.json'))
def objective(n):
    r = n.split('.', 2)[-1]
    if 'scratch' in r: return 'none (scratch)'
    if re.match(r'g5_', r): return 'collapsed SSL'
    if 'rmae' in r: return 'R-MAE'
    if 'segft' in r: return 'BEV segmentation'
    if 'radial' in r: return 'JEPA + radial masking'
    if 'sig' in r or 'ftpp' in r: return 'JEPA + SIGReg'
    if 'cw30' in r: return 'JEPA variant + reweighting'
    if 'var' in r or 'pubssl' in r: return 'JEPA zero-token variant'
    if any(t in r for t in ('theirenv', 'released', 'pristine_full', 'base_s', 'nest_c', 'their_ft', 'theirs_resume', 'newckpt')): return 'JEPA (AD-L-JEPA)'
    return None
dn = SJ['det_names']; cb = np.array([n.split('.')[0] for n in dn]); ob = np.array([objective(n) for n in dn], object)
keep = np.array([o is not None for o in ob]); cb, ob = cb[keep], ob[keep].astype(str)
def rss(y, *fs):
    X = np.column_stack([np.ones(len(y))] + [(f == l).astype(float) for f in fs for l in sorted(set(f))[1:]])
    b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b; return float(r @ r), X.shape[1]
def F2(y, A, B):   # type II F for A given B
    r_b, k_b = rss(y, B); r_ab, k_ab = rss(y, A, B)
    return ((r_b - r_ab) / max(k_ab - k_b, 1)) / (r_ab / (len(y) - k_ab)), k_ab - k_b
def perm_within(A, B):
    A2 = A.copy()
    for l in set(B): ix = np.nonzero(B == l)[0]; A2[ix] = A[rng.permutation(ix)]
    return A2
S_ = dict(n_detectors=int(keep.sum()), n_dropped=int((~keep).sum()), levels=dict(code_base=sorted(set(cb)), objective=sorted(set(ob))),
          crosstab={c: {o: int(((cb == c) & (ob == o)).sum()) for o in sorted(set(ob))} for c in sorted(set(cb))}, comps=[])
for k, sc in enumerate(SJ['scores']):
    y = np.array(sc)[keep]; row = dict(pc=k + 1, significant=k < SJ['nsig'])
    for lab, A, B in (('code_base', cb, ob), ('objective', ob, cb)):
        f0, df = F2(y, A, B)
        nul = np.array([F2(y, perm_within(A, B), B)[0] for _ in range(5000)])
        row[lab] = dict(F=float(f0), df=int(df), p=float((np.sum(nul >= f0 - 1e-12) + 1) / 5001))
    S_['comps'].append(row); print('S PC%d code base F %.2f p %.4f | objective F %.2f p %.4f' % (k + 1, row['code_base']['F'], row['code_base']['p'], row['objective']['F'], row['objective']['p']), flush=True)
OUT['S'] = S_

# ---- A variance audit
def anova(gs):
    N = sum(len(g) for g in gs); a = len(gs); gm = np.concatenate(gs).mean()
    ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in gs); ssw = sum(((g - g.mean()) ** 2).sum() for g in gs)
    msb, msw = ssb / (a - 1), ssw / (N - a); n0 = (N - sum(len(g) ** 2 for g in gs) / N) / (a - 1)
    s2r = max(0.0, (msb - msw) / n0); F = msb / msw
    return dict(F=F, p=float(1 - stats.f.cdf(F, a - 1, N - a)), seed_sd=float(np.sqrt(msw)), config_sd=float(np.sqrt(s2r)), icc=float(s2r / (s2r + msw)), df=[a - 1, N - a])
G = {r: np.array([M[k] for k in v]) for r, v in REC.items()}
def summ(rows): return {q: dict(median=float(np.median([r[q] for r in rows])), p5=float(np.percentile([r[q] for r in rows], 5)),
                                p95=float(np.percentile([r[q] for r in rows], 95))) for q in ('F', 'p', 'seed_sd', 'config_sd', 'icc')}
A_ = dict(full=anova(list(G.values())), n_per_config={r: len(v) for r, v in G.items()})
te = G['pristine.second.theirenv_ft']; rows = []
for c in itertools.combinations(range(len(te)), 3):
    gs = [v if r != 'pristine.second.theirenv_ft' else te[list(c)] for r, v in G.items()]; rows.append(anova(gs))
A_['theirenv_n3'] = dict(n_subsets=len(rows), **summ(rows))
rows = []
for _ in range(2000):
    gs = [v if len(v) <= 3 else rng.choice(v, 3, replace=False) for v in G.values()]; rows.append(anova(gs))
A_['balanced_n3'] = dict(n_draws=2000, **summ(rows))
OUT['A'] = A_; print('A', json.dumps(A_)[:900], flush=True)

# ---- E selection symmetry
SEL = ['sigreg.second.scratch_s%d', 'pristine.second.theirenv_ft_s%d', 'variant.second.varft_s%d', 'variant.second.varsigft_s%d',
       'variant.second.varradialmy_s%d_ft_second', 'pristine.second.rmaefull_s%d_ft_second', 'variant.second.cw30_s%d_ft_second',
       'variant.second.segft_cw30_s%d_ft_second']
NSEL = ['sigreg.second.scratch_s%d', 'pristine.second.pristine_full_s%d', 'variant.second.pubssl_varft_s%d', 'pristine.second.psigft_s%d',
        'pristine.second.adljradial_s%d_ft_second', 'pristine.second.rmaefull_s%d_ft_second', 'variant.second.cw30_s%d_ft_second',
        'variant.second.segft_cw30_s%d_ft_second']
E_ = {}
for lab, L in (('selected', SEL), ('non_selected', NSEL)):
    E_[lab] = {}
    for s in (1, 2, 3):
        mem = [f % s for f in L]; miss = [k for k in mem if k not in M]
        if miss: E_[lab]['set%d' % s] = dict(missing=miss); continue
        E_[lab]['set%d' % s] = dict(members=mem, member_mean=float(np.mean([M[k] for k in mem])), fused=ke.score(ke.fuse(mem, mode='avg')))
OUT['E'] = E_; print('E', json.dumps(E_)[:900], flush=True)

# ---- E2 ensemble sd: 3 disjoint 8-seed AD-L-JEPA ensembles vs the 3 selected 8-family ensembles (avg fusion)
a = [v['avg']['mAP'] for v in R['ens8_blocks'].values()]
b = [v['fused']['mAP'] for v in E_['selected'].values() if 'fused' in v]
E2 = dict(adljepa_blocks=a, fam8_sets=b, pred_sd_mean_of_8=POOLED_SD / np.sqrt(8),
          adljepa_member_means=[v['member_mean'] for v in R['ens8_blocks'].values()],
          fam8_member_means=[v['member_mean'] for v in E_['selected'].values() if 'member_mean' in v])
if len(a) >= 2 and len(b) >= 2:
    w = stats.ttest_ind(b, a, equal_var=False)
    z_ = np.array(b + a); n_ = len(b); obs = np.mean(b) - np.mean(a)
    perm = [np.mean(z_[list(c)]) - np.mean(np.delete(z_, list(c))) for c in itertools.combinations(range(len(z_)), n_)]
    E2.update(sd_adljepa=float(np.std(a, ddof=1)), sd_fam8=float(np.std(b, ddof=1)), diff=float(obs), welch_t=float(w.statistic),
              welch_p_two_sided=float(w.pvalue), exact_perm_p_one_sided=float(np.mean(np.array(perm) >= obs - 1e-12)))
OUT['E2'] = E2; print('E2', json.dumps(E2), flush=True)
json.dump(OUT, open(D + '/paper_extra.json', 'w'), indent=1, default=float)
print('saved paper_extra.json')
