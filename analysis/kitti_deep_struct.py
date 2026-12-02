"""Structure in the coin flips? (1) residual low-rank structure beyond the Rasch model, vs a parametric null;
(2) what the significant components mean (object loadings vs distance / points / class / occlusion / box IoU;
detector scores vs recipe, seed twins); (3) what sets an object's coin b_o (regression on object properties)."""
import json, re
import numpy as np
D = '/mnt/sda1/up2093/deep'
rng = np.random.default_rng(1)
CL = ['Car', 'Pedestrian', 'Cyclist']; MO = [0.7, 0.5, 0.5]
z = np.load(D + '/found.npz'); names = list(z['names'])
X = np.concatenate([z['found_' + c] for c in CL], 1).astype(float)
I = np.concatenate([z['iou_' + c] for c in CL], 1)
cls = np.concatenate([np.full(z['found_' + c].shape[1], i) for i, c in enumerate(CL)])
meta = np.concatenate([z['meta_' + c] for c in CL], 0)  # pts, dist, occ, trunc, h2d
bad = ('frozen', 'ft200', 'ft1000', 'iso', 'anchor')
DUP = ('pristine.second.hzenv_ftfinal', 'pristine.second.hzenv_gpu0', 'pristine.second.pristine_ftfinal')
LINEAGE = ('sigreg.second.their_ft_final', 'sigreg.second.theirs_resume80', 'pristine.second.newckpt_adjepa')
H = [i for i, n in enumerate(names) if not any(b in n for b in bad) and n not in DUP]
def recipe(n):
    if n in LINEAGE: return 'authors_ft_lineage'
    r = n.split('.', 2)[-1]; r = re.sub(r'nest_c\d_f\d', 'base_s', r); return n.split('.')[0] + '.' + re.sub(r'_s\d', '', r)
REC = np.array([recipe(names[i]) for i in H])
Y = X[H]
OH = np.eye(3)[cls]  # objects x 3
def fit(Y, iters=80, lam=0.05):
    a = np.zeros((len(Y), 3)); b = np.zeros(Y.shape[1])   # per-class detector permissiveness
    for _ in range(iters):
        P = 1 / (1 + np.exp(-(a[:, cls] + b))); b += ((Y - P).sum(0) - lam * b) / ((P * (1 - P)).sum(0) + lam)
        P = 1 / (1 + np.exp(-(a[:, cls] + b))); a += ((Y - P) @ OH) / ((P * (1 - P)) @ OH)
    return a, b
a, b = fit(Y); P = 1 / (1 + np.exp(-(a[:, cls] + b)))
pbar = Y.mean(0); cont = (pbar > 0.02) & (pbar < 0.98)
print('healthy detectors %d, contested objects (2-98%%) %d' % (len(H), cont.sum()))
def resid(Yx, Px): return (Yx - Px) / np.sqrt(Px * (1 - Px))
Rm = resid(Y[:, cont], P[:, cont]); Rm -= Rm.mean(0)
sv = np.linalg.svd(Rm, compute_uv=False); ev = sv ** 2 / (sv ** 2).sum()
null = []
for _ in range(20):
    Ys = (rng.random(P.shape) < P).astype(float)
    a2, b2 = fit(Ys); P2 = 1 / (1 + np.exp(-(a2[:, cls] + b2)))
    R2 = resid(Ys[:, cont], P2[:, cont]); R2 -= R2.mean(0)
    s2 = np.linalg.svd(R2, compute_uv=False); null.append(s2 ** 2 / (s2 ** 2).sum())
null = np.array(null)
print('\n(1) residual variance share of top components: observed vs null (Bernoulli draws from the fitted model, refit), 20 sims')
nsig = 0
for k in range(8):
    sig = ev[k] > null[:, k].max()
    nsig += sig and nsig == k
    print('   PC%d  observed %.4f  null mean %.4f max %.4f  %s' % (k + 1, ev[k], null[:, k].mean(), null[:, k].max(), 'SIGNIFICANT' if sig else ''))
tot_struct = sum(ev[k] - null[:, k].mean() for k in range(nsig))
print('   significant components: %d; structured share of residual variance above null: %.1f%%' % (nsig, 100 * tot_struct))
U, S, Vt = np.linalg.svd(Rm, full_matrices=False)
mc = meta[cont]; cc = cls[cont]; ic = np.median(I[H][:, cont], 0)
near_thr = np.array([(ic[j] >= MO[cc[j]] - 0.15) & (ic[j] < MO[cc[j]] + 0.1) for j in range(len(cc))], float)
feat = {'log points': np.log1p(mc[:, 0]), 'distance': mc[:, 1], 'occluded': mc[:, 2], 'truncated': mc[:, 3], '2D height': mc[:, 4],
        'is Car': (cc == 0).astype(float), 'is Ped': (cc == 1).astype(float), 'is Cyc': (cc == 2).astype(float),
        'box IoU near threshold': near_thr}
OUT = dict(ev=ev[:8].tolist(), null_mean=null[:, :8].mean(0).tolist(), null_max=null[:, :8].max(0).tolist(), nsig=int(nsig), comps=[])
print('\n(2) what the significant components are')
for k in range(max(nsig, 2)):
    v = Vt[k]; u = U[:, k] * S[k]
    cors = {f: float(np.corrcoef(v, x)[0, 1]) for f, x in feat.items()}
    top = sorted(cors.items(), key=lambda t: -abs(t[1]))[:4]
    # detector scores: shared by seed twins? one-way ANOVA F with permutation p over recipes with >= 2 members
    multi = [r for r in set(REC) if (REC == r).sum() >= 2]; keep = np.isin(REC, multi); uu, ll = u[keep], REC[keep]
    def F(l):
        g = [uu[l == r] for r in multi]; gm = uu.mean()
        return (sum(len(x) * (x.mean() - gm) ** 2 for x in g) / (len(g) - 1)) / (sum(((x - x.mean()) ** 2).sum() for x in g) / (len(uu) - len(g)))
    f0 = F(ll); nul = np.array([F(rng.permutation(ll)) for _ in range(2000)]); pv = (np.sum(nul >= f0) + 1) / 2001
    hi_ = [names[H[i]] for i in np.argsort(-u)[:3]]; lo_ = [names[H[i]] for i in np.argsort(u)[:3]]
    print('   PC%d (%.2f%% of residual var): object loadings correlate with %s' % (k + 1, 100 * ev[k], ', '.join('%s %+.2f' % t for t in top)))
    print('        detector scores: recipe F %.2f, permutation p %.3f | high: %s | low: %s' % (f0, pv, hi_, lo_))
    OUT['comps'].append(dict(ev=float(ev[k]), cors=cors, recipe_F=float(f0), recipe_p=float(pv), high=hi_, low=lo_))
OUT['note'] = 'per-class detector permissiveness'
# detector scores on every reported component, for the code-base x objective ANOVA in paper_extra.py (2026-11-08)
OUT['det_names'] = [names[i] for i in H]; OUT['scores'] = [(U[:, k] * S[k]).tolist() for k in range(max(nsig, 2))]
# (3) what sets the coin
print('\n(3) what sets an object\'s coin b_o (linear regression, all objects, b clipped to [-6, 6])')
bb = np.clip(b, -6, 6)
for c in range(3):
    m = cls == c
    F_ = np.c_[np.ones(m.sum()), np.log1p(meta[m, 0]), meta[m, 1], meta[m, 2], meta[m, 3] > 0.15, np.log(meta[m, 4] + 1)]
    coef, *_ = np.linalg.lstsq(F_, bb[m], rcond=None); pr = F_ @ coef
    r2 = 1 - ((bb[m] - pr) ** 2).sum() / ((bb[m] - bb[m].mean()) ** 2).sum()
    r2p = []
    for j, nm in enumerate(['log points', 'distance', 'occlusion', 'truncated', 'log 2D height']):
        G = np.c_[np.ones(m.sum()), F_[:, j + 1]]; cf, *_ = np.linalg.lstsq(G, bb[m], rcond=None)
        r2p.append((nm, 1 - ((bb[m] - G @ cf) ** 2).sum() / ((bb[m] - bb[m].mean()) ** 2).sum()))
    print('   %-10s R^2 all features %.2f | alone: %s' % (CL[c], r2, ', '.join('%s %.2f' % t for t in r2p)))
    OUT.setdefault('coinR2', {})[CL[c]] = dict(all=float(r2), alone=dict(r2p))
json.dump(OUT, open(D + '/struct_perclass.json', 'w'), indent=1)
