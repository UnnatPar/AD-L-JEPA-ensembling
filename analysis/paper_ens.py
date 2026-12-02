"""Paper ensemble analyses (2026-11-07). CPU only, from existing val result.pkl files.

E1  selection robustness: ensembles of 8 recipes drawn at random from all healthy SECOND recipes (one random seed each)
    vs the 8-family ensembles used in the paper (71.39 / 71.48 / 71.72); leave-one-family-out of 8 families seed 1.
E2  coin model predicts the ensemble curve: K = 1..24 random detectors from the healthy pool. Coin model: detector d
    finds object o with prob p_o (fraction of healthy detectors finding it), independently. Ensemble finds o iff the
    fraction of members finding it >= tau. tau is fitted ONCE at K = 8; recall at every other K, and per-object find
    probability, are predictions. Observed: per-object found status of the fused ensemble (matched score >= its
    F1-optimal threshold, the same rule as for single detectors).
Usage: python paper_ens.py > paper_ens.log ; writes paper_ens.json"""
import glob, json, os, pickle, re, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitti_ensemble as ke2
from kitti_deep import extract, ap_r40, CLS
from paper_stats_lib import healthy, parse, f1_found

D = '/mnt/sda1/up2093/deep'
POOL, REC = healthy()                          # list of detector keys, {recipe: [keys]}
for k in POOL: assert k in ke2.RUNS, k
FAM = ['sigreg.second.scratch_s%d', 'pristine.second.theirenv_ft_s%d', 'variant.second.varft_s%d', 'variant.second.varsigft_s%d',
       'variant.second.varradialmy_s%d_ft_second', 'pristine.second.rmaefull_s%d_ft_second', 'variant.second.cw30_s%d_ft_second',
       'variant.second.segft_cw30_s%d_ft_second']

def _init(q):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(q.get())   # numba IoU kernel: one small context per GPU, set before first use

def job(spec):
    tag, grp = spec
    dts = ke2.fuse(grp, mode='avg'); e = extract(ke2.gts, dts)
    W = np.ones(len(ke2.gts), np.int64)
    aps = [ap_r40(e[c], W) for c in CLS]
    return tag, grp, float(np.mean(aps)), aps, f1_found(e)

if __name__ == '__main__':
    rng = np.random.default_rng(1)
    recs = sorted(REC)
    specs = []
    for i in range(60):
        rs = rng.choice(recs, 8, replace=False); specs.append(('rand8_%02d' % i, [str(rng.choice(REC[r])) for r in rs]))
    fam1 = [f % 1 for f in FAM]
    for j in range(8): specs.append(('loo_%d' % j, fam1[:j] + fam1[j + 1:]))
    for K in (2, 3, 4, 6, 8, 12, 16, 24):
        for i in range(6): specs.append(('curve_K%02d_%d' % (K, i), [str(x) for x in rng.choice(POOL, K, replace=False)]))
    import itertools
    TE = ['pristine.second.theirenv_ft_s%d' % s for s in range(1, 9)]
    for K in (2, 4, 8):
        for c in itertools.combinations(TE, K): specs.append(('te_K%d_%s' % (K, ''.join(x[-1] for x in c)), list(c)))
    import multiprocessing as mp
    ctx = mp.get_context('spawn'); q = ctx.Queue()
    for g in (0, 1, 2, 3): q.put(g)
    with ctx.Pool(4, initializer=_init, initargs=(q,)) as p: res = p.map(job, specs, chunksize=1)
    R = {t: dict(grp=g, mAP=m, aps=a) for t, g, m, a, _ in res}
    FOUND = {t: f for t, _, _, _, f in res}

    # ---- E1
    r8 = np.array([R[t]['mAP'] for t in R if t.startswith('rand8')])
    print('E1. random 8-recipe ensembles (n=%d): mean %.2f sd %.2f min %.2f max %.2f | paper 8-family: 71.39 / 71.48 / 71.72 '
          '-> percentile of 71.39: %.0f, of 70.97 (8 theirenv seeds): %.0f' % (len(r8), r8.mean(), r8.std(), r8.min(), r8.max(),
          (r8 < 71.39).mean() * 100, (r8 < 70.97).mean() * 100))
    for j in range(8): print('    leave out %-45s %.2f' % (FAM[j] % 1, R['loo_%d' % j]['mAP']))

    # ---- E1b single configuration (authors' ckpt, theirenv_ft): every subset of its 8 seeds at K = 2/4/8
    TEK = {}
    for K in (2, 4, 8):
        v = np.array([R[t]['mAP'] for t in R if t.startswith('te_K%d_' % K)]); TEK[K] = v.tolist()
        print('E1b. theirenv_ft, all %d subsets of K=%d: mean %.2f sd %.2f min %.2f max %.2f' % (len(v), K, v.mean(), v.std(ddof=1) if len(v) > 1 else 0, v.min(), v.max()))
    print('     (8 families seed 1/2/3: 71.39 / 71.48 / 71.72)')

    # ---- E2 coin prediction
    single = {k: f1_found(pickle.load(open(D + '/ext/%s.pkl' % k, 'rb'))) for k in POOL}
    X = np.array([single[k] for k in POOL], float); p_o = X.mean(0)
    W1 = np.ones(len(ke2.gts), np.int64)
    single_map = [np.mean([ap_r40(pickle.load(open(D + '/ext/%s.pkl' % k, 'rb'))[c], W1) for c in CLS]) for k in POOL]
    from scipy.stats import binom
    def pred(K, tau):     # P(Binom(K, p_o) >= ceil(tau*K)) per object
        m = np.ceil(tau * K - 1e-9); return 1 - binom.cdf(m - 1, K, p_o)
    obs = {K: np.mean([FOUND[t] for t in FOUND if t.startswith('curve_K%02d' % K)], 0) for K in (2, 3, 4, 6, 8, 12, 16, 24)}
    obs[1] = X.mean(0)
    taus = np.linspace(0.05, 0.95, 181)
    tau = taus[np.argmin([abs(pred(8, t).mean() - obs[8].mean()) for t in taus])]
    print('\nE2. coin model, tau fitted at K=8: %.3f' % tau)
    out = {}
    for K in sorted(obs):
        pr = pred(K, tau); ob = obs[K]
        mp = np.mean([R[t]['mAP'] for t in R if t.startswith('curve_K%02d' % K)]) if K > 1 else float(np.mean(single_map))
        print('    K=%2d  recall obs %.2f%%  pred %.2f%% | per-object corr %.3f | fused mAP %.2f' % (
            K, ob.mean() * 100, pr.mean() * 100, np.corrcoef(pr, ob)[0, 1] if pr.std() > 0 else np.nan, mp))
        out[K] = dict(obs=float(ob.mean()), pred=float(pr.mean()), mAP=float(mp))
    # ---- K-curve fit A - B/K on mean fused mAP (K=1 = mean single), and K=1 predicted from a fit without K=1
    Ks = np.array(sorted(out), float); mu = np.array([out[int(k)]['mAP'] for k in Ks])
    sdK = {int(K): float(np.std([R[t]['mAP'] for t in R if t.startswith('curve_K%02d' % K)], ddof=1)) if K > 1 else float(np.std(single_map, ddof=1)) for K in Ks}
    def fitAB(k, y):
        X_ = np.c_[np.ones_like(k), -1 / k]; (A_, B_), *_ = np.linalg.lstsq(X_, y, rcond=None)
        return A_, B_, 1 - ((y - X_ @ np.array([A_, B_])) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    A, B, r2 = fitAB(Ks, mu); A2, B2, r22 = fitAB(Ks[1:], mu[1:])
    print('\nK-curve: A %.2f B %.2f R2 %.3f | fit without K=1: A %.2f B %.2f R2 %.3f -> K=1 predicted %.2f (observed %.2f)' % (A, B, r2, A2, B2, r22, A2 - B2, mu[0]))
    for K in Ks: print('    K=%2d mean %.2f sd %.2f recall obs %.2f%%' % (K, out[int(K)]['mAP'], sdK[int(K)], out[int(K)]['obs'] * 100))
    KFIT = dict(A=A, B=B, r2=r2, A_noK1=A2, B_noK1=B2, r2_noK1=r22, K1_pred=A2 - B2, K1_obs=float(mu[0]), sd=sdK)
    json.dump(dict(theirenv_subsets=TEK, kfit=KFIT, R={t: dict(grp=v['grp'], mAP=v['mAP'], aps=v['aps']) for t, v in R.items()}, curve=out, tau=float(tau),
                   rand8=r8.tolist()), open(D + '/paper_ens.json', 'w'), indent=1, default=float)
