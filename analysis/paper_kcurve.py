"""Matched ensemble-size curves (2026-11-08, plan E2). Three pools of 24 detectors, the same draw scheme for each:
  adljepa  theirenv_ft s1-s24 (authors' ckpt, one configuration)
  fam8     the 8 selected families x seeds 1-3 (paper's 8-family detectors)
  full     the full healthy pool, a fresh random subsample of 24 per permutation
R = 10 random permutations of the pool; each permutation is cut into floor(24/K) disjoint draws of size K, for
K in {1, 2, 3, 4, 6, 8, 12, 24}. So every pool gets the same number of draws per K (10 * floor(24/K)), and draws within
a permutation are disjoint. Fusion: avg mode (as all ensemble claims). Fit A - B/K per pool; sd across draws per K.
Usage: python paper_kcurve.py > paper_kcurve.log ; writes paper_kcurve.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_stats_lib import healthy
D = '/mnt/sda1/up2093/deep'; KG = (1, 2, 3, 4, 6, 8, 12, 24); NPERM = 10
SEL = ['sigreg.second.scratch_s%d', 'pristine.second.theirenv_ft_s%d', 'variant.second.varft_s%d', 'variant.second.varsigft_s%d',
       'variant.second.varradialmy_s%d_ft_second', 'pristine.second.rmaefull_s%d_ft_second', 'variant.second.cw30_s%d_ft_second',
       'variant.second.segft_cw30_s%d_ft_second']

def _init(q):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(q.get())

def job(spec):
    import kitti_ensemble as ke
    tag, grp = spec
    if len(grp) == 1: return tag, grp, ke.score(ke.load(grp[0]))['mAP']
    return tag, grp, ke.score(ke.fuse(grp, mode='avg'))['mAP']

if __name__ == '__main__':
    POOL, REC = healthy(); rng = np.random.default_rng(7)
    pools = dict(adljepa=['pristine.second.theirenv_ft_s%d' % s for s in range(1, 25)], fam8=[f % s for f in SEL for s in (1, 2, 3)])
    for p, v in pools.items():
        miss = [k for k in v if k not in POOL]; assert not miss, (p, miss)
    specs = []
    for name in ('adljepa', 'fam8', 'full'):
        for r in range(NPERM):
            base = pools[name] if name != 'full' else list(rng.choice(POOL, 24, replace=False))
            perm = [str(x) for x in rng.permutation(base)]
            for K in KG:
                for j in range(24 // K): specs.append(('%s|r%d|K%d|%d' % (name, r, K, j), perm[j * K:(j + 1) * K]))
    print('fusions/scores: %d' % len(specs), flush=True)
    import multiprocessing as mp
    ctx = mp.get_context('spawn'); q = ctx.Queue()
    for g in (0, 1, 2, 3): q.put(g)
    with ctx.Pool(4, initializer=_init, initargs=(q,)) as pl: res = pl.map(job, specs, chunksize=1)
    OUT = dict(K=list(KG), n_perm=NPERM, draws_per_K={K: NPERM * (24 // K) for K in KG}, pools={})
    for name in ('adljepa', 'fam8', 'full'):
        mu, sd, vals = [], [], {}
        for K in KG:
            v = [m for t, g, m in res if t.startswith(name + '|') and t.split('|')[2] == 'K%d' % K]; vals[K] = v
            mu.append(float(np.mean(v))); sd.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        k = np.array(KG, float); X = np.c_[np.ones_like(k), -1 / k]; (A, B), *_ = np.linalg.lstsq(X, np.array(mu), rcond=None)
        r2 = 1 - ((np.array(mu) - X @ np.array([A, B])) ** 2).sum() / ((np.array(mu) - np.mean(mu)) ** 2).sum()
        OUT['pools'][name] = dict(mean=mu, sd=sd, A=float(A), B=float(B), r2=float(r2), values={str(K): v for K, v in vals.items()})
        print('%-8s ' % name + ' '.join('K%d %.2f+-%.2f' % (K, m, s) for K, m, s in zip(KG, mu, sd)) + ' | A %.2f B %.2f R2 %.3f' % (A, B, r2), flush=True)
    json.dump(OUT, open(D + '/paper_kcurve.json', 'w'), indent=1)
