"""q48 phase A ensembles (2026-11-21). Same fusion (kitti_ensemble.fuse, mode='avg', iou 0.55) and scoring
(kitti_deep.extract + ap_r40, moderate R40) as paper_ens.py. Per arm (scratch, ALSO, Occ-MAE, AD-L-JEPA s1-8):
K=8 ensemble of all 8 seeds; all 70 4-of-8 and 28 2-of-8 subsets; singles (K=1). AD-L-JEPA also gets s9-16, s17-24 K=8.
Writes q48_ens.json. Usage: python q48_ens.py > q48_ens.log"""
import itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitti_ensemble as ke2
from kitti_deep import extract, ap_r40, CLS
SEC = '/mnt/sda1/up2093/adljepa-pristine/output/kitti_models/second/%s/eval/epoch_80/val/default/result.pkl'
ARMS = {a: ['q48.%s_te_s%d' % (a, s) for s in range(1, 9)] for a in ('scratch', 'also', 'occmae')}
for a, ks in ARMS.items():
    for k in ks:
        ke2.RUNS[k] = SEC % k.split('.', 1)[1]; assert os.path.exists(ke2.RUNS[k]), k
ARMS['adljepa'] = ['pristine.second.theirenv_ft_s%d' % s for s in range(1, 9)]
EXTRA = {'adljepa_s9-16': ['pristine.second.theirenv_ft_s%d' % s for s in range(9, 17)],
         'adljepa_s17-24': ['pristine.second.theirenv_ft_s%d' % s for s in range(17, 25)]}
for g in list(ARMS.values()) + list(EXTRA.values()):
    for k in g: assert k in ke2.RUNS, k

def _init(q): os.environ['CUDA_VISIBLE_DEVICES'] = str(q.get())
def job(spec):
    tag, grp = spec
    dts = ke2.fuse(grp, mode='avg') if len(grp) > 1 else ke2.load(grp[0])
    e = extract(ke2.gts, dts); W = np.ones(len(ke2.gts), np.int64)
    aps = [ap_r40(e[c], W) for c in CLS]
    return tag, grp, float(np.mean(aps)), aps

if __name__ == '__main__':
    specs = []
    for a, ks in ARMS.items():
        for K in (1, 2, 4, 8):
            for c in itertools.combinations(range(8), K):
                specs.append(('%s|K%d|%s' % (a, K, ''.join(str(i + 1) for i in c)), [ks[i] for i in c]))
    for t, g in EXTRA.items(): specs.append(('%s|K8|all' % t, g))
    print('specs', len(specs), flush=True)
    import multiprocessing as mp
    ctx = mp.get_context('spawn'); q = ctx.Queue()
    for g in (0, 1, 2, 3): q.put(g)
    with ctx.Pool(4, initializer=_init, initargs=(q,)) as p: res = p.map(job, specs, chunksize=1)
    R = {t: dict(grp=g, mAP=m, aps=a) for t, g, m, a in res}
    S = {}
    for a in list(ARMS) + list(EXTRA):
        for K in (1, 2, 4, 8):
            v = np.array([r['mAP'] for t, r in R.items() if t.startswith(a + '|K%d|' % K)])
            if len(v): S['%s|K%d' % (a, K)] = dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                                   min=float(v.min()), max=float(v.max()))
            if len(v): print('%-16s K=%d n=%3d mean %.2f sd %s range %.2f-%.2f' % (a, K, len(v), v.mean(),
                             '%.2f' % v.std(ddof=1) if len(v) > 1 else '  - ', v.min(), v.max()), flush=True)
    for a in ARMS:
        r = R['%s|K8|12345678' % a]; print('K8 %-8s %.2f  Car %.2f Ped %.2f Cyc %.2f' % (a, r['mAP'], *r['aps']))
    json.dump(dict(runs=R, summary=S), open('q48_ens.json', 'w'), indent=1)
