"""Three disjoint 8-seed ensembles per method (2026-11-28). Same fusion and scoring as q48_ens.py (kitti_ensemble.fuse
mode='avg', iou 0.55; kitti_deep.extract + ap_r40, moderate R40). Blocks s1-8 / s9-16 / s17-24 for scratch, ALSO, Occ-MAE
(q48 *_te_sN) and AD-L-JEPA (theirenv_ft_sN). Also scores every member (K=1) the same way. Writes q48_ens3.json.
Usage: python q48_ens3.py > q48_ens3.log"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitti_ensemble as ke2
from kitti_deep import extract, ap_r40, CLS
SEC = '/mnt/sda1/up2093/adljepa-pristine/output/kitti_models/second/%s/eval/epoch_80/val/default/result.pkl'
def name(m, s): return 'pristine.second.theirenv_ft_s%d' % s if m == 'adljepa' else 'q48.%s_te_s%d' % (m, s)
BLOCKS = {'%s|s%d-%d' % (m, lo, lo + 7): [name(m, s) for s in range(lo, lo + 8)] for m in ('scratch', 'also', 'occmae', 'adljepa') for lo in (1, 9, 17)}
for ks in BLOCKS.values():
    for k in ks:
        if k not in ke2.RUNS: ke2.RUNS[k] = SEC % k.split('.')[-1]
        assert os.path.exists(ke2.RUNS[k]), k

def _init(q): os.environ['CUDA_VISIBLE_DEVICES'] = str(q.get())
def job(spec):
    tag, grp = spec
    dts = ke2.fuse(grp, mode='avg') if len(grp) > 1 else ke2.load(grp[0])
    e = extract(ke2.gts, dts); W = np.ones(len(ke2.gts), np.int64)
    aps = [float(ap_r40(e[c], W)) for c in CLS]
    return tag, grp, float(np.mean(aps)), aps

if __name__ == '__main__':
    specs = [('%s|K8' % b, ks) for b, ks in BLOCKS.items()] + [('%s|K1|%s' % (b, k), [k]) for b, ks in BLOCKS.items() for k in ks]
    print('specs', len(specs), flush=True)
    import multiprocessing as mp
    ctx = mp.get_context('spawn'); q = ctx.Queue()
    for g in (0, 1, 2, 3): q.put(g)
    with ctx.Pool(4, initializer=_init, initargs=(q,)) as p: res = p.map(job, specs, chunksize=1)
    R = {t: dict(grp=g, mAP=m, aps=dict(zip(CLS, a))) for t, g, m, a in res}
    B = {}
    for b in BLOCKS:
        mem = [R[t]['mAP'] for t in R if t.startswith(b + '|K1|')]; e = R[b + '|K8']
        B[b] = dict(ens_mAP=e['mAP'], ens_aps=e['aps'], member_mean=float(np.mean(mem)), gain=float(e['mAP'] - np.mean(mem)),
                    member_perclass_mean={c: float(np.mean([R[t]['aps'][c] for t in R if t.startswith(b + '|K1|')])) for c in CLS})
        print('%-16s K8 %.2f (Car %.2f Ped %.2f Cyc %.2f) members %.2f gain %+.2f' % (b, e['mAP'], *e['aps'].values(), np.mean(mem), B[b]['gain']), flush=True)
    M = {}
    for m in ('scratch', 'also', 'occmae', 'adljepa'):
        v = np.array([B['%s|s%d-%d' % (m, lo, lo + 7)]['ens_mAP'] for lo in (1, 9, 17)])
        M[m] = dict(ens=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)))
        print('%-8s ensembles %s mean %.2f sd %.2f' % (m, np.round(v, 2), v.mean(), v.std(ddof=1)))
    pooled = float(np.sqrt(np.mean([M[m]['sd'] ** 2 for m in M]))); df = len(M) * 2
    S = dict(pooled_ens_sd=pooled, pooled_df=df, sd_diff_two_ensembles=pooled * np.sqrt(2), sd_diff_df=df)
    print('pooled ensemble sd %.3f (df %d); sd of difference of two independent 8-seed ensembles %.3f (df %d)' % (pooled, df, pooled * np.sqrt(2), df))
    json.dump(dict(note=__doc__.split('\n')[0], runs=R, blocks=B, methods=M, summary=S), open('q48_ens3.json', 'w'), indent=1)
