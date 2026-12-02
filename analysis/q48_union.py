"""Union-vs-fusion test for the paper's Eq. (union) (queued 2026-11-28; see q48_union.md).
Seeds are independent training runs, so given an object, whether seed k finds it is independent of the other seeds BY DESIGN
(p_o = per-seed find probability for that method). What Eq. (union) does NOT guarantee is that the FUSED ensemble finds every
object some member finds: fuse() divides each cluster score by K, so a box from one member keeps 1/K of its score.
This script measures, per method (K = 8 seeds, s1-8; AD-L-JEPA also s9-16 and s17-24), on all objects and on contested objects:
  single   = mean find rate of the K members
  union    = share of objects found by at least one member (the ceiling Eq. (union) describes, realized on these members)
  fused    = share of objects the fused ensemble finds (same rule as members: matched score >= ensemble's own F1-optimal threshold)
  realized = (fused - single) / (union - single): share of the ceiling's extra recall the fusion actually delivers
  fused_not_union = objects the ensemble finds that no member finds (box averaging / threshold effects)
Definitions match q48_coin.py / q48_ens.py: fusion = kitti_ensemble.fuse(mode='avg', iou=0.55); found as above; contested = pooled
find rate over the 32-detector pool (4 methods x s1-8) in [5%, 95%]. 95% CIs: bootstrap over val frames.
Usage (devbox05):  python q48_union.py > q48_union.log   -> deep/q48_union.json      Self-test (no data): python q48_union.py --selftest"""
import argparse, json, os, sys
import numpy as np


def rates(Xm, xf, mask):
    """Xm: members x objects (0/1), xf: fused ensemble (0/1) per object, mask: objects to use."""
    Xm, xf = Xm[:, mask], xf[mask]; K = len(Xm); p = Xm.mean(0); anym = Xm.max(0)
    single, union, fused = p.mean(), anym.mean(), xf.mean()
    return dict(objects=int(mask.sum()), single=float(single), union=float(union), fused=float(fused),
                realized=float((fused - single) / (union - single)) if union > single else None,
                fused_not_union=int(((xf > 0) & (anym == 0)).sum()), union_not_fused=int(((xf == 0) & (anym > 0)).sum()))


def boot_ci(Xm, xf, mask, frames, nboot, rng, key):
    m = np.where(mask)[0]; uf, inv = np.unique(frames[m], return_inverse=True); vals = []
    for _ in range(nboot):
        pick = np.isin(inv, rng.integers(0, len(uf), len(uf)))     # frame resample (presence; duplicates ignored for speed)
        mm = np.zeros_like(mask); mm[m[pick]] = True
        v = rates(Xm, xf, mm)[key]
        if v is not None: vals.append(v)
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def selftest():
    rng = np.random.default_rng(0); no, K = 5000, 8
    p = rng.beta(0.6, 0.6, no); Xm = (rng.random((K, no)) < p).astype(float)
    full = Xm.max(0)                                                   # perfect fusion = union
    half = np.where(Xm.sum(0) >= 2, 1.0, 0.0)                          # fusion that needs 2 members
    allm = np.ones(no, bool)
    r1, r2 = rates(Xm, full, allm), rates(Xm, half, allm)
    print('perfect fusion realized %.3f (expect 1.000); needs-2 fusion realized %.3f (expect < 1)' % (r1['realized'], r2['realized']))
    assert abs(r1['realized'] - 1) < 1e-9 and r2['realized'] < 0.95
    print('selftest OK')


def main(nboot):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import kitti_ensemble as ke2
    from kitti_deep import extract, ap_r40, CLS
    SEC = '/mnt/sda1/up2093/adljepa-pristine/output/kitti_models/second/%s/eval/epoch_80/val/default/result.pkl'
    D = '/mnt/sda1/up2093/deep'; rng = np.random.default_rng(0); W = np.ones(len(ke2.gts), np.int64)
    GROUPS = {a: ['q48.%s_te_s%d' % (a, s) for s in range(1, 9)] for a in ('scratch', 'also', 'occmae')}
    GROUPS['adljepa'] = ['pristine.second.theirenv_ft_s%d' % s for s in range(1, 9)]
    GROUPS['adljepa_s9-16'] = ['pristine.second.theirenv_ft_s%d' % s for s in range(9, 17)]
    GROUPS['adljepa_s17-24'] = ['pristine.second.theirenv_ft_s%d' % s for s in range(17, 25)]
    for g in GROUPS.values():
        for k in g:
            if k not in ke2.RUNS: ke2.RUNS[k] = SEC % k.split('.')[-1]
            assert os.path.exists(ke2.RUNS[k]), k

    def f1_thr(e):
        b = e['brk']
        if len(b) == 0: return np.inf
        o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
        tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]

    def found(e):                                                      # same objects order for every detector (asserted below)
        return np.concatenate([e[c]['objs'][:, 2] >= f1_thr(e[c]) for c in CLS]).astype(float)

    EX, ref_objs = {}, None
    def ext(k, dts=None):
        if k not in EX:
            p = D + '/ext/%s.pkl' % k
            if dts is None and os.path.exists(p): import pickle; EX[k] = pickle.load(open(p, 'rb'))
            else: EX[k] = extract(ke2.gts, dts if dts is not None else ke2.load(k))
        return EX[k]

    names32 = [k for a in ('scratch', 'also', 'occmae', 'adljepa') for k in GROUPS[a]]
    X32 = np.array([found(ext(k)) for k in names32])
    ref = ext(names32[0])
    for k in list(EX):
        for c in CLS: assert np.array_equal(EX[k][c]['objs'][:, :2], ref[c]['objs'][:, :2]), (k, c)
    cls = np.concatenate([np.full(len(ref[c]['objs']), i) for i, c in enumerate(CLS)])
    frames = np.concatenate([ref[c]['objs'][:, 0] for c in CLS]).astype(np.int64)
    k_all = X32.mean(0); con = (k_all >= 0.05) & (k_all <= 0.95)
    OUT = dict(note=__doc__.split('\n')[0], nboot=nboot, groups=GROUPS, results={})
    for g, ks in GROUPS.items():
        Xm = np.array([found(ext(k)) for k in ks])
        fe = extract(ke2.gts, ke2.fuse(ks, mode='avg'))
        for c in CLS: assert np.array_equal(fe[c]['objs'][:, :2], ref[c]['objs'][:, :2]), (g, c)
        xf = found(fe); mAP = float(np.mean([ap_r40(fe[c], W) for c in CLS]))
        R = dict(fused_mAP=mAP)
        for lab, mask in [('all', np.ones(len(xf), bool)), ('contested', con)] + [('contested_' + c, con & (cls == i)) for i, c in enumerate(CLS)]:
            r = rates(Xm, xf, mask); r['realized_ci95'] = boot_ci(Xm, xf, mask, frames, nboot, rng, 'realized'); R[lab] = r
        OUT['results'][g] = R
        for lab in ('all', 'contested'):
            r = R[lab]
            print('%-16s %-9s single %.3f  union %.3f  fused %.3f  realized %.2f [%.2f, %.2f]  fused-not-union %d  union-not-fused %d' % (
                g, lab, r['single'], r['union'], r['fused'], r['realized'], *r['realized_ci95'], r['fused_not_union'], r['union_not_fused']), flush=True)
        print('%-16s fused mAP %.2f (should match q48_ens.json K8 for this group)' % (g, mAP), flush=True)
    json.dump(OUT, open(D + '/q48_union.json', 'w'), indent=1); print('wrote', D + '/q48_union.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nboot', type=int, default=1000); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(); selftest() if a.selftest else main(a.nboot)
