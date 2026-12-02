"""What does a real gain look like? PV-RCNN (+~3 Car AP over SECOND) found rates per SECOND-defined object pool,
and whether its extra finds come from box precision (SECOND had a box at IoU just under the threshold)."""
import glob, os, pickle, numpy as np
D = '/mnt/sda1/up2093/deep'
z = np.load(D + '/found.npz'); names = list(z['names'])
bad = ('frozen', 'ft200', 'ft1000', 'iso', 'anchor')
ok = [i for i, n in enumerate(names) if not any(b in n for b in bad)]
def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]
pv = sorted(glob.glob(D + '/ext/*pv_rcnn*.pkl'))
MO = {'Car': 0.7, 'Pedestrian': 0.5, 'Cyclist': 0.5}
for c in ('Car', 'Pedestrian', 'Cyclist'):
    F = z['found_' + c][ok]; I = z['iou_' + c][ok]; p = F.mean(0)
    pools = {'never': p < 0.05, 'contested': (p >= 0.05) & (p <= 0.95), 'always': p > 0.95}
    PF = []
    for f in pv:
        e = pickle.load(open(f, 'rb'))[c]; t = f1_thr(e); PF.append(e['objs'][:, 2] >= t)
    PF = np.array(PF, float); pp = PF.mean(0)
    print('%s: SECOND mean recall %.1f%%, PV-RCNN (n=%d) %.1f%%' % (c, 100 * F.mean(), len(pv), 100 * PF.mean()))
    for k, v in pools.items():
        print('   SECOND-%-9s n %4d: SECOND finds %5.1f%%  PV-RCNN finds %5.1f%%' % (k, v.sum(), 100 * p[v].mean(), 100 * pp[v].mean()))
    # objects PV-RCNN finds (>50% of PV runs) but SECOND mostly misses (p < 0.5): what did SECOND have there?
    gain = (pp > 0.5) & (p < 0.5)
    if gain.sum():
        bi = np.median(I[:, gain], 0)  # median over SECOND detectors of best IoU of any same-class det
        print('   PV-RCNN gains (PV>50%%, SECOND<50%%): %d objects; SECOND median best IoU there: >= %.2f-0.15 (box just short) %.0f%%, < 0.1 (no box) %.0f%%' % (
            gain.sum(), MO[c], 100 * ((bi >= MO[c] - 0.15) & (bi < MO[c])).mean(), 100 * (bi < 0.1).mean()))
