"""Why does a seed ensemble beat its members? False-positive and localization tests (queued 2026-11-28; see q48_mech.md).
Fusion = kitti_ensemble.fuse (BEV IoU 0.55):  'rescore' = summed member scores / K with the top member's box (score fusion only);
'avg' = same scores with the score-weighted average box (the paper's ensemble). avg - rescore isolates box averaging.
FP  decorrelation (why): for each member detection above that member's F1-optimal threshold, support = number of OTHER members with a
    same-class box at BEV IoU >= 0.55 (the fusion's clustering rule; any score). Label TP if its 3D IoU with a same-class GT box
    >= 0.7 (Car) / 0.5 (Ped, Cyc), else FP (approximation: no difficulty filter, no duplicate handling, DontCare not used).
    Prediction: FPs are mostly lone (support 0), TPs mostly supported -> fusion cuts lone FPs to 1/K of their score.
FP  payoff (where): interpolated precision at recall 0.1..0.9 per class, members (mean) vs rescore vs avg; plus each curve's max recall
    (a check on the miss channel: if max recall rises, part of the score-fusion gain is recall).
LOC payoff (where): per class, share of GT objects with a box at IoU >= threshold, Car near-miss share (best IoU 0.55-0.70), mean IoU of
    found boxes: members vs rescore vs avg.
AP decomposition per class: members (mean) -> rescore -> avg, for every 8-seed block. "Found" = matched score >= the detector's own
F1-optimal threshold (same as q48_coin.py / q48_union.py).
Blocks: <method>_s1-8, _s9-16, _s17-24 for scratch/also/occmae/adljepa; a block is skipped (and logged) if any result.pkl is missing.
Usage (devbox05): python q48_mech.py > q48_mech.log  -> deep/q48_mech.json     Self-test (no data): python q48_mech.py --selftest"""
import argparse, json, os, pickle, sys
import numpy as np

RECALLS = np.round(np.arange(0.1, 0.91, 0.1), 2)
MINOV = {'Car': 0.7, 'Pedestrian': 0.5, 'Cyclist': 0.5}


def pr_curve(e):
    """Exact PR points from extract() breakpoints: rows (score, frame, dtp, dfp, dfn); base = per-frame (tp, fp, fn) at t=+inf."""
    b = e['brk']; base = e['base'].sum(0)
    if len(b) == 0: return np.zeros(1), np.zeros(1)
    o = np.argsort(-b[:, 0], kind='stable'); cum = np.cumsum(b[o, 2:5], 0) + base
    tp, fp, fn = cum.T
    return tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)


def prec_at(prec, rec, recalls=RECALLS):
    """Interpolated precision: max precision at recall >= r (0 if r is never reached)."""
    return np.array([prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in recalls])


def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]


def support_counts(owner, keep, bev, K, iou=0.55, others_ok=None):
    """owner: member id of each box (all scores); keep: boxes to score (above own threshold); bev: box x box BEV IoU.
    Returns, for each kept box, the number of OTHER members with a box at BEV IoU >= iou.
    others_ok: optional mask; if given, only those boxes of other members count (e.g. above their own threshold)."""
    out = []
    for i in np.where(keep)[0]:
        others = {owner[j] for j in np.where(bev[i] >= iou)[0] if owner[j] != owner[i] and (others_ok is None or others_ok[j])}
        out.append(len(others))
    return np.array(out, np.int64)


def loc_stats(e, thr):
    o = e['objs']                                       # (frame, gt, matched score, matched IoU, max candidate IoU)
    best = o[:, 4]; found = o[:, 2] >= f1_thr(e)
    return dict(n=int(len(o)), share_box_at_thr=float((best >= thr).mean()), mean_matched_iou_found=float(o[found, 3].mean()) if found.any() else None,
                share_near_miss=float(((best >= 0.55) & (best < 0.70)).mean()))


def selftest():
    e = dict(brk=np.array([[0.9, 0, 1, 0, -1], [0.8, 0, 0, 1, 0], [0.7, 1, 1, 0, -1]], float), base=np.array([[0, 0, 2], [0, 0, 1]], float))
    p, r = pr_curve(e)
    assert np.allclose(p, [1, 0.5, 2 / 3]) and np.allclose(r, [1 / 3, 1 / 3, 2 / 3]), (p, r)
    pa = prec_at(p, r, np.array([0.3, 0.5, 0.9])); assert np.allclose(pa, [1, 2 / 3, 0]), pa
    # 3 members; boxes 0,1,2 overlap (members 0,1,2); box 3 (member 0) alone; box 4 (member 1) overlaps box 0 only
    owner = np.array([0, 1, 2, 0, 1]); bev = np.eye(5)
    for i, j in [(0, 1), (0, 2), (1, 2), (0, 4)]: bev[i, j] = bev[j, i] = 0.8
    s = support_counts(owner, np.array([1, 1, 1, 1, 0], bool), bev, 3)
    assert s.tolist() == [2, 2, 2, 0], s     # box 0: members 1 and 2 (box 4 is also member 1, counted once); box 3 lone
    s2 = support_counts(owner, np.array([1, 1, 1, 1, 0], bool), bev, 3, others_ok=np.array([1, 0, 1, 1, 1], bool))
    assert s2.tolist() == [2, 2, 1, 0], s2   # box 1 cannot support; box 0 still gets member 1 via box 4; box 2 loses member 1

    print('pr_curve/prec_at/support_counts OK'); print('selftest OK')


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    import kitti_ensemble as ke2
    from kitti_deep import extract, ap_r40, CLS
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    SEC = '/mnt/sda1/up2093/adljepa-pristine/output/kitti_models/second/%s/eval/epoch_80/val/default/result.pkl'
    D = '/mnt/sda1/up2093/deep'; W = np.ones(len(ke2.gts), np.int64)
    def names(m, lo, hi): return ['pristine.second.theirenv_ft_s%d' % s if m == 'adljepa' else 'q48.%s_te_s%d' % (m, s) for s in range(lo, hi + 1)]
    BLOCKS = {}
    for m in ('scratch', 'also', 'occmae', 'adljepa'):
        for lo, hi in ((1, 8), (9, 16), (17, 24)):
            ks = names(m, lo, hi); paths = [ke2.RUNS.get(k, SEC % k.split('.')[-1]) for k in ks]
            if all(os.path.exists(p) for p in paths):
                for k, p in zip(ks, paths): ke2.RUNS[k] = p
                BLOCKS['%s_s%d-%d' % (m, lo, hi)] = ks
            else: print('SKIP %s_s%d-%d (missing %d result.pkl)' % (m, lo, hi, sum(not os.path.exists(p) for p in paths)), flush=True)
    EX = {}
    def ext(k):
        if k not in EX:
            p = D + '/ext/%s.pkl' % k
            EX[k] = pickle.load(open(p, 'rb')) if os.path.exists(p) else extract(ke2.gts, ke2.load(k))
        return EX[k]
    GTB = []
    for inf in ke2.infos:
        a = inf['annos']; n = len(a['gt_boxes_lidar']); GTB.append((np.asarray(a['name'][:n]), np.asarray(a['gt_boxes_lidar'], np.float32)))

    def fp_support(ks):
        """Support histograms (0..K-1 other members) for member TPs and FPs above each member's own F1 threshold, per class."""
        R = [ke2.load(k) for k in ks]; K = len(R)
        thr = [{c: f1_thr(ext(k)[c]) for c in CLS} for k in ks]
        H = {c: dict(tp=np.zeros(K, np.int64), fp=np.zeros(K, np.int64), tp_thr=np.zeros(K, np.int64), fp_thr=np.zeros(K, np.int64)) for c in CLS}
        for f in range(len(ke2.gts)):
            gname, gbox = GTB[f]
            for c in CLS:
                own, box, sc = [], [], []
                for k, r in enumerate(R):
                    nm = np.asarray(r[f]['name'])
                    if nm.size == 0: continue                      # empty frame: numpy compares an empty float array to str as scalar False
                    m = nm.astype(str) == c
                    if m.any(): own += [k] * int(m.sum()); box.append(r[f]['boxes_lidar'][m]); sc += r[f]['score'][m].tolist()
                if not own: continue
                own = np.array(own); box = np.concatenate(box).astype(np.float32); sc = np.array(sc)
                keep = np.array([sc[i] >= thr[own[i]][c] for i in range(len(own))])
                if not keep.any(): continue
                bev = iou3d_nms_utils.boxes_bev_iou_cpu(torch.from_numpy(box), torch.from_numpy(box)).numpy()
                s = support_counts(own, keep, bev, K)
                s2 = support_counts(own, keep, bev, K, others_ok=keep)   # support only from other members' boxes above THEIR own F1 threshold
                g = gbox[gname == c]
                if len(g):
                    iou = iou3d_nms_utils.boxes_iou3d_gpu(torch.from_numpy(box[keep]).cuda(), torch.from_numpy(g).cuda()).cpu().numpy().max(1)
                    tp = iou >= MINOV[c]
                else: tp = np.zeros(int(keep.sum()), bool)
                H[c]['tp'] += np.bincount(s[tp], minlength=K)[:K]; H[c]['fp'] += np.bincount(s[~tp], minlength=K)[:K]
                H[c]['tp_thr'] += np.bincount(s2[tp], minlength=K)[:K]; H[c]['fp_thr'] += np.bincount(s2[~tp], minlength=K)[:K]
        out = {}
        for c in CLS:
            tp, fp = H[c]['tp'], H[c]['fp']
            out[c] = dict(tp_hist=tp.tolist(), fp_hist=fp.tolist(), fp_lone_share=float(fp[0] / max(fp.sum(), 1)), tp_lone_share=float(tp[0] / max(tp.sum(), 1)),
                          fp_mean_support=float((fp * np.arange(K)).sum() / max(fp.sum(), 1)), tp_mean_support=float((tp * np.arange(K)).sum() / max(tp.sum(), 1)))
            t2, f2 = H[c]['tp_thr'], H[c]['fp_thr']
            out[c].update(tp_hist_thr=t2.tolist(), fp_hist_thr=f2.tolist(), fp_lone_share_thr=float(f2[0] / max(f2.sum(), 1)), tp_lone_share_thr=float(t2[0] / max(t2.sum(), 1)),
                          fp_mean_support_thr=float((f2 * np.arange(K)).sum() / max(f2.sum(), 1)), tp_mean_support_thr=float((t2 * np.arange(K)).sum() / max(t2.sum(), 1)))
        return out

    OUT = dict(note=__doc__.split('\n')[0], recalls=RECALLS.tolist(), blocks=BLOCKS, ap={}, precision={}, max_recall={}, loc={}, fp_support={})
    for b, ks in BLOCKS.items():
        mem = [ext(k) for k in ks]
        fe = {mode: extract(ke2.gts, ke2.fuse(ks, mode=mode)) for mode in ('rescore', 'avg')}
        ap = {'members': {c: float(np.mean([ap_r40(e[c], W) for e in mem])) for c in CLS}}
        for mode in fe: ap[mode] = {c: float(ap_r40(fe[mode][c], W)) for c in CLS}
        for k in ap: ap[k]['mAP'] = float(np.mean([ap[k][c] for c in CLS]))
        OUT['ap'][b] = ap
        OUT['precision'][b] = {c: dict(members=np.mean([prec_at(*pr_curve(e[c])) for e in mem], 0).tolist(),
                                        rescore=prec_at(*pr_curve(fe['rescore'][c])).tolist(), avg=prec_at(*pr_curve(fe['avg'][c])).tolist()) for c in CLS}
        OUT['max_recall'][b] = {c: dict(members=float(np.mean([pr_curve(e[c])[1].max() for e in mem])), rescore=float(pr_curve(fe['rescore'][c])[1].max()),
                                         avg=float(pr_curve(fe['avg'][c])[1].max())) for c in CLS}
        OUT['loc'][b] = {c: dict(members={k2: float(np.mean([loc_stats(e[c], MINOV[c])[k2] or 0 for e in mem])) for k2 in ('share_box_at_thr', 'mean_matched_iou_found', 'share_near_miss')},
                                  rescore=loc_stats(fe['rescore'][c], MINOV[c]), avg=loc_stats(fe['avg'][c], MINOV[c])) for c in CLS}
        OUT['fp_support'][b] = fp_support(ks)
        a = OUT['ap'][b]
        print('%-16s AP mAP members %.2f -> rescore %.2f -> avg %.2f | Car %.2f/%.2f/%.2f Ped %.2f/%.2f/%.2f Cyc %.2f/%.2f/%.2f' % (
            b, a['members']['mAP'], a['rescore']['mAP'], a['avg']['mAP'], *[a[x][c] for c in CLS for x in ('members', 'rescore', 'avg')]), flush=True)
        for c in CLS:
            P = OUT['precision'][b][c]; L = OUT['loc'][b][c]; M = OUT['max_recall'][b][c]; S = OUT['fp_support'][b][c]
            print('   %-10s prec@R(0.3,0.5,0.7) members %s rescore %s avg %s | maxR %.3f/%.3f/%.3f' % (
                c, *[str(np.round(np.array(P[x])[[2, 4, 6]], 3)) for x in ('members', 'rescore', 'avg')], M['members'], M['rescore'], M['avg']), flush=True)
            print('   %-10s FP lone %.2f (mean support %.2f) vs TP lone %.2f (mean support %.2f) | box@thr %.3f/%.3f/%.3f near-miss %.3f/%.3f/%.3f IoU(found) %.3f/%.3f/%.3f' % (
                c, S['fp_lone_share'], S['fp_mean_support'], S['tp_lone_share'], S['tp_mean_support'],
                L['members']['share_box_at_thr'], L['rescore']['share_box_at_thr'], L['avg']['share_box_at_thr'],
                L['members']['share_near_miss'], L['rescore']['share_near_miss'], L['avg']['share_near_miss'],
                L['members']['mean_matched_iou_found'], L['rescore']['mean_matched_iou_found'] or 0, L['avg']['mean_matched_iou_found'] or 0), flush=True)
            print('   %-10s at-threshold support: FP lone %.2f (mean %.2f) vs TP lone %.2f (mean %.2f)' % (
                c, S['fp_lone_share_thr'], S['fp_mean_support_thr'], S['tp_lone_share_thr'], S['tp_mean_support_thr']), flush=True)
    json.dump(OUT, open(D + '/q48_mech.json', 'w'), indent=1); print('wrote', D + '/q48_mech.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); a = ap.parse_args()
    selftest() if a.selftest else main()
