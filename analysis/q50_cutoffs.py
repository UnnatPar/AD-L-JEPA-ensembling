"""Item 6 (2026-11-30): sensitivity of the contested-object share to (a) the contested cutoffs and (b) the 'found' threshold rule.
Pool = the paper's n24 pool: scratch / ALSO / Occ-MAE q48 *_te_s1-24 + AD-L-JEPA theirenv_ft_s1-24 = 96 SECOND detectors.
Inputs: deep/ext/<key>.pkl per-object extracts (official matcher; same files q48_coin.py uses). Pure numpy, CPU.
Baseline (must reproduce q48_coin_n24.json): found = matched score >= detector's own F1-optimal threshold per class;
contested = found by 5-95% of detectors. Also reports same- vs different-method pairwise disagreement under each rule.
Usage: python q50_cutoffs.py ROOT OUT_JSON"""
import itertools, json, pickle, sys
import numpy as np
ROOT, OUT = sys.argv[1], sys.argv[2]
CLS = ['Car', 'Pedestrian', 'Cyclist']
METH = {'scratch': ['q48.scratch_te_s%d' % s for s in range(1, 25)], 'also': ['q48.also_te_s%d' % s for s in range(1, 25)],
        'occmae': ['q48.occmae_te_s%d' % s for s in range(1, 25)], 'adljepa': ['pristine.second.theirenv_ft_s%d' % s for s in range(1, 25)]}
names = [k for v in METH.values() for k in v]; meth = np.array([m for m, v in METH.items() for _ in v])
E = {k: pickle.load(open('%s/deep/ext/%s.pkl' % (ROOT, k), 'rb')) for k in names}
for k in names:
    for c in CLS: assert np.array_equal(E[k][c]['objs'][:, :2], E[names[0]][c]['objs'][:, :2]), (k, c)

def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]

THR = {c: np.array([f1_thr(E[k][c]) for k in names]) for c in CLS}
SC = {c: np.array([E[k][c]['objs'][:, 2] for k in names]) for c in CLS}          # matched score, 0 if unmatched
cls = np.concatenate([np.full(SC[c].shape[1], i) for i, c in enumerate(CLS)])
RULES = {'F1-optimal (paper)': lambda c: SC[c] >= THR[c][:, None],
         'F1-optimal - 0.1': lambda c: SC[c] >= (THR[c] - 0.1)[:, None],
         'F1-optimal + 0.1': lambda c: SC[c] >= (THR[c] + 0.1)[:, None],
         'fixed score 0.3': lambda c: SC[c] >= 0.3,
         'fixed score 0.5': lambda c: SC[c] >= 0.5,
         'any match (score > 0)': lambda c: SC[c] > 0}
CUTS = [(0.05, 0.95), (0.10, 0.90), (0.20, 0.80), (0.025, 0.975)]
pi, pj = map(np.array, zip(*itertools.combinations(range(len(names)), 2))); same = meth[pi] == meth[pj]
out = dict(pool=names, n_detectors=len(names), thresholds_f1={c: [float(np.median(THR[c])), float(THR[c].min()), float(THR[c].max())] for c in CLS}, rules={})
print('detectors %d objects %d | median F1 thr Car %.3f Ped %.3f Cyc %.3f' % (len(names), len(cls), *[np.median(THR[c]) for c in CLS]))
for rn, rule in RULES.items():
    X = np.concatenate([rule(c) for c in CLS], 1); k = X.mean(0); R = dict(found_rate=float(X.mean()), cuts={})
    for lo, hi in CUTS:
        con = (k >= lo) & (k <= hi)
        R['cuts']['%g-%g' % (lo, hi)] = dict(all=float(con.mean()), never=float((k < lo).mean()), always=float((k > hi).mean()),
                                            **{c: float(con[cls == i].mean()) for i, c in enumerate(CLS)})
    strict = (k > 0) & (k < 1); R['any_disagreement'] = float(strict.mean())
    D = (X[pi] != X[pj]).mean(1); R['disagree_same'] = float(D[same].mean()); R['disagree_diff'] = float(D[~same].mean())
    out['rules'][rn] = R
    b = R['cuts']['0.05-0.95']
    print('\n%-22s found %.1f%% | pairwise disagreement same-method %.2f%% diff-method %.2f%% | found by some but not all %.1f%%' % (
        rn, 100 * R['found_rate'], 100 * R['disagree_same'], 100 * R['disagree_diff'], 100 * R['any_disagreement']))
    for cut, v in R['cuts'].items():
        print('   contested %-11s all %5.1f%%  Car %5.1f%%  Ped %5.1f%%  Cyc %5.1f%%   never %5.1f%%  always %5.1f%%' % (
            cut, 100 * v['all'], 100 * v['Car'], 100 * v['Pedestrian'], 100 * v['Cyclist'], 100 * v['never'], 100 * v['always']))
# regression against the paper numbers (q48_coin_n24.json: contested 27.1%, Car 21.6, Ped 49.3, Cyc 35.5, never 12.4)
b = out['rules']['F1-optimal (paper)']['cuts']['0.05-0.95']
ok = abs(100 * b['all'] - 27.1) < 0.06 and abs(100 * b['never'] - 12.4) < 0.06
print('\nREGRESSION vs q48_coin_n24 (27.1%% contested, 12.4%% never): %.2f%% / %.2f%% -> %s' % (100 * b['all'], 100 * b['never'], 'OK' if ok else 'MISMATCH'))
out['regression_ok'] = bool(ok)
json.dump(out, open(OUT, 'w'), indent=1)
