"""q43 negative control (2026-11-08): checkpoints of ONE run at epochs 70/78/79 vs its own epoch 80 should share coins.
Object disagreement (share of valid GT whose found status differs; found = matched score >= the detector's own
F1-optimal threshold per class, as paper_stats S2) must be far below that of independent runs and grow with epoch
distance. Reference: mean disagreement of every seed-twin and cross-recipe pair in paper_stats.json (S2).
Usage: python negctl.py > negctl.log ; writes negctl.json"""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_stats_lib import f1_found, healthy, parse
import itertools
D = '/mnt/sda1/up2093/deep'
RUNS = [('pristine', 'theirenv_ft_s2'), ('variant', 'varft_s1'), ('sigreg', 'base_s1'), ('variant', 'cw30_s1_ft_second')]
ST = json.load(open(D + '/paper_stats.json'))
ref = {t: v['dis_mean'] for t, v in ST['S2']['types'].items()}
_, REC = healthy()
def between(key):   # mean found-status disagreement over all seed pairs of this run's configuration
    ks = REC[parse(key)[0]]; F = {k: f1_found(pickle.load(open(D + '/ext/%s.pkl' % k, 'rb'))) for k in ks}
    v = [float((F[a] != F[b]).mean() * 100) for a, b in itertools.combinations(ks, 2)]; return dict(n_seeds=len(ks), pairs=len(v), mean=float(np.mean(v)))
OUT = dict(pairs={}, reference=ref)
print('reference disagreement (paper_stats S2):', {t: round(float(x), 2) for t, x in ref.items() if x is not None})
for a, n in RUNS:
    e80 = pickle.load(open(D + '/ext/%s.second.%s.pkl' % (a, n), 'rb')); f80 = f1_found(e80)
    row = {}; key = '%s.second.%s' % (a, n); row['between_seed'] = between(key)
    for ep in (70, 78, 79):
        p = D + '/ext_negctl/%s.negctl_e%d.%s.pkl' % (a, ep, n)
        if not os.path.exists(p): row[ep] = None; continue
        e = pickle.load(open(p, 'rb')); f = f1_found(e)
        assert f.shape == f80.shape, (p, f.shape, f80.shape)
        row[ep] = float((f != f80).mean() * 100)
    OUT['pairs']['%s.%s' % (a, n)] = row
    print('%-32s disagreement vs epoch 80: e70 %s | e78 %s | e79 %s (%%) | same configuration between seeds %.2f%% (%d pairs)' % (
        '%s.%s' % (a, n), *['%.2f' % row[e] if row[e] is not None else 'n/a' for e in (70, 78, 79)], row['between_seed']['mean'], row['between_seed']['pairs']))
for ep in (70, 78, 79):
    v = [r[ep] for r in OUT['pairs'].values() if r[ep] is not None]
    if v: print('mean e%d vs e80: %.2f%% (n=%d)' % (ep, np.mean(v), len(v)))
json.dump(OUT, open(D + '/negctl.json', 'w'), indent=1)
