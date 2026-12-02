"""Shared helpers for paper_stats.py / paper_ens.py: healthy SECOND pool, recipe parsing, found vector."""
import glob, os, re
import numpy as np
from kitti_deep import CLS
D = '/mnt/sda1/up2093/deep'
BAD = ('frozen', 'ftctl', 'ft200', 'ft1000', 'kd8', 'kd0', 'kdpv', 'kdorig', 'paper_repro', 'sigreg_n', 'hzenv', 'ftfinal',
       'their_ft_final', 'theirs_resume', 'newckpt', 'ftpp001', 'ftpp01')
SAME_INIT_RECIPES = ('theirenv_ft', 'released', 'scratch')
def parse(k):
    a, arch, r = k.split('.', 2)
    m = re.match(r'nest_c(\d)_f(\d)', r)
    if m: return a + '.' + arch + '.base', 'c' + m.group(1)
    m = re.match(r'base_s(\d)$', r)
    if m and a == 'sigreg': return a + '.' + arch + '.base', 'c' + m.group(1)
    rec = re.sub(r'_s\d+', '', r); s = re.search(r'_s(\d+)', r)
    init = 'same' if rec in SAME_INIT_RECIPES else ('s' + s.group(1) if s else k)
    return a + '.' + arch + '.' + rec, init
def healthy(min_seeds=3):
    ks = [os.path.basename(f)[:-4] for f in glob.glob(D + '/ext/*.pkl')]
    ks = [k for k in ks if '.second.' in k and not any(b in k for b in BAD)]
    rec = {}
    for k in ks: rec.setdefault(parse(k)[0], []).append(k)
    rec = {r: sorted(v) for r, v in rec.items() if len(v) >= min_seeds}
    return sorted(k for v in rec.values() for k in v), rec
def f1_thr(e):
    b = e['brk']
    if len(b) == 0: return np.inf
    o = np.argsort(-b[:, 0]); s = b[o, 0]; cum = np.cumsum(b[o, 2:5], 0) + e['base'].sum(0)
    tp, fp, fn = cum.T; return s[np.argmax(2 * tp / np.maximum(2 * tp + fp + fn, 1))]
def f1_found(e): return np.concatenate([e[c]['objs'][:, 2] >= f1_thr(e[c]) for c in CLS])
