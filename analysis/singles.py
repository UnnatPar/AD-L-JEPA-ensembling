"""mAP of every detector in the healthy SECOND pool (paper_stats_lib.healthy, the paper_stats S1 pool), from deep/ext
extracts with kitti_deep.ap_r40 (exact official AP). CPU. Writes deep/singles.json: {key: mAP}, n, mean, best."""
import os; os.environ.setdefault('CUDA_VISIBLE_DEVICES', ''); os.environ.setdefault('NUMBA_ENABLE_CUDASIM', '1')
import json, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kitti_deep import CLS, ap_r40
from paper_stats_lib import healthy
D = '/mnt/sda1/up2093/deep'; POOL, _ = healthy()
M = {}
for k in POOL:
    e = pickle.load(open(D + '/ext/%s.pkl' % k, 'rb')); w = np.ones(len(e['Car']['nv']), np.int64)
    M[k] = float(np.mean([ap_r40(e[c], w) for c in CLS]))
b = max(M, key=M.get)
json.dump(dict(n=len(M), mean=float(np.mean(list(M.values()))), best=M[b], best_key=b, mAP=M), open(D + '/singles.json', 'w'), indent=1)
print('n %d mean %.2f best %.2f (%s)' % (len(M), np.mean(list(M.values())), M[b], b))
