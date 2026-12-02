import sys, json; sys.path.insert(0, '/mnt/sda1/up2093/deep')
import numpy as np, kitti_ensemble as ke
P = '/mnt/sda1/up2093/adljepa-pristine/output/kitti_models/second/theirenv_ft_s%d/eval/epoch_80/val/default/result.pkl'
blk = ['pristine.second.theirenv_ft_s%d' % s for s in range(9, 17)]
for s in range(9, 18): ke.RUNS['pristine.second.theirenv_ft_s%d' % s] = P % s
m = {k: ke.score(ke.load(k))['mAP'] for k in blk}
out = dict(members=m, member_mean=float(np.mean(list(m.values()))), avg=ke.score(ke.fuse(blk, mode='avg')), rescore=ke.score(ke.fuse(blk, mode='rescore')))
json.dump(out, open('/mnt/sda1/up2093/deep/ens_block2_interim.json', 'w'), indent=1, default=float); print(json.dumps(out, default=float))
