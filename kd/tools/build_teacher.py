"""Fuse ensemble members' train-split predictions into teacher boxes per frame (lidar frame) for KittiDatasetKD.
Uses kitti_ensemble.fuse (score = sum of per-member best score / K, box = top member's boxes_lidar).
Usage: python build_teacher.py --out teacher.pkl RESULT_PKL [RESULT_PKL ...]"""
import argparse, pickle, sys
import numpy as np
sys.path.insert(0, '/mnt/sda1/up2093/deep')
import kitti_ensemble as ke2
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('pkls', nargs='+'); a = p.parse_args()
import copy
ke2.infos = pickle.load(open('/mnt/sda1/up2093/adljepa-variant/data/kitti/kitti_infos_train.pkl', 'rb'))
ke2.gts = [copy.deepcopy(i['annos']) for i in ke2.infos]
for i, f in enumerate(a.pkls): ke2.RUNS['m%d' % i] = f
fused = ke2.fuse(['m%d' % i for i in range(len(a.pkls))], mode='rescore')
CLS = ['Car', 'Pedestrian', 'Cyclist']
T = {}
for inf, d in zip(ke2.infos, fused):
    fid = inf['point_cloud']['lidar_idx']
    assert d['frame_id'] is None or str(d['frame_id']) == fid, (d['frame_id'], fid)
    n = len(d.get('name', []))
    T[fid] = dict(boxes=np.array(d['boxes_lidar'], np.float32).reshape(-1, 7) if n else np.zeros((0, 7), np.float32),
                  cls=np.array([CLS.index(x) + 1 for x in d['name']], np.int64) if n else np.zeros(0, np.int64),
                  score=np.array(d['score'], np.float32).reshape(-1) if n else np.zeros(0, np.float32))
pickle.dump(T, open(a.out, 'wb'))
s = np.concatenate([t['score'] for t in T.values()])
print('teacher: %d frames, %d boxes, score>=0.1: %d, >=0.5: %d' % (len(T), len(s), (s >= 0.1).sum(), (s >= 0.5).sum()))
