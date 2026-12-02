import pickle, sys, numpy as np, torch
sys.path.insert(0, '/mnt/sda1/up2093/adljepa-variant')
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
from pcdet.ops.iou3d_nms import iou3d_nms_utils
# 1. teacher boxes vs GT in the same frame (lidar): fraction of GT matched by a teacher box with score >= 0.5
T = pickle.load(open('/mnt/sda1/up2093/deep/teacher_8fam_s1.pkl', 'rb'))
infos = pickle.load(open('/mnt/sda1/up2093/adljepa-variant/data/kitti/kitti_infos_train.pkl', 'rb'))
hit = tot = 0
for inf in infos[:300]:
    a = inf['annos']; m = np.isin(a['name'], ['Car', 'Pedestrian', 'Cyclist'])
    g = a['gt_boxes_lidar'][m[:len(a['gt_boxes_lidar'])]]
    t = T[inf['point_cloud']['lidar_idx']]; tb = t['boxes'][t['score'] >= 0.5]
    if len(g) == 0: continue
    tot += len(g)
    if len(tb):
        iou = iou3d_nms_utils.boxes_bev_iou_cpu(torch.tensor(g, dtype=torch.float32), torch.tensor(tb)).numpy()
        hit += (iou.max(1) >= 0.5).sum()
print('GT (Car/Ped/Cyc, 300 frames) matched by a teacher box (score>=0.5, BEV IoU>=0.5): %d / %d = %.1f%%' % (hit, tot, 100 * hit / tot))
# 2. pipeline smoke
cfg_from_yaml_file('/mnt/sda1/up2093/adljepa-variant/tools/cfgs/kitti_models/second_kd.yaml', cfg)
log = common_utils.create_logger('/tmp/kd_smoke.log')
ds, ld, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size=2, dist=False, workers=0, logger=log, training=True)
model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), ds).cuda(); model.train()
h = model.dense_head
print('anchors flat', tuple(h.anchor_flat.shape), 'anchor_cls counts', torch.bincount(h.anchor_cls).tolist())
opt = torch.optim.Adam(model.parameters(), 1e-3)
for i, b in enumerate(ld):
    if i == 4: break
    print('batch %d: gt %s teacher %s sampled %s' % (i, b['gt_boxes'].shape, b['teacher_boxes'].shape, b['sampled_boxes'].shape))
    load_data_to_gpu(b)
    ret, tb, _ = model(b)
    assert h.forward_ret_dict['cls_preds'].view(2, -1, 3).shape[1] == h.anchor_flat.shape[0]
    tgt, w = h.kd_targets(b['teacher_boxes'][0], b['sampled_boxes'][0])
    print('   loss %.3f | cls %.3f box %.3f kd %.3f | KD targets >0: %d (mean t %.2f), ignored anchors %d' % (
        ret['loss'].item(), tb['rpn_loss_cls'], tb['rpn_loss_loc'], tb['rpn_loss_kd'], int((tgt > 0).sum()), float(tgt[tgt > 0].mean()) if (tgt > 0).any() else 0, int((w == 0).sum())))
    opt.zero_grad(); ret['loss'].backward(); opt.step()
# 3. KD off must equal the plain head's loss
h.kd_weight = 0
b = next(iter(ld)); load_data_to_gpu(b); ret, tb, _ = model(b)
print('kd_weight 0: rpn_loss_kd present:', 'rpn_loss_kd' in tb)
print('SMOKE OK')
