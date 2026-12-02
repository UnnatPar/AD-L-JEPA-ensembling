"""AnchorHeadSingle + offline ensemble distillation on the classification logits (2026-11-04).

Soft target per anchor a and class c: the score of the best teacher box of class c that matches a (BEV IoU >=
the class's matched threshold, anchors of class c only); 0 for anchors below the unmatched threshold; ignored in
between (mirrors the hard target assigner). Anchors overlapping a GT-sampled (pasted) box are ignored. Loss:
quality focal loss  |t - sigmoid(x)|^2 * BCE(x, t), summed and normalised by the number of anchors with t > 0.
"""
import torch
import torch.nn.functional as F
from ...ops.iou3d_nms import iou3d_nms_utils
from .anchor_head_single import AnchorHeadSingle


class AnchorHeadSingleKD(AnchorHeadSingle):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.model_cfg
        self.kd_weight = cfg.get('KD_WEIGHT', 1.0)
        self.anchor_flat = torch.cat(self.anchors, dim=-3).view(-1, self.anchors[0].shape[-1])
        self.anchor_cls = torch.cat([torch.full(a.shape[:-1], i, dtype=torch.long, device=a.device) for i, a in enumerate(self.anchors)], dim=-2).view(-1)
        gen = cfg.ANCHOR_GENERATOR_CONFIG
        self.kd_matched = torch.tensor([g['matched_threshold'] for g in gen], device=self.anchor_flat.device)
        self.kd_unmatched = torch.tensor([g['unmatched_threshold'] for g in gen], device=self.anchor_flat.device)

    def forward(self, data_dict):
        out = super().forward(data_dict)
        if self.training and 'teacher_boxes' in data_dict:
            self.forward_ret_dict['teacher_boxes'] = data_dict['teacher_boxes']
            self.forward_ret_dict['sampled_boxes'] = data_dict['sampled_boxes']
        return out

    def kd_targets(self, teacher, sampled):
        A = self.anchor_flat; ac = self.anchor_cls; NA = A.shape[0]
        tgt = torch.zeros(NA, self.num_class, device=A.device); w = torch.ones(NA, device=A.device)
        tb = teacher[teacher[:, 7] > 0]
        if len(tb):
            iou = iou3d_nms_utils.boxes_iou_bev(A[:, :7].contiguous(), tb[:, :7].contiguous())  # [NA, T]
            same = ac[:, None] == (tb[:, 7].long() - 1)[None]
            iou = iou * same
            best, j = iou.max(1)
            mt, ut = self.kd_matched[ac], self.kd_unmatched[ac]
            pos = best >= mt
            tgt[pos, ac[pos]] = tb[j[pos], 8]
            w[(best >= ut) & ~pos] = 0
        sb = sampled[sampled[:, 3] > 0]
        if len(sb):
            w[iou3d_nms_utils.boxes_iou_bev(A[:, :7].contiguous(), sb[:, :7].contiguous()).max(1)[0] > 0.1] = 0
        return tgt, w

    def get_loss(self):
        rpn_loss, tb_dict = super().get_loss()
        if 'teacher_boxes' not in self.forward_ret_dict or self.kd_weight == 0:
            return rpn_loss, tb_dict
        cls_preds = self.forward_ret_dict['cls_preds']; B = cls_preds.shape[0]
        logits = cls_preds.view(B, -1, self.num_class)
        T, S = self.forward_ret_dict['teacher_boxes'], self.forward_ret_dict['sampled_boxes']
        kd = 0.0; npos = 0.0
        for b in range(B):
            tgt, w = self.kd_targets(T[b], S[b])
            x = logits[b]
            q = (tgt - torch.sigmoid(x)).abs().pow(2)
            kd = kd + (q * F.binary_cross_entropy_with_logits(x, tgt, reduction='none') * w[:, None]).sum()
            npos = npos + float(((tgt > 0).any(1) & (w > 0)).sum())
        kd = kd / max(npos, 1.0) * self.kd_weight
        tb_dict['rpn_loss_kd'] = float(kd)
        return rpn_loss + kd, tb_dict
