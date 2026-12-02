"""KITTI dataset with offline ensemble-teacher boxes carried through augmentation (2026-11-04).

Teacher boxes (lidar frame, from tools/build_teacher.py) are appended to gt_boxes before augmentation with names
'KD_<class>' and gt_boxes_mask True, so GT-sampling keeps them (and treats them as obstacles) and flip / rotation /
scaling transform them exactly like GT. They are split out afterwards into
  teacher_boxes [N, 9] = x, y, z, dx, dy, dz, heading, class (1..3), score
  sampled_boxes [M, 7] = boxes pasted by GT-sampling (the teacher never saw them; the head masks KD there).
"""
import pickle
import numpy as np
from ...utils import common_utils
from .kitti_dataset import KittiDataset

CLS = ['Car', 'Pedestrian', 'Cyclist']


class KittiDatasetKD(KittiDataset):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger)
        self.teacher = None
        if training and dataset_cfg.get('TEACHER_PKL', None):
            self.teacher = pickle.load(open(dataset_cfg.TEACHER_PKL, 'rb'))
            self.teacher_min_score = dataset_cfg.get('TEACHER_MIN_SCORE', 0.1)
            if logger: logger.info('KD teacher: %d frames from %s' % (len(self.teacher), dataset_cfg.TEACHER_PKL))

    def prepare_data(self, data_dict):
        if not (self.training and self.teacher is not None):
            return super().prepare_data(data_dict)
        t = self.teacher.get(str(data_dict['frame_id']))
        tb = np.zeros((0, 7), np.float32); tc = np.zeros(0, np.int64); ts = np.zeros(0, np.float32)
        if t is not None:
            k = t['score'] >= self.teacher_min_score
            tb, tc, ts = t['boxes'][k].astype(np.float32), t['cls'][k].astype(np.int64), t['score'][k].astype(np.float32)
        gt_boxes_mask = np.array([n in self.class_names for n in data_dict['gt_names']], dtype=np.bool_)
        n_gt_kept = int(gt_boxes_mask.sum())
        data_dict['gt_boxes'] = np.concatenate([data_dict['gt_boxes'][:, :7], tb], 0)
        data_dict['gt_names'] = np.concatenate([data_dict['gt_names'], np.array(['KD_' + CLS[c - 1] for c in tc], dtype=data_dict['gt_names'].dtype if len(data_dict['gt_names']) else '<U16')])
        gt_boxes_mask = np.concatenate([gt_boxes_mask, np.ones(len(tb), np.bool_)])
        data_dict = self.data_augmentor.forward(data_dict={**data_dict, 'gt_boxes_mask': gt_boxes_mask})
        names = data_dict['gt_names'].astype(str); boxes = data_dict['gt_boxes']
        is_kd = np.array([n.startswith('KD_') for n in names], np.bool_)
        assert is_kd.sum() == len(tb), 'teacher boxes lost in augmentation (%d of %d)' % (is_kd.sum(), len(tb))
        kd_idx = np.nonzero(is_kd)[0]
        assert len(kd_idx) == 0 or (kd_idx == np.arange(n_gt_kept, n_gt_kept + len(tb))).all(), 'teacher boxes moved'
        data_dict['teacher_boxes'] = np.concatenate([boxes[is_kd][:, :7], tc.reshape(-1, 1), ts.reshape(-1, 1)], 1).astype(np.float32)
        data_dict['sampled_boxes'] = boxes[n_gt_kept + len(tb):, :7].astype(np.float32)
        data_dict['gt_boxes'] = boxes[~is_kd]; data_dict['gt_names'] = data_dict['gt_names'][~is_kd]
        # remainder identical to DatasetTemplate.prepare_data after augmentation
        selected = common_utils.keep_arrays_by_name(data_dict['gt_names'], self.class_names)
        data_dict['gt_boxes'] = data_dict['gt_boxes'][selected]; data_dict['gt_names'] = data_dict['gt_names'][selected]
        gt_classes = np.array([self.class_names.index(n) + 1 for n in data_dict['gt_names']], dtype=np.int32)
        data_dict['gt_boxes'] = np.concatenate((data_dict['gt_boxes'], gt_classes.reshape(-1, 1).astype(np.float32)), axis=1)
        if data_dict.get('points', None) is not None:
            data_dict = self.point_feature_encoder.forward(data_dict)
        data_dict = self.data_processor.forward(data_dict=data_dict)
        if len(data_dict['gt_boxes']) == 0:
            return self.__getitem__(np.random.randint(self.__len__()))
        data_dict.pop('gt_names', None)
        return data_dict

    @staticmethod
    def collate_batch(batch_list, _unused=False):
        extra = {}
        for key in ('teacher_boxes', 'sampled_boxes'):
            if key in batch_list[0]:
                vals = [b.pop(key) for b in batch_list]
                m = max(max(len(v) for v in vals), 1)
                out = np.zeros((len(vals), m, vals[0].shape[-1]), np.float32)
                if key == 'teacher_boxes': out[..., 7] = 0  # class 0 = padding
                for i, v in enumerate(vals): out[i, :len(v)] = v
                extra[key] = out
        ret = KittiDataset.collate_batch(batch_list, _unused)
        ret.update(extra)
        return ret
