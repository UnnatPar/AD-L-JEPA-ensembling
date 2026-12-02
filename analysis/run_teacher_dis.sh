#!/usr/bin/env bash
# Rerun teacher_disagreement.py once q46 has produced train-split inference for 8-family seed sets 2 and 3 (CPU only).
R=/mnt/sda1/up2093; D=$R/deep
need() { for S in 2 3; do for p in adljepa-sigreg/output/kitti_models/second/scratch_s$S adljepa-variant/output/kitti_models/second/varft_s$S \
  adljepa-variant/output/kitti_models/second/varsigft_s$S adljepa-variant/output/kitti_models/second/varradialmy_s${S}_ft_second \
  adljepa-pristine/output/kitti_models/second/rmaefull_s${S}_ft_second adljepa-variant/output/kitti_models/second/cw30_s${S}_ft_second \
  adljepa-variant/output/kitti_models/second/segft_cw30_s${S}_ft_second; do [ -e $R/$p/eval/epoch_80/train/train_split/result.pkl ] || return 1; done; done; }
until need; do sleep 900; done
sleep 120   # let the last result.pkl finish writing
echo "=== TDIS START $(date -Is) ==="
cd $D && source $R/miniconda3/bin/activate adljepa && timeout 3600 python -W ignore teacher_disagreement.py --workers 8 > teacher_disagreement.log 2>&1
echo "=== TDIS EXIT $? $(date -Is) ==="
