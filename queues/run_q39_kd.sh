#!/usr/bin/env bash
# Queue 39 -- offline ensemble distillation into SECOND. Teacher: 8-family ensemble, seed 1 (val 71.39), fused train-split
# predictions (deep/teacher_8fam_s1.pkl). Student: exactly the varft recipe (variant repo, adljepa env, second.yaml,
# var_s{S} SSL ckpt, 80 ep, 4 GPUs) + quality-focal KD on anchor class logits (KD_WEIGHT 1). Comparator varft_s1-3:
# 66.43 / 67.40 / 66.39 (mean 66.74). ~3.3 h per seed; > 5 h = failed.
set -x
R=/mnt/sda1/up2093; V=$R/adljepa-variant
source $R/miniconda3/bin/activate adljepa; export PYTHONPATH=$V PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
cd $V/tools || exit 1
md5sum cfgs/kitti_models/second_kd.yaml ../pcdet/datasets/kitti/kitti_dataset_kd.py ../pcdet/models/dense_heads/anchor_head_single_kd.py $R/deep/teacher_8fam_s1.pkl
echo "=== KD START $(date -Is) ==="
for S in 1 2 3; do
  CK=$V/output/kitti_models/ad_l_jepa_kitti/var_s${S}/ckpt/checkpoint_epoch_30.pth; ls -l $CK || { echo "=== KD s$S NO SSL CKPT ==="; continue; }
  timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/second_kd.yaml --pretrained_model $CK --extra_tag kd8_s${S}
  echo "=== KD kd8_s${S} TRAIN EXIT $? $(date -Is) ==="
  FINAL=$V/output/kitti_models/second_kd/kd8_s${S}/ckpt/checkpoint_epoch_80.pth
  ls -l $FINAL || { echo "=== KD kd8_s${S} NO CKPT ==="; continue; }
  bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/second_kd.yaml --ckpt $FINAL --extra_tag kd8_s${S}
  echo "=== KD kd8_s${S} EXIT $? $(date -Is) ==="
done
echo "=== KD ALL COMPLETE $(date -Is) ==="
