#!/usr/bin/env bash
# Queue 47 -- scratch SECOND, s1-s8, in the AD-L-JEPA authors' env + upstream FT code (2026-11-16).
# Matched baseline for the established-methods study: every method (scratch, AD-L-JEPA theirenv_ft s1-24, and the
# re-run SSL baselines) is fine-tuned with the SAME code/env/recipe (adljepa-pristine, cfgs/kitti_models/second.yaml,
# 4-GPU dist_train), differing only in --pretrained_model. Old sigreg.second.scratch s1-3 used our env (-0.5-0.8 mAP env
# offset, ledger 2026-10), so it is not comparable.  ~3.4 h each, > 5 h = failed. No LOADCHECK (no init); assert
# the log has NO '==> Done (loaded' line instead.
# Markers: "=== Q47 <tag> TRAIN EXIT n", "=== Q47 <tag> EXIT n", "NO CKPT", "BADINIT", "=== Q47 ALL COMPLETE".
set -x
R=/mnt/sda1/up2093; P=$R/adljepa-pristine
E=/home/hz1922/anaconda3/envs/adjepa
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled
echo "=== Q47 START $(date -Is) ==="
for S in $(seq 1 8); do
  T=scratch_te_s$S
  ( export PATH=$E/bin:$PATH PYTHONPATH=$P PYTHONDONTWRITEBYTECODE=1; cd $P/tools || exit 1
    timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/second.yaml --extra_tag $T
    echo "=== Q47 $T TRAIN EXIT $? $(date -Is) ==="
    L=$(ls -t $P/output/kitti_models/second/$T/log_train_*.txt | head -1)
    grep -aq '==> Done (loaded' $L && { echo "=== Q47 $T BADINIT ==="; exit 0; }
    F=$P/output/kitti_models/second/$T/ckpt/checkpoint_epoch_80.pth
    ls -l $F || { echo "=== Q47 $T NO CKPT ==="; exit 0; }
    bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/second.yaml --ckpt $F --extra_tag $T
    echo "=== Q47 $T EXIT $? $(date -Is) ===" )
done
echo "=== Q47 ALL COMPLETE $(date -Is) ==="
