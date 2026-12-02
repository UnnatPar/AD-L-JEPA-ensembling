#!/usr/bin/env bash
# Queue 45 -- theirenv_ft s9-s24 (2026-11-08): 24 seeds of the original AD-L-JEPA recipe (released SSL ckpt, upstream
# FT code, their conda env), so the single-configuration ensemble has three DISJOINT 8-seed sets (s1-8 / s9-16 /
# s17-24) like the 8-family ensembles (71.39 / 71.48 / 71.72), and the null arms extend to n = 8 (+ seed sd, best-of-N).
# Same loop as q42 phase B. Waits for q43 (which waits for q44). ~3.4 h each, > 5 h = failed; LOADCHECK 73/163.
# Markers: "=== Q45 <tag> TRAIN EXIT n", "=== Q45 <tag> EXIT n", "NO CKPT", "BADLOAD", "=== Q45 ALL COMPLETE".
set -x
R=/mnt/sda1/up2093; P=$R/adljepa-pristine
E=/home/hz1922/anaconda3/envs/adjepa
REL=$R/released/ad_l_jepa_released/checkpoint_epoch_30.pth
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled
until grep -aq 'Q43 ALL COMPLETE' $R/queue43.log 2>/dev/null; do sleep 600; done
echo "=== Q45 START $(date -Is) ==="
for S in $(seq 9 24); do
  T=theirenv_ft_s$S
  ( export PATH=$E/bin:$PATH PYTHONPATH=$P PYTHONDONTWRITEBYTECODE=1; cd $P/tools || exit 1
    timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/second.yaml --pretrained_model $REL --extra_tag $T
    echo "=== Q45 $T TRAIN EXIT $? $(date -Is) ==="
    L=$(ls -t $P/output/kitti_models/second/$T/log_train_*.txt | head -1)
    LD=$(grep -a '==> Done (loaded' $L | head -1 | grep -oE 'loaded [0-9]+/[0-9]+'); echo "LOADCHECK $T: $LD"
    [ "$LD" = "loaded 73/163" ] || { echo "=== Q45 $T BADLOAD ==="; exit 0; }
    F=$P/output/kitti_models/second/$T/ckpt/checkpoint_epoch_80.pth
    ls -l $F || { echo "=== Q45 $T NO CKPT ==="; exit 0; }
    bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/second.yaml --ckpt $F --extra_tag $T
    echo "=== Q45 $T EXIT $? $(date -Is) ===" )
done
echo "=== Q45 ALL COMPLETE $(date -Is) ==="
