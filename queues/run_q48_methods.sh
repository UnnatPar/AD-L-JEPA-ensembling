#!/usr/bin/env bash
# Queue 48 -- established-methods study, phase A (2026-11-16; plan: experiments-plan-methods.md).
# All arms fine-tuned with the SAME code/env/recipe as AD-L-JEPA theirenv_ft s1-24 (adljepa-pristine, authors' conda env,
# cfgs/kitti_models/second.yaml, 4-GPU dist_train, 80 ep, unfixed seed); arms differ only in --pretrained_model.
#   scratch_te_sS   no init                                  check: no '==> Done (loaded' line
#   also_te_sS      ALSO released KITTI3D ckpt (epoch 499)   check: loaded 156/163 (3D + 2D backbone, as released)
#   occmae_te_sS    Occupancy-MAE, pretrained here once with the official repo's KITTI config (voxel_mae_kitti.yaml:
#                   30 ep, 4/GPU, mask 0.5, adam_onecycle 0.003) on 4 GPUs; sources copied from chaytonmin/Occupancy-MAE
#                   @aef8653, torch.argwhere -> torch.nonzero (torch 1.10).   check: loaded 73/163
# Order: Occ-MAE pretrain, then seeds interleaved (scratch, ALSO, Occ-MAE per S) so a stop leaves arms balanced.
# ~3.4 h per fine-tune, > 5 h = failed; pretrain estimate 2-6 h, > 12 h = failed.
# Markers: "=== Q48 <tag> TRAIN EXIT n", "=== Q48 <tag> EXIT n", "NO CKPT", "BADLOAD", "=== Q48 ALL COMPLETE".
set -x
R=/mnt/sda1/up2093; P=$R/adljepa-pristine; E=/home/hz1922/anaconda3/envs/adjepa
ALSO=$R/ext_methods/also_kitti3d_e499.ckpt
OM=$P/output/kitti_models/voxel_mae_kitti/occmae_pre1/ckpt/checkpoint_epoch_30.pth
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled PATH=$E/bin:$PATH PYTHONPATH=$P PYTHONDONTWRITEBYTECODE=1
while pgrep -f "extra_tag scratch_te_s1" >/dev/null; do sleep 300; done   # q47 orphan: scratch_te_s1 training, reused below
echo "=== Q48 START $(date -Is) ==="
cd $P/tools || exit 1
sed -i 's/BATCH_SIZE_PER_GPU: 16/BATCH_SIZE_PER_GPU: 4/' cfgs/kitti_models/voxel_mae_kitti.yaml   # official default (AD-L-JEPA: "default settings")
grep -n BATCH_SIZE_PER_GPU cfgs/kitti_models/voxel_mae_kitti.yaml
if [ ! -e $OM ]; then
  timeout 43200 bash ./scripts/dist_train_voxel_mae.sh 4 --cfg_file cfgs/kitti_models/voxel_mae_kitti.yaml --extra_tag occmae_pre1
  echo "=== Q48 occmae_pre1 PRETRAIN EXIT $? $(date -Is) ==="
fi
ls -l $OM || echo "=== Q48 occmae_pre1 NO CKPT ==="; md5sum $OM $ALSO
ft() { T=$1; INIT=$2; WANT=$3
  [ -n "$INIT" ] && { [ -e "$INIT" ] || { echo "=== Q48 $T NO INIT ==="; return; }; }
  F=$P/output/kitti_models/second/$T/ckpt/checkpoint_epoch_80.pth
  [ -e $F ] && echo "=== Q48 $T TRAIN SKIPPED (ckpt exists) ===" || \
  timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/second.yaml ${INIT:+--pretrained_model $INIT} --extra_tag $T
  echo "=== Q48 $T TRAIN EXIT $? $(date -Is) ==="
  L=$(ls -t $P/output/kitti_models/second/$T/log_train_*.txt | head -1)
  LD=$(grep -a '==> Done (loaded' $L | head -1 | grep -oE 'loaded [0-9]+/[0-9]+'); echo "LOADCHECK $T: ${LD:-none}"
  [ "${LD:-none}" = "$WANT" ] || { echo "=== Q48 $T BADLOAD ==="; return; }
  ls -l $F || { echo "=== Q48 $T NO CKPT ==="; return; }
  bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/second.yaml --ckpt $F --extra_tag $T
  echo "=== Q48 $T EXIT $? $(date -Is) ==="; }
for S in $(seq 1 8); do
  ft scratch_te_s$S "" none
  ft also_te_s$S $ALSO "loaded 156/163"
  ft occmae_te_s$S $OM "loaded 73/163"
done
echo "=== Q48 ALL COMPLETE $(date -Is) ==="
