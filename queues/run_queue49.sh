#!/usr/bin/env bash
# Queue 49 (2026-11-30) -- distillation for ONE more pretraining arm (user: "lets run the distillation on one").
# Arm = Occupancy-MAE (closest competitor to AD-L-JEPA; same 73/163 load pattern as the released AD-L-JEPA ckpt).
# Exact copy of the AD-L-JEPA design in q44/q46 with the init swapped (REL -> Occ-MAE occmae_pre1 epoch 30):
#   occft_sS        plain FT, sigreg run_ft_pipeline_direct.sh            (= released_sS)
#   kd0_occ_sS      KD_WEIGHT 0 control, variant second_kd.yaml           (= kd0_rel_sS)
#   kdorig_occ_sS   8-seed Occ-MAE teacher, rescore, KD_WEIGHT 1          (= kdorig_rel_sS)
# Teacher rotation as kdorig_rel: s1-3 occmae_te s1-8 (T1), s4-6 s9-16 (T2), s7-8 s17-24 (T3). kd0 uses the same rows.
# n=8 per arm, unfixed seeds, interleaved by seed so a stop leaves arms balanced. 24 runs x ~3.4 h ~ 82 h + ~1 h teachers.
# Load check runs DURING training (aborts within minutes on a wrong load instead of after 3.4 h); must be loaded 73/163.
# Markers: "=== Q49 <tag> TRAIN EXIT n", "=== Q49 <tag> EXIT n", "BADLOAD", "NO CKPT", "MISSING", "=== Q49 ALL COMPLETE".
set -x
R=/mnt/sda1/up2093; V=$R/adljepa-variant; D=$R/deep
OM=$R/adljepa-pristine/output/kitti_models/voxel_mae_kitti/occmae_pre1/ckpt/checkpoint_epoch_30.pth
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled
echo "=== Q49 START $(date -Is) ==="
source $R/miniconda3/bin/activate adljepa
ls -l $OM && md5sum $OM || { echo "=== Q49 INIT MISSING ==="; exit 1; }

infer() { g=$1; tag=$2
  [ -e $(tp $tag) ] && { echo "=== Q49 INFER $tag CACHED ==="; return; }
  ( cd $R/adljepa-pristine/tools && export PYTHONPATH=$R/adljepa-pristine && \
    CUDA_VISIBLE_DEVICES=$g timeout 3600 python test.py --cfg_file cfgs/kitti_models/second.yaml --batch_size 4 --workers 4 \
      --ckpt $R/adljepa-pristine/output/kitti_models/second/$tag/ckpt/checkpoint_epoch_80.pth --extra_tag $tag --eval_tag train_split \
      --set DATA_CONFIG.DATA_SPLIT.test train DATA_CONFIG.INFO_PATH.test "['kitti_infos_train.pkl']" > $D/q49_train_$tag.log 2>&1
    echo "=== Q49 INFER $tag EXIT $? $(date -Is) ===" ) }
tp() { echo $R/adljepa-pristine/output/kitti_models/second/$1/eval/epoch_80/train/train_split/result.pkl; }

# ---- teachers: train-split inference for occmae_te s1-24, 4 at a time ----
for B in 0 4 8 12 16 20; do for g in 0 1 2 3; do infer $g occmae_te_s$((B+g+1)) & done; wait; done
mkt() { out=$1; a=$2; b=$3; P=(); for S in $(seq $a $b); do P+=($(tp occmae_te_s$S)); done
  [ -e $out ] && { echo "=== Q49 TEACHER $out CACHED ==="; return; }
  ls -l "${P[@]}" > /dev/null && (cd $V/tools && PYTHONPATH=$V python build_teacher.py --out $out "${P[@]}") || echo "=== Q49 TEACHER $out MISSING ==="; }
mkt $D/teacher_occ8_a.pkl 1 8
mkt $D/teacher_occ8_b.pkl 9 16
mkt $D/teacher_occ8_c.pkl 17 24
md5sum $D/teacher_occ8_*.pkl

# run CMD in its own process group; watch LOGDIR for the load line; kill the group if it is not "loaded 73/163"
watched() { T=$1; LOGDIR=$2; shift 2
  setsid "$@" & PID=$!; LD=""
  for i in $(seq 1 120); do
    L=$(ls -t $LOGDIR/log_train_*.txt 2>/dev/null | head -1)
    [ -n "$L" ] && LD=$(sed '/Start training/q' $L | grep -a '==> Done (loaded' | head -1 | grep -oE 'loaded [0-9]+/[0-9]+')
    [ -n "$LD" ] && break
    [ -n "$L" ] && grep -aq 'Start training' $L && break
    kill -0 $PID 2>/dev/null || break; sleep 10
  done
  echo "LOADCHECK $T: ${LD:-none}"
  if [ "$LD" != "loaded 73/163" ]; then kill -- -$PID 2>/dev/null; sleep 20; kill -9 -- -$PID 2>/dev/null; echo "=== Q49 $T BADLOAD ==="; wait $PID; return 1; fi
  wait $PID; return $?; }

occft() { S=$1; T=occft_s$S; O=$R/adljepa-sigreg/output/kitti_models/second/$T
  ls $O/eval/epoch_80/val/default/log_eval_*.txt >/dev/null 2>&1 && { echo "=== Q49 $T SKIPPED (done) ==="; return; }
  watched $T $O env ROOT=$R timeout 21600 bash $R/adljepa-sigreg/tools/scripts/run_ft_pipeline_direct.sh $T "$OM" second
  echo "=== Q49 $T EXIT $? $(date -Is) ==="; }
kd() { name=$1; tpk=$2; w=$3; T=$4
  ( cd $V/tools || exit 1; export PYTHONPATH=$V; O=$V/output/kitti_models/$name/$T
    ls $O/eval/epoch_80/val/default/log_eval_*.txt >/dev/null 2>&1 && { echo "=== Q49 $T SKIPPED (done) ==="; exit 0; }
    ls -l $tpk || { echo "=== Q49 $T TEACHER MISSING ==="; exit 0; }
    sed -e "s#TEACHER_PKL: .*#TEACHER_PKL: $tpk#" -e "s#KD_WEIGHT: .*#KD_WEIGHT: $w#" cfgs/kitti_models/second_kd.yaml > cfgs/kitti_models/$name.yaml
    echo "TEACHER $T $(md5sum $tpk) KD_WEIGHT $w"
    watched $T $O timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --pretrained_model $OM --extra_tag $T
    rc=$?; echo "=== Q49 $T TRAIN EXIT $rc $(date -Is) ==="
    F=$O/ckpt/checkpoint_epoch_80.pth
    ls -l $F || { echo "=== Q49 $T NO CKPT ==="; exit 0; }
    bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --ckpt $F --extra_tag $T
    echo "=== Q49 $T EXIT $? $(date -Is) ===" ) }

for S in 1 2 3 4 5 6 7 8; do
  if [ $S -le 3 ]; then OR=$D/teacher_occ8_a.pkl; elif [ $S -le 6 ]; then OR=$D/teacher_occ8_b.pkl; else OR=$D/teacher_occ8_c.pkl; fi
  occft $S
  kd second_kd0_occ    $OR 0.0 kd0_occ_s$S
  kd second_kdorig_occ $OR 1.0 kdorig_occ_s$S
done
echo "=== Q49 ALL COMPLETE $(date -Is) ==="
