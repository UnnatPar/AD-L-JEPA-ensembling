#!/usr/bin/env bash
# Queue 49b (2026-11-30) -- ALSO distillation (user: distillation for AD-L-JEPA, Occupancy-MAE AND ALSO). Starts after q49 (Occ-MAE).
# Generated from run_queue49.sh by sed: arm/teacher/tags renamed, init = ALSO released KITTI3D ckpt, load check 156/163.
# Exact copy of the AD-L-JEPA design in q44/q46 with the init swapped (REL -> ALSO also_kitti3d_e499.ckpt):
#   alsoft_sS        plain FT, sigreg run_ft_pipeline_direct.sh            (= released_sS)
#   kd0_also_sS      KD_WEIGHT 0 control, variant second_kd.yaml           (= kd0_rel_sS)
#   kdorig_also_sS   8-seed ALSO teacher, rescore, KD_WEIGHT 1          (= kdorig_rel_sS)
# Teacher rotation as kdorig_rel: s1-3 also_te s1-8 (T1), s4-6 s9-16 (T2), s7-8 s17-24 (T3). kd0 uses the same rows.
# n=8 per arm, unfixed seeds, interleaved by seed so a stop leaves arms balanced. 24 runs x ~3.4 h ~ 82 h + ~1 h teachers.
# Load check runs DURING training (aborts within minutes on a wrong load instead of after 3.4 h); must be loaded 156/163 (3D + 2D backbone, as in q48 also_te).
# Markers: "=== Q49B <tag> TRAIN EXIT n", "=== Q49B <tag> EXIT n", "BADLOAD", "NO CKPT", "MISSING", "=== Q49B ALL COMPLETE".
set -x
R=/mnt/sda1/up2093; V=$R/adljepa-variant; D=$R/deep
OM=$R/ext_methods/also_kitti3d_e499.ckpt
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled
until grep -aq "Q49 ALL COMPLETE" $R/queue49.log 2>/dev/null; do sleep 600; done
echo "=== Q49B START $(date -Is) ==="
source $R/miniconda3/bin/activate adljepa
ls -l $OM && md5sum $OM || { echo "=== Q49B INIT MISSING ==="; exit 1; }

infer() { g=$1; tag=$2
  [ -e $(tp $tag) ] && { echo "=== Q49B INFER $tag CACHED ==="; return; }
  ( cd $R/adljepa-pristine/tools && export PYTHONPATH=$R/adljepa-pristine && \
    CUDA_VISIBLE_DEVICES=$g timeout 3600 python test.py --cfg_file cfgs/kitti_models/second.yaml --batch_size 4 --workers 4 \
      --ckpt $R/adljepa-pristine/output/kitti_models/second/$tag/ckpt/checkpoint_epoch_80.pth --extra_tag $tag --eval_tag train_split \
      --set DATA_CONFIG.DATA_SPLIT.test train DATA_CONFIG.INFO_PATH.test "['kitti_infos_train.pkl']" > $D/q49b_train_$tag.log 2>&1
    echo "=== Q49B INFER $tag EXIT $? $(date -Is) ===" ) }
tp() { echo $R/adljepa-pristine/output/kitti_models/second/$1/eval/epoch_80/train/train_split/result.pkl; }

# ---- teachers: train-split inference for also_te s1-24, 4 at a time ----
for B in 0 4 8 12 16 20; do for g in 0 1 2 3; do infer $g also_te_s$((B+g+1)) & done; wait; done
mkt() { out=$1; a=$2; b=$3; P=(); for S in $(seq $a $b); do P+=($(tp also_te_s$S)); done
  [ -e $out ] && { echo "=== Q49B TEACHER $out CACHED ==="; return; }
  ls -l "${P[@]}" > /dev/null && (cd $V/tools && PYTHONPATH=$V python build_teacher.py --out $out "${P[@]}") || echo "=== Q49B TEACHER $out MISSING ==="; }
mkt $D/teacher_also8_a.pkl 1 8
mkt $D/teacher_also8_b.pkl 9 16
mkt $D/teacher_also8_c.pkl 17 24
md5sum $D/teacher_also8_*.pkl

# run CMD in its own process group; watch LOGDIR for the load line; kill the group if it is not "loaded 156/163"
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
  if [ "$LD" != "loaded 156/163" ]; then kill -- -$PID 2>/dev/null; sleep 20; kill -9 -- -$PID 2>/dev/null; echo "=== Q49B $T BADLOAD ==="; wait $PID; return 1; fi
  wait $PID; return $?; }

alsoft() { S=$1; T=alsoft_s$S; O=$R/adljepa-sigreg/output/kitti_models/second/$T
  ls $O/eval/epoch_80/val/default/log_eval_*.txt >/dev/null 2>&1 && { echo "=== Q49B $T SKIPPED (done) ==="; return; }
  watched $T $O env ROOT=$R timeout 21600 bash $R/adljepa-sigreg/tools/scripts/run_ft_pipeline_direct.sh $T "$OM" second
  echo "=== Q49B $T EXIT $? $(date -Is) ==="; }
kd() { name=$1; tpk=$2; w=$3; T=$4
  ( cd $V/tools || exit 1; export PYTHONPATH=$V; O=$V/output/kitti_models/$name/$T
    ls $O/eval/epoch_80/val/default/log_eval_*.txt >/dev/null 2>&1 && { echo "=== Q49B $T SKIPPED (done) ==="; exit 0; }
    ls -l $tpk || { echo "=== Q49B $T TEACHER MISSING ==="; exit 0; }
    sed -e "s#TEACHER_PKL: .*#TEACHER_PKL: $tpk#" -e "s#KD_WEIGHT: .*#KD_WEIGHT: $w#" cfgs/kitti_models/second_kd.yaml > cfgs/kitti_models/$name.yaml
    echo "TEACHER $T $(md5sum $tpk) KD_WEIGHT $w"
    watched $T $O timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --pretrained_model $OM --extra_tag $T
    rc=$?; echo "=== Q49B $T TRAIN EXIT $rc $(date -Is) ==="
    F=$O/ckpt/checkpoint_epoch_80.pth
    ls -l $F || { echo "=== Q49B $T NO CKPT ==="; exit 0; }
    bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --ckpt $F --extra_tag $T
    echo "=== Q49B $T EXIT $? $(date -Is) ===" ) }

for S in 1 2 3 4 5 6 7 8; do
  if [ $S -le 3 ]; then OR=$D/teacher_also8_a.pkl; elif [ $S -le 6 ]; then OR=$D/teacher_also8_b.pkl; else OR=$D/teacher_also8_c.pkl; fi
  alsoft $S
  kd second_kd0_also    $OR 0.0 kd0_also_s$S
  kd second_kdorig_also $OR 1.0 kdorig_also_s$S
done
echo "=== Q49B ALL COMPLETE $(date -Is) ==="
