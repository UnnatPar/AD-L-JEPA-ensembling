#!/usr/bin/env bash
# Queue 44 -- distillation into the ORIGINAL AD-L-JEPA student (2026-11-07). Replaces q42 phases A and C, whose
# students were varft (variant SSL ckpt): there was no reason for the variant init. Student here = released AD-L-JEPA
# SSL ckpt + second_kd.yaml (variant repo only for the KD dataset/head code; adljepa env). Comparators: 'released'
# recipe (same init, plain FT) and the matched control (KD_WEIGHT 0, same teacher rows in the pipeline).
#  0  wait for q42 phase B to end (theirenv_ft_s8 EXIT), then stop q42 (its A/C would train varft students).
#  1  teachers: PV-RCNN x6 train-split inference -> teacher_pv6.pkl; theirenv_ft s1-s8 -> teacher_orig8.pkl
#  2  distil, 3 seeds each, in priority order: kdpv_rel, kd0_rel (control), kd8_rel (8-family, q39 teacher), kdorig_rel
#  3  write "=== Q42 ALL COMPLETE" to queue42.log so q43 (negative control) starts.
# ~3.4 h per student, > 5 h = failed; LOADCHECK must say loaded 73/163 (same as theirenv_ft) or the arm is aborted.
# Markers: "=== Q44 <tag> ... EXIT n", "NO CKPT", "BADLOAD", "MISSING", "=== Q44 ALL COMPLETE".
set -x
R=/mnt/sda1/up2093; V=$R/adljepa-variant; D=$R/deep
REL=$R/released/ad_l_jepa_released/checkpoint_epoch_30.pth
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled
echo "=== Q44 START $(date -Is) ==="

# ---- 0: stop q42 after phase B ----
until grep -aqE 'Q42 theirenv_ft_s8 (EXIT|NO CKPT)' $R/queue42.log; do sleep 60; done
pkill -u up2093 -f run_queue42.sh; sleep 5
pkill -u up2093 -f -- '--eval_tag (train_split|sanity_val)'; sleep 20
echo "=== Q44 STOPPED Q42 $(date -Is) ==="; nvidia-smi --query-gpu=memory.used --format=csv,noheader

source $R/miniconda3/bin/activate adljepa
infer() { g=$1; repo=$2; cfg=$3; tag=$4; sp=$5
  ( cd $R/$repo/tools && export PYTHONPATH=$R/$repo && \
    if [ $sp = train ]; then X=(--eval_tag train_split --set DATA_CONFIG.DATA_SPLIT.test train DATA_CONFIG.INFO_PATH.test "['kitti_infos_train.pkl']"); else X=(--eval_tag sanity_val); fi; \
    CUDA_VISIBLE_DEVICES=$g timeout 3600 python test.py --cfg_file cfgs/kitti_models/$cfg.yaml --batch_size 4 --workers 4 \
      --ckpt $R/$repo/output/kitti_models/$cfg/$tag/ckpt/checkpoint_epoch_80.pth --extra_tag $tag "${X[@]}" > $D/q44_${sp}_$tag.log 2>&1
    echo "=== Q44 INFER $sp $tag EXIT $? $(date -Is) ===" ) }
tp() { echo $R/$1/output/kitti_models/$2/$3/eval/epoch_80/train/train_split/result.pkl; }
# distil NAME TEACHER_PKL KD_WEIGHT PREFIX : 3 seeds, released init; output dir follows NAME
distil() { name=$1; tp=$2; w=$3; pre=$4
  ( cd $V/tools || exit 1; export PYTHONPATH=$V
    ls -l $tp || { echo "=== Q44 $pre TEACHER MISSING ==="; exit 0; }
    sed -e "s#TEACHER_PKL: .*#TEACHER_PKL: $tp#" -e "s#KD_WEIGHT: .*#KD_WEIGHT: $w#" cfgs/kitti_models/second_kd.yaml > cfgs/kitti_models/$name.yaml
    grep -n 'TEACHER_PKL\|KD_WEIGHT' cfgs/kitti_models/$name.yaml; md5sum $tp
    for S in 1 2 3; do
      T=${pre}_s$S
      timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --pretrained_model $REL --extra_tag $T
      echo "=== Q44 $T TRAIN EXIT $? $(date -Is) ==="
      L=$(ls -t $V/output/kitti_models/$name/$T/log_train_*.txt | head -1)
      LD=$(grep -a '==> Done (loaded' $L | head -1 | grep -oE 'loaded [0-9]+/[0-9]+'); echo "LOADCHECK $T: $LD"
      [ "$LD" = "loaded 73/163" ] || { echo "=== Q44 $T BADLOAD ==="; exit 0; }
      F=$V/output/kitti_models/$name/$T/ckpt/checkpoint_epoch_80.pth
      ls -l $F || { echo "=== Q44 $T NO CKPT ==="; continue; }
      bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --ckpt $F --extra_tag $T
      echo "=== Q44 $T EXIT $? $(date -Is) ==="
    done ) }

# ---- 1: teachers ----
infer 0 adljepa-pristine pv_rcnn rmaefull_s1_ft_pv_rcnn val &          # sanity: must reproduce its recorded val mAP
infer 1 adljepa-pristine pv_rcnn rmaefull_s1_ft_pv_rcnn train &
infer 2 adljepa-pristine pv_rcnn rmaefull_s2_ft_pv_rcnn train &
infer 3 adljepa-pristine pv_rcnn rmaefull_s3_ft_pv_rcnn train &
wait
infer 0 adljepa-variant pv_rcnn varradial_s1_ft_pv_rcnn train &
infer 1 adljepa-variant pv_rcnn varradial_s2_ft_pv_rcnn train &
infer 2 adljepa-variant pv_rcnn varradial_s3_ft_pv_rcnn train &
infer 3 adljepa-pristine second theirenv_ft_s2 train &
wait
grep -a -A3 'Car AP_R40@0.70, 0.70' $D/q44_val_rmaefull_s1_ft_pv_rcnn.log | grep -a 3d
for S in 3 4 5 6; do infer $((S-3)) adljepa-pristine second theirenv_ft_s$S train & done; wait
for S in 7 8; do infer $((S-7)) adljepa-pristine second theirenv_ft_s$S train & done; wait
PVP=(); for s in 1 2 3; do PVP+=($(tp adljepa-pristine pv_rcnn rmaefull_s${s}_ft_pv_rcnn) $(tp adljepa-variant pv_rcnn varradial_s${s}_ft_pv_rcnn)); done
OP=(); for S in 1 2 3 4 5 6 7 8; do OP+=($(tp adljepa-pristine second theirenv_ft_s$S)); done
ls -l "${PVP[@]}" && (cd $V/tools && PYTHONPATH=$V python build_teacher.py --out $D/teacher_pv6.pkl "${PVP[@]}") || echo "=== Q44 PV TEACHER MISSING ==="
ls -l "${OP[@]}" && (cd $V/tools && PYTHONPATH=$V python build_teacher.py --out $D/teacher_orig8.pkl "${OP[@]}") || echo "=== Q44 ORIG TEACHER MISSING ==="

# ---- 2: students (released init) ----
distil second_kdpv_rel   $D/teacher_pv6.pkl      1.0 kdpv_rel
distil second_kd0_rel    $D/teacher_8fam_s1.pkl  0.0 kd0_rel
distil second_kd8_rel    $D/teacher_8fam_s1.pkl  1.0 kd8_rel
distil second_kdorig_rel $D/teacher_orig8.pkl    1.0 kdorig_rel

echo "=== Q44 ALL COMPLETE $(date -Is) ==="
echo "=== Q42 ALL COMPLETE (via q44) $(date -Is) ===" >> $R/queue42.log
