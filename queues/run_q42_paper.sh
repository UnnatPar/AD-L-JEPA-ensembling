#!/usr/bin/env bash
# Queue 42 -- experiments for the short paper (2026-11-07). Three phases, sequential, 4x1080Ti.
#  B  theirenv_ft s4-s8: the strongest single SECOND recipe (original AD-L-JEPA: released SSL ckpt, upstream FT code,
#     their conda env; s1-s3 = 66.?/67.?/67.85, mean 67.29). Gives 8 seeds of the best recipe, the equal-K
#     control for "8 families (71.39-71.72) beat 8 seeds of the strongest model". ~3.4 h each, > 5 h = failed.
#  A  PV-RCNN x6 teacher (val 74.93: rmaefull s1-3 pristine + varradial s1-3 variant) -> train-split inference,
#     build_teacher.py (rescore mode, same as q39), distil into the q39 student recipe (varft, KD_WEIGHT 1), 3 seeds.
#  C  same-recipe teacher: theirenv_ft s1-s8 train-split inference -> teacher, distil 3 seeds. Pairs with q39
#     (8-family teacher) to test whether teacher diversity carries through to the student.
# Markers: "=== Q42 <tag> ... EXIT n", "NO CKPT", "=== Q42 ALL COMPLETE". Paths derive from the cfg name (q40 lesson).
set -x
R=/mnt/sda1/up2093; P=$R/adljepa-pristine; V=$R/adljepa-variant; D=$R/deep
E=/home/hz1922/anaconda3/envs/adjepa                      # their env, for theirenv training only
REL=$R/released/ad_l_jepa_released/checkpoint_epoch_30.pth
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled
echo "=== Q42 START $(date -Is) ==="

# ---- B: theirenv_ft s4-s8 (copy of run_box1_q13.sh loop) ----
for S in 4 5 6 7 8; do
  T=theirenv_ft_s$S
  ( export PATH=$E/bin:$PATH PYTHONPATH=$P PYTHONDONTWRITEBYTECODE=1; cd $P/tools || exit 1
    timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/second.yaml --pretrained_model $REL --extra_tag $T
    echo "=== Q42 $T TRAIN EXIT $? $(date -Is) ==="
    L=$(ls -t $P/output/kitti_models/second/$T/log_train_*.txt | head -1)
    echo "LOADCHECK $T: $(grep -a '==> Done (loaded' $L | head -1 | grep -oE 'loaded [0-9]+/[0-9]+')"   # expect 73/163
    F=$P/output/kitti_models/second/$T/ckpt/checkpoint_epoch_80.pth
    ls -l $F || { echo "=== Q42 $T NO CKPT ==="; exit 0; }
    bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/second.yaml --ckpt $F --extra_tag $T
    echo "=== Q42 $T EXIT $? $(date -Is) ===" )
done

source $R/miniconda3/bin/activate adljepa
# single-GPU inference: infer GPU REPO CFG TAG SPLIT(train|val)
infer() { g=$1; repo=$2; cfg=$3; tag=$4; sp=$5
  ( cd $R/$repo/tools && export PYTHONPATH=$R/$repo && \
    if [ $sp = train ]; then X=(--eval_tag train_split --set DATA_CONFIG.DATA_SPLIT.test train DATA_CONFIG.INFO_PATH.test "['kitti_infos_train.pkl']"); else X=(--eval_tag sanity_val); fi; \
    CUDA_VISIBLE_DEVICES=$g timeout 3600 python test.py --cfg_file cfgs/kitti_models/$cfg.yaml --batch_size 4 --workers 4 \
      --ckpt $R/$repo/output/kitti_models/$cfg/$tag/ckpt/checkpoint_epoch_80.pth --extra_tag $tag "${X[@]}" > $D/q42_${sp}_$tag.log 2>&1
    echo "=== Q42 INFER $sp $tag EXIT $? $(date -Is) ===" ) }
# distil 3 seeds from TEACHER_PKL with cfg NAME (copy of second_kd.yaml); output dir follows NAME
distil() { name=$1; tp=$2; pre=$3
  ( cd $V/tools || exit 1; export PYTHONPATH=$V
    sed "s#TEACHER_PKL: .*#TEACHER_PKL: $tp#" cfgs/kitti_models/second_kd.yaml > cfgs/kitti_models/$name.yaml
    grep -n TEACHER_PKL cfgs/kitti_models/$name.yaml; md5sum $tp
    for S in 1 2 3; do
      CK=$V/output/kitti_models/ad_l_jepa_kitti/var_s${S}/ckpt/checkpoint_epoch_30.pth; ls -l $CK || continue
      timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --pretrained_model $CK --extra_tag ${pre}_s$S
      echo "=== Q42 ${pre}_s$S TRAIN EXIT $? $(date -Is) ==="
      F=$V/output/kitti_models/$name/${pre}_s$S/ckpt/checkpoint_epoch_80.pth
      ls -l $F || { echo "=== Q42 ${pre}_s$S NO CKPT ==="; continue; }
      bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --ckpt $F --extra_tag ${pre}_s$S
      echo "=== Q42 ${pre}_s$S EXIT $? $(date -Is) ==="
    done ) }
tp() { echo $R/$1/output/kitti_models/$2/$3/eval/epoch_80/train/train_split/result.pkl; }

# ---- A: PV-RCNN x6 teacher ----
infer 0 adljepa-pristine pv_rcnn rmaefull_s1_ft_pv_rcnn val &          # sanity: must reproduce its recorded val mAP
infer 1 adljepa-pristine pv_rcnn rmaefull_s1_ft_pv_rcnn train &
infer 2 adljepa-pristine pv_rcnn rmaefull_s2_ft_pv_rcnn train &
infer 3 adljepa-pristine pv_rcnn rmaefull_s3_ft_pv_rcnn train &
wait
infer 0 adljepa-variant pv_rcnn varradial_s1_ft_pv_rcnn train &
infer 1 adljepa-variant pv_rcnn varradial_s2_ft_pv_rcnn train &
infer 2 adljepa-variant pv_rcnn varradial_s3_ft_pv_rcnn train &
wait
grep -a -A3 'Car AP_R40@0.70, 0.70' $D/q42_val_rmaefull_s1_ft_pv_rcnn.log | grep -a 3d
PVP=(); for s in 1 2 3; do PVP+=($(tp adljepa-pristine pv_rcnn rmaefull_s${s}_ft_pv_rcnn) $(tp adljepa-variant pv_rcnn varradial_s${s}_ft_pv_rcnn)); done
ls -l "${PVP[@]}" || { echo "=== Q42 PV TEACHER MISSING ==="; }
(cd $V/tools && PYTHONPATH=$V python build_teacher.py --out $D/teacher_pv6.pkl "${PVP[@]}") && distil second_kdpv $D/teacher_pv6.pkl kdpv

# ---- C: same-recipe teacher (theirenv_ft x8) ----
for S in 2 3 4 5; do infer $((S-2)) adljepa-pristine second theirenv_ft_s$S train & done; wait
for S in 6 7 8; do infer $((S-6)) adljepa-pristine second theirenv_ft_s$S train & done; wait
OP=(); for S in 1 2 3 4 5 6 7 8; do OP+=($(tp adljepa-pristine second theirenv_ft_s$S)); done
ls -l "${OP[@]}" || { echo "=== Q42 ORIG TEACHER MISSING ==="; }
(cd $V/tools && PYTHONPATH=$V python build_teacher.py --out $D/teacher_orig8.pkl "${OP[@]}") && distil second_kdorig $D/teacher_orig8.pkl kdorig
echo "=== Q42 ALL COMPLETE $(date -Is) ==="
