#!/usr/bin/env bash
# Queue 46 -- matched-design distillation (2026-11-08; plan in experiments-table.md, ledger "PLAN (matched-design").
# Every q44/q46 arm to n=8, released AD-L-JEPA SSL init, unfixed seeds (labels only), interleaved by seed so a stop
# leaves the arms balanced:
#   released_s4-8      plain fine-tune of the released ckpt, our code (sigreg repo, run_ft_pipeline_direct.sh, as s1-3)
#   kd0_rel_s4-8       KD_WEIGHT 0 control, teacher rows rotate with kd8_rel
#   kd8_rel_s4-8       8-family teacher       s4-6: seed set 2,  s7-8: seed set 3   (s1-3 in q44: seed set 1)
#   kdpv_rel_s4-8      PV-RCNN x6 teacher     s4: T1 (rmaefull+varradial),  s5-8: T2 (adljradial+varradialmy)
#   kdorig_rel_s4-8    8-seed AD-L-JEPA       s4-6: theirenv s9-16,  s7-8: theirenv s17-24  (s1-3 in q44: s1-8)
# Teachers: build_teacher.py (rescore mode, the q39 rule) on train-split inference. Waits for q45 (needs s9-24).
# ~3.4 h per run; > 5 h = failed. LOADCHECK must be 73/163.
# Markers: "=== Q46 <tag> TRAIN EXIT n", "=== Q46 <tag> EXIT n", "NO CKPT", "BADLOAD", "MISSING", "=== Q46 ALL COMPLETE".
set -x
R=/mnt/sda1/up2093; V=$R/adljepa-variant; D=$R/deep
REL=$R/released/ad_l_jepa_released/checkpoint_epoch_30.pth
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 WANDB_MODE=disabled
until grep -aq 'Q45 ALL COMPLETE' $R/queue45.log 2>/dev/null; do sleep 600; done
echo "=== Q46 START $(date -Is) ==="
source $R/miniconda3/bin/activate adljepa

infer() { g=$1; repo=$2; cfg=$3; tag=$4
  [ -e $R/$repo/output/kitti_models/$cfg/$tag/eval/epoch_80/train/train_split/result.pkl ] && { echo "=== Q46 INFER $tag CACHED ==="; return; }
  ( cd $R/$repo/tools && export PYTHONPATH=$R/$repo && \
    CUDA_VISIBLE_DEVICES=$g timeout 3600 python test.py --cfg_file cfgs/kitti_models/$cfg.yaml --batch_size 4 --workers 4 \
      --ckpt $R/$repo/output/kitti_models/$cfg/$tag/ckpt/checkpoint_epoch_80.pth --extra_tag $tag --eval_tag train_split \
      --set DATA_CONFIG.DATA_SPLIT.test train DATA_CONFIG.INFO_PATH.test "['kitti_infos_train.pkl']" > $D/q46_train_$tag.log 2>&1
    echo "=== Q46 INFER $tag EXIT $? $(date -Is) ===" ) }
tp() { echo $R/$1/output/kitti_models/$2/$3/eval/epoch_80/train/train_split/result.pkl; }
# 8-family member (repo, tag) for seed index S
fam() { S=$1; echo "adljepa-sigreg:scratch_s$S adljepa-pristine:theirenv_ft_s$S adljepa-variant:varft_s$S adljepa-variant:varsigft_s$S" \
  "adljepa-variant:varradialmy_s${S}_ft_second adljepa-pristine:rmaefull_s${S}_ft_second adljepa-variant:cw30_s${S}_ft_second adljepa-variant:segft_cw30_s${S}_ft_second"; }
batch() { cfg=$1; shift; i=0; for rt in "$@"; do infer $((i % 4)) ${rt%%:*} $cfg ${rt#*:} & i=$((i+1)); [ $((i % 4)) = 0 ] && wait; done; wait; }

# ---- teachers ----
batch second $(fam 2) $(fam 3)
batch pv_rcnn adljepa-pristine:adljradial_s1_ft_pv_rcnn adljepa-pristine:adljradial_s2_ft_pv_rcnn adljepa-pristine:adljradial_s3_ft_pv_rcnn \
              adljepa-variant:varradialmy_s1_ft_pv_rcnn_r2 adljepa-variant:varradialmy_s2_ft_pv_rcnn adljepa-variant:varradialmy_s3_ft_pv_rcnn
batch second $(for S in $(seq 9 24); do echo adljepa-pristine:theirenv_ft_s$S; done)
mkc() { out=$1; cfg=$2; shift 2; P=(); for rt in "$@"; do P+=($(tp ${rt%%:*} $cfg ${rt#*:})); done
  ls -l "${P[@]}" > /dev/null && (cd $V/tools && PYTHONPATH=$V python build_teacher.py --out $out "${P[@]}") || echo "=== Q46 TEACHER $out MISSING ==="; }
mkc $D/teacher_8fam_s2.pkl second $(fam 2)
mkc $D/teacher_8fam_s3.pkl second $(fam 3)
mkc $D/teacher_pv6b.pkl pv_rcnn adljepa-pristine:adljradial_s1_ft_pv_rcnn adljepa-pristine:adljradial_s2_ft_pv_rcnn adljepa-pristine:adljradial_s3_ft_pv_rcnn \
    adljepa-variant:varradialmy_s1_ft_pv_rcnn_r2 adljepa-variant:varradialmy_s2_ft_pv_rcnn adljepa-variant:varradialmy_s3_ft_pv_rcnn
mkc $D/teacher_orig8_b.pkl second $(for S in $(seq 9 16); do echo adljepa-pristine:theirenv_ft_s$S; done)
mkc $D/teacher_orig8_c.pkl second $(for S in $(seq 17 24); do echo adljepa-pristine:theirenv_ft_s$S; done)
md5sum $D/teacher_*.pkl

# ---- students ----
released() { S=$1; T=released_s$S
  ROOT=$R bash $R/adljepa-sigreg/tools/scripts/run_ft_pipeline_direct.sh $T "$REL" second
  echo "=== Q46 $T EXIT $? $(date -Is) ==="
  L=$(ls -t $R/adljepa-sigreg/output/kitti_models/second/$T/log_train_*.txt | head -1)
  echo "LOADCHECK $T: $(grep -a '==> Done (loaded' $L | head -1 | grep -oE 'loaded [0-9]+/[0-9]+')"; }
kd() { name=$1; tpk=$2; w=$3; T=$4
  ( cd $V/tools || exit 1; export PYTHONPATH=$V
    ls -l $tpk || { echo "=== Q46 $T TEACHER MISSING ==="; exit 0; }
    sed -e "s#TEACHER_PKL: .*#TEACHER_PKL: $tpk#" -e "s#KD_WEIGHT: .*#KD_WEIGHT: $w#" cfgs/kitti_models/second_kd.yaml > cfgs/kitti_models/$name.yaml
    echo "TEACHER $T $(md5sum $tpk) KD_WEIGHT $w"
    timeout 18000 bash ./scripts/dist_train.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --pretrained_model $REL --extra_tag $T
    echo "=== Q46 $T TRAIN EXIT $? $(date -Is) ==="
    L=$(ls -t $V/output/kitti_models/$name/$T/log_train_*.txt | head -1)
    LD=$(grep -a '==> Done (loaded' $L | head -1 | grep -oE 'loaded [0-9]+/[0-9]+'); echo "LOADCHECK $T: $LD"
    [ "$LD" = "loaded 73/163" ] || { echo "=== Q46 $T BADLOAD ==="; exit 0; }
    F=$V/output/kitti_models/$name/$T/ckpt/checkpoint_epoch_80.pth
    ls -l $F || { echo "=== Q46 $T NO CKPT ==="; exit 0; }
    bash ./scripts/dist_test.sh 4 --cfg_file cfgs/kitti_models/$name.yaml --ckpt $F --extra_tag $T
    echo "=== Q46 $T EXIT $? $(date -Is) ===" ) }
for S in 4 5 6 7 8; do
  if [ $S -le 6 ]; then F8=$D/teacher_8fam_s2.pkl; OR=$D/teacher_orig8_b.pkl; else F8=$D/teacher_8fam_s3.pkl; OR=$D/teacher_orig8_c.pkl; fi
  if [ $S -le 4 ]; then PV=$D/teacher_pv6.pkl; else PV=$D/teacher_pv6b.pkl; fi
  released $S
  kd second_kd0_rel   $F8 0.0 kd0_rel_s$S
  kd second_kd8_rel   $F8 1.0 kd8_rel_s$S
  kd second_kdpv_rel  $PV 1.0 kdpv_rel_s$S
  kd second_kdorig_rel $OR 1.0 kdorig_rel_s$S
done
echo "=== Q46 ALL COMPLETE $(date -Is) ==="
