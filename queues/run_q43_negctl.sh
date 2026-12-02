#!/usr/bin/env bash
# Queue 43 -- negative control for the coin-flip model (2026-11-07): detectors that SHOULD share coins.
# Epoch 70 / 78 / 79 checkpoints of 4 runs vs their own epoch 80: object disagreement must be far below the ~8.6% of
# independent runs and grow with epoch distance; if it does not, the disagreement metric cannot detect shared coins.
# Waits for queue 42. Val inference only, single GPU each, ~5 min; outputs eval/epoch_E/val/negctl/result.pkl.
R=/mnt/sda1/up2093
while ! grep -q 'Q42 ALL COMPLETE' $R/queue42.log; do sleep 600; done
source $R/miniconda3/bin/activate adljepa; export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
echo "=== Q43 START $(date -Is) ==="
run() { g=$1; repo=$2; tag=$3; ep=$4
  ( cd $R/$repo/tools && export PYTHONPATH=$R/$repo && CUDA_VISIBLE_DEVICES=$g timeout 1800 python test.py --cfg_file cfgs/kitti_models/second.yaml \
      --batch_size 4 --workers 4 --ckpt $R/$repo/output/kitti_models/second/$tag/ckpt/checkpoint_epoch_$ep.pth --extra_tag $tag --eval_tag negctl \
      > $R/deep/q43_${tag}_e$ep.log 2>&1; echo "=== Q43 $tag e$ep EXIT $? $(date -Is) ===" ) }
for ep in 70 78 79; do
  run 0 adljepa-pristine theirenv_ft_s2 $ep & run 1 adljepa-variant varft_s1 $ep & run 2 adljepa-sigreg base_s1 $ep & run 3 adljepa-variant cw30_s1_ft_second $ep &
  wait
done
: > $R/deep/runs_negctl.txt
for ep in 70 78 79; do for t in pristine:theirenv_ft_s2 variant:varft_s1 sigreg:base_s1 variant:cw30_s1_ft_second; do
  a=${t%%:*}; n=${t#*:}; echo "$a.negctl_e$ep.$n $R/adljepa-$a/output/kitti_models/second/$n/eval/epoch_$ep/val/negctl/result.pkl" >> $R/deep/runs_negctl.txt; done; done
cd $R/deep && python kitti_deep.py extract --runs runs_negctl.txt --out ext_negctl > q43_extract.log 2>&1
echo "=== Q43 ALL COMPLETE $(date -Is) ==="
