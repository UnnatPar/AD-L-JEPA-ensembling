#!/usr/bin/env bash
# Post-queue analyses (2026-11-08). After q43: negative control. After q45 (theirenv n=24): full refresh of every
# paper JSON (old outputs kept under v2/). Markers: "=== POST <step> <date>" + "exit n" in post.log.
R=/mnt/sda1/up2093; cd $R/deep || exit 1
source $R/miniconda3/bin/activate adljepa
st() { echo "=== POST $1 $(date -Is) ==="; }
until grep -aq 'Q43 ALL COMPLETE' $R/queue43.log 2>/dev/null; do sleep 600; done
st negctl; CUDA_VISIBLE_DEVICES=3 python negctl.py > negctl.log 2>&1; echo "exit $?"
until grep -aq 'Q45 ALL COMPLETE' $R/queue45.log 2>/dev/null; do sleep 600; done
mkdir -p v2 && for f in found.npz analysis.json proof.json struct_perclass.json paper_stats.json paper_ens.json paper_extra.json runs.txt; do [ -e v2/$f ] || cp -p $f v2/$f; done
st ext;     CUDA_VISIBLE_DEVICES=3 python refresh_ext.py > refresh_ext.log 2>&1; echo "exit $?"
st stats;   CUDA_VISIBLE_DEVICES=3 python paper_stats.py > paper_stats.log 2>&1; echo "exit $?"
st analyze; CUDA_VISIBLE_DEVICES=3 python kitti_deep_analyze.py > analyze.log 2>&1; echo "exit $?"
st proof;   python kitti_deep_proof.py > proof.log 2>&1; echo "exit $?"
st struct;  python kitti_deep_struct.py > struct.log 2>&1; echo "exit $?"
st extra;   CUDA_VISIBLE_DEVICES=3 python paper_extra.py > paper_extra.log 2>&1; echo "exit $?"
st null;    CUDA_VISIBLE_DEVICES=3 python null_arms.py theirenv > null_arms_theirenv24.log 2>&1; echo "exit $?"
            CUDA_VISIBLE_DEVICES=3 python null_arms.py base > null_arms_base.log 2>&1; echo "exit $?"
st ens;     python paper_ens.py > paper_ens.log 2>&1; echo "exit $?"
st kcurve;  python paper_kcurve.py > paper_kcurve.log 2>&1; echo "exit $?"
st DONE
