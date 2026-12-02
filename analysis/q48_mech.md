# q48_mech — why does a seed ensemble beat its members? False positives and localization (queued 2026-11-28)

The paper states the mechanisms BEFORE the method and tests each AFTER it. This run covers the false-positive (ranking) and
localization channels; the miss channel is only checked through max recall. Fusion = `kitti_ensemble.fuse` (BEV IoU 0.55).
`rescore` = summed member scores / K with the top member's box (score fusion only); `avg` = same scores with the score-weighted
average box (the paper's ensemble). avg − rescore isolates box averaging.

| Channel | Why (decorrelation across seeds) | Where (payoff) |
|---|---|---|
| False positives / ranking | support of each member detection = other members with a same-class box at BEV IoU ≥ 0.55; prediction: FPs mostly lone (support 0), TPs mostly supported | precision at recall 0.1..0.9 per class: members (mean) vs rescore vs avg; rescore − members AP |
| Localization | (members' boxes differ; averaging cancels part of the error) | share of objects with a box at IoU ≥ 0.7/0.5/0.5, Car near-miss share (best IoU 0.55–0.70), mean IoU of found boxes; avg − rescore AP |
| Misses (check only) | — | max recall of each PR curve: members vs rescore vs avg |

TP/FP labels for the support test are an approximation: 3D IoU with a same-class GT box ≥ 0.7 (Car) / 0.5 (Ped, Cyc); no difficulty
filter, no duplicate handling, DontCare not used. AP, precision and localization use the official-style extract as before.

## Before running: check run paths (not verifiable from the laptop repo)
The script looks up each run in `kitti_ensemble.RUNS` (read from `/mnt/sda1/up2093/deep/runs.txt`, lines `name path`), else assumes
`/mnt/sda1/up2093/adljepa-pristine/output/kitti_models/second/<tag>/eval/epoch_80/val/default/result.pkl`, with tags
`scratch_te_s9`, `also_te_s17`, ... (q48d / q48e) and `theirenv_ft_s9`, ... (AD-L-JEPA). If the log prints `SKIP <block>` for an
s9-16 block, find the real result.pkl paths (queue48d.log / queue48e.log) and append `q48.<arm>_te_s<N> <path>` lines to runs.txt,
then rerun. Do not edit the script for this. Missing blocks only reduce coverage; the s1-8 blocks are enough for a first read.
Use the same environment that ran q48_union.py (it imports kitti_ensemble / pcdet the same way).

## Run (devbox05, per CONTEXT.md access rules)
```
cd /mnt/sda1/up2093/deep
python q48_mech.py --selftest            # no data; must print "selftest OK"
python q48_mech.py > q48_mech.log        # 2 fusions (rescore, avg) + one GPU support pass per block
cp q48_mech.json q48_mech.log <repo>/paper/data/      # paper/ stays uncommitted
```
Sanity checks (stop and report if they fail):
- avg mAP per s1-8 block = q48_ens.json K8 (scratch 69.95, also 70.18, occmae 71.05, adljepa 70.97); adljepa s9-16 70.88, s17-24 71.25.
- adljepa rescore mAP = paper_extra.json R/ens8_blocks rescore: s1-8 69.23, s9-16 69.43, s17-24 69.34.

## Report back
1. The AP lines (members → rescore → avg, per class) for every block.
2. Per class, precision at recall 0.3 / 0.5 / 0.7 and max recall for members, rescore, avg.
3. Per class, box-at-threshold share, Car near-miss share, mean IoU of found boxes (members / rescore / avg).
4. Per class, FP lone share and mean support vs TP lone share and mean support.
State plainly which predictions hold and which do not; do not re-tune the fusion.
