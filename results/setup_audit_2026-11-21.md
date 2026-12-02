# Setup audit (2026-11-21): every paper number -> runs -> setup

Main setup (verified from log_train headers of all 48 runs: theirenv_ft s1-24, scratch/also/occmae_te s1-8):
devbox05 4x GTX 1080 Ti; adljepa-pristine (upstream OpenPCDet fork) + authors' conda env (hz1922 adjepa);
cfgs/kitti_models/second.yaml unmodified: total batch 16 (4x4), 80 ep, adam_onecycle LR 0.003, wd 0.01, grad clip 10,
aug gt_sampling + flip(x) + rot +-pi/4 + scale 0.95-1.05; fix_random_seed False; eval = epoch_80 ckpt only; KITTI val 3769.
Inits: ALSO released KITTI3D e499 (156/163; pretrained on the same 3712 train frames, 0 overlap with val);
AD-L-JEPA released SSL epoch_30 (73/163; ad_l_jepa_kitti.yaml: train split, mask 0.5, 30 ep, gt_sampling ON);
Occ-MAE pretrained here: official repo voxel_mae_kitti.yaml (identical to ext_methods/Occupancy-MAE except batch 4->2/GPU),
train split, mask 0.5, 30 ep, gt_sampling ON. One ckpt per method, fixed across seeds.

| result | value | source | setup |
|---|---|---|---|
| seed sd / method sd / ICC | 0.62 / 0.40 / 0.29, F(3,28)=4.28 | q48_coin.json mAP (recomputed) | main, 4x8 (ADL s1-8) |
| vs scratch Holm | ADL 0.007, ALSO 0.09, Occ 0.11 | ledger analysis 1 | main |
| best-of-3 vs self-reports | P=0 for ALSO 67.68, Occ 68.24, ADL 67.92 | transcript table | main |
| contested 26% (Car 21, Ped 48, Cyc 35) | | q48_coin.json C | main, 32 det |
| disagreement 8.5 vs 9.4%, ratio 0.867 | | q48_coin.json T2/T3 | main |
| Rasch held-out max 1.7 / mean 0.8 pp | | q48_coin.json T1 rasch_contested | main |
| ensemble +4.3 (3.84 ALSO, 4.16 ADL, 4.25 scratch, 4.81 Occ) | | q48_ens.json summary | main; avg fusion, BEV IoU 0.55 (code default, never tuned) |
| ensemble sd 0.19 | 70.97/70.88/71.25 | q48_ens adljepa*, K8 | main, ADL only |
| power 5 / 18 | sigma 0.60 from OLD 74-detector pool (ledger 11-07) | -> with 0.62: 5 / 20 (0.75: 9) | |
| distill +1.18, exact p 0.0003, Holm-3 0.0009 | kdorig 67.93 vs released 66.75 | q46_final.json | DEVIATION: adljepa-variant (KD) / adljepa-sigreg (comparator) + MY env (miniconda adljepa); teacher fused in 'rescore' mode (not avg); teacher rotates s1-3 T1(s1-8) s4-6 T2(s9-16) s7-8 T3(s17-24); KD weight 1, min score 0.1, cfg otherwise == second.yaml. Baselines agree across stacks: kd0 66.61, released 66.75, ADL main n=24 66.69 |
| published 1.6-2.9 vs scratch | ADL +1.56 (own scratch 66.36), ALSO +2.33, Occ +2.89 (both vs ALSO's 65.35) | papers | |
| published 0.4-1.3 between methods | ADL Table 1 pairwise: Occ-ALSO 0.44, ADL-Occ 0.84, ADL-ALSO 1.28 | ADL Table 1 | not self-reports |
