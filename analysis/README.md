# Why KITTI val resists positive deltas (2026-11-04)

Tools: `tools/kitti_deep.py` (exact per-frame decomposition of the official 3D AP R40 moderate; `check` reproduces
get_official_eval_result to 1e-13 on base_s1), `tools/kitti_deep_analyze.py`, `tools/kitti_deep_coin.py`,
`tools/kitti_deep_pv.py`. Inputs: 110 epoch-80 val result.pkl (98 SECOND, 12 PV-RCNN; list in `runs.txt`).
Output: `analysis.json`. Drive mapping from the KITTI object devkit (train_rand / train_mapping).

1. Size. Valid moderate GT: Car 7874, Ped 1739, Cyc 544. One Cyc object = 0.18 Cyc AP = 0.06 mAP.
   Val = 3769 frames but only 45 drives (one drive 577 frames). Drive-bootstrap sd of a single model's mAP 4.7;
   paired drive-bootstrap sd of a two-model difference 0.5-0.8 mAP (frame bootstrap 0.6).
2. Pools (98 SECOND detectors, F1-optimal threshold each). Found by >95% / 5-95% / <5% of detectors:
   Car 62 / 27 / 11%, Ped 24 / 54 / 22%, Cyc 39 / 44 / 17%. Never-found: median 28 pts / 40 m (Car), occluded.
   Union recall over detectors 86-93% vs single-detector 53-78%.
3. Independent coin flips. Pairwise object disagreement observed 906 vs 893 predicted by independent Bernoulli(p_o)
   draws (ratio 0.96-1.03 per class). Disagreement is 8.6-9.0% for every pair type: FT seed, SSL seed, pretrained vs
   scratch, vs collapsed SSL, vs released ckpt, variant vs +SIGReg. Methods do not change p_o; they re-draw the coins.
   Recall sd across seeds exceeds the coin prediction (Car 0.55 vs 0.21): an extra correlated per-run component
   (operating point, cf. q37).
4. Box precision. 49% of contested Car misses had a box at IoU 0.55-0.70; 45% of all Car misses; 8.8% of Car TPs sit
   at IoU 0.70-0.75.
5. Real gain for contrast: PV-RCNN (+~3 Car AP) finds 7-11% of SECOND's never-found objects and +5-14 points on
   contested, i.e. it changes p_o; no SSL variant does.

## Proof of the coin-flip model (`tools/kitti_deep_proof.py`, `proof.json`)

Model: logit P(detector d finds object o) = a_d (permissiveness) + b_o (findability), independent across detectors;
fitted on 87 healthy SECOND fine-tunes (36 recipes). Positive controls: 5 frozen-encoder SECOND, 12 PV-RCNN.
- T1 held-out: coin from a random half predicts the other half's per-object find rate within 1.1 points (20 splits).
- T2 disagreement observed/predicted: seed twins 0.95, different recipes 0.97, PV vs PV 0.89; frozen vs full 1.17,
  PV-RCNN vs SECOND 1.36 (controls break the model). ~890-900 objects flip per SECOND pair, net 69-84.
- T3 recipe effect is real but tiny: twins agree 1.6% more than different recipes (permutation p = 0.010), ~15 objects.
- T4 recall-vs-distance spread exceeds pure coins at range (Car 40-50 m sd 2.4 vs 0.8), but residuals carry no recipe
  effect in any of 16 bins (permutation ANOVA, all p > 0.09): extra spread is per-run, not per-method.
Slides 5-7 of the review deck (tools/make_review_deck.py) show T1/T2/T4.

## Correction: duplicate detectors (2026-11-04)
hzenv_ftfinal, hzenv_gpu0 and pristine_ftfinal are the authors' released fine-tune evaluated again (0 disagreements with
their_ft_final). Excluded; their_ft_final / theirs_resume80 / newckpt_adjepa treated as one recipe. Rerun: 84 healthy
detectors, 33 recipes; ratios unchanged (twins 0.947, different 0.968, frozen 1.17, PV 1.36); recipe effect 2.2%
(~20 objects of ~900, permutation p < 0.001).

## Structure in the flips (`tools/kitti_deep_struct.py`, `struct_perclass.json`)
Rasch with per-class detector permissiveness; SVD of standardized residuals on 3286 contested objects vs a parametric
null (20 refits). 7 components above null, together 1.5% of residual variance; object loadings unrelated to distance,
points, occlusion, truncation, class or box-IoU-near-threshold (|r| <= 0.07). Detector scores cluster by code lineage
(sigreg repo vs authors' checkpoint lineage vs variant repo), not by pretraining idea. 98.5% of the residual is noise.
What sets the coin: log points + distance + occlusion + truncation + 2D height explain R^2 0.44 Car, 0.21 Ped, 0.53 Cyc.

## Ensembling (`tools/kitti_ensemble.py`, `ensemble.json`)
Fuse K val result.pkl: BEV-IoU clusters (>= 0.55), score = sum of per-detector best score / K, box = score-weighted mean
(location, size, 2D box; yaw of top). Official eval. Self-fusion sanity reproduces the single model (66.42).
| | members mean | best single | fused |
|---|---|---|---|
| 3 seeds, original recipe (3 triplets) | 65.2-65.9 | 65.9-66.6 | 67.80 / 68.70 / 69.06 |
| 9 seeds, original recipe | 65.65 | 66.60 | **70.51** (Car 83.69, Ped 55.75, Cyc 72.11) |
| 9 different recipes | 66.00 | 66.85 | **70.64** |
Rescoring only (top box kept): 9 seeds 69.12; box averaging adds ~1.4 mAP, +2.1 Car.

## Ensembles of distinct families (`tools/kitti_ensemble2.py`, `ensemble2.json`)
Families (best version each, chosen by 3-seed val mean): scratch, original (released SSL + our FT), zero-token variant,
variant+SIGReg, variant+radial (our env), R-MAE, small-cluster reweight, BEV-seg encoder.
- 8 families, 1 seed each: 71.39 / 71.48 / 71.72 (seeds 1/2/3); members mean 66.4-66.7.
- 8 seeds of one recipe: 70.22 / 70.27; members mean 65.6-65.7. Diversity adds ~0.3-0.5 beyond K; the rest of the
  1.2 gap is stronger members (selected on val, so mildly optimistic).
- 8 families x 3 seeds (K=24): 71.85 (saturating).
- PV-RCNN 2 families x 3 seeds: 74.93 (members 71.40). Adding SECOND members lowers it (74.56 / 73.64): equal weights
  dilute the stronger detector.
