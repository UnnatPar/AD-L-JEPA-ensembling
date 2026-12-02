# q48_union — does the fused ensemble realize the union of its members? (queued 2026-11-28)

## Why this test (and not a "seed independence" test)
- Seeds are independent training runs (independent RNG over the same data and the same checkpoint). Given an object, whether
  seed k finds it is independent of the other seeds **by design**; p_o is the per-seed find probability for that method.
- A test of "observed vs. expected pairwise disagreement" with p_o estimated from the same seeds is circular: within a method,
  mean pairwise disagreement = 2·n/(n−1)·p̂(1−p̂) exactly, so the ratio is ~1 for any data. That script was moved to
  `deep/_to_delete/q48_indep_TAUTOLOGICAL.py` — do not run it. ICC / variance explained do not test this either.
- What can fail is the step from the paper's Eq. (union) to the real ensemble: `kitti_ensemble.fuse()` divides each cluster's
  score by K, so a box from one member keeps 1/K of its score and may fall below threshold. This script measures that gap.

## What it computes (per group: scratch, also, occmae, adljepa = s1-8; adljepa_s9-16; adljepa_s17-24; K = 8)
On all objects, on contested objects, and on contested objects per class:
- `single`: mean find rate of the 8 members
- `union`: share of objects found by ≥1 member (the ceiling Eq. (union) describes)
- `fused`: share the fused ensemble finds (same "found" rule: matched score ≥ the ensemble's own F1-optimal threshold)
- `realized` = (fused − single) / (union − single), with a 95% CI from a bootstrap over val frames
- `fused_not_union`, `union_not_fused`: object counts
Definitions are identical to `q48_coin.py` / `q48_ens.py` (fusion `mode='avg'`, BEV IoU 0.55; contested = pooled find rate
over the 32-detector pool in [5%, 95%]).

## How to run (devbox05, per CONTEXT.md access rules)
```
cd /mnt/sda1/up2093/deep
python q48_union.py --selftest           # no data; must print "selftest OK"
python q48_union.py > q48_union.log      # CPU fusion; 6 groups x one K=8 fuse + extract each
cp q48_union.json q48_union.log <repo>/paper/data/   # paper/ stays uncommitted
```
Sanity check: each group's printed `fused mAP` must match `q48_ens.json` K8: scratch 69.95, also 70.18, occmae 71.05,
adljepa 70.97, adljepa_s9-16 70.88, adljepa_s17-24 71.25 (±0.01). If not, stop and report.

## How to read it (for the paper)
- `realized` ≈ 1: the fusion delivers the union; Eq. (union) is a good description of the ensemble's recall gain.
- `realized` clearly < 1: the 1/K score down-weighting drops part of the ceiling; report Eq. (union) as an upper bound and
  give the realized share (all and contested, per class) in Results / Limitations.
- Large `fused_not_union`: fusion creates finds no member had (box averaging); mention it.
Report back: the `all` and `contested` lines per group, the per-class contested `realized` values, and the sanity check.
