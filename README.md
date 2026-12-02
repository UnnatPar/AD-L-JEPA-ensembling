# AD-L-JEPA ensembling

Seed variance, seed ensembles, and ensemble distillation for self-supervised LiDAR pretraining
(ALSO, Occupancy-MAE, AD-L-JEPA) fine-tuned with SECOND on KITTI val (moderate 3D AP, R40).

## Layout

| Path | Contents |
|---|---|
| `paper/` | Short paper draft (PDF; work in progress, contains PENDING markers) |
| `analysis/` | Analysis scripts: variance decomposition, permutation tests, ensembles, K-curves, contested-object / coin-flip analysis, mechanism and union-ceiling studies, cutoff and localization sensitivity (q50) |
| `results/` | Output JSONs and logs from those scripts. Suffixes `_v1` / `_n8` are earlier snapshots kept for provenance; unsuffixed files are the latest |
| `kd/` | Ensemble-distillation code for OpenPCDet: teacher builder, KD dataset, KD anchor head (QFL), SECOND KD config |
| `queues/` | Cluster run scripts (q39-q49) that produced the runs analysed here |

## Notes

- Built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) and the AD-L-JEPA code release; the
  `kd/` files are drop-ins into that tree.
- Queue scripts contain absolute cluster paths and will need editing to run elsewhere.
- Distillation for Occupancy-MAE and ALSO (`queues/run_queue49*.sh`) is still running; those results are not yet included.
