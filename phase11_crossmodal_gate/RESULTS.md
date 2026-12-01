# Cross-modal cue mechanism pilot results

Nine new local Intel-GPU models, 100 epochs, three official ETH3D folds, one seed per fold. Development evidence on previously inspected captures; no independent scene or novelty claim.

## Fixed-final held-out results

Mean recovery angular error in degrees, lower is better. All three methods share the new seed rule and training protocol. The older 0.98-degree PCCC run and phase-ten results use different seeds/budgets and are not this pilot's matched controls.

| Gate | Clean | Noise .1 | Noise .3 | Drop half | Shuffle |
|---|---:|---:|---:|---:|---:|
| Geometry only | 2.4924 | 2.4905 | 2.5597 | 2.7110 | 2.5604 |
| Global RGB cues | 2.4980 | 2.4969 | 2.5632 | 2.7076 | 2.5663 |
| Local RGB cues | 2.4928 | 2.4913 | 2.5620 | 2.7091 | 2.5569 |

## All declared fixed-final comparisons

Negative favors the first method. Primary endpoints compare local versus global RGB cues. All intervals are unadjusted conditional capture-bootstrap intervals and do not cover repeated-seed or independent-room uncertainty.

| Contrast | Role | Endpoint | Mean difference | Conditional 95% interval |
|---|---|---|---:|---|
| local_rgb minus global_rgb | primary | clean | -0.0052 | [-0.0142, +0.0033] |
| local_rgb minus global_rgb | primary | average_damaged | -0.0037 | [-0.0117, +0.0040] |
| local_rgb minus geometry | secondary | clean | +0.0004 | [-0.0059, +0.0066] |
| local_rgb minus geometry | secondary | average_damaged | -0.0006 | [-0.0065, +0.0054] |
| global_rgb minus geometry | secondary | clean | +0.0056 | [-0.0038, +0.0156] |
| global_rgb minus geometry | secondary | average_damaged | +0.0031 | [-0.0057, +0.0122] |

Both primary intervals include zero; local RGB cues have no established advantage over scene-level RGB context in this pilot.

## Mechanism and limitations

The six-input RGB gates have equal active capacity (34,052 parameters), identical initialization and matching data/damage RNG streams. Geometry-only has 34,020 parameters. Extra RGB statistics describe local appearance variation, not measured reliability; reflectance boundaries can also change them.

| Gate | Fold | Mean gate response to XYZ-only shuffle on validation |
|---|---:|---:|
| geometry | 0 | 5.89353e-10 |
| geometry | 1 | 3.14685e-10 |
| geometry | 2 | 3.49246e-10 |
| global_rgb | 0 | 0.000123497 |
| global_rgb | 1 | 5.64821e-05 |
| global_rgb | 2 | 1.30987e-05 |
| local_rgb | 0 | 0.000609828 |
| local_rgb | 1 | 9.32965e-05 |
| local_rgb | 2 | 0.000148635 |

A response to shuffled correspondence does not demonstrate correct quality estimation or better illuminant recovery. No target illuminants or corruption identifiers enter the forward call. Synthetic depth damage on real captures is not a rendered-scene or real-sensor failure study.

## Supplementary numerical sensitivity

A post-hoc CPU diagnostic used the first 16 training captures of each fold, with no outer-test scoring or model selection. Doubling RGB left the new normalized appearance cues unchanged in those batches. Coordinate scaling by two or one-half changed one validity decision in each of the fold-0 and fold-1 batches, and none in fold 2; the largest cue change among points remaining valid was 0.03359. These batches can overlap and are not independent samples. The absolute depth-validity threshold can change membership under scaling. This candidate therefore has no demonstrated general coordinate-scale invariance. See numerical_checks.json; the frozen model was not changed after these checks.

## Verification and evidence

Independent audit passed: all 18 checkpoint states loaded, validation selection/histories checked, 1170 clean test predictions reproduced exactly, and 5850 test-error values independently recomputed. Historical sources and numerical results are unchanged. No cloud or external server was used.

All checkpoint-selection results, per-fold outcomes and worst-quarter errors are retained in summary.json and per_fold.json. Repeated seeds, longer matched schedules, broader literature assessment and genuinely independent scenes remain outstanding. This module outputs illumination, not a depth map.

The mechanism builds on an existing multimodal research direction, not a novelty claim. See [primary-source context](LITERATURE.md) and the [frozen protocol](PROTOCOL.md).

![All conditions and all comparisons](figures/all_conditions_and_contrasts.png)

![Every fold validation curve](figures/validation_curves.png)
