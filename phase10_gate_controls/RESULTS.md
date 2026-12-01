# Gate control extension and longer-run feasibility

Completed local Intel-GPU development experiment, 1 December 2026. No Modal or external server job was launched.

Three new scalar constant-gate controls completed 100 epochs across the official ETH3D folds. One learned-gate fold completed 1000 epochs for training/validation feasibility only. Historical pilot sources and results are unchanged.

## Fixed-final held-out results

Mean recovery angular error in degrees; lower is better. All rows below use the 100-epoch protocol. The 1000-epoch model is excluded from this table.

| Method | Clean | Noise .1 | Noise .3 | Drop half | Shuffle |
|---|---:|---:|---:|---:|---:|
| rgb | 2.6819 | 2.6819 | 2.6819 | 2.6819 | 2.6819 |
| ordinary | 2.5608 | 2.5940 | 2.8748 | 2.5638 | 2.6065 |
| mask | 2.5881 | 2.6060 | 2.7452 | 2.9542 | 2.6381 |
| constant | 2.5616 | 2.5683 | 2.6496 | 2.7416 | 2.6041 |
| learned | 2.5740 | 2.5741 | 2.6488 | 2.7603 | 2.5989 |
| learned_clean | 2.8128 | 2.8074 | 2.8968 | 3.3154 | 2.8233 |
| learned_no_consistency | 2.5944 | 2.5938 | 2.6690 | 2.7776 | 2.6158 |
| pccc | 2.3177 | 2.3056 | 2.6299 | 2.3319 | 2.3978 |

## All declared comparisons

Negative favors the first method. Intervals are unadjusted paired capture-bootstrap intervals, conditional on these trained models and previously inspected captures. They do not establish seed or scene generalization.

| Contrast | Endpoint | Mean difference | Conditional 95% interval |
|---|---|---:|---|
| learned minus constant | clean | +0.0124 | [-0.0483, +0.0747] |
| learned minus constant | average_damaged | +0.0046 | [-0.0514, +0.0611] |
| mask minus constant | clean | +0.0265 | [-0.0995, +0.1512] |
| mask minus constant | average_damaged | +0.0949 | [-0.0205, +0.2104] |

## Gate behavior

Only training and inner-validation captures were used for this diagnosis. Missing points are excluded from the valid-point statistics.

| Fold | Clean validation gate mean | Standard deviation | Gate/disagreement correlation |
|---|---:|---:|---:|
| 0 | 0.6543 | 0.0562 | -0.9130 |
| 1 | 0.6491 | 0.0421 | +0.8655 |
| 2 | 0.5370 | 0.0247 | -0.5614 |

The gate is not globally saturated at zero or one. Its association with depth disagreement changes sign across folds. Neither association nor mixing weight is calibrated depth reliability; real depth edges can also cause disagreement.

A supplementary post-hoc training-only check held RGB fixed while permuting XYZ. In all three folds, gate weights followed that permutation within 1.2e-7. Because the gate receives geometry-only cues, its gate distribution cannot independently reveal incorrect RGB/XYZ correspondence. This does not imply that the full fused prediction is invariant. See correspondence_check.json; no held-out scores were used in this check.

All four declared intervals include zero. The study establishes neither an input-gating benefit over the scalar control nor statistical equivalence between methods.

The scalar control has 33,924 active parameters versus 34,020 for the learned gate. Shared branches/head start identically. A positive constant can also be absorbed into geometry-branch scaling, so this is an optimization/control diagnostic rather than a new expressive architecture.

## Longer training feasibility without test scoring

Fold 0 has 26 inner-validation captures. Epoch 100 validation: 1.8333 degrees. Epoch 1000 validation: 1.6498 degrees. Best validation: 1.5424 at epoch 206.

The first 100 epochs reproduce the old learned fold-0 weights and training losses exactly. No new held-out prediction or test accuracy was produced for the 1000-epoch model. Validation-based feasibility cannot demonstrate generalization or be compared with held-out scores.

## Verification and next milestone

Independent audit passed: nine checkpoint states loaded and re-inferred on validation, 390 clean constant-control test predictions reproduced exactly, and all 1950 new test angles independently recomputed. Original source hashes remain unchanged.

Next, define a matched longer-schedule comparison across gate, mask, ordinary and constant controls, with repeated seeds and a frozen selection rule. Estimate local/cloud runtime before execution. Independent scenes and genuine rendered-scene experiments remain outstanding. The current output is illumination, not a depth map; formal thesis-scope alignment remains a supervisor decision.

![Gate diagnosis and validation-only learning curve](figures/gate_and_validation.png)

![All declared control contrasts](figures/control_contrasts.png)
