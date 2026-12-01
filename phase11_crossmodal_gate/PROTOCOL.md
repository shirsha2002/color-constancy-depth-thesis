# Local RGB cue mechanism pilot

Declared 1 December 2026 before new optimizer runs and new held-out scoring.
This is development on previously inspected ETH3D captures, not independent
confirmation. The registered output remains global illuminant RGB, not depth.

## Question and fixed candidates

The earlier geometry-only gate follows an XYZ permutation even when RGB stays
fixed. Test a candidate with four frozen geometric cues plus two RGB cues:
mean and RMS chromaticity distance to the same eight nearest valid camera-ray
neighbors, including ties and excluding self. Clip RGB below zero for cue
construction only, normalize by channel sum with epsilon 1e-8, and detach cue
inputs. RGB passed to the color branch is unchanged. These are appearance
statistics, not true depth-quality labels; object reflectance edges can matter.

Three conditions, three official folds, one seed per fold, nine new models:

| Mode | Gate inputs | Purpose |
|---|---|---|
| geometry | Historical four XYZ cues | New-seed architecture reference |
| global_rgb | Four XYZ cues plus valid-point means of both RGB cues broadcast within a capture | Scene-level RGB context control |
| local_rgb | Four XYZ cues plus both local RGB cues | Point-level candidate |

Both six-input gates have 34,052 active parameters and identical initialization.
Their first four gate weights and all shared branches/head copy the seeded
historical initialization. Extra RGB weights start at zero. The geometry
reference has 34,020 parameters, a 32-parameter difference, not an exact match.

Use seed 20261201+fold, exactly 100 epochs, batch 16, Adam 0.0003, float32,
deterministic Intel XPU, and the original clean/damaged illumination objective
with consistency weight 0.1. Separate order and damage RNGs match schedules
between candidates. No hidden clean depth, illumination label, corruption ID
or test error is supplied to model forward. Training uses illuminant labels
in its loss. No auxiliary quality supervision is introduced in this pilot.

Use the frozen historical capture/inner-validation membership: 104 train, 26
validation and 65 held-out per fold. All 195 raw source captures are hash-checked,
but only training IDs enter optimizer updates. Existing benchmark exposure and
unknown physical scene/view dependence remain limitations.

## Checks before execution

Verify shared initialization, equal six-input parameter counts, finite CPU/XPU
predictions and gradients, nonzero gradients to extra cue weights, point-order
equivariance after updates, all-missing geometry fallback and exact save/reload.
Check that extra cues can change under XYZ-only shuffling on training inputs.
This is a mechanism check, not proof of better illumination accuracy.
Estimate runtime on training captures, then freeze all numerical sources.
Do not start a new experiment if implementation checks fail.

## Evaluation and declaration

Primary: local_rgb minus global_rgb, fixed epoch 100, on clean input and on
each capture's average of four frozen damaged-input errors. Secondary:
local_rgb minus geometry and global_rgb minus geometry on both endpoints.
All six unadjusted conditional intervals are reported. Use 10000 paired
capture-bootstrap replicates, seed 20261202, percentile 2.5 and 97.5.
Do not claim equivalence when an interval includes zero.

The exact 975 historical test arrays and labels are hash-verified. Score only
after all nine jobs finish. Also report best-inner-validation checkpoints,
all five test conditions, per-fold results, mean, median and worst-quarter
mean. Historical earlier-seed methods are context rather than matched controls.
No extra runs or hyperparameters may be selected from these test outcomes.

Post-training gate response to XYZ-only shuffling is a declared diagnostic on
training/validation captures, separate from performance endpoints. Responses
are not calibrated reliability, and observed changes are not proof of utility.

## Bounds and audit

One local GPU worker at a time; 900 seconds per model and 2700 seconds for the
suite, stopping its owned process tree on timeout. No silent retries, external
server or Modal allocation. This pilot is not the 36-run longer-study proposal.

Audit all 18 checkpoints and histories; re-infer both validation and clean test
predictions; independently recompute all 5850 test errors. Preserve all old
sources/results. New real scenes, rendered scenes, repeated seeds, longer
matched schedules and a full literature assessment remain future requirements.
