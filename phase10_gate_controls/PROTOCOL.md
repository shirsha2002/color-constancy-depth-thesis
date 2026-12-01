# Constant gate control and longer training feasibility

Declared 1 December 2026 before new training and new outer-test scoring.
This is a development extension of an already inspected benchmark. No novelty,
independent confirmation, calibrated reliability or monocular-depth gain is claimed.

The 23 November study and its source hashes remain unchanged. The new code
imports that frozen architecture, data transforms, split rule and objective.

## Fixed work

1. Diagnose the existing three learned-gate fixed-final checkpoints using only
   training and inner-validation capture inference. Report valid-point gate
   distributions separately from forced-zero missing points, input-cue
   association, geometry/color feature norms and existing validation curves.
   Synthetic diagnostic damage uses seed 20261201 and is not a real sensor study.
2. Train three constant-gate controls, one per official ETH3D fold, for exactly
   100 epochs, seeds 20261116+fold, batch 16, Adam 0.0003, float32, deterministic
   XPU, paired clean/damaged supervision and consistency weight 0.1. Use the
   original separate sample-order and damage RNG streams. Shared branches/head
   start with the same weights as learned gating; a zero-initialized scalar
   logit replaces the cue MLP. Invalid-point weights stay zero. Report the
   96-parameter active-capacity difference rather than claiming exact matching.
3. Train one learned-gate feasibility run on fold 0, seed 20261116, for 1000
   epochs with the same settings. Record training and inner-validation curves,
   final and best-validation checkpoints. Do not run outer-test inference or
   report a new test accuracy for this longer model. Compare its first 100
   epochs with the historical fold-0 run to check worker compatibility.

This extension adds four trained models. It is not the planned all-dataset,
repeated-seed, full-paper-budget fusion study. Loader integrity checks can read
all source files; optimizer updates and diagnosis use train/validation IDs only.

## Selection and evaluation

The constant controls use epoch 100 as primary and best inner-validation mean
as secondary. After every new job finishes, evaluate all five frozen historical
test conditions with both saved checkpoints. Reuse the exact 975 historical
test arrays and labels after verifying their hashes. Each capture contributes
one out-of-fold prediction per selection and condition.

Four declared descriptive contrasts compare historical learned minus new
constant, on clean and per-capture average-damaged error, and historical mask
minus new constant on the same two endpoints. Use 10000 paired capture
bootstrap replicates with seed 20261201. Report all unadjusted conditional 95%
intervals. These intervals do not cover seed or independent-room uncertainty.
Do not select more runs, epochs, hyperparameters or test conditions based on
these results. Historical ordinary/RGB/PCCC results remain context under the
same original 100-epoch protocol, not capacity-matched alternatives.

The 1000-epoch job is validation-only feasibility evidence. Its validation score
must not be compared with historical held-out test scores. Longer training may
fail to improve and no benefit is promised.

## Checks and bounds

Before execution check source/input hashes, identical shared initialization,
constant gate gradients and updates, all-missing fallback, point-order
invariance, exact save/load and finite CPU/XPU predictions. Benchmark training
only. XPU is selected for comparability with the old pilot and user preference;
CPU may be faster for small batches. No external server or cloud job is touched.

Run one local worker at a time. Constant job limit 900 seconds each; longer
job limit 1800 seconds; suite limit 3000 seconds. Stop on failure or timeout,
do not silently retry or rent compute. Record actual runtimes. Need for larger
studies is a subsequent decision, based on measured runtime and a new protocol.

Audit saved model/config/source identities, histories, validation selection,
fixed test predictions and independent angle recomputation before conclusions.
Capture uncertainty is descriptive because this benchmark has prior exposure.
