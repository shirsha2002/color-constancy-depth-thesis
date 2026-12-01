# Research decision after the gate-control extension

The current study adds a scalar control and longer validation-only feasibility.
It does not establish that input-dependent reliability cues improve prediction.
Do not launch a large hyperparameter search on the already inspected test folds
or assume that increasing epochs alone creates a new algorithm contribution.

## Next mechanism question

Investigate whether available cues distinguish synthetic depth errors from
valid depth boundaries and RGB/geometry correspondence mistakes. This starts
with training/inner-validation captures only. Geometry disagreement is not a
ground-truth reliability label. A gate that only sees the XYZ set has no direct
RGB correspondence information; report the supplementary train-only permutation
check separately from the predeclared performance experiment.

Review relevant primary color-constancy and multimodal reliability work before
claiming novelty or selecting a revised mechanism. Potential cross-modal cues
or auxiliary quality supervision are proposals, not implemented improvements.
If synthetic perturbation error supplies a training target, it must not be
presented as measured real-sensor reliability or leaked into inference inputs.

## Subsequent matched longer study

After locking a mechanism, compare learned, mask, ordinary and scalar gates
under the same longer schedule, repeated seeds and selection rule. A concrete
planning scenario is four conditions by three folds by three seeds, 36 runs
at 1000 epochs. That campaign has not been launched, and 1000 is not established
as optimal; lock the actual schedule using training/validation evidence first.

The observed learned fold-0 1000-epoch run took about 494 seconds after worker
startup. At that rate, 36 equally expensive runs would take about 4.94 hours,
before additional startup, audit and device-load effects. Other controls can
have different costs. This is an extrapolation, not a measured full-suite time.
The local GPU is feasible for bounded work. Before any Modal run, obtain an
actual training-only cloud timing and a concrete cost ceiling; none was rented
for this extension.

Use fixed-final and independently validation-selected results as declared;
do not choose a favorable test epoch. Retain all harms, conditional uncertainty
and per-seed outcomes. Historical test exposure means these benchmarks remain
development evidence even with a new model or more training.

Independent real scenes and genuinely rendered scenes with known illumination
remain necessary research extensions. Original full RGBs, alignment and label
availability are prerequisites for RGB-predicted-depth experiments. Confirm
with the supervisor how the current illumination module fits the registered
monocular-depth thesis before changing its formal scope or title.
