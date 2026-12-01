# Gate controls and training feasibility

Follow-up to the audited ETH3D fusion pilot. The fixed [protocol](PROTOCOL.md)
defines three new constant-gate 100-epoch controls and one 1000-epoch
learned-gate training/validation-only feasibility run, all on local Intel XPU.
No Modal allocation or external server job is used. This is not a complete
paper-budget, repeated-seed or independent-scene study.

Read [results and figures](RESULTS.md), [all declared contrasts](paired.json),
[independent verification](independent_verification.json), and
[the longer-run feasibility record](longer_feasibility.json).

The first 100 epochs of the longer run reproduce historical learned fold-0
weights and training losses exactly. The phase-nine sources are imported
unchanged and checked against their frozen hashes. The scalar control has
33,924 active parameters, compared with 34,020 for the learned gate, so exact
capacity matching is not claimed.

The [supplementary correspondence check](correspondence_check.json) is a
post-hoc training-only architecture diagnostic, separate from the predeclared
test comparisons. It checks whether geometry-only gate weights follow an XYZ
permutation when the RGB points are held fixed. It uses no test accuracy to
select a model or training setting.

## Reproduction

Use the existing project and XPU environments and obtain the attributed
released ETH3D inputs. Checkpoints and training records are provided in
[the model bundle](artifacts/Phase10_Control_Feasibility_Models.zip), with a
per-file SHA-256 inventory. Extract at the repository root.

The full training runner refuses an already frozen or existing run. Do not
rerun completed jobs just to regenerate results. With restored run records:

```powershell
.venv-xpu\Scripts\python.exe phase10_gate_controls/analyze.py
.venv-xpu\Scripts\python.exe phase10_gate_controls/verify.py
.venv-xpu\Scripts\python.exe phase10_gate_controls/check_correspondence.py
.venv\Scripts\python.exe phase10_gate_controls/report.py
```

The audit also uses the original phase-nine learned fold-0 checkpoint and
histories; those remain in the historical 90-model checkpoint release.
Independent verification makes local GPU inference calls, not new optimizer
updates or cloud allocations.

See [the next research milestone](NEXT_STEPS.md). The endpoint remains global
illumination estimation from XYZRGB points, not monocular depth prediction.
