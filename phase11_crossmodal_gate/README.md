# Cross-modal cue pilot, 1 December 2026

This study tests whether local RGB appearance cues help an illumination gate beyond scene-wide RGB context. It follows the geometry-only gate limitation identified in [phase ten](../phase10_gate_controls/RESULTS.md). It does not replace the earlier experiments or establish a new algorithm's novelty.

- [Results, every declared comparison and figures](RESULTS.md)
- [Frozen protocol](PROTOCOL.md) and [primary-source research context](LITERATURE.md)
- [Independent checkpoint and score verification](independent_verification.json)
- [Next milestone](NEXT_STEPS.md) and [supervisor message draft](QQ_Update_English.txt)
- [All nine models and training records](artifacts/Phase11_Crossmodal_Gate_Models.zip), with [file hashes](artifact_manifest.json)

The three gates use geometry cues alone, geometry plus globally averaged RGB-neighborhood cues, or geometry plus local RGB-neighborhood cues. Global and local versions have identical capacity and initial weights. All use the same fold seeds, training order and synthetic damage streams. Each predicts one global illumination RGB vector from a 256-point XYZRGB cloud.

## Data and limits

The experiment reuses all 195 released ETH3D captures and their official three folds. Each run has 104 training, 26 inner-validation and 65 test captures. These captures have already been inspected during development. Room/view independence is not established. Test error intervals condition on the trained models; they do not estimate variation across training seeds or independent scenes.

This is a 100-epoch mechanism pilot, not the paper's 10,000-epoch benchmark. RGB appearance variation can reflect material boundaries as well as geometry problems. A changing gate is not proof of calibrated depth reliability. Synthetic depth corruption on real captures does not constitute a rendered-scene experiment. No additional data, Modal job or external server is used.

## Reproduce and inspect

Use the existing project environment with NumPy and PyTorch XPU on a compatible Intel GPU. The report additionally requires Matplotlib. Input paths and hashes are inherited from the pinned phase-nine manifests; this folder alone is not a standalone data distribution. The repository's earlier data instructions and authors' licensing apply.

```powershell
.venv-xpu\Scripts\python.exe -X utf8 phase11_crossmodal_gate/analyze.py
.venv-xpu\Scripts\python.exe -X utf8 phase11_crossmodal_gate/verify.py
.venv\Scripts\python.exe -X utf8 phase11_crossmodal_gate/report.py
```

To inspect published checkpoints locally, extract the ZIP into the repository root, retaining its internal paths. The archive contains `phase11_crossmodal_gate/runs/...`. Verify its SHA-256 against `artifact_manifest.json` first. Evaluation requires the original input files, the Intel environment, and the published execution/frozen manifests. The verifier independently recomputes all saved error scores and re-infers clean predictions.

The runner deliberately refuses an existing frozen run or run folder. Do not delete the published run or silently retry it. For any new training, create a separately versioned protocol and output folder before looking at new test results.

`checks.json` contains pre-training implementation checks and timing. `numerical_checks.json` is a separately labeled post-hoc training-input sensitivity diagnostic; it is not an additional accuracy experiment or a selection criterion. Loose training files are ignored by Git and distributed in the verified ZIP.
