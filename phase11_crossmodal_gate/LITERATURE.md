# Primary-source context for a bounded mechanism pilot

Checked 1 December 2026. This is a limited review of primary descriptions,
not a systematic novelty assessment. No external implementation or checkpoint
is incorporated into this candidate.

- [Point Cloud Color Constancy, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Xing_Point_Cloud_Color_Constancy_CVPR_2022_paper.pdf).
  The authors estimate illumination from colored spatial points. Their released
  inputs and frozen protocol underpin our historical baselines. This is the
  appropriate task reference, not evidence that our revised cues work.
- [CMX, authors' arXiv version 5](https://arxiv.org/abs/2203.04838v5).
  Cross-modal feature correction and fusion are established concepts in RGB-X
  segmentation. That task and architecture differ from our sparse illumination
  estimator. Adding a cross-modal gate alone is not a novelty claim.
- [When Depth Hurts, authors' 2026 preprint](https://arxiv.org/abs/2609.03378v1).
  The abstract describes RGB-compatible geometry injection for salient-object
  detection and a training-time geometry teacher. It concerns a different task,
  is a preprint, and its reported accuracy is not used as our benchmark or as
  proof of illumination-estimation performance.

Our next question is deliberately narrow: do local RGB neighborhood statistics
help compared with scene-averaged RGB statistics at the same gate parameter
count? Neither a positive nor negative result by itself establishes calibrated
depth quality, a novel method, independent generalization or depth-map accuracy.
