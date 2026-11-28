# 01 - Project overview

## Purpose

This college and portfolio project detects road lane markings in uploaded images and videos. It combines fixed pretrained neural networks with a separate refinement layer so a reviewer can inspect the original predictions, compare smoothing strategies, and export the evidence. The implementation is a local Python application, not a trained-from-scratch model or a vehicle-control system.

The project began with UFLD v2 for dashcam views. A road photograph exposed unstable coordinates that were being drawn as a zigzag. The implementation now offers YOLOPv2 lane segmentation as the web default, retains UFLD v2 as an explicit baseline, and rejects severely implausible curves in adaptive mode. This change was tested on the supplied photograph; it is not a guarantee for every road scene.

## Implemented capabilities

| Capability | Current behavior |
| --- | --- |
| Image and video input | Web uploads and file-based CLI processing; no live camera capture is implemented. |
| Two pretrained models | YOLOPv2 for full-image lane marking segmentation; UFLD v2 ResNet-18/CULane for lane-instance prediction. |
| Three refinement modes | Raw predictions, fixed smoothing, or adaptive refinement using the same decoded observations. |
| Video refinement | Geometry-based association, heuristic reliability, adaptive smoothing, brief missing-track retention, and reset logic. |
| Failure handling | Reject obvious oscillation/jumps in adaptive mode, preserve raw evidence, and explain empty results. |
| Review workspace | Immediate upload preview, original/overlay comparison, run statistics, method comparison, and exports. |
| Local operation | Inference on CPU or optional CUDA, with one shared model resource and isolated tracking state per job. |

## What the output means

A UFLD observation is a predicted lane curve. A YOLOPv2 observation is a connected lane-marking segment extracted from the probability mask. One physical lane boundary may create several segments. Counts across video frames are accumulated observations, not a count of unique physical road lanes.

Solid teal overlays represent current observations. Dashed orange overlays are short-lived estimates retained from previously observed tracks. A missing detection does not prove that a vehicle caused an occlusion. Reliability is an uncalibrated heuristic, not a percentage probability that the detected lane is correct.

## Design decisions at a glance

| Decision | Reason | Practical consequence |
| --- | --- | --- |
| Reuse pretrained weights | Makes a working project possible without first collecting a labeled training dataset. | Generalization is limited by training data; no fine-tuning has been performed. |
| Separate inference from refinement | Allows ablation experiments on identical raw predictions. | A model can be replaced without rewriting the UI or tracker. |
| Keep UI and CLI on one pipeline | Avoids different processing behavior between demos and experiments. | Both produce the same artifact formats. |
| Explicit model selection | The photograph and dashcam use cases differ. | Each result records backend, framing, and prediction unit. |
| Stream video processing | Limits frame-buffer memory use. | Export is incremental; checkpoint memory and download-widget memory still need consideration. |
| Preserve raw and rejected evidence | Makes failures inspectable instead of hiding them behind a smooth line. | JSONL records can be replayed or audited. |

## Project structure

```text
lane-detector/
  app.py                         Streamlit workspace
  pyproject.toml                 Runtime/dev dependencies and CLI entry point
  requirements-lock.txt          Tested dependency snapshot
  configs/default.toml           Validated model/refinement defaults
  scripts/download_weights.py    Official checkpoint downloads
  src/lane_detector/
    models/                      Factory, UFLD network, YOLOPv2 inference
    temporal/                    Quality, association, reliability, smoothing
    evaluation/                  Replay comparison
    config.py, types.py          Shared settings and Lane data contracts
    pipeline.py                  Processing orchestration and artifacts
    media.py, rendering.py       Image/video I/O and overlays
    cli.py                       Command-line entry point
  tests/                         Functional and integration checks
  weights/                       Downloaded model files; ignored by Git
  outputs/                       Per-run outputs; ignored by Git
  project_documentation/         This handbook, topic guides, assets, validation
```

## Validation snapshot

Documentation snapshot: 27 November 2026, Asia/Calcutta. Python 3.12.10 on Windows was used for the recorded checks. The complete current test run and static-check logs are stored in `../validation/`; their exact results appear in the table below when the handbook is generated.

<!-- VALIDATION_SNAPSHOT_START -->
| Check | Recorded result |
| --- | --- |
| Automated suite | 102 passed; 0 failures; 0 errors; 0 skipped. |
| Real checkpoint integration | UFLD v2 reference image/video and YOLOPv2 reference image included in this run. |
| Static checks | See static_checks.txt for the exact commands and results. |
| Qualitative photograph | Four YOLOPv2 marking segments in the supplied example; no labeled accuracy score. |
<!-- VALIDATION_SNAPSHOT_END -->

The checks cover model compatibility and decoding, input-coordinate mapping, image/video processing and H.264 round trips, tracking assignment, turns and jitter, missing-track expiry, geometry rejection, backend/config selection, cached comparisons, and UI state. Real checkpoint integration uses the reference road image and short road video. Additional manual/UI checks processed the supplied photograph and produced four YOLOPv2 marking segments.

These are functionality and qualitative checks. No held-out, labeled accuracy benchmark has been completed, so this documentation does not claim an F1 improvement, calibrated uncertainty, or real-time throughput. Screenshot-based UI review was unavailable in this session; native theme settings, running-app state, automated UI behavior, and real image-processing flows were checked.

## Boundaries and next research steps

Object detection, pothole detection, collision assessment, lane-departure control, metric depth/distance, live camera capture, cloud deployment, and training pipelines are not implemented. The YOLOPv2 artifact contains other prediction heads, but this project consumes its lane head only.

The next evidence-driven step is a labeled, recording-separated test collection containing curves, shadows, low contrast, varied viewpoints, and temporary disappearance. Compare raw, fixed, and adaptive outputs with the same model and framing. Measure accuracy together with motion, recovery, erroneous persistence, coverage, and end-to-end runtime; lower movement by itself can describe a frozen but incorrect curve.

## Source of truth

The implementation and configuration in the repository are authoritative. The six Markdown guides are the editable document sources; their PDFs and the combined handbook are generated from those same sources. A project snapshot and code checksums in `../validation/` make this documentation version traceable. Upstream model attribution remains in `../../THIRD_PARTY_NOTICES.md`.
