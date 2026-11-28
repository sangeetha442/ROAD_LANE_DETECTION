# Road lane detection - Complete project guide

Snapshot: 27 November 2026. See README.md for navigation.

## 01 - Project overview

### Purpose

This college and portfolio project detects road lane markings in uploaded images and videos. It combines fixed pretrained neural networks with a separate refinement layer so a reviewer can inspect the original predictions, compare smoothing strategies, and export the evidence. The implementation is a local Python application, not a trained-from-scratch model or a vehicle-control system.

The project began with UFLD v2 for dashcam views. A road photograph exposed unstable coordinates that were being drawn as a zigzag. The implementation now offers YOLOPv2 lane segmentation as the web default, retains UFLD v2 as an explicit baseline, and rejects severely implausible curves in adaptive mode. This change was tested on the supplied photograph; it is not a guarantee for every road scene.

### Implemented capabilities

| Capability | Current behavior |
| --- | --- |
| Image and video input | Web uploads and file-based CLI processing; no live camera capture is implemented. |
| Two pretrained models | YOLOPv2 for full-image lane marking segmentation; UFLD v2 ResNet-18/CULane for lane-instance prediction. |
| Three refinement modes | Raw predictions, fixed smoothing, or adaptive refinement using the same decoded observations. |
| Video refinement | Geometry-based association, heuristic reliability, adaptive smoothing, brief missing-track retention, and reset logic. |
| Failure handling | Reject obvious oscillation/jumps in adaptive mode, preserve raw evidence, and explain empty results. |
| Review workspace | Immediate upload preview, original/overlay comparison, run statistics, method comparison, and exports. |
| Local operation | Inference on CPU or optional CUDA, with one shared model resource and isolated tracking state per job. |

### What the output means

A UFLD observation is a predicted lane curve. A YOLOPv2 observation is a connected lane-marking segment extracted from the probability mask. One physical lane boundary may create several segments. Counts across video frames are accumulated observations, not a count of unique physical road lanes.

Solid teal overlays represent current observations. Dashed orange overlays are short-lived estimates retained from previously observed tracks. A missing detection does not prove that a vehicle caused an occlusion. Reliability is an uncalibrated heuristic, not a percentage probability that the detected lane is correct.

### Design decisions at a glance

| Decision | Reason | Practical consequence |
| --- | --- | --- |
| Reuse pretrained weights | Makes a working project possible without first collecting a labeled training dataset. | Generalization is limited by training data; no fine-tuning has been performed. |
| Separate inference from refinement | Allows ablation experiments on identical raw predictions. | A model can be replaced without rewriting the UI or tracker. |
| Keep UI and CLI on one pipeline | Avoids different processing behavior between demos and experiments. | Both produce the same artifact formats. |
| Explicit model selection | The photograph and dashcam use cases differ. | Each result records backend, framing, and prediction unit. |
| Stream video processing | Limits frame-buffer memory use. | Export is incremental; checkpoint memory and download-widget memory still need consideration. |
| Preserve raw and rejected evidence | Makes failures inspectable instead of hiding them behind a smooth line. | JSONL records can be replayed or audited. |

### Project structure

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

### Validation snapshot

Documentation snapshot: 27 November 2026, Asia/Calcutta. Python 3.12.10 on Windows was used for the recorded checks. The complete current test run and static-check logs are stored in `validation/`; their exact results appear in the table below when the handbook is generated.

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

### Boundaries and next research steps

Object detection, pothole detection, collision assessment, lane-departure control, metric depth/distance, live camera capture, cloud deployment, and training pipelines are not implemented. The YOLOPv2 artifact contains other prediction heads, but this project consumes its lane head only.

The next evidence-driven step is a labeled, recording-separated test collection containing curves, shadows, low contrast, varied viewpoints, and temporary disappearance. Compare raw, fixed, and adaptive outputs with the same model and framing. Measure accuracy together with motion, recovery, erroneous persistence, coverage, and end-to-end runtime; lower movement by itself can describe a frozen but incorrect curve.

### Source of truth

The implementation and configuration in the repository are authoritative. The six Markdown guides are the editable document sources; their PDFs and the combined handbook are generated from those same sources. A project snapshot and code checksums in `validation/` make this documentation version traceable. Upstream model attribution remains in `../THIRD_PARTY_NOTICES.md`.

## 02 - Technology choices

This chapter explains the stack and its tradeoffs. Versions describe the tested Windows environment in `requirements-lock.txt`, rather than the latest available releases.

### Runtime technologies

| Technology | Tested version | Role and reason for selection | Main tradeoff |
| --- | --- | --- | --- |
| Python | 3.12.10 | Connects inference, media, UI, and CLI in one language. Project minimum: Python 3.11. | Performance depends on native libraries and hardware. |
| PyTorch / torchvision | 2.15.0 / 0.29.2 | Runs both models; torchvision supplies UFLD ResNet-18. Tested with CPU inference. | Substantial memory use; compatible versions matter. |
| OpenCV, headless | 4.14.0.94 | Decodes media, resizes images, extracts components, and draws overlays without desktop GUI dependencies. | Codec support varies; image coordinates are not physical distances. |
| NumPy | 2.5.5 | Provides image arrays, geometry, association costs, and quality checks. | Requires consistent shapes, types, and coordinates. |
| Pillow | 12.3.0 | Matches the original UFLD RGB conversion and PIL resizing. | Interpolation differs from OpenCV; preserve model-specific preprocessing. |
| Streamlit | 1.67.0 | Provides uploads, controls, previews, downloads, and comparisons in Python. | Script reruns require separate model caching and job state. |
| imageio-ffmpeg | 0.8.2 | Bundles FFmpeg for incremental H.264 export. | Encoding costs time; exports omit audio. |
| gdown | 5.2.2 | Downloads UFLD from Google Drive; YOLOPv2 uses standard HTTP. | External hosts can impose access and quota limits. |

`pyproject.toml` declares direct dependencies. The snapshot also records transitive packages, including Streamlit server and table dependencies.

### Development and configuration tools

| Tool | Tested version | Purpose |
| --- | --- | --- |
| pytest | 9.2.0 | Exercises decoding, temporal behavior, media handling, the UI, and optional real-checkpoint integration. |
| Ruff | 0.17.6 | Finds common Python mistakes and inconsistent code patterns. |
| ty | 0.0.112 | Checks Python types and catches incompatible API calls. |
| setuptools | 84.2.1 | Builds the package and exposes the `lane-detector` CLI through an editable installation. |
| TOML / tomllib | Python standard library | Stores readable settings in `configs/default.toml`; dataclasses validate values before processing. |

pytest, Ruff, and ty belong to the optional `dev` group. Synthetic tests verify behavior such as smoothing and expiry; they cannot establish accuracy on unseen roads.

### Execution and reproducibility

The `auto` device setting uses CUDA when a compatible GPU and PyTorch build are available, otherwise CPU. Measure FPS on the actual machine. GPU benchmark speed does not imply CPU real-time performance.

Inference runs locally. No paid AI API, hosted image inference, or cloud training is used. Internet access is needed initially for dependencies and pretrained weights. Both models keep their pretrained parameters fixed; the project enhancements operate on their predictions.

Use `pyproject.toml` for declared compatibility ranges and `requirements-lock.txt` to reproduce the tested Windows/Python environment. Other operating systems may need their own compatible dependency snapshot.

### Official references

- Python documentation: https://docs.python.org/3/
- PyTorch documentation: https://docs.pytorch.org/docs/stable/
- Streamlit documentation: https://docs.streamlit.io/

### Documentation toolchain

These packages generate and check this documentation; they are not needed to run lane detection. They are listed separately in `tools/requirements-docs.txt`.

| Tool | Why it is used | Role boundary |
| --- | --- | --- |
| ReportLab | Creates paginated PDFs with selectable text, tables, page numbers, and embedded figures. | Document generation only. |
| markdown-it-py | Parses the same Markdown chapter sources used for the editable guides. | Prevents manually diverging PDF and Markdown content. |
| pypdf | Checks PDF readability, page counts, and document outlines. | Structural checks do not prove visual quality. |
| PyMuPDF | Renders pages to images and checks extracted text bounds. | Used with visual review of the rendered pages. |

## 03 - Models and inference

This chapter explains both pretrained backends and their image overlays. Their output counts have different meanings.

### Backend comparison

| Aspect | YOLOPv2 | UFLD v2 |
| --- | --- | --- |
| Project role | Web app default for road photographs | CLI/configuration default and dashcam baseline |
| Training source | BDD100K driving imagery | CULane lane annotations |
| Prediction consumed | Pixelwise lane-marking probabilities | Lane locations and existence at fixed anchors |
| Local weights | `weights/yolopv2.pt` | `weights/culane_res18.pth` |
| Format | Official TorchScript model archive | Official ResNet-18 state dictionary checkpoint |
| Output unit | Connected marking segments | Detected lane curves |

Backend selection is explicit in `src/lane_detector/models/factory.py`. Both expose stateless `predict(frame)` inference from BGR `uint8` images to normalized original-image `Lane` curves. A separate refiner maintains temporal history.

### YOLOPv2: full-image marking segmentation

YOLOPv2 was added after UFLD produced an unstable curve on a black-and-white road photograph with a different viewpoint. Pixelwise segmentation can represent curved markings without assigning every point to a fixed lane slot. Supplied photographs showed qualitatively better marking segments, without establishing benchmark accuracy or guaranteeing arbitrary-photo performance.

The current implementation in `models/yolopv2.py` follows the official traced model's preprocessing:

1. Resize the whole input to 1280 x 720, then to 640 x 360.
2. Add 12 gray rows above and below, producing a 384 x 640 image.
3. Convert BGR to RGB, divide by 255, and create a 1 x 3 x 384 x 640 tensor.
4. Run the model in evaluation mode without gradient calculation.

This retains all source content but changes the aspect ratio of photographs that are not 16:9. The lane head returns a 1 x 1 x 384 x 640 probability tensor. It already includes sigmoid; applying another sigmoid would corrupt thresholding. The application uses only the lane head, although the network also computes object and drivable-area outputs.

After removing the 12-row padding, bilinear interpolation restores the probability map to the original dimensions. Pixels above the configurable threshold, initially 0.5, form an 8-connected binary mask. Small or vertically short components are discarded. Measured row-median pixels, including endpoints, produce centerlines.

Disconnected dashes remain separate; no polynomial fitting, extrapolation, or fragment joining is performed. One physical dashed boundary can therefore produce several segments. Pixel probabilities and sharpness supply heuristic, uncalibrated reliability signals.

### UFLD v2: fixed-anchor lane detection

The UFLD backend uses a ResNet-18 backbone and the official CULane checkpoint. Its standard `dashcam` profile converts BGR to RGB, resizes to 1600 x 533, keeps the bottom 320 rows, and applies ImageNet channel normalization.

The network predicts location distributions and existence evidence. Inner lanes use row anchors; outer lanes use column anchors. A local three-bin weighted location estimate produces points in the original-image coordinate system. Inference is single-pass, without test-time augmentation.

The experimental `full_road` profile feeds the whole image into the 1600 x 320 input. Its decoded vertical coordinates are inverted from the trained crop coordinate system before rendering. This preserves coordinate consistency, but does not retrain the network or remove its viewpoint assumptions. Prefer YOLOPv2 for the project's varied-photo workflow.

### Checkpoints and limitations

`scripts/download_weights.py` selects official model sources, checks the expected format, and writes a local `.sha256` digest. An independently obtained expected digest can be supplied with `--sha256`; a newly calculated local hash alone does not authenticate its origin. UFLD parameters are loaded with restricted tensor loading and strict architecture matching. YOLOPv2 uses the official TorchScript archive, which includes model code and should come from the documented trusted source.

Both upstream repositories use MIT licenses, preserved in `THIRD_PARTY_NOTICES.md`. No fine-tuning has been performed. Training on driving imagery limits both models: unusual framing, grayscale contrast, faded paint, intersections, and occlusion can still cause misses or false markings.

### Official model references

- YOLOPv2 code, pretrained release, and paper link: https://github.com/CAIC-AD/YOLOPv2
- UFLD v2 code, CULane configuration, and checkpoints: https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2

## 04 - Architecture and data flow

The application separates inference, refinement, media handling, and presentation. Streamlit and the CLI share one processing pipeline. Both networks use fixed pretrained weights; processing does not train a model.

![System architecture](assets/architecture.png)

Figure 1. Select one detector, then use the shared refinement and export pipeline. Model caching and tracking state have separate lifetimes.

### Layers and responsibilities

```text
Web / CLI -> settings -> detector -> original-image Lane objects
Lane objects -> adaptive quality gate -> association -> reliability -> smoothing / retention
Curves -> overlays + annotated media + JSONL + CSV + JSON
Saved raw JSONL -> independent raw / fixed / adaptive replay -> comparison exports
```

| Layer | Main implementation | Responsibility |
| --- | --- | --- |
| Presentation | `app.py`, `cli.py` | Collect input, select settings, show progress and results |
| Contracts | `config.py`, `types.py` | Validate settings and normalized lane data |
| Model selection | `models/factory.py` | Construct the explicitly selected backend |
| Inference | `models/detector.py`, `models/yolopv2.py` | Convert one frame into decoded curves |
| Refinement | `temporal/` | Assess geometry, associate observations, maintain tracks |
| Processing/export | `pipeline.py`, `media.py`, `rendering.py` | Stream frames, reset history, render and save artifacts |
| Replay | `evaluation/comparison.py` | Compare refinement methods using identical cached predictions |

### Frame and coordinate contracts

Detectors receive BGR `uint8` images and create backend-specific RGB tensors. UFLD v2 uses its dashcam crop or experimental `full_road` mapping. YOLOPv2 resizes and pads complete-image content, then restores lane probabilities to original dimensions. Only its lane output is consumed.

Both return `Lane` objects with finite original-image coordinates in `[0, 1]`. Rendering maps these to `x * (width - 1)` and `y * (height - 1)`. Model evidence, reliability, identity, and observation status accompany each curve.

The prediction units differ: UFLD v2 returns `lanes`; YOLOPv2 returns `lane marking segments`. Separate connected marking fragments can belong to one physical boundary. Counts and identities must therefore be interpreted with the saved backend and prediction-unit metadata.

### State and refinement behavior

Models predict frames independently. Streamlit caches them by checkpoint identity, device, backend, and inference settings. Every `process_media` call creates a fresh `VideoRefiner` and scene detector; jobs never share tracks. Completed UI results retain captured settings when controls change.

| Mode | Quality filtering | Coordinate update | Missing observations |
| --- | --- | --- | --- |
| `raw` | No adaptive geometry gate | Current decoded points | No estimated output |
| `fixed` | No adaptive geometry gate | Fixed-strength smoothing | No estimated output |
| `adaptive` | Reject severely implausible/weak curves | Reliability-dependent smoothing | Brief, decaying estimates |

Raw and fixed modes still calculate tracking metadata and heuristic reliability. Their cached raw curves are not rewritten. The cache contains decoded curves, not all neural-network tensors.

One-to-one association compares overlapping geometry without extending unobserved regions. Curves that cannot be represented as `x(y)` pass through without temporal smoothing or tracking IDs. Adaptive checks reject unstable geometry before association; rejection does not recover the true lane.

Observed curves have current-frame evidence. Estimated curves hold established tracks after at least two supporting observations, lose reliability, and expire at the configured video-time limit, initially 0.25 seconds. Estimates cannot support themselves. Missing detection does not prove physical occlusion.

Fresh jobs, appearance-based scene cuts, resolution changes, rewinds, and sustained tracking failure discard history. Appearance-change detection is a heuristic. A single exported video must have constant dimensions; changing-resolution sources require separate clips.

### Media timing and replay

Video decoding and encoding are incremental. Expiry uses presentation timestamps with monotonic frame-rate fallback, not processing time. Invalid FPS falls back to 30 with a note. Constant-frame-rate H.264 preserves dimensions and nominal FPS without audio. Odd dimensions use 4:4:4 encoding, which some browsers cannot preview.

If decoding ends before the container's reported frame count, the summary notes that only decoded frames were exported. OpenCV cannot always distinguish end-of-file from decode failure when metadata is unreliable.

Replay uses separate refiners, resetting on saved cuts, resolution changes, and non-increasing timestamps. It preserves backend/profile/unit metadata, using `unknown` for legacy omissions. This compares refinement, not neural networks. Displacement includes actual scene motion and is not accuracy.

## 05 - Improvements and validation

The project combines pretrained inference with inspectable video refinement. Its contribution is implemented decision logic and reproducible comparisons. Temporal lane detection and confidence estimation have published methods, including [RVLD](https://openaccess.thecvf.com/content/ICCV2023/papers/Jin_Recursive_Video_Lane_Detection_ICCV_2023_paper.pdf) and [CLRerNet](https://github.com/hirotomusiker/CLRerNet). This project does not claim that tracking, smoothing, or their combination is a new research invention.

![Qualitative model example](assets/qualitative_comparison.png)

Figure 2. Original UFLD output on the supplied photograph (left) and the later YOLOPv2 result (right). This is one qualitative example without ground-truth lane annotations.

### Original video enhancements

The original UFLD v2 implementation adds five connected behaviors:

1. **Lane tracking.** Match observations one to one using overlapping curve geometry, independently of detector output order. Compare horizontal positions at shared image rows inside both curves' observed support. Curves that cannot safely represent `x(y)` bypass temporal blending rather than being reordered into a different shape.
2. **Reliability scoring.** Combine model evidence and distribution sharpness, then incorporate agreement with history when a match exists. The temporal module uses `quality = 0.6 * model_score + 0.4 * sharpness`; matched reliability adds 25% temporal agreement. These are heuristic scores, not calibrated correctness probabilities. Each backend supplies different underlying evidence.
3. **Adaptive smoothing.** Blend the previous estimate and current observation using an exponential moving average: `updated_x = (1 - alpha) * previous_x + alpha * observed_x`. The gain responds to reliability and increases after repeated, coherently supported movement. Blending preserves the current observation's support and does not extend a lane across unseen regions.
4. **Short gap handling.** Temporarily retain established tracks for at most 0.25 seconds of source-video time. Reliability decreases with age; estimates are dashed orange and cannot reinforce themselves. A missing observation does not establish that a vehicle caused an occlusion.
5. **Reset.** Start fresh for each processing job and reset history after detected scene changes, dimension changes, invalid time ordering, or sustained association failure. This prevents one video's estimates from becoming another video's evidence.

These operations stabilize image-space observations. They do not estimate ego-motion or fully separate camera movement, genuine turns, and detector noise.

### Corrections driven by observed failures

A road photograph produced severe UFLD coordinate oscillation despite visible markings. Its heuristic reliability did not establish geometrical correctness. Adaptive mode therefore gained a conservative acceptance gate in [quality.py](../src/lane_detector/temporal/quality.py): reject very weak model evidence, negligible curve extent, arc-length/chord-length ratios above 2.5, or horizontal steps above 0.1 of normalized image width when their vertical step is below 0.04 of image height. These experimental thresholds can also reject difficult valid curves; passing them does not prove that a marking was found.

Rejected geometry is removed and recorded with reasons. The system does not smooth a scribble into an invented replacement lane. Raw and fixed-smoothing modes retain the unfiltered predictions for diagnosis and comparison. Empty accepted output is explicitly reported as "No reliable lanes detected."

Changing UFLD framing alone did not recover the photograph's missing boundaries. YOLOPv2 was added as an explicit alternative after a real CPU inference check produced more plausible visible marking segments on that example. It uses full-image content and the official lane probability head. Connected mask components remain separate; four returned segments do not mean four unique physical lanes. This model is also trained on driving imagery, so varied-photo support is not universal.

Supporting many mask fragments required replacing the small-lane exponential assignment approach with polynomial-time Hungarian matching. This change concerns assignment complexity; it is not polynomial curve fitting. Outputs now retain backend, input-framing, and prediction-unit metadata, including through cached replay, preventing incompatible results from being silently interpreted as equivalent lane instances.

The UFLD loader also handles legacy checkpoint serialization: it first attempts memory-mapped loading and retries without `mmap` only for that compatibility failure. Both paths retain `weights_only=True` and strict parameter matching. No random model substitutes for a failed checkpoint.

### Interface and operational improvements

The redesigned workspace previews uploads before inference. Model, method, and device controls stay visible; checkpoint and refinement settings move into Advanced settings. Media-first results provide side-by-side, overlay-only, and original-only views. Overview, Compare methods, and Exports separate viewing, analysis, and downloads. Image metrics show elapsed time; video metrics show frame count and processing FPS. Diagnostics are collapsed.

Native light/dark themes use teal accents and local fonts. Model resources are cached by checkpoint identity and relevant settings; trackers remain job-specific. Lazy tab bodies avoid preparing inactive comparison/export content. Captured result metadata remains unchanged when current controls change.

Startup guidance distinguishes interruption from inference failure. `KeyboardInterrupt` or `CancelledError` indicates cancellation; a `Server.servers` cleanup error can follow interrupted startup. The documented localhost/headless procedure retains logs and waits for the printed URL. This diagnostic workflow is not a claimed Streamlit/Uvicorn patch.

### Evidence and interpretation

See the validation snapshot in the project overview for current test counts, skips, environment, and commands.

| Evidence | Repository source | What it establishes |
|---|---|---|
| Refinement and assignment checks | [Temporal tests](../tests/test_temporal.py), [quality tests](../tests/test_quality.py), [assignment tests](../tests/test_assignment.py) | Controlled behavior for motion, gaps, geometry, and matching |
| Media and UI contracts | [Pipeline tests](../tests/test_pipeline.py), [app tests](../tests/test_app.py) | Exports, metadata, preview states, and lazy navigation |
| Actual photograph | [Photo summary](../outputs/correction/yolopv2/source_20261127T132655_b021cc6c/summary.json) | Four observed marking segments; qualitative inference evidence |
| Short video | [Video summary](../outputs/correction/yolopv2-video/road_short_20261127T132753_d07f4c83/summary.json) | A 12-frame processing/export smoke test |

Supporting illustrations are the [input](assets/road_input.png), [UFLD failure](assets/ufld_failure.png), and [YOLOPv2 result](assets/yolopv2_result.png). Neither visual inspection nor passing software tests establishes detection accuracy. No F1 score has been computed without labels. Example CPU timings are hardware- and workload-dependent; historical single-image or refinement-only FPS values are not video throughput benchmarks.

### Evaluation still required

Freeze the backend, checkpoint, framing, decoder, and recording split before comparing raw, fixed, and adaptive processing on identical cached predictions. Tune settings on validation recordings and hold out entire test recordings, keeping neighboring frames together.

Use labeled sequences and an appropriate matching protocol for precision, recall, and F1. Compare rejection coverage, erroneous persistence, recovery delay, turn response, and runtime alongside accuracy. Image displacement alone includes real movement, and a frozen incorrect lane can appear perfectly smooth. Evaluate temporary estimates separately from observations. Compare backends only after defining a common annotation representation: segmentation fragments and complete lane instances are different units. Document hardware, timing boundaries, and checkpoint-loading exclusions for reproducible speed measurements.

## 06 - Outputs and usage

### Install and select a model

Run commands from the project root in Windows PowerShell. Use either environment setup:

```powershell
## Standard Python
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
```

```powershell
## Alternative: uv
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

Download the checkpoint for the intended backend, then start the workspace:

```powershell
.venv/Scripts/python.exe scripts/download_weights.py --backend yolopv2
.venv/Scripts/python.exe scripts/download_weights.py --backend ufldv2
.venv/Scripts/python.exe -m streamlit run app.py
```

The web workspace initially selects YOLOPv2 for road-photo segmentation. The CLI and `configs/default.toml` default to UFLD v2. Default checkpoints are `weights/yolopv2.pt` and `weights/culane_res18.pth`. CLI configuration files load only when passed with `--config`; CLI relative paths use the working directory. The web app resolves relative checkpoint paths against the project root.

### Workspace and CLI workflow

Upload an image or video to preview it before inference. Choose the detector, processing method, and device in the sidebar; Advanced settings contains checkpoint paths, UFLD framing, and the missing-track lifetime. Click **Detect lanes** to create a run. Media processing happens on the computer hosting Streamlit; checkpoint downloading is a separate network operation. Local output files remain on disk until removed.

**Overview** offers Side by side, Overlay only, and Original only views. **Compare methods** replays cached detections. **Exports** provides media, records, summary, and timings. Changing controls does not reprocess or relabel a completed result; its caption retains the captured filename, backend, and framing.

Use your own input filenames in these examples:

```powershell
.venv/Scripts/lane-detector.exe process road.jpg --backend yolopv2 --output outputs/photo
.venv/Scripts/lane-detector.exe process dashcam.mp4 --backend ufldv2 --mode adaptive --output outputs/video
.venv/Scripts/lane-detector.exe compare outputs/video/RUN_FOLDER/records.jsonl --output outputs/comparison
```

Replace `RUN_FOLDER` with the generated folder name. Use `--device cpu` to force CPU inference. UFLD alone accepts `--input-profile dashcam|full_road`; the latter is experimental. Explicit `--weights` overrides configured paths. Switching backend without explicit weights selects that backend's default checkpoint; retaining the configured backend preserves its configured path.

### Processing artifacts

Each processing job creates a unique folder with the input stem, UTC timestamp, and eight-character identifier:

```text
outputs/photo/road_TIMESTAMP_ID/
  annotated.png          # annotated.mp4 for video
  records.jsonl
  timings.csv
  summary.json
```

Web uploads use `outputs/web/JOB_ID/source.EXT`, with the same artifact set nested under `result/source_TIMESTAMP_ID/`. Web comparison exports go into that job's `comparison/` directory.

| Artifact | Content |
| --- | --- |
| Annotated media | Current observations in solid teal; temporary estimates dashed amber; low-reliability observations gray |
| `records.jsonl` | One JSON object per frame, including untouched decoded predictions and processed curves |
| `timings.csv` | Frame timing and observation/estimate/rejection counts |
| `summary.json` | Run metadata, aggregate counters, paths, timing, and explanatory notes |

This illustrative record uses invented values to explain the format; it is not a measured model result. The actual file stores each object on one line.

```json
{
  "frame_index": 0, "timestamp": 0.0, "width": 1280, "height": 720,
  "scene_cut": false, "backend": "ufldv2",
  "prediction_unit": "lanes", "input_profile": "dashcam",
  "inference_ms": 12.3,
  "raw_lanes": [{
    "points": [[0.45, 0.5], [0.53, 0.95]],
    "model_score": 0.95, "sharpness": 0.9,
    "reliability": 0.9, "track_id": null, "status": "observed"
  }],
  "lanes": [{
    "points": [[0.45, 0.5], [0.53, 0.95]],
    "model_score": 0.95, "sharpness": 0.9,
    "reliability": 0.9, "track_id": 1, "status": "observed"
  }],
  "rejected_lane_count": 0, "rejected_lanes": []
}
```

`points` contains normalized original-image coordinates. `model_score` and `sharpness` describe model evidence; `reliability` is a heuristic, not calibrated accuracy. `track_id` can be null, and `status` is `observed` or `estimated`.

Adaptive rejection entries contain the original `lane_index`, `accepted`, `reasons`, and `metrics`. Metrics include `model_quality`, `arc_length`, `chord_length`, `curve_ratio`, and `max_short_step`. Rejected curves remain in `raw_lanes` for review. Replay recalculates rejection diagnostics rather than trusting older saved decisions.

The exact timing header is:

```csv
frame_index,timestamp,inference_ms,raw_lane_count,observed_lane_count,estimated_lane_count,scene_cut,rejected_lane_count
```

The summary records backend/profile/unit, `width`, `height`, `frame_count`, `source_fps`, `duration_seconds`, and `device`. `inference_seconds`/`inference_fps` cover detector calls. For video, `elapsed_seconds`/`processing_fps` include decoding, refinement, rendering, and export; still-image decoding happens before this timer. Both exclude checkpoint loading. `observed_lane_count`/`estimated_lane_count` accumulate across frames. `empty_frame_count`, `rejected_lane_count`, and `scene_cut_count` explain missing overlays. `input_path`, `output_path`, `records_path`, `timings_path`, and `notes` locate artifacts and caveats.

### Comparison exports

Comparison writes `raw.jsonl`, `fixed.jsonl`, `adaptive.jsonl`, `comparison.json`, and `comparison.csv`. Choose a fresh output directory to preserve earlier comparisons. Its report contains source metadata, per-mode counts, rejection totals, refinement time/FPS, displacement sample count, and mean observed displacement in pixels. Refinement FPS excludes inference and media I/O. Displacement excludes estimates but includes actual road/camera movement; a smaller value alone cannot establish improved accuracy. Labeled sequences are required for accuracy and recovery-quality claims.
