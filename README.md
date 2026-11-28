# Reliable Road Lane Detection

Road lane detection with two explicitly selected pretrained backends:

- **YOLOPv2 lane segmentation**: the web-app default for varied road photographs.
  Uses the full image and converts connected lane-mask components into lane-marking
  centerlines. Components can be fragments, not unique physical lanes.
- **UFLD v2 (ResNet-18, CULane)**: the original dashcam lane-instance baseline and CLI default.

Both share geometry-based tracking, heuristic reliability, adaptive temporal smoothing,
short missing-detection retention, and tracking reset. The Streamlit app and CLI use the
same pipeline. Both models were trained on driving imagery; varied viewpoints can still fail.

## Quick start (Windows PowerShell)

Run from this project folder with Python 3.12 installed:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
.venv/Scripts/python.exe scripts/download_weights.py --backend yolopv2
.venv/Scripts/python.exe scripts/download_weights.py --backend ufldv2
.venv/Scripts/python.exe -m streamlit run app.py
```

If using uv, `uv venv .venv` followed by `uv pip install --python .venv/Scripts/python.exe -e ".[dev]"`
installs the same project. For Linux/macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.
Torch and torchvision must be a compatible pair. Install an appropriate CUDA build using
[PyTorch's selector](https://pytorch.org/get-started/locally/) if GPU acceleration is needed;
CPU inference is supported. CUDA is optional, and measured speed depends on hardware.
The included requirements-lock.txt records the tested Windows/Python 3.12 environment;
install it first with pip install -r requirements-lock.txt when reproducing that setup.

The app starts without weights and explains how to obtain the selected backend. YOLOPv2
uses the official release V0.0.1 `weights/yolopv2.pt` (approximately 149 MiB). UFLD v2 requires
**the official CULane ResNet-18 checkpoint**, not generic ResNet/ImageNet weights.
The UFLD downloader uses the authors' Google Drive link; YOLOPv2 uses its official
GitHub release. Both checkpoint files are ignored by Git. If quota/sign-in blocks it, download
manually from the [official repository](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2)
and place the file at `weights/culane_res18.pth`. The checkpoint is large (around 0.8 GB
for model parameters alone); allow several GB of free RAM and sufficient disk space.
A local checksum is recorded after download; it is not an upstream authenticity guarantee.

## If startup is interrupted on Windows

A traceback beginning with `KeyboardInterrupt` / `CancelledError` means startup was
interrupted. With the tested Streamlit/Uvicorn versions, cancellation before server
startup finishes can also produce `AttributeError: Server has no attribute servers`
during cleanup. That trailing error alone does not identify why startup was interrupted.

Retry with an explicit local address and manual browser opening:

```powershell
.venv/Scripts/python.exe -m streamlit run app.py --server.headless=true --server.address=127.0.0.1 --server.port=8501
```

Wait for the printed URL, then open http://127.0.0.1:8501. Keep the terminal running;
Ctrl+C stops the server. If no URL appears, rerun with `--logger.level=debug` and retain
the output before interrupting. This diagnostic command is verified locally; it is not
a proven remedy for every startup cancellation.

## Web workspace

- Preview a selected image or video before starting inference.
- Model, method, and device controls live in the sidebar; checkpoint and gap settings are under Advanced settings.
- Overview offers side-by-side, overlay-only, and original-only views, followed by run metrics.
- Compare methods replays the saved predictions; Exports contains media, records, summary, and timing downloads.
- Changing controls does not alter an existing result. Click Detect lanes to create a new run.
- Native light and dark themes are available through Streamlit's appearance settings.

## Terminal usage

```powershell
.venv/Scripts/lane-detector.exe process road.jpg --backend yolopv2 --output outputs/photo --device cpu
.venv/Scripts/lane-detector.exe process road.jpg --backend ufldv2 --output outputs/image --device cpu
.venv/Scripts/lane-detector.exe process dashcam.mp4 --output outputs/video --mode adaptive
.venv/Scripts/lane-detector.exe process dashcam.mp4 --output outputs/raw --mode raw
.venv/Scripts/lane-detector.exe compare outputs/video/RUN_FOLDER/records.jsonl --output outputs/comparison
```

Use `lane-detector --help` and subcommand `--help` for options. Settings are in
`configs/default.toml`; pass `--config configs/default.toml` to load it explicitly.
Relative paths are relative to your working directory. Processing creates a unique run
subfolder under --output; replace RUN_FOLDER above with the name printed by the command. Videos are processed incrementally, keeping their dimensions
and nominal frame rate, and exported as browser-compatible H.264 **without audio**.
Invalid/missing input frame rates fall back to 30 FPS with a recorded warning. Video-time
expiration is based on presentation time, not how long CPU processing takes.

## Input framing and unreliable detections

For road-heavy photographs, select **YOLOPv2** in the web app or use `--backend yolopv2`.
Its output marks the visible regions predicted by the neural network, without extrapolating
curves across missing pixels. Only its lane head is used; the project does not add object
or pothole detection. It runs on CPU using the official legacy TorchScript artifact.

For **UFLD v2**, the default **Dashcam** framing reproduces the checkpoint's training-time crop. UFLD v2
is not a general road-photo segmentation model. A stock photograph, unusual camera
height, very different vanishing point, screenshot borders, or extreme contrast can
produce missing lanes or inaccurate coordinates even when markings look clear to a person.

UFLD's **Full road image (experimental)** feeds the whole image to the network and inversely
maps its anchors into the original image. Try it for photos dominated by road with little
sky or hood visible. It changes framing, not the trained weights, and does not guarantee
that every visible boundary will be detected. CLI: `--input-profile full_road`.

Adaptive mode rejects severely oscillating/jumping or low-quality predictions and reports
**No reliable lanes detected** when none remain. Rejected raw predictions and their reasons
are retained in JSONL diagnostics. This removes unsupported overlays; it is not proof that
the actual lanes have been recovered. Raw/fixed modes keep the original predictions for
inspection and fair comparison. Select the same model and framing for all compared methods. Each result records its
backend, framing, and prediction unit. Replaying raw detections changes the refinement
method only; it does not rerun or compare different neural networks.

## How the enhancement works

1. **Detect (UFLD):** resize to 1600 x 533, normalize RGB pixels and use the bottom 320 rows,
   as in the upstream CULane configuration. Decode the hybrid row/column anchors into
   normalized coordinates of the original image. YOLOPv2 instead resizes the complete image
   to the official 640 x 360 content, adds 12-pixel top/bottom padding, uses RGB /255, removes
   that padding from its lane probabilities, and restores the original image dimensions.
2. **Associate:** match curves one to one using their overlapping geometry, independently
   of output order. Avoid extending short curves beyond observed support.
3. **Assess:** combine model existence, distribution sharpness and temporal agreement.
   This is a heuristic reliability indicator, **not a calibrated probability of correctness**.
4. **Refine:** reject severely implausible curves, then reduce small fluctuations while
   responding faster to coherent movement.
   A fixed-smoothing mode supplies a simple comparison baseline.
5. **Expire/reset:** briefly retain established missing tracks for at most 0.25 seconds,
   with decreasing reliability and dashed amber rendering. Predicted tracks do not
   reinforce themselves. Reset on new jobs, scene cuts, resolution changes and tracking failure.

Solid teal means observed; dashed amber means temporarily estimated. Low-reliability
observations are labeled accordingly. A missing detection does not prove physical occlusion.
Inference is single-pass (no test-time augmentation). Ambiguous non-monotonic outer-lane
curves pass through without temporal refinement. The method stabilizes image-space curves; it does not fully compensate camera/vehicle motion,
recover arbitrary unseen lanes, estimate distances, or control a vehicle. Lane changes,
merges, unusual road topology, camera placement and lighting can cause errors.

## Comparison and honest evaluation

`raw`, `fixed`, and `adaptive` modes reuse the same detector. The comparison command replays
identical **cached raw detections**, resetting each mode at the same scene boundaries.
It exports per-mode records and summaries suitable for a college report. Record observed and
estimated outputs separately. Image-space displacement is a motion/stability proxy; a frozen
incorrect lane can look stable, so this proxy is not detection accuracy.

For quantitative lane accuracy, evaluate predictions against labeled clips with the dataset's
lane-matching protocol; report F1 alongside persistence, recovery delay and runtime. The
included comparison does not invent accuracy scores without labels. Split recordings by
video/road trip before tuning thresholds, and keep the test set untouched. Synthetic tests
check algorithm behavior; they do not establish performance on real roads. General temporal
lane detection has prior research; the project contribution is the implemented refinement
rule and its measured tradeoffs, not a claim that tracking itself is new.

## Tests

```powershell
.venv/Scripts/python.exe -m pytest -m "not integration"
.venv/Scripts/python.exe -m pytest -m integration
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ty check app.py
```

Integration tests use `weights/culane_res18.pth` (or the `LANE_WEIGHTS` environment variable)
and require real sample media supplied through `LANE_TEST_IMAGE` / `LANE_TEST_VIDEO`.
See tests for exact requirements; absent external files are reported as skips.

## Source layout

- `models/`: explicit backend factory, UFLD network/decoding, and YOLOPv2 segmentation.
- `temporal/`: tracking, reliability and smoothing independent of the neural network.
- `pipeline.py`, `media.py`, `rendering.py`: bounded-memory processing, exports and overlays.
- `evaluation/`: replay comparisons; `cli.py` and `app.py`: user interfaces.
- `types.py` and `config.py`: shared data and validated settings.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream source and license.

## Project documentation

The [documentation folder](project_documentation/README.md) contains six topic guides in
Markdown and PDF, an architecture diagram, qualitative examples, and validation evidence.
Start with the [complete PDF handbook](project_documentation/pdf/00_complete_project_guide.pdf)
or its [editable Markdown version](project_documentation/project_guide.md).
## Final Results

The lane detection pipeline was tested on a real road image using the YOLOPv2 detector with fixed smoothing on CPU.

| Metric | Result |
|---|---|
| Observed lane instances | 4 |
| Estimated lane instances | 0 |
| Rejected predictions | 0 |
| Processing time | 3.37 s |
| Lane reliability scores | 0.66 to 0.86 |

The detector found all visible lane markings in a single pass without any rejected predictions. Reliability scores are heuristic, not probabilities of correctness.

**Full results:** [View result images and videos](https://drive.google.com/file/d/1aqYtvSdJXEUszrMzl2GyYZyixLLwAqpc/view?usp=drivesdk)
