# 06 - Outputs and usage

## Install and select a model

Run commands from the project root in Windows PowerShell. Use either environment setup:

```powershell
# Standard Python
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
```

```powershell
# Alternative: uv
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

## Workspace and CLI workflow

Upload an image or video to preview it before inference. Choose the detector, processing method, and device in the sidebar; Advanced settings contains checkpoint paths, UFLD framing, and the missing-track lifetime. Click **Detect lanes** to create a run. Media processing happens on the computer hosting Streamlit; checkpoint downloading is a separate network operation. Local output files remain on disk until removed.

**Overview** offers Side by side, Overlay only, and Original only views. **Compare methods** replays cached detections. **Exports** provides media, records, summary, and timings. Changing controls does not reprocess or relabel a completed result; its caption retains the captured filename, backend, and framing.

Use your own input filenames in these examples:

```powershell
.venv/Scripts/lane-detector.exe process road.jpg --backend yolopv2 --output outputs/photo
.venv/Scripts/lane-detector.exe process dashcam.mp4 --backend ufldv2 --mode adaptive --output outputs/video
.venv/Scripts/lane-detector.exe compare outputs/video/RUN_FOLDER/records.jsonl --output outputs/comparison
```

Replace `RUN_FOLDER` with the generated folder name. Use `--device cpu` to force CPU inference. UFLD alone accepts `--input-profile dashcam|full_road`; the latter is experimental. Explicit `--weights` overrides configured paths. Switching backend without explicit weights selects that backend's default checkpoint; retaining the configured backend preserves its configured path.

## Processing artifacts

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

## Comparison exports

Comparison writes `raw.jsonl`, `fixed.jsonl`, `adaptive.jsonl`, `comparison.json`, and `comparison.csv`. Choose a fresh output directory to preserve earlier comparisons. Its report contains source metadata, per-mode counts, rejection totals, refinement time/FPS, displacement sample count, and mean observed displacement in pixels. Refinement FPS excludes inference and media I/O. Displacement excludes estimates but includes actual road/camera movement; a smaller value alone cannot establish improved accuracy. Labeled sequences are required for accuracy and recovery-quality claims.
