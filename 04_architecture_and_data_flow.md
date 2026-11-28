# 04 - Architecture and data flow

The application separates inference, refinement, media handling, and presentation. Streamlit and the CLI share one processing pipeline. Both networks use fixed pretrained weights; processing does not train a model.

![System architecture](../assets/architecture.png)

Figure 1. Select one detector, then use the shared refinement and export pipeline. Model caching and tracking state have separate lifetimes.

## Layers and responsibilities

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

## Frame and coordinate contracts

Detectors receive BGR `uint8` images and create backend-specific RGB tensors. UFLD v2 uses its dashcam crop or experimental `full_road` mapping. YOLOPv2 resizes and pads complete-image content, then restores lane probabilities to original dimensions. Only its lane output is consumed.

Both return `Lane` objects with finite original-image coordinates in `[0, 1]`. Rendering maps these to `x * (width - 1)` and `y * (height - 1)`. Model evidence, reliability, identity, and observation status accompany each curve.

The prediction units differ: UFLD v2 returns `lanes`; YOLOPv2 returns `lane marking segments`. Separate connected marking fragments can belong to one physical boundary. Counts and identities must therefore be interpreted with the saved backend and prediction-unit metadata.

## State and refinement behavior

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

## Media timing and replay

Video decoding and encoding are incremental. Expiry uses presentation timestamps with monotonic frame-rate fallback, not processing time. Invalid FPS falls back to 30 with a note. Constant-frame-rate H.264 preserves dimensions and nominal FPS without audio. Odd dimensions use 4:4:4 encoding, which some browsers cannot preview.

If decoding ends before the container's reported frame count, the summary notes that only decoded frames were exported. OpenCV cannot always distinguish end-of-file from decode failure when metadata is unreliable.

Replay uses separate refiners, resetting on saved cuts, resolution changes, and non-increasing timestamps. It preserves backend/profile/unit metadata, using `unknown` for legacy omissions. This compares refinement, not neural networks. Displacement includes actual scene motion and is not accuracy.
