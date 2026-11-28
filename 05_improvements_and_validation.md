# 05 - Improvements and validation

The project combines pretrained inference with inspectable video refinement. Its contribution is implemented decision logic and reproducible comparisons. Temporal lane detection and confidence estimation have published methods, including [RVLD](https://openaccess.thecvf.com/content/ICCV2023/papers/Jin_Recursive_Video_Lane_Detection_ICCV_2023_paper.pdf) and [CLRerNet](https://github.com/hirotomusiker/CLRerNet). This project does not claim that tracking, smoothing, or their combination is a new research invention.

![Qualitative model example](../assets/qualitative_comparison.png)

Figure 2. Original UFLD output on the supplied photograph (left) and the later YOLOPv2 result (right). This is one qualitative example without ground-truth lane annotations.

## Original video enhancements

The original UFLD v2 implementation adds five connected behaviors:

1. **Lane tracking.** Match observations one to one using overlapping curve geometry, independently of detector output order. Compare horizontal positions at shared image rows inside both curves' observed support. Curves that cannot safely represent `x(y)` bypass temporal blending rather than being reordered into a different shape.
2. **Reliability scoring.** Combine model evidence and distribution sharpness, then incorporate agreement with history when a match exists. The temporal module uses `quality = 0.6 * model_score + 0.4 * sharpness`; matched reliability adds 25% temporal agreement. These are heuristic scores, not calibrated correctness probabilities. Each backend supplies different underlying evidence.
3. **Adaptive smoothing.** Blend the previous estimate and current observation using an exponential moving average: `updated_x = (1 - alpha) * previous_x + alpha * observed_x`. The gain responds to reliability and increases after repeated, coherently supported movement. Blending preserves the current observation's support and does not extend a lane across unseen regions.
4. **Short gap handling.** Temporarily retain established tracks for at most 0.25 seconds of source-video time. Reliability decreases with age; estimates are dashed orange and cannot reinforce themselves. A missing observation does not establish that a vehicle caused an occlusion.
5. **Reset.** Start fresh for each processing job and reset history after detected scene changes, dimension changes, invalid time ordering, or sustained association failure. This prevents one video's estimates from becoming another video's evidence.

These operations stabilize image-space observations. They do not estimate ego-motion or fully separate camera movement, genuine turns, and detector noise.

## Corrections driven by observed failures

A road photograph produced severe UFLD coordinate oscillation despite visible markings. Its heuristic reliability did not establish geometrical correctness. Adaptive mode therefore gained a conservative acceptance gate in [quality.py](../../src/lane_detector/temporal/quality.py): reject very weak model evidence, negligible curve extent, arc-length/chord-length ratios above 2.5, or horizontal steps above 0.1 of normalized image width when their vertical step is below 0.04 of image height. These experimental thresholds can also reject difficult valid curves; passing them does not prove that a marking was found.

Rejected geometry is removed and recorded with reasons. The system does not smooth a scribble into an invented replacement lane. Raw and fixed-smoothing modes retain the unfiltered predictions for diagnosis and comparison. Empty accepted output is explicitly reported as "No reliable lanes detected."

Changing UFLD framing alone did not recover the photograph's missing boundaries. YOLOPv2 was added as an explicit alternative after a real CPU inference check produced more plausible visible marking segments on that example. It uses full-image content and the official lane probability head. Connected mask components remain separate; four returned segments do not mean four unique physical lanes. This model is also trained on driving imagery, so varied-photo support is not universal.

Supporting many mask fragments required replacing the small-lane exponential assignment approach with polynomial-time Hungarian matching. This change concerns assignment complexity; it is not polynomial curve fitting. Outputs now retain backend, input-framing, and prediction-unit metadata, including through cached replay, preventing incompatible results from being silently interpreted as equivalent lane instances.

The UFLD loader also handles legacy checkpoint serialization: it first attempts memory-mapped loading and retries without `mmap` only for that compatibility failure. Both paths retain `weights_only=True` and strict parameter matching. No random model substitutes for a failed checkpoint.

## Interface and operational improvements

The redesigned workspace previews uploads before inference. Model, method, and device controls stay visible; checkpoint and refinement settings move into Advanced settings. Media-first results provide side-by-side, overlay-only, and original-only views. Overview, Compare methods, and Exports separate viewing, analysis, and downloads. Image metrics show elapsed time; video metrics show frame count and processing FPS. Diagnostics are collapsed.

Native light/dark themes use teal accents and local fonts. Model resources are cached by checkpoint identity and relevant settings; trackers remain job-specific. Lazy tab bodies avoid preparing inactive comparison/export content. Captured result metadata remains unchanged when current controls change.

Startup guidance distinguishes interruption from inference failure. `KeyboardInterrupt` or `CancelledError` indicates cancellation; a `Server.servers` cleanup error can follow interrupted startup. The documented localhost/headless procedure retains logs and waits for the printed URL. This diagnostic workflow is not a claimed Streamlit/Uvicorn patch.

## Evidence and interpretation

See the validation snapshot in the project overview for current test counts, skips, environment, and commands.

| Evidence | Repository source | What it establishes |
|---|---|---|
| Refinement and assignment checks | [Temporal tests](../../tests/test_temporal.py), [quality tests](../../tests/test_quality.py), [assignment tests](../../tests/test_assignment.py) | Controlled behavior for motion, gaps, geometry, and matching |
| Media and UI contracts | [Pipeline tests](../../tests/test_pipeline.py), [app tests](../../tests/test_app.py) | Exports, metadata, preview states, and lazy navigation |
| Actual photograph | [Photo summary](../../outputs/correction/yolopv2/source_20261127T132655_b021cc6c/summary.json) | Four observed marking segments; qualitative inference evidence |
| Short video | [Video summary](../../outputs/correction/yolopv2-video/road_short_20261127T132753_d07f4c83/summary.json) | A 12-frame processing/export smoke test |

Supporting illustrations are the [input](../assets/road_input.png), [UFLD failure](../assets/ufld_failure.png), and [YOLOPv2 result](../assets/yolopv2_result.png). Neither visual inspection nor passing software tests establishes detection accuracy. No F1 score has been computed without labels. Example CPU timings are hardware- and workload-dependent; historical single-image or refinement-only FPS values are not video throughput benchmarks.

## Evaluation still required

Freeze the backend, checkpoint, framing, decoder, and recording split before comparing raw, fixed, and adaptive processing on identical cached predictions. Tune settings on validation recordings and hold out entire test recordings, keeping neighboring frames together.

Use labeled sequences and an appropriate matching protocol for precision, recall, and F1. Compare rejection coverage, erroneous persistence, recovery delay, turn response, and runtime alongside accuracy. Image displacement alone includes real movement, and a frozen incorrect lane can appear perfectly smooth. Evaluate temporary estimates separately from observations. Compare backends only after defining a common annotation representation: segmentation fragments and complete lane instances are different units. Document hardware, timing boundaries, and checkpoint-loading exclusions for reproducible speed measurements.
