# 03 - Models and inference

This chapter explains both pretrained backends and their image overlays. Their output counts have different meanings.

## Backend comparison

| Aspect | YOLOPv2 | UFLD v2 |
| --- | --- | --- |
| Project role | Web app default for road photographs | CLI/configuration default and dashcam baseline |
| Training source | BDD100K driving imagery | CULane lane annotations |
| Prediction consumed | Pixelwise lane-marking probabilities | Lane locations and existence at fixed anchors |
| Local weights | `weights/yolopv2.pt` | `weights/culane_res18.pth` |
| Format | Official TorchScript model archive | Official ResNet-18 state dictionary checkpoint |
| Output unit | Connected marking segments | Detected lane curves |

Backend selection is explicit in `src/lane_detector/models/factory.py`. Both expose stateless `predict(frame)` inference from BGR `uint8` images to normalized original-image `Lane` curves. A separate refiner maintains temporal history.

## YOLOPv2: full-image marking segmentation

YOLOPv2 was added after UFLD produced an unstable curve on a black-and-white road photograph with a different viewpoint. Pixelwise segmentation can represent curved markings without assigning every point to a fixed lane slot. Supplied photographs showed qualitatively better marking segments, without establishing benchmark accuracy or guaranteeing arbitrary-photo performance.

The current implementation in `models/yolopv2.py` follows the official traced model's preprocessing:

1. Resize the whole input to 1280 x 720, then to 640 x 360.
2. Add 12 gray rows above and below, producing a 384 x 640 image.
3. Convert BGR to RGB, divide by 255, and create a 1 x 3 x 384 x 640 tensor.
4. Run the model in evaluation mode without gradient calculation.

This retains all source content but changes the aspect ratio of photographs that are not 16:9. The lane head returns a 1 x 1 x 384 x 640 probability tensor. It already includes sigmoid; applying another sigmoid would corrupt thresholding. The application uses only the lane head, although the network also computes object and drivable-area outputs.

After removing the 12-row padding, bilinear interpolation restores the probability map to the original dimensions. Pixels above the configurable threshold, initially 0.5, form an 8-connected binary mask. Small or vertically short components are discarded. Measured row-median pixels, including endpoints, produce centerlines.

Disconnected dashes remain separate; no polynomial fitting, extrapolation, or fragment joining is performed. One physical dashed boundary can therefore produce several segments. Pixel probabilities and sharpness supply heuristic, uncalibrated reliability signals.

## UFLD v2: fixed-anchor lane detection

The UFLD backend uses a ResNet-18 backbone and the official CULane checkpoint. Its standard `dashcam` profile converts BGR to RGB, resizes to 1600 x 533, keeps the bottom 320 rows, and applies ImageNet channel normalization.

The network predicts location distributions and existence evidence. Inner lanes use row anchors; outer lanes use column anchors. A local three-bin weighted location estimate produces points in the original-image coordinate system. Inference is single-pass, without test-time augmentation.

The experimental `full_road` profile feeds the whole image into the 1600 x 320 input. Its decoded vertical coordinates are inverted from the trained crop coordinate system before rendering. This preserves coordinate consistency, but does not retrain the network or remove its viewpoint assumptions. Prefer YOLOPv2 for the project's varied-photo workflow.

## Checkpoints and limitations

`scripts/download_weights.py` selects official model sources, checks the expected format, and writes a local `.sha256` digest. An independently obtained expected digest can be supplied with `--sha256`; a newly calculated local hash alone does not authenticate its origin. UFLD parameters are loaded with restricted tensor loading and strict architecture matching. YOLOPv2 uses the official TorchScript archive, which includes model code and should come from the documented trusted source.

Both upstream repositories use MIT licenses, preserved in `THIRD_PARTY_NOTICES.md`. No fine-tuning has been performed. Training on driving imagery limits both models: unusual framing, grayscale contrast, faded paint, intersections, and occlusion can still cause misses or false markings.

## Official model references

- YOLOPv2 code, pretrained release, and paper link: https://github.com/CAIC-AD/YOLOPv2
- UFLD v2 code, CULane configuration, and checkpoints: https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2
