# 02 - Technology choices

This chapter explains the stack and its tradeoffs. Versions describe the tested Windows environment in `requirements-lock.txt`, rather than the latest available releases.

## Runtime technologies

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

## Development and configuration tools

| Tool | Tested version | Purpose |
| --- | --- | --- |
| pytest | 9.2.0 | Exercises decoding, temporal behavior, media handling, the UI, and optional real-checkpoint integration. |
| Ruff | 0.17.6 | Finds common Python mistakes and inconsistent code patterns. |
| ty | 0.0.112 | Checks Python types and catches incompatible API calls. |
| setuptools | 84.2.1 | Builds the package and exposes the `lane-detector` CLI through an editable installation. |
| TOML / tomllib | Python standard library | Stores readable settings in `configs/default.toml`; dataclasses validate values before processing. |

pytest, Ruff, and ty belong to the optional `dev` group. Synthetic tests verify behavior such as smoothing and expiry; they cannot establish accuracy on unseen roads.

## Execution and reproducibility

The `auto` device setting uses CUDA when a compatible GPU and PyTorch build are available, otherwise CPU. Measure FPS on the actual machine. GPU benchmark speed does not imply CPU real-time performance.

Inference runs locally. No paid AI API, hosted image inference, or cloud training is used. Internet access is needed initially for dependencies and pretrained weights. Both models keep their pretrained parameters fixed; the project enhancements operate on their predictions.

Use `pyproject.toml` for declared compatibility ranges and `requirements-lock.txt` to reproduce the tested Windows/Python environment. Other operating systems may need their own compatible dependency snapshot.

## Official references

- Python documentation: https://docs.python.org/3/
- PyTorch documentation: https://docs.pytorch.org/docs/stable/
- Streamlit documentation: https://docs.streamlit.io/

## Documentation toolchain

These packages generate and check this documentation; they are not needed to run lane detection. They are listed separately in `../tools/requirements-docs.txt`.

| Tool | Why it is used | Role boundary |
| --- | --- | --- |
| ReportLab | Creates paginated PDFs with selectable text, tables, page numbers, and embedded figures. | Document generation only. |
| markdown-it-py | Parses the same Markdown chapter sources used for the editable guides. | Prevents manually diverging PDF and Markdown content. |
| pypdf | Checks PDF readability, page counts, and document outlines. | Structural checks do not prove visual quality. |
| PyMuPDF | Renders pages to images and checks extracted text bounds. | Used with visual review of the rendered pages. |

