"""Local lane-detection workspace; inference and tracking live in the package."""

from __future__ import annotations

import mimetypes
import sys
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from PIL import Image, UnidentifiedImageError
import streamlit as st
from streamlit.typing import UploadedFile

from lane_detector.config import ModelConfig, load_config

st.set_page_config(
    page_title="Road lane detection", page_icon=":material/add_road:", layout="wide",
)

ROOT = Path(__file__).resolve().parent
BACKENDS = {
    "YOLOPv2 — road-photo segmentation": "yolopv2",
    "UFLD v2 — dashcam lanes": "ufldv2",
}
BACKEND_NAMES = {"yolopv2": "YOLOPv2", "ufldv2": "UFLD v2"}
BACKEND_WEIGHTS = {"yolopv2": "weights/yolopv2.pt", "ufldv2": "weights/culane_res18.pth"}
MODES = {"Adaptive refinement": "adaptive", "Fixed smoothing": "fixed", "Original detector": "raw"}
MODE_NAMES = {value: key for key, value in MODES.items()}
INPUT_PROFILES = {"Dashcam": "dashcam", "Full road image (experimental)": "full_road"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@st.cache_resource(show_spinner=False, max_entries=1)
def load_detector(checkpoint: str, modified_ns: int, size: int, device: str,
                  exist_threshold: float, input_profile: str, backend: str,
                  segmentation_threshold: float):
    """Cache the model by file identity; every processing job owns its tracker."""
    from lane_detector.models.factory import create_detector

    return create_detector(ModelConfig(
        weights=checkpoint, device=device, exist_threshold=exist_threshold,
        input_profile=input_profile, backend=backend,
        segmentation_threshold=segmentation_threshold,
    ))


def download_file(path: Path, label: str, *, key: str, primary: bool = False,
                  icon: str = ":material/download:") -> None:
    if not path.is_file():
        return
    with path.open("rb") as artifact:
        st.download_button(
            label, data=artifact, file_name=path.name,
            mime=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            key=key, on_click="ignore", width="stretch",
            type="primary" if primary else "secondary", icon=icon,
        )


def preview(path: Path, *, label: str, media_type: str) -> None:
    st.caption(label)
    alt = "Original road scene" if label == "Original" else "Road scene with detected lane overlays"
    if media_type == "image":
        st.image(str(path), width="stretch", alt=alt)
    else:
        st.video(str(path), format=mimetypes.guess_type(path.name)[0] or "video/mp4", alt=alt)


def uploaded_preview(uploaded: UploadedFile | None) -> None:
    """Preview the actual selected file before a detector is ever constructed."""
    if uploaded is None:
        with st.container(border=True, height=282, vertical_alignment="center",
                          horizontal_alignment="center"):
            st.subheader("Your road scene starts here", icon=":material/add_photo_alternate:")
            st.caption("Upload an image or video to preview it before detection.")
            with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
                st.badge("Images", icon=":material/image:", color="gray")
                st.badge("Videos", icon=":material/videocam:", color="gray")
        return
    with st.container(border=True):
        st.caption("INPUT PREVIEW")
        try:
            if Path(uploaded.name).suffix.lower() in IMAGE_SUFFIXES:
                with Image.open(uploaded) as image:
                    st.image(image.copy(), width="stretch", alt="Selected road image before detection")
                    st.caption(f"{image.width:,} × {image.height:,} pixels")
                uploaded.seek(0)
            else:
                st.video(uploaded.getvalue(), alt="Selected road video before detection")
        except (OSError, ValueError, UnidentifiedImageError):
            uploaded.seek(0)
            st.warning("This file could not be previewed. Check that it is a valid image or video.")


def show_comparison(job: dict) -> None:
    st.subheader("See what refinement changes")
    st.caption("Original predictions, fixed smoothing, and adaptive refinement · using the same model output.")
    if job["media_type"] == "image":
        st.caption("Use a video to evaluate tracking and smoothing. Images can still show filtering differences.")
    if st.button("Run comparison", key="compare", type="primary", icon=":material/compare_arrows:"):
        from lane_detector.evaluation.comparison import compare_records

        try:
            with st.spinner("Comparing saved predictions…"):
                st.session_state["comparison"] = compare_records(
                    job["result"].records_path, Path(job["directory"]) / "comparison", job["config"],
                )
        except Exception as exc:
            st.error(f"Comparison stopped: {exc}")
    comparison = st.session_state.get("comparison")
    if comparison is None:
        with st.container(border=True):
            st.markdown("**Three methods. One set of predictions.**")
            st.caption("Compare observation counts, rejected curves, movement, and refinement time without rerunning detection.")
        return
    rows = []
    for mode, stats in comparison["modes"].items():
        rows.append({
            "Method": MODE_NAMES.get(mode, mode),
            "Observed": stats.get("observed_lane_count", 0),
            "Estimated": stats.get("estimated_lane_count", 0),
            "Rejected": stats.get("rejected_lane_count", 0),
            "Empty frames": stats.get("empty_frame_count", 0),
            "Movement (px)": stats.get("mean_observed_displacement_px"),
            "Refinement (s)": round(stats.get("refinement_seconds", 0.0), 4),
        })
    st.dataframe(rows, hide_index=True, width="stretch", alt="Comparison of the three refinement methods")
    st.caption("Counts accumulate across frames. Lower image movement alone does not establish better accuracy.")
    with st.expander("How to interpret the comparison", icon=":material/info:"):
        st.markdown(
            "- **Original:** unfiltered model predictions.\n"
            "- **Fixed:** the same predictions with a fixed smoothing strength.\n"
            "- **Adaptive:** geometry checks, reliability, and history guide the result.\n\n"
            "Movement includes real camera and road motion. Refinement time excludes model inference. "
            "Detection accuracy and recovery quality require labeled footage."
        )
    with st.container(horizontal=True):
        download_file(Path(comparison["csv_path"]), "Comparison CSV", key="comparison_csv")
        download_file(Path(comparison["summary_path"]), "Comparison JSON", key="comparison_json")


def show_exports(job: dict) -> None:
    result = job["result"]
    is_video = job["media_type"] == "video"
    st.subheader("Take your results with you")
    st.caption("Download the annotated media or export the run data for your project report.")
    cards = st.columns(2, gap="medium")
    exports = [
        (result.output_path, "Annotated video" if is_video else "Annotated image",
         "Lane overlays, ready to share.", "export_result", ":material/image:"),
        (result.records_path, "Lane records", "Observed, estimated, and raw predictions · JSONL", "records_download", ":material/data_object:"),
        (result.summary_path, "Run summary", "Captured model settings and processing statistics · JSON", "summary_download", ":material/description:"),
        (Path(result.summary.get("timings_path", result.output_path.parent / "timings.csv")),
         "Frame timings", "Inference time and detection counts for each frame · CSV", "timings_download", ":material/timer:"),
    ]
    for i, (path, label, detail, key, icon) in enumerate(exports):
        with cards[i % 2].container(border=True):
            st.markdown(f"**{label}**")
            st.caption(detail)
            download_file(path, "Download", key=key, icon=icon)
    if is_video:
        st.caption("Video exports contain video only; source audio is not included.")


def show_results(job: dict) -> None:
    result, summary = job["result"], job["result"].summary
    backend = summary.get("backend", job["config"].model.backend)
    profile = summary.get("input_profile", "full_image" if backend == "yolopv2" else job["config"].model.input_profile)
    segments = backend == "yolopv2"
    observed = int(summary.get("observed_lane_count", 0))
    estimated = int(summary.get("estimated_lane_count", 0))
    rejected = int(summary.get("rejected_lane_count", 0))
    is_video = job["media_type"] == "video"
    st.space("small")
    title, action = st.columns([3, 1], vertical_alignment="center")
    with title:
        st.subheader("Detection results", icon=":material/done_all:")
        st.caption(
            f"{job['name']} · {BACKEND_NAMES.get(backend, backend)} · "
            f"{profile.replace('_', ' ')} · {summary.get('device', 'unknown device')}"
        )
    with action:
        download_file(result.output_path, "Download result", key="result_download", primary=True)
    with st.container(horizontal=True, gap="small"):
        st.badge("Completed", icon=":material/check_circle:", color="green")
        st.badge(MODE_NAMES.get(job["mode"], job["mode"]), color="primary")
        st.badge("Video" if is_video else "Image", icon=":material/videocam:" if is_video else ":material/image:", color="gray")
    if observed + estimated == 0:
        st.warning("No reliable lanes detected. Try a clearer road view or a different detector.", icon=":material/search_off:")
    if rejected:
        st.info(f"Rejected predictions: {rejected:,}. Adaptive checks removed implausible curves; raw outputs remain in the export.", icon=":material/filter_alt:")
    if job["mode"] in {"raw", "fixed"}:
        st.caption("Diagnostic view: original and fixed modes keep unfiltered model predictions.")
    overview, comparison, exports = st.tabs(
        ["Overview", "Compare methods", "Exports"], key="results_view", on_change="rerun",
    )
    if overview.open:
        with overview:
            if "preview_mode" not in st.session_state:
                st.session_state["preview_mode"] = "Side by side"
            view = st.segmented_control(
                "Preview layout", ["Side by side", "Overlay only", "Original only"],
                required=True, key="preview_mode", persist_state="session",
                label_visibility="collapsed",
            )
            if view == "Side by side":
                with st.container(border=True):
                    original, processed = st.columns(2, gap="medium")
                    with original:
                        preview(Path(job["input_path"]), label="Original", media_type=job["media_type"])
                    with processed:
                        preview(result.output_path, label="Lane overlay", media_type=job["media_type"])
            else:
                path = Path(job["input_path"]) if view == "Original only" else result.output_path
                with st.container(border=True):
                    preview(path, label="Original" if view == "Original only" else "Lane overlay", media_type=job["media_type"])
            with st.container(horizontal=True, gap="small"):
                st.badge("Observed", color="primary")
                st.badge("Estimated · dashed", color="orange")
                st.caption("Reliability scores are heuristic, not probabilities of correctness.")
            with st.grid(4, min_column_width=150):
                st.metric("Observed segments" if segments else "Observed lane instances", f"{observed:,}", border=True)
                st.metric("Estimated segments" if segments else "Estimated lane instances", f"{estimated:,}", border=True)
                if is_video:
                    st.metric("Processed frames", f"{summary.get('frame_count', 0):,}", border=True)
                    st.metric("Processing FPS", f"{summary.get('processing_fps', 0.0):.1f}", border=True)
                else:
                    st.metric("Processing time", f"{summary.get('elapsed_seconds', 0.0):.2f} s", border=True)
                    st.metric("Rejected predictions", f"{rejected:,}", border=True)
            st.caption(
                "Counts accumulate across frames; they are not unique physical lanes."
                if is_video else "Segments are connected marking fragments, not necessarily unique physical lanes."
                if segments else "Counts describe this image's model observations."
            )
            with st.expander("Run details and interpretation", icon=":material/info:"):
                st.caption("These are the settings captured when this result was created. Changing the sidebar does not reprocess it.")
                st.markdown(
                    f"**Model:** {BACKEND_NAMES.get(backend, backend)} · "
                    f"**Framing:** {profile.replace('_', ' ')} · "
                    f"**Elapsed:** {summary.get('elapsed_seconds', 0.0):.2f} s · "
                    f"**Scene resets:** {summary.get('scene_cut_count', 0):,}"
                )
                if segments:
                    st.caption("YOLOPv2 returns lane marking segments. Dashed boundaries may form multiple fragments, and tracking identities can change.")
                st.caption("Solid teal is a current observation. Dashed orange is a temporary estimate that expires without fresh evidence.")
                for note in summary.get("notes", []):
                    st.caption(str(note))
    if comparison.open:
        with comparison:
            show_comparison(job)
    if exports.open:
        with exports:
            show_exports(job)


for state_key in ("last_job", "comparison"):
    if state_key not in st.session_state:
        st.session_state[state_key] = None
try:
    defaults = load_config(ROOT / "configs" / "default.toml")
except (OSError, ValueError, TypeError) as exc:
    st.error(f"Could not read project settings: {exc}")
    st.stop()

with st.sidebar:
    st.title("Lane detection", icon=":material/add_road:")
    st.caption("MODEL & PROCESSING")
    backend_label = st.radio("Detector", list(BACKENDS), key="backend")
    backend = BACKENDS[backend_label]
    st.caption("Full-image lane marking segmentation." if backend == "yolopv2" else "Lane-instance detection for dashcam views.")
    method = st.radio("Processing method", list(MODES), key="method")
    st.caption({
        "adaptive": "Recommended · filters unstable curves and refines video tracks.",
        "fixed": "Fixed smoothing, with unfiltered model predictions.",
        "raw": "Inspect original model predictions without refinement.",
    }[MODES[method]])
    device = st.segmented_control(
        "Device", ["auto", "cpu", "cuda"], default="auto", required=True, key="device",
        format_func=lambda value: {"auto": "Auto", "cpu": "CPU", "cuda": "CUDA"}[value],
        help="Auto uses CUDA when available, otherwise CPU.",
    )
    input_profile = "dashcam"
    with st.expander("Advanced settings", icon=":material/tune:"):
        if backend == "ufldv2":
            framing = st.radio(
                "Input framing", list(INPUT_PROFILES),
                index=list(INPUT_PROFILES.values()).index(defaults.model.input_profile),
                key="input_profile", persist_state="session",
                help="Full road image changes the crop for road-heavy photos. It does not retrain the model.",
            )
            input_profile = INPUT_PROFILES[framing]
            if input_profile == "full_road":
                st.caption("Experimental framing. It can still fail when the viewpoint differs from training footage.")
        default_weights = str(defaults.model.weights) if defaults.model.backend == backend else BACKEND_WEIGHTS[backend]
        weight_value = st.text_input(
            "Checkpoint path", value=default_weights, key=f"weights_{backend}",
            persist_state="session", help="The local checkpoint matching the selected model.",
        )
        gap = st.slider(
            "Keep missing lanes for at most (seconds)", min_value=0.0,
            max_value=max(0.6, float(defaults.temporal.max_gap_seconds)),
            value=float(defaults.temporal.max_gap_seconds), step=0.05, key="gap",
            disabled=MODES[method] != "adaptive", help="Expiry uses video time, not processing speed.",
        )
    weight_path = Path(weight_value).expanduser()
    if not weight_path.is_absolute():
        weight_path = ROOT / weight_path
    try:
        weight_stat = weight_path.stat()
        weights_ready = weight_path.is_file() and weight_stat.st_size > 0
    except OSError:
        weight_stat, weights_ready = None, False
    if weights_ready:
        st.badge("Checkpoint found", color="green", icon=":material/check_circle:")
    else:
        st.info("Checkpoint not found. Complete the model setup in the workspace.")
    with st.expander("About this workspace", icon=":material/help:"):
        st.caption("Choose YOLOPv2 for road photos or UFLD v2 for the dashcam baseline. Both were trained on driving imagery; unusual scenes can still fail.")
        st.caption("Adaptive mode adds geometry checks, lane tracking, smoothing, and short gap handling. Temporal features apply to videos.")
        st.caption("Files are processed on the computer running this app.")

header, status_column = st.columns([4, 1], vertical_alignment="center")
with header:
    st.caption("ROAD VISION WORKSPACE")
    st.title("Road lane detection")
    st.write("Upload a road scene. Detect its markings. Inspect the result.")
with status_column:
    st.badge("Local processing", icon=":material/computer:", color="gray")
    st.caption(f"Selected model · {BACKEND_NAMES[backend]}")

if not weights_ready:
    with st.container(border=True):
        st.subheader("Set up your model", icon=":material/download:")
        st.write("Download the selected checkpoint, then refresh to begin.")
        python = ".venv/Scripts/python.exe" if sys.platform == "win32" else ".venv/bin/python"
        st.code(f"{python} scripts/download_weights.py --backend {backend}", language="bash")

has_result = st.session_state.get("last_job") is not None
with st.container(border=True):
    st.caption("01 · INPUT")
    upload_column, action_column = st.columns([3, 1], vertical_alignment="bottom", gap="medium")
    with upload_column:
        uploaded = st.file_uploader(
            "Choose a road image or dashcam video",
            type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv"],
            key="road_file", label_visibility="collapsed",
            help="Images or videos up to 200 MB. Files stay on this computer.",
        )
    with action_column:
        if uploaded is not None:
            st.caption(f"{uploaded.size / 1024 / 1024:.1f} MB · {'Image' if Path(uploaded.name).suffix.lower() in IMAGE_SUFFIXES else 'Video'}")
        else:
            st.caption("Choose a file to get started.")
        run = st.button(
            "Detect lanes", type="primary", icon=":material/play_arrow:",
            disabled=uploaded is None or not weights_ready, key="process", width="stretch",
        )
    if uploaded is not None:
        st.caption(f"Selected file · {uploaded.name}")
    else:
        st.caption("JPG, PNG, BMP, WebP · MP4, AVI, MOV, MKV")

input_preview_slot = st.empty()
last_job = st.session_state.get("last_job")
new_upload = uploaded is not None and (
    last_job is None or uploaded.file_id != last_job.get("upload_id")
)
if not has_result or new_upload:
    with input_preview_slot.container():
        uploaded_preview(uploaded)

processing_slot = st.container()
results_slot = st.container()
if run and uploaded is not None and weight_stat is not None:
    from lane_detector.pipeline import process_media

    config = replace(
        defaults,
        model=replace(defaults.model, weights=str(weight_path.resolve()), device=device,
                      input_profile=input_profile, backend=backend),
        temporal=replace(defaults.temporal, max_gap_seconds=gap),
    )
    job_dir = ROOT / "outputs" / "web" / uuid4().hex
    suffix = Path(uploaded.name.replace("\\", "/")).suffix.lower()
    input_path = job_dir / f"source{suffix}"
    with processing_slot:
        with st.status("Preparing the detector…", expanded=True) as processing:
            progress_bar = st.progress(0.0, text="Loading the selected model")

            def progress(done: int, total: int) -> None:
                fraction = min(done / total, 1.0) if total > 0 else 0.0
                text = f"Processing frame {done:,} of {total:,}" if total > 0 else f"Processed {done:,} frames"
                progress_bar.progress(fraction, text=text)

            try:
                job_dir.mkdir(parents=True, exist_ok=False)
                input_path.write_bytes(uploaded.getbuffer())
                detector = load_detector(
                    str(weight_path.resolve()), weight_stat.st_mtime_ns, weight_stat.st_size,
                    device, defaults.model.exist_threshold, input_profile, backend,
                    defaults.model.segmentation_threshold,
                )
                processing.update(label="Detecting lane markings…")
                result = process_media(input_path, job_dir / "result", detector, config=config,
                                       mode=MODES[method], progress=progress)
                st.session_state["last_job"] = {
                    "directory": str(job_dir), "input_path": str(input_path), "name": uploaded.name,
                    "mode": MODES[method], "config": config, "result": result,
                    "media_type": "image" if suffix in IMAGE_SUFFIXES else "video",
                    "upload_id": uploaded.file_id,
                }
                st.session_state["comparison"] = None
                st.session_state["results_view"] = "Overview"
                st.session_state["preview_mode"] = "Side by side"
                input_preview_slot.empty()
                progress_bar.progress(1.0, text="Result and exports are ready")
                processing.update(label="Detection complete", state="complete", expanded=False)
            except Exception as exc:
                processing.update(label="Processing stopped", state="error", expanded=False)
                st.error(f"Processing stopped: {exc}")

if st.session_state.get("last_job") is not None:
    with results_slot:
        show_results(st.session_state["last_job"])
