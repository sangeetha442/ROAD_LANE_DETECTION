"""Command line entry point; cached comparisons do not load a model."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrained lane detection and temporal refinement.")
    commands = parser.add_subparsers(dest="command", required=True)
    process = commands.add_parser("process", help="Annotate an image or video and cache raw lane predictions.")
    process.add_argument("input", type=Path, help="Road image or dashcam video")
    process.add_argument("--output", type=Path, default=Path("outputs"), help="Parent directory for a unique result folder")
    process.add_argument("--backend", choices=["ufldv2", "yolopv2"], help="Lane detector backend (default: configuration or ufldv2)")
    process.add_argument("--weights", type=Path, help="Checkpoint matching the selected lane detector backend")
    process.add_argument("--mode", choices=["raw", "fixed", "adaptive"], default="adaptive")
    process.add_argument("--device", choices=["auto", "cpu", "cuda"], help="Inference device (default: configuration or auto)")
    process.add_argument("--input-profile", choices=["dashcam", "full_road"], help="UFLD v2 viewpoint profile; supported only with --backend ufldv2")
    process.add_argument("--config", type=Path, help="Optional TOML configuration")
    compare = commands.add_parser("compare", help="Replay cached raw predictions through all three modes.")
    compare.add_argument("records", type=Path, help="records.jsonl from a previous processing job")
    compare.add_argument("--output", type=Path, default=Path("outputs/comparison"))
    compare.add_argument("--config", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from lane_detector.config import load_config

        config = load_config(args.config)
        if args.command == "compare":
            from lane_detector.evaluation.comparison import compare_records

            report = compare_records(args.records, args.output, config)
            print(json.dumps(report, indent=2))
            return 0
        from lane_detector.models.factory import DEFAULT_WEIGHTS, create_detector

        model_config = config.model
        if args.backend is not None and args.backend != model_config.backend:
            weights = model_config.weights
            if args.weights is None:
                weights = DEFAULT_WEIGHTS[args.backend]
            model_config = replace(model_config, backend=args.backend, weights=weights)
        if args.weights is not None:
            model_config = replace(model_config, weights=str(args.weights))
        if args.device is not None:
            model_config = replace(model_config, device=args.device)
        if args.input_profile is not None:
            if model_config.backend != "ufldv2":
                raise ValueError("--input-profile applies only to the ufldv2 backend; yolopv2 uses the full image.")
            model_config = replace(model_config, input_profile=args.input_profile)
        config = replace(config, model=model_config)
        from lane_detector.pipeline import process_media

        detector = create_detector(config.model)

        def show_progress(completed: int, total: int) -> None:
            if completed == 1 or completed % 30 == 0 or completed == total:
                label = f"{completed}/{total}" if total > 0 else str(completed)
                print(f"Processed {label} frames", file=sys.stderr)

        result = process_media(args.input, args.output, detector, config=config, mode=args.mode, progress=show_progress)
        print(json.dumps({"summary_path": str(result.summary_path), **result.summary}, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Processing interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
