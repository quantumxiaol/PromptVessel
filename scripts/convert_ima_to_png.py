from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "datasets/pngs"


@dataclass(frozen=True)
class DicomMeta:
    path: Path
    instance_number: int
    rows: int
    columns: int
    image_position: list[float] | None
    image_orientation: list[float] | None
    slice_position: float | None
    pixel_spacing: list[float] | None
    slice_thickness: float | None
    spacing_between_slices: float | None
    window_center: float | None
    window_width: float | None
    rescale_slope: float
    rescale_intercept: float
    photometric_interpretation: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a CTA CE IMA/DICOM folder into PNG slices.")
    parser.add_argument("--dicom-dir", required=True, help="Input folder containing IMA/DICOM files.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output folder. Defaults to datasets/pngs/<input-folder-name>/.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Root used when --out-dir is omitted. Defaults to datasets/pngs.",
    )
    parser.add_argument("--recursive", action="store_true", help="Recursively scan input folder for DICOM files.")
    parser.add_argument("--window-center", type=float, default=None, help="Override DICOM WindowCenter.")
    parser.add_argument("--window-width", type=float, default=None, help="Override DICOM WindowWidth.")
    parser.add_argument(
        "--fallback-percentiles",
        type=float,
        nargs=2,
        default=(1.0, 99.0),
        metavar=("LOW", "HIGH"),
        help="Percentile window used if no valid DICOM/CLI window is available.",
    )
    parser.add_argument("--metadata-name", default="conversion_metadata.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dicom_dir = Path(args.dicom_dir).expanduser().resolve()
    if not dicom_dir.exists() or not dicom_dir.is_dir():
        raise FileNotFoundError(f"DICOM folder not found: {dicom_dir}")

    out_dir = Path(args.out_dir).expanduser() if args.out_dir else Path(args.output_root).expanduser() / dicom_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    metas = load_dicom_metas(dicom_dir, recursive=args.recursive)
    if not metas:
        raise ValueError(f"No readable DICOM/IMA files found in {dicom_dir}")

    low_pct, high_pct = args.fallback_percentiles
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError("--fallback-percentiles must satisfy 0 <= LOW < HIGH <= 100")

    records: list[dict[str, Any]] = []
    digits = max(4, len(str(len(metas))))
    for sorted_index, meta in enumerate(metas):
        image = dicom_to_png_image(
            meta,
            window_center=args.window_center,
            window_width=args.window_width,
            fallback_percentiles=(low_pct, high_pct),
        )
        png_name = f"slice_{sorted_index:0{digits}d}_inst{meta.instance_number:04d}_{safe_stem(meta.path.stem)}.png"
        png_path = out_dir / png_name
        image.save(png_path)

        records.append(
            {
                "sorted_index": sorted_index,
                "instance_number": meta.instance_number,
                "dicom_path": str(meta.path),
                "png_path": str(png_path),
                "rows": meta.rows,
                "columns": meta.columns,
                "image_position": meta.image_position,
                "slice_position": meta.slice_position,
                "pixel_spacing": meta.pixel_spacing,
                "slice_thickness": meta.slice_thickness,
                "spacing_between_slices": meta.spacing_between_slices,
                "window_center": args.window_center or meta.window_center,
                "window_width": args.window_width or meta.window_width,
                "rescale_slope": meta.rescale_slope,
                "rescale_intercept": meta.rescale_intercept,
                "photometric_interpretation": meta.photometric_interpretation,
            }
        )

    metadata = {
        "dicom_dir": str(dicom_dir),
        "out_dir": str(out_dir),
        "count": len(records),
        "window_center_override": args.window_center,
        "window_width_override": args.window_width,
        "fallback_percentiles": [low_pct, high_pct],
        "records": records,
    }
    metadata_path = out_dir / args.metadata_name
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"Converted {len(records)} DICOM slices")
    print(f"Output dir: {out_dir}")
    print(f"Metadata: {metadata_path}")


def load_dicom_metas(dicom_dir: Path, recursive: bool) -> list[DicomMeta]:
    pattern = "**/*" if recursive else "*"
    metas: list[DicomMeta] = []
    for path in sorted(item for item in dicom_dir.glob(pattern) if item.is_file()):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
            continue

        image_position = _float_list(getattr(ds, "ImagePositionPatient", None))
        image_orientation = _float_list(getattr(ds, "ImageOrientationPatient", None))
        slice_position = _slice_position(image_position, image_orientation)

        metas.append(
            DicomMeta(
                path=path.resolve(),
                instance_number=int(_float_value(getattr(ds, "InstanceNumber", None), len(metas))),
                rows=int(ds.Rows),
                columns=int(ds.Columns),
                image_position=image_position,
                image_orientation=image_orientation,
                slice_position=slice_position,
                pixel_spacing=_float_list(getattr(ds, "PixelSpacing", None)),
                slice_thickness=_optional_float(getattr(ds, "SliceThickness", None)),
                spacing_between_slices=_optional_float(getattr(ds, "SpacingBetweenSlices", None)),
                window_center=_optional_float(getattr(ds, "WindowCenter", None)),
                window_width=_optional_float(getattr(ds, "WindowWidth", None)),
                rescale_slope=_float_value(getattr(ds, "RescaleSlope", None), 1.0),
                rescale_intercept=_float_value(getattr(ds, "RescaleIntercept", None), 0.0),
                photometric_interpretation=str(getattr(ds, "PhotometricInterpretation", "")),
            )
        )

    return sorted(
        metas,
        key=lambda item: (
            item.slice_position is None,
            item.slice_position if item.slice_position is not None else item.instance_number,
            item.instance_number,
            item.path.name,
        ),
    )


def dicom_to_png_image(
    meta: DicomMeta,
    window_center: float | None,
    window_width: float | None,
    fallback_percentiles: tuple[float, float],
) -> Image.Image:
    ds = pydicom.dcmread(str(meta.path), force=True)
    pixels = ds.pixel_array.astype(np.float32)
    pixels = pixels * meta.rescale_slope + meta.rescale_intercept

    center = window_center if window_center is not None else meta.window_center
    width = window_width if window_width is not None else meta.window_width
    if center is None or width is None or width <= 0:
        low, high = np.percentile(pixels, fallback_percentiles)
    else:
        low = center - width / 2.0
        high = center + width / 2.0

    scaled = ((pixels - low) / max(high - low, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
    if meta.photometric_interpretation.upper() == "MONOCHROME1":
        scaled = 255 - scaled
    return Image.fromarray(scaled, mode="L").convert("RGB")


def safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value)
    return cleaned[:120].strip("._-") or "dicom"


def _slice_position(image_position: list[float] | None, image_orientation: list[float] | None) -> float | None:
    if image_position is None:
        return None
    if image_orientation is None or len(image_orientation) != 6:
        return image_position[2] if len(image_position) >= 3 else None
    col_axis = np.asarray(image_orientation[:3], dtype=np.float64)
    row_axis = np.asarray(image_orientation[3:], dtype=np.float64)
    normal = np.cross(col_axis, row_axis)
    return float(np.dot(np.asarray(image_position, dtype=np.float64), normal))


def _float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if isinstance(value, pydicom.multival.MultiValue):
            return float(value[0])
        return float(value)
    except (TypeError, ValueError):
        return None


def _float_value(value: Any, default: float) -> float:
    parsed = _optional_float(value)
    return default if parsed is None else parsed


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
