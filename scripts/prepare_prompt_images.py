from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promptvessel.image_io import write_json  # noqa: E402


DEFAULT_DICOM_DIR = (
    PROJECT_ROOT
    / "datasets/raw/DENG_ZHENG_HUA_05617022/CT_HEAD_PERFUSION_20180311_173712_370000/__0501"
)
DEFAULT_STL_PATH = PROJECT_ROOT / "datasets/labled/01004/最终的血管图.stl"


@dataclass(frozen=True)
class SliceMeta:
    path: Path
    sorted_index: int
    instance_number: int
    rows: int
    cols: int
    image_position: np.ndarray
    col_axis: np.ndarray
    row_axis: np.ndarray
    normal_axis: np.ndarray
    row_spacing: float
    col_spacing: float
    slice_position: float
    slice_thickness: float
    spacing_between_slices: float
    window_center: float | None
    window_width: float | None
    rescale_slope: float
    rescale_intercept: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create in-context CE reference panels by projecting a vessel STL onto DICOM slices."
    )
    parser.add_argument("--dicom-dir", default=str(DEFAULT_DICOM_DIR), help="Directory containing DICOM/IMA CE slices.")
    parser.add_argument("--stl", default=str(DEFAULT_STL_PATH), help="Vessel STL path in DICOM patient coordinates.")
    parser.add_argument("--out-dir", default="prompt", help="Directory for ref panels, raw slices, and metadata.")
    parser.add_argument("--demo-dir", default="prompt", help="Directory for target_raw.png used by the VLM demo script.")
    parser.add_argument(
        "--ref-indices",
        type=int,
        nargs=2,
        default=None,
        help="Optional zero-based sorted slice indices for ref1/ref2. Defaults to auto selection.",
    )
    parser.add_argument(
        "--target-index",
        type=int,
        default=None,
        help="Optional zero-based sorted slice index for target. Defaults to auto selection.",
    )
    parser.add_argument("--window-center", type=float, default=None, help="Override DICOM WindowCenter.")
    parser.add_argument("--window-width", type=float, default=None, help="Override DICOM WindowWidth.")
    parser.add_argument(
        "--slab-mm",
        type=float,
        default=None,
        help="STL points within +/- this distance from a slice are projected. Defaults to DICOM spacing/thickness.",
    )
    parser.add_argument("--mask-dilate", type=int, default=11, help="Odd MaxFilter size for thickening projected STL marks.")
    parser.add_argument("--grid-step", type=int, default=64, help="Pixel spacing for the yellow target grid.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dicom_dir = Path(args.dicom_dir).expanduser().resolve()
    stl_path = Path(args.stl).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser()
    demo_dir = Path(args.demo_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    slices = load_dicom_series(dicom_dir)
    vertices = read_stl_vertices(stl_path)
    slab_mm = args.slab_mm or default_slab_mm(slices)
    scores = score_slices(slices, vertices, slab_mm)
    ref_indices, target_index = choose_indices(scores, args.ref_indices, args.target_index)

    metadata: dict[str, Any] = {
        "dicom_dir": str(dicom_dir),
        "stl_path": str(stl_path),
        "slab_mm": slab_mm,
        "mask_dilate": args.mask_dilate,
        "grid_step": args.grid_step,
        "selected": {},
    }

    for label, index in (("ref1", ref_indices[0]), ("ref2", ref_indices[1]), ("target", target_index)):
        meta = slices[index]
        raw = dicom_to_image(meta, args.window_center, args.window_width)
        mask = stl_mask_for_slice(meta, vertices, slab_mm=slab_mm, dilate_size=args.mask_dilate)
        marked = render_marked(raw, mask)

        raw_path = out_dir / f"{label}_raw.png"
        marked_path = out_dir / f"{label}_marked.png"
        raw.save(raw_path)
        marked.save(marked_path)

        item: dict[str, Any] = {
            "slice_index": meta.sorted_index,
            "instance_number": meta.instance_number,
            "z_position": meta.slice_position,
            "stl_point_score": int(scores[index]),
            "raw_path": str(raw_path),
            "marked_path": str(marked_path),
            "dicom_path": str(meta.path),
        }

        if label.startswith("ref"):
            panel = make_panel(raw, marked)
            panel_path = out_dir / f"{label}_panel.png"
            panel.save(panel_path)
            item["panel_path"] = str(panel_path)
        else:
            target_grid = render_grid(raw, step=args.grid_step)
            target_grid_path = out_dir / "target_grid.png"
            target_grid.save(target_grid_path)
            demo_raw_path = demo_dir / "target_raw.png"
            raw.save(demo_raw_path)
            item["grid_path"] = str(target_grid_path)
            item["demo_raw_path"] = str(demo_raw_path)

        metadata["selected"][label] = item

    write_json(out_dir / "prompt_image_metadata.json", metadata)
    print(f"Reference 1: {out_dir / 'ref1_panel.png'}")
    print(f"Reference 2: {out_dir / 'ref2_panel.png'}")
    print(f"Target grid: {out_dir / 'target_grid.png'}")
    print(f"Target raw: {demo_dir / 'target_raw.png'}")
    print(f"Metadata: {out_dir / 'prompt_image_metadata.json'}")


def load_dicom_series(dicom_dir: Path) -> list[SliceMeta]:
    if not dicom_dir.exists():
        raise FileNotFoundError(f"DICOM directory not found: {dicom_dir}")

    metas: list[SliceMeta] = []
    for path in sorted(item for item in dicom_dir.iterdir() if item.is_file()):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception:
            continue
        required = ("Rows", "Columns", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing")
        if any(not hasattr(ds, name) for name in required):
            continue

        orientation = np.asarray([float(value) for value in ds.ImageOrientationPatient], dtype=np.float64)
        col_axis = orientation[:3]
        row_axis = orientation[3:]
        normal_axis = np.cross(col_axis, row_axis)
        image_position = np.asarray([float(value) for value in ds.ImagePositionPatient], dtype=np.float64)
        pixel_spacing = [float(value) for value in ds.PixelSpacing]

        metas.append(
            SliceMeta(
                path=path.resolve(),
                sorted_index=-1,
                instance_number=int(getattr(ds, "InstanceNumber", len(metas))),
                rows=int(ds.Rows),
                cols=int(ds.Columns),
                image_position=image_position,
                col_axis=col_axis,
                row_axis=row_axis,
                normal_axis=normal_axis,
                row_spacing=float(pixel_spacing[0]),
                col_spacing=float(pixel_spacing[1]),
                slice_position=float(np.dot(image_position, normal_axis)),
                slice_thickness=_float_value(getattr(ds, "SliceThickness", None), 1.0),
                spacing_between_slices=_float_value(getattr(ds, "SpacingBetweenSlices", None), 0.0),
                window_center=_optional_float(getattr(ds, "WindowCenter", None)),
                window_width=_optional_float(getattr(ds, "WindowWidth", None)),
                rescale_slope=_float_value(getattr(ds, "RescaleSlope", None), 1.0),
                rescale_intercept=_float_value(getattr(ds, "RescaleIntercept", None), 0.0),
            )
        )

    if not metas:
        raise ValueError(f"No readable DICOM slices found in {dicom_dir}")

    sorted_metas = sorted(metas, key=lambda item: (item.slice_position, item.instance_number))
    return [
        SliceMeta(
            path=meta.path,
            sorted_index=index,
            instance_number=meta.instance_number,
            rows=meta.rows,
            cols=meta.cols,
            image_position=meta.image_position,
            col_axis=meta.col_axis,
            row_axis=meta.row_axis,
            normal_axis=meta.normal_axis,
            row_spacing=meta.row_spacing,
            col_spacing=meta.col_spacing,
            slice_position=meta.slice_position,
            slice_thickness=meta.slice_thickness,
            spacing_between_slices=meta.spacing_between_slices,
            window_center=meta.window_center,
            window_width=meta.window_width,
            rescale_slope=meta.rescale_slope,
            rescale_intercept=meta.rescale_intercept,
        )
        for index, meta in enumerate(sorted_metas)
    ]


def read_stl_vertices(stl_path: Path) -> np.ndarray:
    if not stl_path.exists():
        raise FileNotFoundError(f"STL not found: {stl_path}")

    data = stl_path.read_bytes()
    if len(data) >= 84:
        triangle_count = struct.unpack_from("<I", data, 80)[0]
        expected_size = 84 + triangle_count * 50
        if expected_size == len(data):
            dtype = np.dtype(
                [
                    ("normal", "<f4", 3),
                    ("vertices", "<f4", (3, 3)),
                    ("attribute_byte_count", "<u2"),
                ]
            )
            triangles = np.frombuffer(data, dtype=dtype, count=triangle_count, offset=84)
            return triangles["vertices"].reshape(-1, 3).astype(np.float64, copy=True)

    vertices: list[list[float]] = []
    for raw_line in data.decode("utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not vertices:
        raise ValueError(f"Unable to parse STL vertices: {stl_path}")
    return np.asarray(vertices, dtype=np.float64)


def default_slab_mm(slices: list[SliceMeta]) -> float:
    first = slices[0]
    spacing = first.spacing_between_slices or first.slice_thickness
    return max(0.5, min(1.2, max(first.slice_thickness, spacing) * 0.75))


def score_slices(slices: list[SliceMeta], vertices: np.ndarray, slab_mm: float) -> np.ndarray:
    normal_axis = slices[0].normal_axis
    vertex_positions = vertices @ normal_axis
    scores = np.zeros(len(slices), dtype=np.int64)
    for index, meta in enumerate(slices):
        scores[index] = int(np.count_nonzero(np.abs(vertex_positions - meta.slice_position) <= slab_mm))
    return scores


def choose_indices(
    scores: np.ndarray,
    ref_indices: list[int] | None,
    target_index: int | None,
) -> tuple[tuple[int, int], int]:
    if ref_indices is not None:
        refs = tuple(_check_index(index, len(scores)) for index in ref_indices)
    else:
        refs = tuple(_auto_pick(scores, count=2, min_gap=max(12, len(scores) // 12)))
    if target_index is not None:
        target = _check_index(target_index, len(scores))
    else:
        forbidden = set(refs)
        candidates = _auto_pick(scores, count=6, min_gap=max(8, len(scores) // 20))
        target = next((index for index in candidates if index not in forbidden), candidates[-1])
    return (refs[0], refs[1]), target


def dicom_to_image(meta: SliceMeta, window_center: float | None = None, window_width: float | None = None) -> Image.Image:
    ds = pydicom.dcmread(str(meta.path), force=True)
    pixels = ds.pixel_array.astype(np.float32)
    pixels = pixels * meta.rescale_slope + meta.rescale_intercept
    center = window_center or meta.window_center or float(np.percentile(pixels, 50))
    width = window_width or meta.window_width or float(np.percentile(pixels, 99) - np.percentile(pixels, 1))
    lower = center - width / 2.0
    upper = center + width / 2.0
    scaled = ((pixels - lower) / max(upper - lower, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(scaled, mode="L").convert("RGB")


def stl_mask_for_slice(meta: SliceMeta, vertices: np.ndarray, slab_mm: float, dilate_size: int) -> Image.Image:
    vertex_positions = vertices @ meta.normal_axis
    selected = vertices[np.abs(vertex_positions - meta.slice_position) <= slab_mm]
    mask = np.zeros((meta.rows, meta.cols), dtype=np.uint8)
    if selected.size:
        rel = selected - meta.image_position
        cols = np.rint((rel @ meta.col_axis) / meta.col_spacing).astype(np.int64)
        rows = np.rint((rel @ meta.row_axis) / meta.row_spacing).astype(np.int64)
        inside = (rows >= 0) & (rows < meta.rows) & (cols >= 0) & (cols < meta.cols)
        mask[rows[inside], cols[inside]] = 255

    image = Image.fromarray(mask, mode="L")
    kernel_size = dilate_size if dilate_size % 2 == 1 else dilate_size + 1
    if kernel_size > 1:
        image = image.filter(ImageFilter.MaxFilter(kernel_size))
    return image


def render_marked(raw: Image.Image, mask: Image.Image) -> Image.Image:
    alpha = mask.point(lambda value: int(value * 0.56))
    red = Image.new("RGB", raw.size, (255, 24, 24))
    return Image.composite(red, raw, alpha)


def make_panel(raw: Image.Image, marked: Image.Image) -> Image.Image:
    gap = 8
    panel = Image.new("RGB", (raw.width * 2 + gap, raw.height), (0, 0, 0))
    panel.paste(raw, (0, 0))
    panel.paste(marked, (raw.width + gap, 0))
    return panel


def render_grid(raw: Image.Image, step: int = 64) -> Image.Image:
    image = raw.convert("RGBA")
    grid = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid)
    width, height = image.size
    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=(255, 220, 0, 92), width=1)
        if x > 0:
            draw.text((x + 2, 2), str(x), fill=(255, 230, 0, 180))
    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=(255, 220, 0, 92), width=1)
        if y > 0:
            draw.text((2, y + 2), str(y), fill=(255, 230, 0, 180))
    return Image.alpha_composite(image, grid).convert("RGB")


def _auto_pick(scores: np.ndarray, count: int, min_gap: int) -> list[int]:
    picked: list[int] = []
    for index in np.argsort(scores)[::-1].tolist():
        if scores[index] <= 0:
            break
        if all(abs(index - existing) >= min_gap for existing in picked):
            picked.append(int(index))
        if len(picked) >= count:
            return picked
    if len(picked) < count:
        raise ValueError("Unable to auto-select enough STL-overlapping slices.")
    return picked


def _check_index(index: int, length: int) -> int:
    if index < 0 or index >= length:
        raise ValueError(f"Slice index out of range: {index}; expected 0..{length - 1}")
    return index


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
    main()
