from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
    rescale_slope: float
    rescale_intercept: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export an aligned CE NIfTI and binary vessel-mask NIfTI from a DICOM CE series and vessel STL."
    )
    parser.add_argument("--dicom-dir", default=str(DEFAULT_DICOM_DIR), help="Directory containing CTA CE IMA/DICOM slices.")
    parser.add_argument("--stl", default=str(DEFAULT_STL_PATH), help="Vessel STL in DICOM patient coordinates.")
    parser.add_argument("--out-dir", default=None, help="Defaults to datasets/nii/<STL parent folder name>.")
    parser.add_argument("--ce-name", default="ce.nii.gz")
    parser.add_argument("--mask-name", default="vessel_mask.nii.gz")
    parser.add_argument("--metadata-name", default="nifti_export_metadata.json")
    parser.add_argument("--boundary-width", type=int, default=2, help="Line width in pixels for STL slice contours.")
    parser.add_argument("--pre-fill-dilate", type=int, default=3, help="Odd MaxFilter size before 2D hole filling.")
    parser.add_argument("--no-fill-holes", action="store_true", help="Keep STL contours only instead of filling vessel cross-sections.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dicom_dir = Path(args.dicom_dir).expanduser().resolve()
    stl_path = Path(args.stl).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else PROJECT_ROOT / "datasets/nii" / stl_path.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)

    slices = load_dicom_series(dicom_dir)
    triangles = read_stl_triangles(stl_path)
    affine_lps, affine_ras, slice_spacing = build_affines(slices)

    ce = build_ce_volume(slices)
    mask = rasterize_stl_mask(
        triangles=triangles,
        slices=slices,
        boundary_width=args.boundary_width,
        pre_fill_dilate=args.pre_fill_dilate,
        fill_holes=not args.no_fill_holes,
    )

    ce_path = out_dir / args.ce_name
    mask_path = out_dir / args.mask_name
    metadata_path = out_dir / args.metadata_name

    save_nifti(ce, affine_ras, ce_path, dtype=np.int16, description="CTA CE HU volume")
    save_nifti(mask, affine_ras, mask_path, dtype=np.uint8, description="Binary vessel mask from STL")

    metadata = {
        "dicom_dir": str(dicom_dir),
        "stl_path": str(stl_path),
        "ce_path": str(ce_path),
        "mask_path": str(mask_path),
        "shape": list(ce.shape),
        "mask_shape": list(mask.shape),
        "dtype": str(ce.dtype),
        "mask_dtype": str(mask.dtype),
        "mask_nonzero_voxels": int(mask.sum()),
        "slice_count": len(slices),
        "rows": slices[0].rows,
        "cols": slices[0].cols,
        "col_spacing_mm": slices[0].col_spacing,
        "row_spacing_mm": slices[0].row_spacing,
        "slice_spacing_mm": slice_spacing,
        "affine_lps": affine_lps.tolist(),
        "affine_ras": affine_ras.tolist(),
        "boundary_width": args.boundary_width,
        "pre_fill_dilate": args.pre_fill_dilate,
        "fill_holes": not args.no_fill_holes,
        "first_slice": {
            "path": str(slices[0].path),
            "instance_number": slices[0].instance_number,
            "slice_position": slices[0].slice_position,
        },
        "last_slice": {
            "path": str(slices[-1].path),
            "instance_number": slices[-1].instance_number,
            "slice_position": slices[-1].slice_position,
        },
    }
    write_json(metadata_path, metadata)

    print(f"CE NIfTI: {ce_path}")
    print(f"Mask NIfTI: {mask_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Shape: {ce.shape}")
    print(f"Mask foreground voxels: {int(mask.sum())}")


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
                slice_thickness=float(_optional_float(getattr(ds, "SliceThickness", None)) or 1.0),
                spacing_between_slices=float(_optional_float(getattr(ds, "SpacingBetweenSlices", None)) or 0.0),
                rescale_slope=float(_optional_float(getattr(ds, "RescaleSlope", None)) or 1.0),
                rescale_intercept=float(_optional_float(getattr(ds, "RescaleIntercept", None)) or 0.0),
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
            rescale_slope=meta.rescale_slope,
            rescale_intercept=meta.rescale_intercept,
        )
        for index, meta in enumerate(sorted_metas)
    ]


def read_stl_triangles(stl_path: Path) -> np.ndarray:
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
            return triangles["vertices"].astype(np.float64, copy=True)

    vertices: list[list[float]] = []
    for raw_line in data.decode("utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not vertices or len(vertices) % 3 != 0:
        raise ValueError(f"Unable to parse STL triangles: {stl_path}")
    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3)


def build_affines(slices: list[SliceMeta]) -> tuple[np.ndarray, np.ndarray, float]:
    first = slices[0]
    if len(slices) > 1:
        positions = np.asarray([item.slice_position for item in slices], dtype=np.float64)
        slice_spacing = float(np.median(np.diff(positions)))
    else:
        slice_spacing = first.spacing_between_slices or first.slice_thickness

    affine_lps = np.eye(4, dtype=np.float64)
    affine_lps[:3, 0] = first.col_axis * first.col_spacing
    affine_lps[:3, 1] = first.row_axis * first.row_spacing
    affine_lps[:3, 2] = first.normal_axis * slice_spacing
    affine_lps[:3, 3] = first.image_position

    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine_ras = lps_to_ras @ affine_lps
    return affine_lps, affine_ras, slice_spacing


def build_ce_volume(slices: list[SliceMeta]) -> np.ndarray:
    rows, cols = slices[0].rows, slices[0].cols
    volume = np.zeros((cols, rows, len(slices)), dtype=np.int16)
    for index, meta in enumerate(slices):
        ds = pydicom.dcmread(str(meta.path), force=True)
        pixels = ds.pixel_array.astype(np.float32)
        hu = np.rint(pixels * meta.rescale_slope + meta.rescale_intercept)
        volume[:, :, index] = hu.astype(np.int16).T
    return volume


def rasterize_stl_mask(
    *,
    triangles: np.ndarray,
    slices: list[SliceMeta],
    boundary_width: int,
    pre_fill_dilate: int,
    fill_holes: bool,
) -> np.ndarray:
    first = slices[0]
    rows, cols = first.rows, first.cols
    slice_positions = np.asarray([item.slice_position for item in slices], dtype=np.float64)
    slice_spacing = float(np.median(np.diff(slice_positions))) if len(slices) > 1 else first.slice_thickness
    z0 = slice_positions[0]

    rel = triangles - first.image_position
    voxel_triangles = np.empty_like(triangles, dtype=np.float64)
    voxel_triangles[:, :, 0] = np.tensordot(rel, first.col_axis, axes=([2], [0])) / first.col_spacing
    voxel_triangles[:, :, 1] = np.tensordot(rel, first.row_axis, axes=([2], [0])) / first.row_spacing
    voxel_triangles[:, :, 2] = (np.tensordot(triangles, first.normal_axis, axes=([2], [0])) - z0) / slice_spacing

    segments_by_slice: list[list[tuple[float, float, float, float]]] = [[] for _ in slices]
    z_min = np.floor(voxel_triangles[:, :, 2].min(axis=1)).astype(np.int64)
    z_max = np.ceil(voxel_triangles[:, :, 2].max(axis=1)).astype(np.int64)

    for tri, k_min, k_max in zip(voxel_triangles, z_min, z_max, strict=True):
        start = max(0, int(k_min))
        stop = min(len(slices) - 1, int(k_max))
        if stop < start:
            continue
        for k in range(start, stop + 1):
            points = triangle_plane_intersection_2d(tri, float(k))
            if len(points) >= 2:
                (x1, y1), (x2, y2) = points[0], points[1]
                if segment_near_image(x1, y1, x2, y2, cols=cols, rows=rows):
                    segments_by_slice[k].append((x1, y1, x2, y2))

    mask = np.zeros((cols, rows, len(slices)), dtype=np.uint8)
    kernel_size = pre_fill_dilate if pre_fill_dilate % 2 == 1 else pre_fill_dilate + 1
    for k, segments in enumerate(segments_by_slice):
        if not segments:
            continue
        image = Image.new("L", (cols, rows), 0)
        draw = ImageDraw.Draw(image)
        for x1, y1, x2, y2 in segments:
            draw.line((x1, y1, x2, y2), fill=255, width=max(1, boundary_width))
        if kernel_size > 1:
            image = image.filter(ImageFilter.MaxFilter(kernel_size))
        boundary = np.asarray(image, dtype=np.uint8) > 0
        filled = fill_holes_2d(boundary) if fill_holes else boundary
        mask[:, :, k] = filled.T.astype(np.uint8)
    return mask


def triangle_plane_intersection_2d(triangle: np.ndarray, z: float) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for edge_start, edge_end in ((0, 1), (1, 2), (2, 0)):
        p1 = triangle[edge_start]
        p2 = triangle[edge_end]
        z1 = float(p1[2] - z)
        z2 = float(p2[2] - z)
        if abs(z1) < 1e-6 and abs(z2) < 1e-6:
            points.append((float(p1[0]), float(p1[1])))
            points.append((float(p2[0]), float(p2[1])))
        elif abs(z1) < 1e-6:
            points.append((float(p1[0]), float(p1[1])))
        elif abs(z2) < 1e-6:
            points.append((float(p2[0]), float(p2[1])))
        elif z1 * z2 < 0:
            t = abs(z1) / (abs(z1) + abs(z2))
            point = p1 + t * (p2 - p1)
            points.append((float(point[0]), float(point[1])))

    deduped: list[tuple[float, float]] = []
    for point in points:
        if not any(abs(point[0] - old[0]) < 1e-4 and abs(point[1] - old[1]) < 1e-4 for old in deduped):
            deduped.append(point)
    return deduped[:2]


def segment_near_image(x1: float, y1: float, x2: float, y2: float, *, cols: int, rows: int) -> bool:
    return not (max(x1, x2) < -2 or min(x1, x2) > cols + 1 or max(y1, y2) < -2 or min(y1, y2) > rows + 1)


def fill_holes_2d(foreground: np.ndarray) -> np.ndarray:
    rows, cols = foreground.shape
    background = ~foreground
    outside = np.zeros_like(background, dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for x in range(cols):
        if background[0, x]:
            outside[0, x] = True
            queue.append((0, x))
        if background[rows - 1, x]:
            outside[rows - 1, x] = True
            queue.append((rows - 1, x))
    for y in range(rows):
        if background[y, 0] and not outside[y, 0]:
            outside[y, 0] = True
            queue.append((y, 0))
        if background[y, cols - 1] and not outside[y, cols - 1]:
            outside[y, cols - 1] = True
            queue.append((y, cols - 1))

    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < rows and 0 <= nx < cols and background[ny, nx] and not outside[ny, nx]:
                outside[ny, nx] = True
                queue.append((ny, nx))

    holes = background & ~outside
    return foreground | holes


def save_nifti(data: np.ndarray, affine_ras: np.ndarray, path: Path, *, dtype: Any, description: str) -> None:
    image = nib.Nifti1Image(data.astype(dtype, copy=False), affine_ras)
    image.header.set_data_dtype(dtype)
    image.header.set_xyzt_units("mm")
    image.header["descrip"] = description[:80].encode("ascii", errors="ignore")
    image.set_qform(affine_ras, code=1)
    image.set_sform(affine_ras, code=1)
    nib.save(image, str(path))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if isinstance(value, pydicom.multival.MultiValue):
            return float(value[0])
        return float(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    main()
