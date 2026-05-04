from pathlib import Path

from PIL import Image

from promptvessel.image_io import render_overlay


def test_render_overlay_creates_png(tmp_path: Path) -> None:
    image_path = tmp_path / "slice.png"
    output_path = tmp_path / "overlay.png"
    Image.new("RGB", (64, 64), (20, 20, 20)).save(image_path)

    render_overlay(
        image_path,
        {
            "vessel_regions": [
                {
                    "confidence": 0.8,
                    "bbox_2d": [10, 10, 30, 30],
                    "points_2d": [[10, 10], [30, 10], [30, 30], [10, 30]],
                }
            ]
        },
        output_path,
    )

    assert output_path.exists()
    assert Image.open(output_path).size == (64, 64)
