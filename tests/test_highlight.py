from __future__ import annotations

import base64
import json

from PIL import Image

from radiasense.highlight import (
    FindingHighlightAgent,
    annotate,
    extract_json,
    parse_regions,
)


def _image(width: int = 200, height: int = 100) -> Image.Image:
    return Image.new("RGB", (width, height), (20, 30, 40))


def test_extract_json_handles_fences_and_prose():
    response = 'Here is the result:\n```json\n{"review_regions": []}\n```'
    assert extract_json(response) == {"review_regions": []}


def test_parse_regions_converts_and_orders_boxes():
    payload = {
        "review_regions": [
            {
                "label": "left lower zone opacity",
                "box_2d": [900, 100, 100, 900],
                "note": "Asymmetric density for review.",
            }
        ]
    }
    regions = parse_regions(payload, 200, 100)

    assert len(regions) == 1
    assert regions[0]["box_px"] == [20, 10, 180, 90]
    assert regions[0]["box_2d"] == [10, 20, 90, 180]


def test_parse_regions_drops_negative_and_invalid_boxes():
    payload = {
        "review_regions": [
            {"label": "normal cardiac silhouette", "box_2d": [100, 100, 900, 900]},
            {"label": "unremarkable lung", "box_2d": [100, 100, 900, 900]},
            {"label": "tiny speck", "box_2d": [500, 500, 501, 501]},
            {"label": "bad", "box_2d": ["a", "b", "c", "d"]},
            {"label": "mass-like region", "box_2d": [200, 200, 800, 800]},
        ]
    }
    regions = parse_regions(payload, 200, 100)

    assert [region["label"] for region in regions] == ["mass-like region"]


def test_parse_regions_keeps_normal_word_inside_a_finding():
    payload = {
        "review_regions": [
            {
                "label": "cortical ribbon",
                "box_2d": [100, 100, 900, 900],
                "note": "Loss of normal grey-white differentiation.",
            }
        ]
    }

    assert len(parse_regions(payload, 200, 100)) == 1


def test_annotate_preserves_dimensions():
    image = _image(320, 240)
    regions = parse_regions(
        {"review_regions": [{"label": "lesion", "box_2d": [100, 100, 400, 400]}]},
        image.width,
        image.height,
    )
    annotated = annotate(image, regions)

    assert annotated.size == image.size
    assert annotated.mode == "RGB"


def test_build_returns_data_url_and_regions():
    response = json.dumps(
        {
            "observations": ["Midline lesion"],
            "review_regions": [
                {"label": "midline lesion", "box_2d": [300, 300, 700, 700], "note": "review"}
            ],
        }
    )
    result = FindingHighlightAgent().build(_image(), {"available": True, "response": response})

    assert result["available"] is True
    assert result["regions"][0]["label"] == "midline lesion"
    header, encoded = result["image"].split(",", 1)
    assert header == "data:image/png;base64"
    assert base64.b64decode(encoded)[:8] == b"\x89PNG\r\n\x1a\n"


def test_build_reports_missing_visual_model():
    result = FindingHighlightAgent().build(_image(), {"available": False})

    assert result["available"] is False
    assert "GEMINI_API_KEY" in result["note"]
