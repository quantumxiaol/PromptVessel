from promptvessel.parsing import extract_json


def test_extract_json_from_fenced_block() -> None:
    text = """```json
{"regions": [{"bbox_2d": [1, 2, 3, 4]}], "needs_human_review": true}
```"""

    parsed = extract_json(text)

    assert parsed is not None
    assert parsed["vessel_regions"][0]["bbox_2d"] == [1, 2, 3, 4]
    assert parsed["needs_human_review"] is True


def test_extract_json_from_surrounding_text() -> None:
    parsed = extract_json('说明 {"vessel_regions": [], "global_notes": "ok"} 结束')

    assert parsed is not None
    assert parsed["vessel_regions"] == []
    assert parsed["global_notes"] == "ok"
