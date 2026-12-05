import json, os
import pytest
from analyzer.fileio import atomic_path, atomic_write_json, atomic_write_text, positive, read_json_dict


def test_atomic_write_creates_and_replaces(tmp_path):
    p = tmp_path / "sub" / "a.txt"
    atomic_write_text(str(p), "one")
    atomic_write_text(str(p), "two")
    assert p.read_text() == "two"
    assert [f.name for f in p.parent.iterdir()] == ["a.txt"]      # no temp files left behind


def test_failed_write_keeps_previous_file_and_leaves_no_temp(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("valid")
    with pytest.raises(RuntimeError):
        with atomic_path(str(p)) as tmp:
            open(tmp, "w").write("half written")
            raise RuntimeError("crash while writing")
    assert p.read_text() == "valid"
    assert [f.name for f in tmp_path.iterdir()] == ["a.txt"]


def test_atomic_write_json_roundtrip(tmp_path):
    p = tmp_path / "a.json"
    atomic_write_json(str(p), {"x": [1, 2]}, indent=2)
    assert json.loads(p.read_text()) == {"x": [1, 2]}


@pytest.mark.parametrize("content", ["", "{broken", "[1, 2]", '"text"', "123", "null"])
def test_read_json_dict_rejects_non_objects(tmp_path, content):
    p = tmp_path / "x.json"
    p.write_text(content)
    assert read_json_dict(str(p)) is None


def test_read_json_dict_accepts_object_and_missing_file(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"a": 1}')
    assert read_json_dict(str(p)) == {"a": 1}
    assert read_json_dict(str(tmp_path / "nope.json")) is None


@pytest.mark.parametrize("value,kw", [("abc", {}), (0, {}), (-1, {}), ("nan", {}), ("inf", {}), ("1.5", {"integer": True}),
                                      (-0.1, {"allow_zero": True})])
def test_positive_rejects_bad_values(value, kw):
    with pytest.raises(ValueError):
        positive(value, "X", **kw)


def test_positive_accepts_good_values():
    assert positive("0.5", "X") == 0.5
    assert positive("7", "X", integer=True) == 7
    assert positive("0", "X", allow_zero=True) == 0
