"""Publish an explicit corpus part through the EEGDash API."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from eegdash.corpus_merge import PART_STORE, RECIPE, merge_parts, zarr_problems

zarr = pytest.importorskip("zarr")


@pytest.fixture
def part(tmp_path):
    part = tmp_path / "part"
    store = zarr.open_group(part / PART_STORE, mode="w")
    window = RECIPE["window"]
    store.attrs.update(
        format="reve-samples",
        version=1,
        sfreq=RECIPE["sfreq"],
        window=window,
        units=RECIPE["units"],
        band_pass_hz=[RECIPE["l_freq"], RECIPE["h_freq"]],
        recipe=RECIPE,
        dataset="demo-1.0",
        position_bank_sha256="a" * 64,
    )
    bucket = store.create_group("0")
    data = np.arange(window, dtype=np.float32).reshape(1, window, 1)
    bucket.create_array("data", data=data)
    bucket.create_array("session", data=np.array([0]))
    bucket.create_array("stats", data=np.zeros((1, 2, 1)))
    bucket.create_array("positions", data=np.zeros((1, 3)))
    bucket.attrs.update(
        dataset="demo-1.0",
        channels=["Cz"],
        sessions=[{"n_samples": 1, "duration": window + 1}],
    )
    (part / "manifest_part.csv").write_text(
        "dataset_id,big_recording_index,session_index\ndemo-1.0,0,0\n"
    )
    (part / "_DONE").touch()
    return part


@pytest.mark.parametrize(
    "link,bank", [("copy", "a" * 64), ("hard", None), ("symlink", "a" * 64)]
)
def test_merge_preserves_samples_and_electrode_bank(tmp_path, part, link, bank):
    if bank is None:
        del zarr.open_group(part / PART_STORE, mode="r+").attrs["position_bank_sha256"]
    src = part / PART_STORE / "0"
    out = merge_parts([part], tmp_path, "demo", link=link).store
    chunks = [p for p in src.rglob("*") if p.is_file() and p.name != "zarr.json"]
    assert chunks
    for chunk in chunks:
        placed = out / "0" / chunk.relative_to(src)
        assert placed.samefile(chunk) == (link != "copy")
        assert placed.is_symlink() == (link == "symlink")
    merged = zarr.open_group(out, mode="r")["0"]
    assert merged.attrs["bucket"] == 0
    assert "bucket" not in zarr.open_group(src, mode="r").attrs
    np.testing.assert_array_equal(
        merged["data"][:],
        np.arange(RECIPE["window"], dtype=np.float32).reshape(1, -1, 1),
    )
    assert merged.attrs.get("position_bank_sha256") == bank
    with out.with_name("demo-manifest.csv").open(newline="") as file:
        assert next(csv.DictReader(file))["dataset_id"] == "demo-1.0"


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"position_bank_sha256": "b" * 64}, "different or unrecorded electrode banks"),
        ({"dataset": ""}, "must declare its dataset"),
        ({"dataset": "ds004362"}, "benchmark source"),
        ({"recipe": RECIPE | {"sfreq": 1}}, "another recipe"),
        ({"version": 2}, "differs from"),
    ],
)
def test_merge_refuses_mixed_parts(tmp_path, part, changes, message):
    other = tmp_path / "other"
    shutil.copytree(part, other)
    zarr.open_group(other / PART_STORE, mode="r+").attrs.update(changes)
    with pytest.raises(ValueError, match=message):
        merge_parts([part, other], tmp_path, "mixed")
    assert not (tmp_path / "mixed").exists()


def test_merge_cross_device_failure(tmp_path, part, monkeypatch):
    import errno
    import os

    def cross_device(*args):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", cross_device)
    with pytest.raises(ValueError, match="pass link='symlink' or link='copy'"):
        merge_parts([part], tmp_path, "exdev")
    assert not (tmp_path / "exdev").exists()


@pytest.mark.parametrize(
    "rows,message",
    [
        ("", "missing session rows"),
        ("demo-1.0,x,0", "invalid bucket or session"),
        ("demo-1.0,1,0", "names a bucket 1"),
        ("other,0,0", "wrong dataset"),
        ("demo-1.0,0,-1", "wrong dataset or session"),
        ("demo-1.0,0,0\ndemo-1.0,0,0", "duplicate session"),
    ],
)
def test_invalid_manifest_leaves_no_release(tmp_path, part, rows, message):
    path = part / "manifest_part.csv"
    path.write_text("dataset_id,big_recording_index,session_index\n" + rows + "\n")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        merge_parts([part], out, "demo")
    assert not list(out.iterdir())


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("recipe", [], "recipe must be an object"),
        ("units", "mV", "units differ"),
        ("n_buckets", 3, "not numbered"),
        ("n_samples", 2, "its buckets 1"),
    ],
)
def test_merge_validates_the_base_before_reuse(tmp_path, part, field, value, message):
    base = merge_parts([part], tmp_path, "base").store
    zarr.open_group(base, mode="r+").attrs[field] = value
    with pytest.raises(ValueError, match=message):
        merge_parts([part], tmp_path, "next", base=base)
    assert not (tmp_path / "next").exists()


def test_append_preserves_base_and_renumbers_new_sessions(tmp_path, part):
    base = merge_parts([part], tmp_path, "base", licences={"demo-1.0": "CC0-1.0"}).store
    with pytest.raises(ValueError, match="already in the base"):
        merge_parts([part], tmp_path, "next", base=base)
    src = zarr.open_group(part / PART_STORE, mode="r+")
    src.attrs["dataset"] = "demo-2.0"
    src["0"].attrs["dataset"] = "demo-2.0"
    manifest = part / "manifest_part.csv"
    manifest.write_text(manifest.read_text().replace("demo-1.0", "demo-2.0"))
    report = merge_parts(
        [part], tmp_path, "next", base=base, licences={"demo-2.0": "CC-BY-4.0"}
    )
    assert report.n_base_buckets == 1 and report.n_samples == 2
    assert report.new_datasets == ["demo-2.0"]
    assert zarr.open_group(report.store, mode="r").attrs["licences"] == {
        "demo-1.0": "CC0-1.0",
        "demo-2.0": "CC-BY-4.0",
    }
    with report.store.with_name("next-manifest.csv").open() as f:
        assert [
            (r["dataset_id"], r["big_recording_index"]) for r in csv.DictReader(f)
        ] == [("demo-1.0", "0"), ("demo-2.0", "1")]
    assert list(zarr.open_group(base, mode="r").group_keys()) == ["0"]


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("recipe", [], "recipe must be an object"),
        ("units", None, "no units attribute"),
        ("sfreq", 100, "settings and recipe disagree"),
        ("dataset", "other", "belongs to another dataset"),
    ],
)
def test_invalid_part_attributes(tmp_path, part, field, value, message):
    zarr.open_group(part / PART_STORE, mode="r+").attrs[field] = value
    with pytest.raises(ValueError, match=message):
        merge_parts([part], tmp_path, "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    "key,shape,message",
    [
        ("data", (1, 1), "data of shape"),
        ("positions", (1, 2), "positions"),
        ("stats", (1, 1, 1), "stats"),
        ("session", (2,), "session ids"),
        ("session", (1,), "session order"),
    ],
)
def test_damaged_bucket_is_not_published(tmp_path, part, key, shape, message):
    bucket = zarr.open_group(part / PART_STORE, mode="r+")["0"]
    bucket.create_array(key, data=np.ones(shape), overwrite=True)
    with pytest.raises(ValueError, match=f"damaged part .*{message}"):
        merge_parts([part], tmp_path, "broken")
    assert not (tmp_path / "broken").exists()


BCI = json.loads(
    Path(__file__).parents[2].joinpath("eegdash/corpora/bci-v0.json").read_text()
)


@pytest.fixture
def bci_part(part):
    """The part as bci-v0 writes it: two windows (the second holds one sample), robust stats, one event."""
    store = zarr.open_group(part / PART_STORE, mode="r+")
    store.attrs.update(recipe=BCI, version=2, band_pass_hz=[0.1, None])
    bucket, window = store["0"], BCI["window"]
    arrays = {
        "data": np.zeros((2, window, 1), dtype=np.float32),
        "session": np.array([0, 0]),
        "length": np.array([window, 1], dtype=np.int32),
        "robust": np.zeros((1, 2, 1), dtype=np.float32),
        "events": np.array([[0, 0.5, 100, 0.0, 0]]),
    }
    for key, data in arrays.items():
        bucket.create_array(key, data=data, overwrite=True)
    bucket.attrs.update(
        sessions=[{"n_samples": 2, "duration": window + 1}], event_types={"0": "a"}
    )
    return part


def test_a_bci_part_is_published_with_its_arrays(tmp_path, bci_part):
    store = merge_parts([bci_part], tmp_path, "bci", link="copy").store
    merged = zarr.open_group(store, mode="r+")
    assert merged["0"]["length"][:].tolist() == [2000, 1]
    assert merged["0"]["events"].shape == (1, 5) and merged.attrs["version"] == 2
    assert zarr_problems(store) == []
    del merged["0/length"]  # checked against the recipe the store records
    assert zarr_problems(store) == ["bucket 0: no length array"]


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("length", None, "no length array"),
        ("length", [2000, 2], "length disagrees"),
        ("robust", None, "no robust array"),
        ("robust", np.zeros((1, 1, 1)), "robust"),
        ("events", None, "no events array"),
        ("events", np.zeros((1, 4)), "expected"),
        ("events", [[1, 0.5, 100, 0, 0]], "an event outside"),  # a second session
        ("events", [[0, 11, 2200, 0, 0]], "sample outside its session"),
        ("events", [[0, 0.5, 100, 0, 3]], "type code not in event_types"),
    ],
)
def test_bucket_lacking_what_its_recipe_asks_is_not_published(
    tmp_path, bci_part, key, value, message
):
    bucket = zarr.open_group(bci_part / PART_STORE, mode="r+")["0"]
    if value is None:
        del bucket[key]
    else:
        bucket.create_array(key, data=np.asarray(value), overwrite=True)
    with pytest.raises(ValueError, match=f"damaged part .*{message}"):
        merge_parts([bci_part], tmp_path, "broken")
    assert not (tmp_path / "broken").exists()


@pytest.mark.parametrize(
    "parts,name,link,message",
    [
        ([], "demo", "copy", "at least one part"),
        (["part", "part"], "demo", "copy", "distinct part"),
        (["missing"], "demo", "copy", "without _DONE"),
        (["part"], "../outside", "copy", "plain file name"),
        (["part"], "part", "copy", "outside each other"),
        (["part"], "demo", "move", "link must be"),
    ],
)
def test_invalid_merge_request(tmp_path, part, parts, name, link, message):
    with pytest.raises(ValueError, match=message):
        merge_parts([tmp_path / p for p in parts], tmp_path, name, link=link)
    assert list(tmp_path.iterdir()) == [part]
