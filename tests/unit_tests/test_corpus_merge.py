"""Publish an explicit corpus part through the EEGDash API."""

import csv
import shutil

import numpy as np
import pytest

from eegdash.corpus_merge import PART_STORE, RECIPE, merge_parts


def test_merge_preserves_samples_and_electrode_bank(tmp_path):
    zarr = pytest.importorskip("zarr")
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
    release = merge_parts([part], tmp_path, "demo", link="copy")
    merged = zarr.open_group(release.store, mode="r")["0"]
    np.testing.assert_array_equal(merged["data"][:], data)
    assert merged.attrs["position_bank_sha256"] == "a" * 64
    with release.store.with_name("demo-manifest.csv").open(newline="") as file:
        assert next(csv.DictReader(file))["dataset_id"] == "demo-1.0"

    other = tmp_path / "other"
    shutil.copytree(part, other)
    zarr.open_group(other / PART_STORE, mode="r+").attrs["position_bank_sha256"] = (
        "b" * 64
    )
    with pytest.raises(ValueError, match="different or unrecorded electrode banks"):
        merge_parts([part, other], tmp_path, "mixed")
    assert not (tmp_path / "mixed").exists()


def test_merge_links_chunks_and_copies_metadata(tmp_path, monkeypatch):
    import errno
    import os

    zarr = pytest.importorskip("zarr")
    window = RECIPE["window"]
    part = tmp_path / "part"
    store = zarr.open_group(part / PART_STORE, mode="w")
    store.attrs.update(
        format="reve-samples",
        version=1,
        sfreq=RECIPE["sfreq"],
        window=window,
        units=RECIPE["units"],
        band_pass_hz=[RECIPE["l_freq"], RECIPE["h_freq"]],
        recipe=RECIPE,
        dataset="demo-1.0",
    )
    bucket = store.create_group("0")
    bucket.create_array("data", data=np.ones((1, window, 1), dtype=np.float32))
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
    src = part / PART_STORE / "0"
    chunks = [p for p in src.rglob("*") if p.is_file() and p.name != "zarr.json"]
    assert chunks
    for link in ("hard", "symlink"):
        out = merge_parts([part], tmp_path, link, link=link).store / "0"
        for chunk in chunks:
            placed = out / chunk.relative_to(src)
            assert placed.samefile(chunk)
            assert placed.is_symlink() == (link == "symlink")
        assert zarr.open_group(out, mode="r").attrs["bucket"] == 0
    assert "bucket" not in zarr.open_group(src, mode="r").attrs  # source untouched

    def cross_device(*args):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", cross_device)
    with pytest.raises(ValueError, match="pass link='symlink' or link='copy'"):
        merge_parts([part], tmp_path, "exdev")
    assert not (tmp_path / "exdev").exists()
