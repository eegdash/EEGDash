"""eegdash.io.nwb, laid out like the catalogue's NWB files (nm000350, on008610)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import h5py
import mne
import numpy as np
import pytest

from braindecode.datasets import BaseConcatDataset
from eegdash.dataset.base import _read_nwb_with_channels_tsv, electrode_labels
from eegdash.dataset.dataset import _VALID_DATA_EXTENSIONS, EEGDashDataset
from eegdash.io.nwb import _MAX_STRAY, read_raw_nwb


def _write(path, data, *, conversion=1.0, unit="volts", n_series=1):
    with h5py.File(path, "w") as f:
        table = f.create_group("general/extracellular_ephys/electrodes")
        table.create_dataset("id", data=np.arange(data.shape[1]))
        for i in range(n_series):
            es = f.create_group(f"acquisition/es{i}")
            es.attrs["neurodata_type"] = "ElectricalSeries"
            d = es.create_dataset("data", data=data)
            d.attrs["conversion"] = conversion
            d.attrs["unit"] = unit
            es.create_dataset("electrodes", data=np.arange(data.shape[1])).attrs[
                "table"
            ] = table.ref
            es.create_dataset("starting_time", data=0.0).attrs["rate"] = 1000.0
    return path


def test_scaled_lazy_read(tmp_path):
    data = np.arange(150, dtype=np.float32).reshape(50, 3)  # (n_times, n_channels)
    raw = read_raw_nwb(_write(tmp_path / "a.nwb", data, conversion=1e-3))
    assert (raw.info["sfreq"], raw.ch_names, raw.preload) == (
        1000.0,
        ["0", "1", "2"],
        False,
    )
    np.testing.assert_allclose(raw.get_data(), data.T * 1e-3, rtol=1e-6)
    np.testing.assert_allclose(
        raw.get_data(picks=[2], start=10, stop=13), data[10:13, 2:3].T * 1e-3, rtol=1e-6
    )
    assert ".nwb" in _VALID_DATA_EXTENSIONS


@pytest.mark.parametrize("kwargs", [{"unit": "degrees"}, {"n_series": 2}])
def test_rejects_what_it_cannot_read(tmp_path, kwargs):
    with pytest.raises(ValueError):
        read_raw_nwb(_write(tmp_path / "b.nwb", np.zeros((10, 2)), **kwargs))


def test_channels_tsv_names_types_bads(tmp_path):
    path = _write(tmp_path / "sub-01_task-x_ieeg.nwb", np.zeros((10, 2)))
    (tmp_path / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\tstatus\nch01\tECOG\tV\tgood\nch02\tECOG\tV\tbad\n"
    )
    raw = _read_nwb_with_channels_tsv(path)
    assert raw.ch_names == ["ch01", "ch02"]
    assert raw.get_channel_types() == ["ecog", "ecog"]
    assert raw.info["bads"] == ["ch02"]


def test_electrode_positions_as_read_raw_bids(tmp_path):
    """nm000369 sub-S6, nm000371: the deposit's electrodes.tsv + coordsystem.json apply."""
    ieeg = tmp_path / "sub-01" / "ieeg"
    ieeg.mkdir(parents=True)
    path = _write(ieeg / "sub-01_task-x_ieeg.nwb", np.zeros((10, 2)))
    (ieeg / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\nA1\tSEEG\tV\nA2\tSEEG\tV\n"
    )
    (ieeg / "sub-01_space-ACPC_electrodes.tsv").write_text(
        "name\tx\ty\tz\tsize\nA1\t10\t-20\t30\tn/a\nA2\tn/a\tn/a\tn/a\tn/a\n"
    )
    (ieeg / "sub-01_space-ACPC_coordsystem.json").write_text(
        '{"iEEGCoordinateSystem": "ACPC", "iEEGCoordinateUnits": "mm"}'
    )
    raw = _read_nwb_with_channels_tsv(path)
    np.testing.assert_allclose(raw.info["chs"][0]["loc"][:3], [0.01, -0.02, 0.03])
    assert np.isnan(raw.info["chs"][1]["loc"][:3]).all()


def _write_timeseries(path, data, *, unit, rate=None, timestamps=None, extra=()):
    """A generic TimeSeries in acquisition, no electrode table (nm000369, nm000371)."""
    with h5py.File(path, "w") as f:
        for name in extra:  # 1-D, unitless companions (nm000371: Audio, Stimulus)
            ts = f.create_group(f"acquisition/{name}")
            ts.attrs["neurodata_type"] = "TimeSeries"
            ts.create_dataset("data", data=np.zeros(data.shape[0])).attrs["unit"] = ""
        ts = f.create_group("acquisition/iEEG")
        ts.attrs["neurodata_type"] = "TimeSeries"
        d = ts.create_dataset("data", data=data)
        d.attrs["unit"] = unit
        d.attrs["conversion"] = 1.0
        if rate is not None:
            ts.create_dataset("starting_time", data=0.0).attrs["rate"] = rate
        else:
            ts.create_dataset("timestamps", data=timestamps)
    return path


def test_timeseries_microvolts_at_rate(tmp_path):
    """nm000369: ``acquisition/ECoG`` is a TimeSeries in microvolts at 512 Hz."""
    data = np.arange(40, dtype=float).reshape(20, 2)
    raw = read_raw_nwb(
        _write_timeseries(tmp_path / "a.nwb", data, unit="microvolts", rate=512.0)
    )
    assert (raw.info["sfreq"], raw.ch_names) == (512.0, ["0", "1"])
    np.testing.assert_allclose(raw.get_data(), data.T * 1e-6)


def test_timeseries_jittered_timestamps_nominal_rate(tmp_path):
    """nm000371: "µV", 1024 Hz LSL timestamps that jitter (even backwards).

    The deposit's iEEG timestamps stray up to 17 samples from a 1024 Hz clock.
    The start is the median offset, not the jittered first timestamp.
    """
    n = 2048
    ts = 100.0 + np.arange(n) / 1024.0
    ts[[0, 10, 500]] += [-0.0005, 0.013, -0.012]  # out of order, as in the deposit
    data = np.ones((n, 3))
    path = _write_timeseries(
        tmp_path / "b.nwb", data, unit="µV", timestamps=ts, extra=("Audio",)
    )
    with h5py.File(path, "a") as f:
        f["timestamps_reference_time"] = "2020-01-01T12:00:00+00:00"
    raw = read_raw_nwb(path)
    assert raw.info["sfreq"] == 1024.0
    assert raw.info["meas_date"] == datetime(2020, 1, 1, 12, 1, 40, tzinfo=timezone.utc)
    np.testing.assert_allclose(raw.get_data(start=n - 5), 1e-6)


@pytest.mark.parametrize(
    "ts, match",
    [
        # the rate changes halfway
        (np.cumsum(np.r_[np.full(50, 0.001), np.full(50, 0.004)]), "Irregular"),
        # 100 s at 1 kHz with a 50 ms gap: the rates agree to 5e-4, the clock does not
        (
            np.r_[np.arange(25_000), np.arange(25_000, 100_000) + 50] / 1000.0,
            "Irregular",
        ),
        # chunked clock (four samples per stamp): the median step is 0
        (np.repeat(np.arange(25) * 0.004, 4), "nonuniform timestamps"),
        # decreasing clock, jittered
        (
            np.r_[0.0003, np.zeros(99)] - np.arange(100) / 1000.0,
            "nonuniform timestamps",
        ),
    ],
)
def test_timeseries_irregular_timestamps_refused(tmp_path, ts, match):
    with pytest.raises(ValueError, match=match):
        read_raw_nwb(
            _write_timeseries(
                tmp_path / "c.nwb", np.ones((len(ts), 1)), unit="V", timestamps=ts
            )
        )


def test_timeseries_not_voltage_is_not_picked(tmp_path):
    with pytest.raises(ValueError, match="found 0"):
        read_raw_nwb(
            _write_timeseries(tmp_path / "d.nwb", np.ones((10, 2)), unit="", rate=10.0)
        )


def test_nwb_electrode_location_labels_surfaced_no_positions(tmp_path):
    """on008610: NWB electrodes ``location`` is a label, x/y/z stay absent."""
    ieeg = tmp_path / "sub-01" / "ieeg"
    ieeg.mkdir(parents=True)
    path = _write(ieeg / "sub-01_task-x_ieeg.nwb", np.zeros((10, 2)))
    with h5py.File(path, "a") as f:
        tab = f["general/extracellular_ephys/electrodes"]
        tab.create_dataset("location", data=np.array([b"VPL", b"insula"], dtype="S8"))
    (ieeg / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\nch01\tSEEG\tV\nch02\tSEEG\tV\n"
    )
    labels = electrode_labels(path)
    assert set(labels["location"]) == {"VPL", "insula"}

    raw = _read_nwb_with_channels_tsv(path)
    assert "electrode_labels" in raw.info["temp"]
    assert set(raw.info["temp"]["electrode_labels"]["location"]) == {"VPL", "insula"}
    assert np.isnan([ch["loc"][0] for ch in raw.info["chs"]]).all()


def _write_pynwb_electrical_series(
    path,
    raw_int,
    *,
    conversion,
    channel_conversion,
    offset,
    sfreq=None,
    starting_time=None,
    timestamps=None,
    electrode_ids=(101, 102, 103, 104),
    region_order=(2, 0, 3, 1),
    session_start=datetime(2024, 3, 10, 9, 0, 0, tzinfo=timezone.utc),
    trials=(),
    stimuli=(),
    invalid=(),
):
    """Write a deterministic PyNWB ElectricalSeries file with scaling and intervals."""
    pynwb = pytest.importorskip("pynwb")
    nwbfile = pynwb.NWBFile(
        session_description="deterministic NWB scaling and timing fixture",
        identifier=f"eegdash-585-{path.stem}",
        session_start_time=session_start,
    )
    device = nwbfile.create_device(name="amp")
    group = nwbfile.create_electrode_group(
        name="grid", description="cortical grid", location="cortex", device=device
    )
    for eid in electrode_ids:
        nwbfile.add_electrode(id=eid, location=f"region_{eid}", group=group)
    region = nwbfile.create_electrode_table_region(
        region=list(region_order), description="ordered recording channels"
    )
    series_kwargs = dict(
        name="ElectricalSeries",
        data=raw_int,
        electrodes=region,
        conversion=conversion,
        channel_conversion=channel_conversion,
        offset=offset,
    )
    if timestamps is not None:
        series_kwargs["timestamps"] = timestamps
    else:
        series_kwargs["starting_time"] = starting_time
        series_kwargs["rate"] = sfreq
    nwbfile.add_acquisition(pynwb.ecephys.ElectricalSeries(**series_kwargs))
    for start_t, stop_t in trials:
        nwbfile.add_trial(start_time=start_t, stop_time=stop_t)
    if stimuli:
        iv = pynwb.epoch.TimeIntervals(name="stimuli", description="stimulus epochs")
        for start_t, stop_t in stimuli:
            iv.add_row(start_time=start_t, stop_time=stop_t)
        nwbfile.add_time_intervals(iv)
    for start_t, stop_t in invalid:
        nwbfile.add_invalid_time_interval(start_time=start_t, stop_time=stop_t)
    with pynwb.NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)
    return path


@pytest.fixture
def pynwb_bids_fixture(tmp_path):
    """Build a small BIDS-laid-out PyNWB ElectricalSeries recording with ground truth."""
    pytest.importorskip("pynwb")
    ds_name = "ds_nwb_585"
    ds_root = tmp_path / ds_name
    ieeg_dir = ds_root / "sub-01" / "ieeg"
    ieeg_dir.mkdir(parents=True)
    (ds_root / "dataset_description.json").write_text(
        json.dumps({"Name": ds_name, "BIDSVersion": "1.9.0"})
    )
    path = ieeg_dir / "sub-01_task-test_ieeg.nwb"

    rng = np.random.default_rng(585)
    # Give each channel a distinct DC signature and dynamic range so channel swaps
    # or double scaling fail with large error.
    n_times, n_channels = 500, 4
    base_shifts = np.array([-3000, -500, 1200, 4500], dtype=np.int16)
    raw_int = (
        rng.integers(-600, 600, size=(n_times, n_channels), dtype=np.int16)
        + base_shifts[None, :]
    )
    conversion = 2.5e-6
    channel_conversion = np.array([1.0, 2.0, 0.5, 4.0], dtype=np.float64)
    offset = 0.00125  # 1.25 mV in volts
    sfreq = 250.0
    starting_time = 12.0
    session_start = datetime(2024, 3, 10, 9, 0, 0, tzinfo=timezone.utc)

    _write_pynwb_electrical_series(
        path,
        raw_int,
        conversion=conversion,
        channel_conversion=channel_conversion,
        offset=offset,
        sfreq=sfreq,
        starting_time=starting_time,
        electrode_ids=(101, 102, 103, 104),
        region_order=(2, 0, 3, 1),
        session_start=session_start,
        trials=((12.4, 12.8), (13.2, 13.6)),
        stimuli=((12.2, 12.3),),
        invalid=((13.0, 13.1),),
    )
    expected = (
        raw_int.astype(np.float64) * conversion * channel_conversion[None, :] + offset
    ).T
    return {
        "cache_dir": tmp_path,
        "dataset": ds_name,
        "path": path,
        "expected": expected,
        "ch_names": ["103", "101", "104", "102"],
        "sfreq": sfreq,
        "meas_date": datetime(2024, 3, 10, 9, 0, 12, tzinfo=timezone.utc),
    }


@pytest.mark.parametrize("preload", [False, True])
def test_pynwb_scaling_slices_projections_and_annotations(pynwb_bids_fixture, preload):
    """Compare native MNE and EEGDash against NumPy ground truth across read modes."""
    fx = pynwb_bids_fixture
    expected = fx["expected"]

    raw_mne = mne.io.read_raw_nwb(fx["path"], ch_type="eeg", preload=preload)
    raw_ed = read_raw_nwb(fx["path"], ch_type="eeg", preload=preload)

    for raw in (raw_mne, raw_ed):
        assert raw.preload is preload
        assert raw.ch_names == fx["ch_names"]
        assert raw.info["sfreq"] == fx["sfreq"]
        assert raw.info["meas_date"] == fx["meas_date"]
        # MNE keeps NWB scaling in raw_extras, not ch['cal'], preventing double scaling.
        assert all(ch["cal"] == 1.0 for ch in raw.info["chs"])

        # Full read matches ground truth in volts (conversion * channel_conversion + offset).
        np.testing.assert_allclose(raw.get_data(), expected, rtol=1e-12, atol=1e-15)

        # Sliced reads: contiguous, strided, reversed, non-monotonic picks, and crop.
        np.testing.assert_allclose(
            raw[:, 50:120][0], expected[:, 50:120], rtol=1e-12, atol=1e-15
        )
        np.testing.assert_allclose(
            raw[::2, 20:80][0], expected[::2, 20:80], rtol=1e-12, atol=1e-15
        )
        np.testing.assert_allclose(
            raw[::-1, 20:80][0], expected[::-1, 20:80], rtol=1e-12, atol=1e-15
        )
        np.testing.assert_allclose(
            raw.get_data(picks=[3, 1], start=50, stop=120),
            expected[[3, 1], 50:120],
            rtol=1e-12,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            raw.copy().crop(tmin=0.2, tmax=1.2).get_data(),
            expected[:, 50:301],
            rtol=1e-12,
            atol=1e-15,
        )

        # Interval annotations and derived event sample indices are unshifted.
        annots = sorted(
            zip(
                raw.annotations.onset,
                raw.annotations.duration,
                raw.annotations.description,
            )
        )
        assert [desc for _, _, desc in annots] == [
            "NWB/stimuli",
            "NWB/trials",
            "BAD_nwb_invalid",
            "NWB/trials",
        ]
        np.testing.assert_allclose(
            [onset for onset, _, _ in annots], [0.2, 0.4, 1.0, 1.2], atol=1e-12
        )
        np.testing.assert_allclose(
            [dur for _, dur, _ in annots], [0.1, 0.4, 0.1, 0.4], atol=1e-12
        )
        events, event_id = mne.events_from_annotations(raw, verbose=False)
        assert event_id == {"NWB/stimuli": 1, "NWB/trials": 2}
        np.testing.assert_array_equal(events[:, 0], [50, 100, 300])

    # Native MNE and EEGDash match identically on full, sliced, and projected reads.
    np.testing.assert_allclose(
        raw_ed.get_data(), raw_mne.get_data(), rtol=0, atol=1e-15
    )

    # 1) Average-reference projection (deferred before apply_proj, active after).
    exp_car = expected - expected.mean(axis=0, keepdims=True)
    for raw in (raw_mne, raw_ed):
        proj_raw = raw.copy().set_eeg_reference("average", projection=True)
        np.testing.assert_allclose(
            proj_raw.get_data(), expected, rtol=1e-12, atol=1e-15
        )
        proj_raw.apply_proj()
        np.testing.assert_allclose(proj_raw.get_data(), exp_car, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(
            proj_raw.get_data(picks=[3, 1], start=50, stop=120),
            exp_car[[3, 1], 50:120],
            rtol=1e-12,
            atol=1e-15,
        )

    # 2) Bad-channel exclusion preserves the bad channel's unprojected offset+signal.
    exp_bad = expected.copy()
    exp_bad[1:] -= exp_bad[1:].mean(axis=0, keepdims=True)
    for raw in (raw_mne, raw_ed):
        bad_raw = raw.copy()
        bad_raw.info["bads"] = ["103"]
        bad_raw.set_eeg_reference("average", projection=True)
        bad_raw.apply_proj()
        np.testing.assert_allclose(bad_raw.get_data(), exp_bad, rtol=1e-12, atol=1e-15)

    # 3) Non-average SSP projector (P @ 1 != 0) verifies offset passes through mult.
    proj_vec = np.array([0.6, 0.8, 0.0, 0.0])
    exp_ssp = (np.eye(4) - np.outer(proj_vec, proj_vec)) @ expected
    ssp = mne.Projection(
        data=dict(
            col_names=fx["ch_names"],
            row_names=None,
            data=proj_vec[None, :],
            nrow=1,
            ncol=4,
        ),
        desc="non_avg_ssp",
        active=False,
        kind=1,
        explained_var=None,
    )
    for raw in (raw_mne, raw_ed):
        ssp_raw = raw.copy().add_proj(ssp)
        ssp_raw.apply_proj()
        np.testing.assert_allclose(ssp_raw.get_data(), exp_ssp, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(
            ssp_raw.get_data(picks=[3, 0, 1], start=10, stop=60),
            exp_ssp[[3, 0, 1], 10:60],
            rtol=1e-12,
            atol=1e-15,
        )

    if preload:
        exp_ref0 = expected - expected[0:1]
        for raw in (raw_mne, raw_ed):
            reref = raw.copy().set_eeg_reference(ref_channels=["103"], projection=False)
            np.testing.assert_allclose(
                reref.get_data(), exp_ref0, rtol=1e-12, atol=1e-15
            )


def test_pynwb_eegdash_dataset_entry_point_and_sidecar_no_double_scaling(
    pynwb_bids_fixture,
):
    """EEGDashDataset / BaseConcatDataset reads NWB with exact scaling and timing."""
    fx = pynwb_bids_fixture
    expected = fx["expected"]

    ds = EEGDashDataset(
        cache_dir=fx["cache_dir"], dataset=fx["dataset"], download=False
    )
    assert isinstance(ds, BaseConcatDataset)
    assert len(ds.datasets) == 1

    raw_ds = ds.datasets[0].raw
    raw_mne = mne.io.read_raw_nwb(fx["path"], preload=False)
    assert raw_ds.preload is False
    assert raw_ds.ch_names == fx["ch_names"]
    np.testing.assert_allclose(raw_ds.get_data(), expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(
        raw_ds.get_data(picks=[3, 1], start=50, stop=120),
        raw_mne.get_data(picks=[3, 1], start=50, stop=120),
        rtol=0,
        atol=1e-15,
    )
    events_ds, _ = mne.events_from_annotations(raw_ds, verbose=False)
    events_mne, _ = mne.events_from_annotations(raw_mne, verbose=False)
    np.testing.assert_array_equal(events_ds, events_mne)

    # Projection on default sEEG channel type matches ground truth.
    proj_ds = raw_ds.copy().set_eeg_reference(
        "average", ch_type="seeg", projection=True
    )
    proj_ds.apply_proj()
    np.testing.assert_allclose(
        proj_ds.get_data(),
        expected - expected.mean(axis=0, keepdims=True),
        rtol=1e-12,
        atol=1e-15,
    )

    # Adding channels.tsv with uV units applies names/types/bads without double scaling.
    tsv = fx["path"].with_name("sub-01_task-test_channels.tsv")
    tsv.write_text(
        "name\ttype\tunits\tstatus\n"
        "C0\tECOG\tuV\tgood\n"
        "C1\tECOG\tuV\tgood\n"
        "C2\tECOG\tuV\tbad\n"
        "C3\tECOG\tuV\tgood\n"
    )
    raw_tsv = _read_nwb_with_channels_tsv(fx["path"])
    assert raw_tsv.ch_names == ["C0", "C1", "C2", "C3"]
    assert raw_tsv.get_channel_types() == ["ecog", "ecog", "ecog", "ecog"]
    assert raw_tsv.info["bads"] == ["C2"]
    np.testing.assert_allclose(raw_tsv.get_data(), expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    ("unit", "unit_scale"),
    [("volts", 1.0), ("millivolts", 1e-3), ("microvolts", 1e-6)],
)
@pytest.mark.parametrize("preload", [False, True])
def test_pynwb_timeseries_unit_conversion_and_offset(
    tmp_path, unit, unit_scale, preload
):
    """PyNWB TimeSeries applies unit_scale to both conversion and nonzero offset."""
    pynwb = pytest.importorskip("pynwb")
    rng = np.random.default_rng(7)
    raw_int = rng.integers(-2000, 2000, size=(120, 3), dtype=np.int16)
    conversion = 2.0
    offset = 15.0

    path = tmp_path / f"ts_{unit}_{preload}.nwb"
    nwbfile = pynwb.NWBFile(
        session_description="unit scaling",
        identifier=f"unit-{unit}-{preload}",
        session_start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    nwbfile.add_acquisition(
        pynwb.base.TimeSeries(
            name="iEEG",
            data=raw_int,
            unit=unit,
            conversion=conversion,
            offset=offset,
            starting_time=2.5,
            rate=512.0,
        )
    )
    with pynwb.NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)

    expected = ((raw_int.astype(np.float64) * conversion + offset) * unit_scale).T
    raw_mne = mne.io.read_raw_nwb(path, preload=preload)
    raw_ed = read_raw_nwb(path, preload=preload)
    np.testing.assert_allclose(raw_mne.get_data(), expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(raw_ed.get_data(), expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    ("delta_samples", "mne_accepts", "eegdash_accepts"),
    [
        (0.5e-3, True, True),  # within MNE's 1e-3 sample-period tolerance
        (2.0e-3, False, True),  # just past MNE tolerance; handled by EEGDash fallback
        (float(_MAX_STRAY), False, True),  # exact EEGDash stray ceiling (32 samples)
        (_MAX_STRAY + 0.5, False, False),  # just past _MAX_STRAY: refused by both
    ],
)
def test_pynwb_timestamp_jitter_boundaries(
    tmp_path, caplog, delta_samples, mne_accepts, eegdash_accepts
):
    """Characterize exact MNE vs EEGDash timestamp jitter acceptance boundaries."""
    pytest.importorskip("pynwb")
    sfreq = 1024.0
    n_times = 4096
    t0 = 100.0
    ts = t0 + np.arange(n_times) / sfreq
    ts[500] += delta_samples / sfreq
    # Perturb the first sample slightly (well within rtol=1e-3 over 4 s) when
    # exercising EEGDash's jitter fallback to verify median-offset anchoring.
    if not mne_accepts and eegdash_accepts:
        ts[0] -= 0.001

    raw_int = np.arange(n_times * 4, dtype=np.int16).reshape(n_times, 4)
    path = _write_pynwb_electrical_series(
        tmp_path / f"jitter_{delta_samples}.nwb",
        raw_int,
        conversion=1e-6,
        channel_conversion=np.array([1.0, 2.0, 0.5, 3.0]),
        offset=0.0005,
        timestamps=ts,
        trials=((100.5, 101.0),),
    )

    if mne_accepts:
        raw_mne = mne.io.read_raw_nwb(path)
        assert raw_mne.info["sfreq"] == pytest.approx(sfreq)
    else:
        with pytest.raises(ValueError, match="nonuniform timestamps"):
            mne.io.read_raw_nwb(path)

    caplog.clear()
    if eegdash_accepts:
        with caplog.at_level("WARNING", logger="eegdash"):
            raw_ed = read_raw_nwb(path)
        assert raw_ed.info["sfreq"] == pytest.approx(sfreq)
        assert raw_ed.info["meas_date"] == datetime(
            2024, 3, 10, 9, 1, 40, tzinfo=timezone.utc
        )
        # Trial at 100.5 s stays anchored to median start 100.0 s -> sample 512.
        np.testing.assert_allclose(raw_ed.annotations.onset, [0.5], atol=1e-6)
        events, _ = mne.events_from_annotations(raw_ed, verbose=False)
        np.testing.assert_array_equal(events[:, 0], [512])
        assert ("NWB timestamps jitter" in caplog.text) is (not mne_accepts)
    else:
        with pytest.raises(ValueError, match="Irregular timestamps"):
            read_raw_nwb(path)


@pytest.mark.parametrize(
    ("ts", "match"),
    [
        # 50 ms step discontinuity at the exact midpoint of an even-length series:
        # rates agree to 5e-4, and median interpolation must not halve the 50-sample gap.
        (
            np.r_[np.arange(50_000), np.arange(50_000, 100_000) + 50] / 1000.0,
            "Irregular timestamps",
        ),
        # Rate drift exceeding rtol=1e-3 (mean differs from median by ~2e-3).
        (
            np.r_[
                np.arange(500) / 1000.0,
                0.5 + np.arange(500) / 996.0,
            ],
            "Irregular timestamps",
        ),
        # Non-finite timestamp (NaN) falls back to MNE's original nonuniform error.
        (
            np.r_[np.arange(50) / 1000.0, np.nan, np.arange(51, 100) / 1000.0],
            "nonuniform timestamps",
        ),
    ],
)
def test_discontinuity_and_drift_boundaries_refused(tmp_path, ts, match):
    """Step discontinuities (including exact midpoint) and rate drift are rejected."""
    with pytest.raises(ValueError, match=match):
        read_raw_nwb(
            _write_timeseries(
                tmp_path / "disc.nwb", np.ones((len(ts), 1)), unit="V", timestamps=ts
            )
        )


def test_non_jitter_clock_value_error_propagates_unchanged(tmp_path):
    """MNE clock ValueErrors unrelated to nonuniform timestamps are re-raised."""
    path = _write_timeseries(
        tmp_path / "neg_rate.nwb", np.ones((10, 2)), unit="V", rate=-100.0
    )
    with pytest.raises(ValueError, match="finite positive NWB sampling rate"):
        read_raw_nwb(path)
