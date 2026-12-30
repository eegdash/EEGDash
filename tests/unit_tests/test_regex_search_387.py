# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Unit and regression tests for unified regex query search (Issue #387)."""

import copy
import json
import logging
import re
from unittest.mock import MagicMock, patch

import pytest

from eegdash.api import _CATALOG_SEARCH_FIELDS, EEGDash
from eegdash.http_api_client import (
    EEGDashAPIClient,
    _merge_clause,
    normalize_regex_query,
)


def _resp(payload, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    return response


@pytest.fixture
def mocked_eegdash(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr("eegdash.api.get_client", MagicMock(return_value=client))
    return EEGDash(database="eegdash", api_url="https://api.test"), client


@pytest.fixture
def client_and_session():
    with patch("eegdash.http_api_client.requests.Session") as session_cls:
        session = session_cls.return_value
        client = EEGDashAPIClient(api_url="https://api.test")
        yield client, session


# --------------------------------------------------------------------------- #
# normalize_regex_query: pure recursive normalizer
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "raw_query,expected",
    [
        (None, None),
        ([], []),
        ({}, {}),
        ({"task": {}}, {"task": {}}),
        ({"task": re.compile("rest")}, {"task": {"$regex": "rest"}}),
        (
            {"task": re.compile("rest", re.IGNORECASE)},
            {"task": {"$regex": "rest", "$options": "i"}},
        ),
        (
            {"task": re.compile("rest", re.IGNORECASE | re.MULTILINE | re.DOTALL)},
            {"task": {"$regex": "rest", "$options": "ims"}},
        ),
        (
            {"task": {"$not": re.compile("rest", re.IGNORECASE)}},
            {"task": {"$not": {"$regex": "rest", "$options": "i"}}},
        ),
        (
            {"tasks": {"$elemMatch": re.compile("rest", re.IGNORECASE)}},
            {"tasks": {"$elemMatch": {"$regex": "rest", "$options": "i"}}},
        ),
        (
            {
                "$or": (
                    {"task": re.compile("rest", re.IGNORECASE)},
                    {"$and": [{"subject": re.compile("^01")}, {"run": "1"}]},
                )
            },
            {
                "$or": [
                    {"task": {"$regex": "rest", "$options": "i"}},
                    {"$and": [{"subject": {"$regex": "^01"}}, {"run": "1"}]},
                ]
            },
        ),
        (
            {"$nor": [{"task": re.compile("artifact", re.IGNORECASE)}]},
            {"$nor": [{"task": {"$regex": "artifact", "$options": "i"}}]},
        ),
        # Plain $in without regex is untouched.
        (
            {"task": {"$in": ["rest", "sleep"]}},
            {"task": {"$in": ["rest", "sleep"]}},
        ),
        # Single pattern inside $in collapses to direct field regex.
        (
            {"task": {"$in": [re.compile("rest", re.IGNORECASE)]}},
            {"task": {"$regex": "rest", "$options": "i"}},
        ),
        # Mixed list in $in expands to $or (MongoDB JSON rejects $regex in $in).
        (
            {
                "dataset": "ds002718",
                "task": {"$in": [re.compile("rest", re.IGNORECASE), "sleep"]},
            },
            {
                "dataset": "ds002718",
                "$or": [
                    {"task": {"$regex": "rest", "$options": "i"}},
                    {"task": "sleep"},
                ],
            },
        ),
        # Sibling operator on same field is preserved alongside $in expansion.
        (
            {
                "task": {
                    "$in": [re.compile("rest", re.IGNORECASE)],
                    "$ne": "rest_bad",
                }
            },
            {
                "task": {"$ne": "rest_bad"},
                "$and": [{"task": {"$regex": "rest", "$options": "i"}}],
            },
        ),
        # Existing top-level $or is preserved when another field expands to $or.
        (
            {
                "$or": [{"dataset": "ds1"}, {"dataset": "ds2"}],
                "task": {"$in": [re.compile("rest", re.IGNORECASE), "sleep"]},
            },
            {
                "$or": [{"dataset": "ds1"}, {"dataset": "ds2"}],
                "$and": [
                    {
                        "$or": [
                            {"task": {"$regex": "rest", "$options": "i"}},
                            {"task": "sleep"},
                        ]
                    }
                ],
            },
        ),
        # Two fields expanding to $or collect cleanly under $and.
        (
            {
                "task": {"$in": [re.compile("rest", re.IGNORECASE), "sleep"]},
                "subject": {"$in": [re.compile("^0"), "10"]},
            },
            {
                "$and": [
                    {
                        "$or": [
                            {"task": {"$regex": "rest", "$options": "i"}},
                            {"task": "sleep"},
                        ]
                    },
                    {"$or": [{"subject": {"$regex": "^0"}}, {"subject": "10"}]},
                ]
            },
        ),
    ],
)
def test_normalize_regex_query_cases(raw_query, expected):
    snapshot = copy.deepcopy(raw_query)
    normalized = normalize_regex_query(raw_query)
    assert normalized == expected
    # Never mutate caller-owned structures.
    assert raw_query == snapshot
    if normalized is not None:
        assert json.loads(json.dumps(normalized)) == expected


@pytest.mark.parametrize(
    "bad_pattern,match",
    [
        (re.compile(""), "empty regex"),
        (re.compile(b"rest"), "strings, not bytes"),
        (re.compile("rest", re.VERBOSE), "Unsupported regex flag"),
        (re.compile("rest", re.ASCII), "Unsupported regex flag"),
        (re.compile("rest", re.IGNORECASE | re.VERBOSE), "Unsupported regex flag"),
    ],
)
def test_normalize_regex_query_rejects_invalid_patterns(bad_pattern, match):
    with pytest.raises(ValueError, match=match):
        normalize_regex_query({"task": bad_pattern})


def test_merge_clause_handles_multi_key_and_existing_and():
    target = {"$and": [{"a": 1}]}
    _merge_clause(target, {"b": 2, "c": 3})
    assert target == {"$and": [{"a": 1}, {"b": 2, "c": 3}]}


# --------------------------------------------------------------------------- #
# EEGDashAPIClient HTTP serialization with compiled regexes
# --------------------------------------------------------------------------- #


def test_http_client_serializes_regex_in_all_query_endpoints(client_and_session):
    client, session = client_and_session
    session.get.return_value = _resp({"data": [{"task": "RestingState"}], "count": 42})
    session.patch.return_value = _resp({"matched_count": 3, "modified_count": 3})

    raw = {"task": re.compile("rest", re.IGNORECASE)}
    raw_copy = copy.deepcopy(raw)

    assert client.find(raw, limit=5) == [{"task": "RestingState"}]
    assert client.count_documents(raw) == 42
    assert client.find_datasets({"name": re.compile("face", re.IGNORECASE)}, limit=2)
    assert client.update_many(raw, {"checked": True}) == (3, 3)

    # Caller dict never mutated.
    assert raw == raw_copy
    # Every GET filter parameter is valid JSON with $regex/$options.
    for _, kwargs in session.get.call_args_list[:2]:
        assert json.loads(kwargs["params"]["filter"]) == {
            "task": {"$regex": "rest", "$options": "i"}
        }
    assert json.loads(session.get.call_args_list[2].kwargs["params"]["filter"]) == {
        "name": {"$regex": "face", "$options": "i"}
    }
    assert session.patch.call_args.kwargs["json"] == {
        "filter": {"task": {"$regex": "rest", "$options": "i"}},
        "update": {"checked": True},
    }

    # Empty response with query=None skips NEMAR twin retry cleanly.
    session.get.return_value = _resp({"data": []})
    assert client.find_datasets(None) == []


# --------------------------------------------------------------------------- #
# EEGDash high-level public entry points
# --------------------------------------------------------------------------- #


def test_find_and_count_parity_between_kwarg_and_positional_regex(mocked_eegdash):
    eeg, client = mocked_eegdash
    client.find.return_value = [{"task": "RestingState"}]
    client.count_documents.return_value = 20919
    client.find_one.return_value = {"task": "RestingState"}
    client.update_many.return_value = (2, 2)

    pat = re.compile("rest", re.IGNORECASE)
    expected = {"task": {"$regex": "rest", "$options": "i"}}

    eeg.find(task=pat, limit=5)
    eeg.find({"task": pat}, limit=5)
    assert client.find.call_args_list[0].args == (expected,)
    assert client.find.call_args_list[1].args == (expected,)

    assert eeg.count(task=pat) == 20919
    assert eeg.count({"task": pat}) == 20919
    assert client.count_documents.call_args_list[0].args == (expected,)
    assert client.count_documents.call_args_list[1].args == (expected,)

    assert eeg.find_one({"task": pat}) == {"task": "RestingState"}
    assert eeg.exists({"task": pat}) is True
    assert client.find_one.call_args.args == (expected,)

    assert eeg.update_field({"task": pat}, update={"reviewed": True}) == (2, 2)
    assert client.update_many.call_args.args == (expected, {"reviewed": True})


def test_find_mixed_regex_and_literal_list_expands_to_or_without_false_warning(
    mocked_eegdash, caplog
):
    eeg, client = mocked_eegdash
    client.find.return_value = [{"entities_mne": {"task": "RestingState"}}]

    with caplog.at_level(logging.WARNING):
        eeg.find(
            dataset="ds002718",
            task=[re.compile("rest", re.IGNORECASE), "sleep"],
            limit=5,
        )

    sent_query = client.find.call_args.args[0]
    assert sent_query == {
        "dataset": "ds002718",
        "$or": [
            {"task": {"$regex": "rest", "$options": "i"}},
            {"task": "sleep"},
        ],
    }
    assert not any("matched no records" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    "raw_query,kwargs,expected",
    [
        (
            {"task": re.compile("^rest", re.IGNORECASE)},
            {"task": re.compile("open$", re.IGNORECASE)},
            {
                "$and": [
                    {"task": {"$regex": "^rest", "$options": "i"}},
                    {"task": {"$regex": "open$", "$options": "i"}},
                ]
            },
        ),
        (
            {"task": "rest"},
            {"task": re.compile("rest", re.IGNORECASE)},
            {
                "$and": [
                    {"task": "rest"},
                    {"task": {"$regex": "rest", "$options": "i"}},
                ]
            },
        ),
        (
            {"task": {"$regex": "rest", "$options": "i"}},
            {"task": "rest"},
            {
                "$and": [
                    {"task": {"$regex": "rest", "$options": "i"}},
                    {"task": "rest"},
                ]
            },
        ),
        (
            {"task": "rest"},
            {"task": [re.compile("rest", re.IGNORECASE), "sleep"]},
            {
                "$and": [
                    {"task": "rest"},
                    {
                        "$or": [
                            {"task": {"$regex": "rest", "$options": "i"}},
                            {"task": "sleep"},
                        ]
                    },
                ]
            },
        ),
    ],
)
def test_find_combines_overlapping_regex_constraints_with_and(
    mocked_eegdash, raw_query, kwargs, expected
):
    eeg, client = mocked_eegdash
    client.find.return_value = []

    eeg.find(raw_query, **kwargs)

    assert client.find.call_args.args == (expected,)


def test_find_still_rejects_conflicting_plain_scalar_constraints(mocked_eegdash):
    eeg, _ = mocked_eegdash
    with pytest.raises(ValueError, match="Conflicting constraints"):
        eeg.find({"subject": "01"}, subject="02")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": re.compile("rest", re.VERBOSE)},
        {"task": re.compile("rest", re.ASCII)},
        {"task": [re.compile("rest", re.VERBOSE), "sleep"]},
    ],
)
def test_find_rejects_unsupported_regex_flags_in_kwargs(mocked_eegdash, kwargs):
    eeg, client = mocked_eegdash
    with pytest.raises(ValueError, match="Unsupported regex flag"):
        eeg.find(**kwargs)
    client.find.assert_not_called()


def test_find_datasets_normalizes_regex_without_mutating_input(mocked_eegdash):
    eeg, client = mocked_eegdash
    client.find_datasets.return_value = [{"dataset_id": "ds002718"}]

    query = {
        "$or": [
            {"name": re.compile("face", re.IGNORECASE)},
            {"tasks": {"$elemMatch": re.compile("face", re.IGNORECASE)}},
        ]
    }
    snapshot = copy.deepcopy(query)

    result = eeg.find_datasets(query, limit=10)

    assert result == [{"dataset_id": "ds002718"}]
    assert query == snapshot
    client.find_datasets.assert_called_once_with(
        {
            "$or": [
                {"name": {"$regex": "face", "$options": "i"}},
                {"tasks": {"$elemMatch": {"$regex": "face", "$options": "i"}}},
            ]
        },
        limit=10,
    )


# --------------------------------------------------------------------------- #
# EEGDash.search_datasets: regex filters + webpage-mirroring catalog search
# --------------------------------------------------------------------------- #


def test_search_datasets_supports_compiled_regex_across_alias_fields(mocked_eegdash):
    eeg, client = mocked_eegdash
    client.find_datasets.return_value = []

    eeg.search_datasets(
        modality=re.compile("eeg", re.IGNORECASE),
        task=re.compile("rest", re.IGNORECASE),
        source=re.compile("openneuro|nemar", re.IGNORECASE),
        clinical_group=re.compile("adhd", re.IGNORECASE),
        license=re.compile("^CC", re.IGNORECASE),
        limit=15,
    )

    sent_query = client.find_datasets.call_args.args[0]
    assert client.find_datasets.call_args.kwargs == {"limit": 15}
    assert sent_query["modality"] == {"$regex": "eeg", "$options": "i"}
    assert sent_query["task"] == {"$regex": "rest", "$options": "i"}
    assert sent_query["license"] == {"$regex": "^CC", "$options": "i"}
    # First multi-path regex (clinical_group) sits at $or; second (source) moves into $and.
    assert sent_query["$or"] == [
        {"clinical.group": {"$regex": "adhd", "$options": "i"}},
        {"clinical_group": {"$regex": "adhd", "$options": "i"}},
    ]
    assert sent_query["$and"] == [
        {
            "$or": [
                {"source": {"$regex": "openneuro|nemar", "$options": "i"}},
                {"provider": {"$regex": "openneuro|nemar", "$options": "i"}},
            ]
        }
    ]


def test_search_datasets_rejects_regex_on_numeric_range_field(mocked_eegdash):
    eeg, client = mocked_eegdash
    with pytest.raises(ValueError, match="does not support regex"):
        eeg.search_datasets(n_subjects_min=re.compile("10"))  # type: ignore[arg-type]
    client.find_datasets.assert_not_called()


@pytest.mark.parametrize(
    "search_query,expected_clause",
    [
        ("epilepsy", {"$regex": "epilepsy", "$options": "i"}),
        ("P300 (visual)", {"$regex": r"P300\ \(visual\)", "$options": "i"}),
        (
            re.compile("eeg|meg", re.IGNORECASE),
            {"$regex": "eeg|meg", "$options": "i"},
        ),
        (re.compile("^ds00"), {"$regex": "^ds00"}),
    ],
)
def test_search_datasets_catalog_query_mirrors_webpage_fields(
    mocked_eegdash, search_query, expected_clause
):
    eeg, client = mocked_eegdash
    client.find_datasets.return_value = []

    eeg.search_datasets(search_query, limit=20)

    sent_query = client.find_datasets.call_args.args[0]
    assert sent_query == {
        "$or": [{field: expected_clause} for field in _CATALOG_SEARCH_FIELDS]
    }


def test_search_datasets_combines_catalog_query_with_facet_filters(mocked_eegdash):
    eeg, client = mocked_eegdash
    client.find_datasets.return_value = []

    eeg.search_datasets(
        re.compile("rest", re.IGNORECASE),
        source="openneuro",
        license="CC0",
        limit=10,
    )

    sent_query = client.find_datasets.call_args.args[0]
    assert sent_query["license"] == "CC0"
    assert sent_query["$or"] == [
        {"source": "openneuro"},
        {"provider": "openneuro"},
    ]
    assert sent_query["$and"] == [
        {
            "$or": [
                {field: {"$regex": "rest", "$options": "i"}}
                for field in _CATALOG_SEARCH_FIELDS
            ]
        }
    ]


@pytest.mark.parametrize(
    "bad_query,exc_type,match",
    [
        ("", ValueError, "empty string"),
        ("   ", ValueError, "empty string"),
        (123, TypeError, "string, compiled re.Pattern, or None"),
        (re.compile("rest", re.VERBOSE), ValueError, "Unsupported regex flag"),
    ],
)
def test_search_datasets_rejects_invalid_catalog_query(
    mocked_eegdash, bad_query, exc_type, match
):
    eeg, client = mocked_eegdash
    with pytest.raises(exc_type, match=match):
        eeg.search_datasets(bad_query)
    client.find_datasets.assert_not_called()
