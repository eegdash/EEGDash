# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Structured machine-readable trace records for reader-level repairs.

This module records every preflight, reader-level, and fallback repair
attempted or applied while loading an EEG/MEG/iEEG/fNIRS recording, without
mutating original recording bytes on disk.

Each :class:`RecordingRepairTrace` is keyed by recording identifier/path and
the pre-read SHA-256 digest (``input_sha256``) of the primary recording file,
and verifies post-read byte integrity (``original_file_intact``). Active
recording traces propagate across reader layers via a thread- and async-safe
:class:`contextvars.ContextVar` so clean reads incur no extra work when no
repair triggers.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar

from ..io import eeglab as _eeglab_io

TRACE_SCHEMA_VERSION = "1.0"
DEFAULT_RULE_VERSION = "1.0.0"

_T = TypeVar("_T")


class RepairOutcome(StrEnum):
    """Outcome classification for a single repair rule or full recording load."""

    UNCHANGED = "unchanged"
    FULL_RECOVERY = "full_recovery"
    PARTIAL_RECOVERY = "partial_recovery"
    TRUNCATED = "truncated"
    PARTIAL_SELECTION = "partial_selection"
    FAILED = "failed"


_OUTCOME_RANK: dict[RepairOutcome, int] = {
    RepairOutcome.UNCHANGED: 0,
    RepairOutcome.FULL_RECOVERY: 1,
    RepairOutcome.PARTIAL_RECOVERY: 2,
    RepairOutcome.PARTIAL_SELECTION: 3,
    RepairOutcome.TRUNCATED: 4,
    RepairOutcome.FAILED: 5,
}


def _outcome_rank(outcome: RepairOutcome) -> int:
    """Return severity rank for selecting an aggregate trace outcome."""
    return _OUTCOME_RANK[outcome]


def _file_stat_signature(path: Path | str | None) -> tuple[int, int, int] | None:
    """Return lightweight ``(st_size, st_mtime_ns, st_ino)`` for a regular file."""
    if path is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (st.st_size, st.st_mtime_ns, st.st_ino)


def sha256_file(path: Path | str | None) -> str | None:
    """Compute the SHA-256 hex digest of a regular file.

    Parameters
    ----------
    path : pathlib.Path | str | None
        Path to hash. Directories, missing files, and ``None`` return ``None``.

    Returns
    -------
    str | None
        Lowercase 64-character SHA-256 hex digest, or ``None`` if unavailable.

    """
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        with file_path.open("rb") as fid:
            return hashlib.file_digest(fid, "sha256").hexdigest()
    except OSError:
        return None


def _atomic_write_text(path: Path, content: str) -> Path:
    """Atomically write UTF-8 text to *path*, leaving prior state intact on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fid:
            fid.write(content)
            fid.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


@dataclass
class RepairRuleRecord:
    """Single attempted or applied repair rule event.

    Parameters
    ----------
    rule_id : str
        Stable machine-readable identifier for the repair rule.
    rule_version : str, default ``"1.0.0"``
        Semantic version of the repair rule logic.
    trigger : str, default ``""``
        Condition or exception class that triggered the repair attempt.
    attempted : bool, default True
        Whether the repair rule was attempted.
    applied : bool, default False
        Whether the repair rule succeeded and changed the read outcome.
    outcome : RepairOutcome | str, default ``RepairOutcome.UNCHANGED``
        Result category from :class:`RepairOutcome`.
    before_summary : dict[str, Any], optional
        Structured summary of relevant state/error before the repair.
    after_summary : dict[str, Any], optional
        Structured summary of relevant state/counts after the repair.
    warnings : list[str], optional
        Human-readable warnings emitted by the repair rule.
    reference_verified : bool | None, default None
        Whether preservation was verified against an independent clean
        reference (``True``), failed verification (``False``), or had no
        independent reference available (``None``).

    """

    rule_id: str
    rule_version: str = DEFAULT_RULE_VERSION
    trigger: str = ""
    attempted: bool = True
    applied: bool = False
    outcome: RepairOutcome = RepairOutcome.UNCHANGED
    before_summary: dict[str, Any] = field(default_factory=dict)
    after_summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    reference_verified: bool | None = None

    def __post_init__(self) -> None:
        self.outcome = RepairOutcome(self.outcome)
        self.before_summary = dict(self.before_summary)
        self.after_summary = dict(self.after_summary)
        self.warnings = list(self.warnings)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this rule record into a JSON-compatible dictionary."""
        return {
            "rule_id": self.rule_id,
            "rule_version": self.rule_version,
            "trigger": self.trigger,
            "attempted": self.attempted,
            "applied": self.applied,
            "outcome": self.outcome.value,
            "before_summary": dict(self.before_summary),
            "after_summary": dict(self.after_summary),
            "warnings": list(self.warnings),
            "reference_verified": self.reference_verified,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RepairRuleRecord:
        """Reconstruct a :class:`RepairRuleRecord` from a serialized dictionary."""
        return cls(
            rule_id=str(data["rule_id"]),
            rule_version=str(data.get("rule_version", DEFAULT_RULE_VERSION)),
            trigger=str(data.get("trigger", "")),
            attempted=bool(data.get("attempted", True)),
            applied=bool(data.get("applied", False)),
            outcome=RepairOutcome(data.get("outcome", RepairOutcome.UNCHANGED)),
            before_summary=dict(data.get("before_summary") or {}),
            after_summary=dict(data.get("after_summary") or {}),
            warnings=list(data.get("warnings") or []),
            reference_verified=data.get("reference_verified"),
        )


@dataclass
class RecordingRepairTrace:
    """Machine-readable repair trace for a single recording load.

    Parameters
    ----------
    recording_id : str
        Logical identifier for the recording (e.g. ``"<dataset>:<bids_relpath>"``).
    recording_path : str
        Filesystem path to the primary recording file.
    input_sha256 : str | None, default None
        Pre-read SHA-256 hex digest of ``recording_path`` when it is a regular file.
    post_read_sha256 : str | None, default None
        Post-read SHA-256 hex digest of ``recording_path``.
    original_file_intact : bool | None, default None
        ``True`` when ``input_sha256`` and ``post_read_sha256`` are both present
        and equal, ``False`` when bytes changed, ``None`` when unavailable.
    rules : list[RepairRuleRecord], optional
        Ordered sequence of rule records attempted or applied during loading.
    error : str | None, default None
        Terminal exception summary if loading failed.
    schema_version : str, default ``"1.0"``
        Trace JSON schema version.

    """

    recording_id: str
    recording_path: str
    input_sha256: str | None = None
    post_read_sha256: str | None = None
    original_file_intact: bool | None = None
    rules: list[RepairRuleRecord] = field(default_factory=list)
    error: str | None = None
    schema_version: str = TRACE_SCHEMA_VERSION
    _pre_stat: tuple[int, int, int] | None = field(
        default=None, repr=False, compare=False
    )
    _post_stat: tuple[int, int, int] | None = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def for_path(
        cls,
        path: Path | str,
        *,
        recording_id: str | None = None,
        eager_hash: bool = False,
    ) -> RecordingRepairTrace:
        """Create a trace for *path* using cheap ``os.stat`` by default.

        Parameters
        ----------
        path : pathlib.Path | str
            Primary recording file path.
        recording_id : str | None, default None
            Logical recording identifier. Defaults to ``str(path)``.
        eager_hash : bool, default False
            When ``False`` (default), capture only ``os.stat`` metadata on the
            hot path and defer SHA-256 hashing until :meth:`compute_input_sha256`,
            :meth:`verify_original_integrity`, or :meth:`to_dict` is called.

        """
        path_str = str(path)
        return cls(
            recording_id=recording_id or path_str,
            recording_path=path_str,
            input_sha256=sha256_file(path) if eager_hash else None,
            _pre_stat=_file_stat_signature(path),
        )

    def record_rule(
        self,
        rule_id: str,
        *,
        rule_version: str = DEFAULT_RULE_VERSION,
        trigger: str = "",
        attempted: bool = True,
        applied: bool = False,
        outcome: RepairOutcome | str = RepairOutcome.UNCHANGED,
        before_summary: Mapping[str, Any] | None = None,
        after_summary: Mapping[str, Any] | None = None,
        warnings: Iterable[str] | None = None,
        reference_verified: bool | None = None,
    ) -> RepairRuleRecord:
        """Append and return a :class:`RepairRuleRecord` on this trace."""
        record = RepairRuleRecord(
            rule_id=rule_id,
            rule_version=rule_version,
            trigger=trigger,
            attempted=attempted,
            applied=applied,
            outcome=RepairOutcome(outcome),
            before_summary=dict(before_summary or {}),
            after_summary=dict(after_summary or {}),
            warnings=list(warnings or ()),
            reference_verified=reference_verified,
        )
        self.rules.append(record)
        return record

    def compute_input_sha256(self, path: Path | str | None = None) -> str | None:
        """Lazily compute and cache ``input_sha256`` when original bytes are intact."""
        if self.input_sha256 is not None:
            return self.input_sha256
        if self.original_file_intact is False or self._pre_stat is None:
            return None
        target = path if path is not None else self.recording_path
        if _file_stat_signature(target) != self._pre_stat:
            self.original_file_intact = False
            self.post_read_sha256 = sha256_file(target)
            return None
        digest = sha256_file(target)
        self.input_sha256 = digest
        if self.original_file_intact is True and self.post_read_sha256 is None:
            self.post_read_sha256 = digest
        return digest

    def snapshot_post_read_stat(self, path: Path | str | None = None) -> bool | None:
        """Compare post-read ``os.stat`` metadata without hashing unchanged files."""
        target = path if path is not None else self.recording_path
        self._post_stat = _file_stat_signature(target)
        if self.input_sha256 is not None:
            self.post_read_sha256 = sha256_file(target)
            self.original_file_intact = (
                self.post_read_sha256 is not None
                and self.post_read_sha256 == self.input_sha256
            )
            return self.original_file_intact
        if self._pre_stat is not None:
            if self._post_stat == self._pre_stat:
                self.original_file_intact = True
            else:
                self.original_file_intact = False
                self.post_read_sha256 = sha256_file(target)
        elif self._post_stat is not None:
            self.original_file_intact = False
            self.post_read_sha256 = sha256_file(target)
        else:
            self.original_file_intact = None
        return self.original_file_intact

    def verify_original_integrity(self, path: Path | str | None = None) -> bool | None:
        """Re-hash the input file and record whether its bytes stayed untouched."""
        target = path if path is not None else self.recording_path
        post_stat = _file_stat_signature(target)
        self._post_stat = post_stat
        self.post_read_sha256 = sha256_file(target)
        if self.input_sha256 is not None:
            self.original_file_intact = (
                self.post_read_sha256 is not None
                and self.post_read_sha256 == self.input_sha256
            )
        elif self._pre_stat is not None:
            if post_stat is not None and post_stat == self._pre_stat:
                self.input_sha256 = self.post_read_sha256
                self.original_file_intact = True
            else:
                self.original_file_intact = False
        elif post_stat is not None:
            self.original_file_intact = False
        else:
            self.original_file_intact = None
        return self.original_file_intact

    @property
    def applied_rules(self) -> list[RepairRuleRecord]:
        """Return rule records that were applied."""
        return [rule for rule in self.rules if rule.applied]

    @property
    def attempted_rules(self) -> list[RepairRuleRecord]:
        """Return rule records that were attempted."""
        return [rule for rule in self.rules if rule.attempted]

    @property
    def outcome(self) -> RepairOutcome:
        """Return aggregate :class:`RepairOutcome` across recorded rules."""
        if self.error is not None:
            return RepairOutcome.FAILED
        applied = self.applied_rules
        if not applied:
            if any(rule.outcome is RepairOutcome.FAILED for rule in self.rules):
                return RepairOutcome.FAILED
            return RepairOutcome.UNCHANGED
        return max((rule.outcome for rule in applied), key=_outcome_rank)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this trace into a JSON-compatible dictionary."""
        if self.input_sha256 is None and self.original_file_intact is not False:
            self.compute_input_sha256()
        return {
            "schema_version": self.schema_version,
            "recording_id": self.recording_id,
            "recording_path": self.recording_path,
            "input_sha256": self.input_sha256,
            "post_read_sha256": self.post_read_sha256,
            "original_file_intact": self.original_file_intact,
            "outcome": self.outcome.value,
            "attempted_count": len(self.attempted_rules),
            "applied_count": len(self.applied_rules),
            "error": self.error,
            "rules": [rule.to_dict() for rule in self.rules],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecordingRepairTrace:
        """Reconstruct a :class:`RecordingRepairTrace` from a serialized dictionary."""
        return cls(
            schema_version=str(data.get("schema_version", TRACE_SCHEMA_VERSION)),
            recording_id=str(data["recording_id"]),
            recording_path=str(data["recording_path"]),
            input_sha256=data.get("input_sha256"),
            post_read_sha256=data.get("post_read_sha256"),
            original_file_intact=data.get("original_file_intact"),
            error=data.get("error"),
            rules=[RepairRuleRecord.from_dict(r) for r in (data.get("rules") or ())],
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this trace to a deterministic JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_json(cls, payload: str) -> RecordingRepairTrace:
        """Deserialize a :class:`RecordingRepairTrace` from a JSON string."""
        return cls.from_dict(json.loads(payload))

    def write_trace_json(self, path: Path | str, *, indent: int = 2) -> Path:
        """Atomically write this trace to *path* as UTF-8 JSON."""
        return _atomic_write_text(Path(path), self.to_json(indent=indent) + "\n")


_ACTIVE_TRACE: ContextVar[RecordingRepairTrace | None] = ContextVar(
    "eegdash_active_repair_trace", default=None
)


@contextmanager
def trace_context(
    trace: RecordingRepairTrace | None,
) -> Iterator[RecordingRepairTrace | None]:
    """Bind *trace* as the active repair trace for the current execution context."""
    token = _ACTIVE_TRACE.set(trace)
    try:
        yield trace
    finally:
        _ACTIVE_TRACE.reset(token)


def get_active_trace() -> RecordingRepairTrace | None:
    """Return the active :class:`RecordingRepairTrace`, or ``None`` if unset."""
    return _ACTIVE_TRACE.get()


def record_active_repair(
    rule_id: str,
    *,
    rule_version: str = DEFAULT_RULE_VERSION,
    trigger: str = "",
    attempted: bool = True,
    applied: bool = False,
    outcome: RepairOutcome | str = RepairOutcome.UNCHANGED,
    before_summary: Mapping[str, Any] | None = None,
    after_summary: Mapping[str, Any] | None = None,
    warnings: Iterable[str] | None = None,
    reference_verified: bool | None = None,
) -> RepairRuleRecord | None:
    """Record a rule event on the active trace, or no-op when no trace is active."""
    trace = _ACTIVE_TRACE.get()
    if trace is None:
        return None
    return trace.record_rule(
        rule_id,
        rule_version=rule_version,
        trigger=trigger,
        attempted=attempted,
        applied=applied,
        outcome=outcome,
        before_summary=before_summary,
        after_summary=after_summary,
        warnings=warnings,
        reference_verified=reference_verified,
    )


def run_traced_repair(
    rule_id: str,
    fn: Callable[[], _T],
    *,
    trigger: str,
    success_outcome: RepairOutcome | str,
    before_summary: Mapping[str, Any] | None = None,
    after_summary_fn: Callable[[_T], Mapping[str, Any]] | None = None,
    warnings: Iterable[str] | None = None,
    rule_version: str = DEFAULT_RULE_VERSION,
) -> _T:
    """Execute a repair callable and record its success or failure on the active trace.

    Exceptions raised by *fn* are recorded with ``attempted=True``,
    ``applied=False``, and ``outcome=RepairOutcome.FAILED`` before re-raising.
    """
    try:
        result = fn()
    except Exception as exc:
        record_active_repair(
            rule_id,
            rule_version=rule_version,
            trigger=trigger,
            attempted=True,
            applied=False,
            outcome=RepairOutcome.FAILED,
            before_summary=before_summary,
            after_summary={"error": f"{type(exc).__name__}: {exc}"},
            warnings=warnings,
        )
        raise
    if _ACTIVE_TRACE.get() is None:
        return result
    after = after_summary_fn(result) if after_summary_fn is not None else {}
    record_active_repair(
        rule_id,
        rule_version=rule_version,
        trigger=trigger,
        attempted=True,
        applied=True,
        outcome=success_outcome,
        before_summary=before_summary,
        after_summary=after,
        warnings=warnings,
    )
    return result


def summarize_repair_traces(
    traces: Iterable[RecordingRepairTrace],
) -> dict[str, dict[str, int]]:
    """Compute per-rule rollup counts across a collection of repair traces.

    Parameters
    ----------
    traces : Iterable[RecordingRepairTrace]
        Recording repair traces to aggregate.

    Returns
    -------
    dict[str, dict[str, int]]
        Mapping from ``rule_id`` to integer counters: ``attempted``,
        ``applied``, ``unchanged``, ``full_recovery``, ``partial_recovery``,
        ``truncated``, ``partial_selection``, ``failed``,
        ``verified_preservation``, and ``unavailable_reference``.

    """
    totals: dict[str, dict[str, int]] = {}
    for trace in traces:
        for rule in trace.rules:
            bucket = totals.setdefault(
                rule.rule_id,
                {
                    "attempted": 0,
                    "applied": 0,
                    "unchanged": 0,
                    "full_recovery": 0,
                    "partial_recovery": 0,
                    "truncated": 0,
                    "partial_selection": 0,
                    "failed": 0,
                    "verified_preservation": 0,
                    "unavailable_reference": 0,
                },
            )
            if rule.attempted:
                bucket["attempted"] += 1
            if rule.applied:
                bucket["applied"] += 1
            bucket[rule.outcome.value] += 1
            if rule.applied and rule.outcome is not RepairOutcome.FAILED:
                if rule.reference_verified is True:
                    bucket["verified_preservation"] += 1
                elif rule.reference_verified is None:
                    bucket["unavailable_reference"] += 1
    return dict(sorted(totals.items()))


def write_trace_collection_json(
    traces: Iterable[RecordingRepairTrace],
    path: Path | str,
    *,
    indent: int = 2,
) -> Path:
    """Atomically export traces and per-rule rollup totals as a single JSON file."""
    trace_list = list(traces)
    payload = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "rule_rollup": summarize_repair_traces(trace_list),
        "traces": [trace.to_dict() for trace in trace_list],
    }
    return _atomic_write_text(
        Path(path), json.dumps(payload, indent=indent, sort_keys=False) + "\n"
    )


# Register thread-safe trace hook on EEGLAB reader fallbacks.
_eeglab_io.set_repair_recorder(record_active_repair)


__all__ = [
    "DEFAULT_RULE_VERSION",
    "RecordingRepairTrace",
    "RepairOutcome",
    "RepairRuleRecord",
    "TRACE_SCHEMA_VERSION",
    "get_active_trace",
    "record_active_repair",
    "run_traced_repair",
    "sha256_file",
    "summarize_repair_traces",
    "trace_context",
    "write_trace_collection_json",
]
