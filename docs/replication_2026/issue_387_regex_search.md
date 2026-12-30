# Issue #387: Unified Regex Search Across the EEGDash Python API

## Problem Proven at Public Entry Points

Prior to this change, compiled `re.Pattern` filters were only translated to MongoDB `$regex` clauses inside `build_query_from_kwargs` for plain single-path keyword arguments (`EEGDash.find(task=re.compile("rest", re.I))`). Every other public entry point broke or dropped semantics:

1. **Positional query dicts & nested operators** (`EEGDash.find`, `count`, `find_one`, `exists`, `update_field`, `find_datasets`, and `EEGDashAPIClient.*`) raised `TypeError: Object of type Pattern is not JSON serializable` whenever `re.Pattern` appeared in a query dict, `$or`, `$and`, `$nor`, `$not`, or `$elemMatch`.
2. **Mixed lists of regexes and literals** (`task=[re.compile("rest", re.I), "sleep"]`) produced `{"task": {"$in": [re.Pattern, "sleep"]}}`, which both failed JSON serialization and is rejected by MongoDB JSON queries (`400 Invalid or unsupported MongoDB query`).
3. **Overlapping positional + keyword regex constraints** (`find({"task": re.compile(...)}, task="rest")` or vice versa) raised `ValueError: Conflicting constraints` or `TypeError: unhashable type: 'dict'`.
4. **Unsupported regex flags** (`re.VERBOSE`, `re.ASCII`) were silently stripped in keyword arguments, even though the EEGDash REST server explicitly enforces `400 {"$options may only contain i, m, s"}`.
5. **Dataset catalogue search (`EEGDash.search_datasets`)** rejected compiled regexes on multi-path / aliased fields (`modality`, `source`, `clinical_group`) and had no free-text / regex search mirroring the website search palette (`docs/source/_static/js/eegdash-search.js`).

## Design (One Path Per Operation)

- **`eegdash/http_api_client.py` (`normalize_regex_query`)**: Single pure, non-mutating recursive normalizer shared by `EEGDashAPIClient._get` / `update_many` and all `EEGDash` query methods:
  - Converts every `re.Pattern` to `{"$regex": pattern}` (+ `"$options"` from `re.IGNORECASE` → `i`, `re.MULTILINE` → `m`, `re.DOTALL` → `s`).
  - Raises `ValueError` on empty patterns, `bytes` patterns, or unsupported flags (`re.VERBOSE`, `re.ASCII`, `re.LOCALE`).
  - Rewrites field-level `$in` lists containing any `re.Pattern` into `$or` (or direct field regex for single-pattern `$in`), preserving sibling operators and existing `$or` / `$and` clauses without mutating caller dicts or lists.
- **`eegdash/api.py` (`_prepare_query`, `find_datasets`, `search_datasets`)**:
  - Routes `find`, `count`, `find_one`, `exists`, and `update_field` through `_prepare_query` (validating kwarg pattern flags up front, combining overlapping regex constraints with `$and`, and normalizing via `normalize_regex_query`).
  - Normalizes `find_datasets(query, ...)` via `normalize_regex_query`.
  - Extends `search_datasets` to support compiled `re.Pattern` on `modality`, `task`, `clinical_group`, `source`, and `license`, plus an optional `query: str | re.Pattern | None` argument mirroring the website search palette fields (`dataset_id`, `name`, `computed_title`, `tasks`, `task`, `recording_modality`, `tags.pathology`, `tags.modality`, `tags.type`).

## Before / After Live API Verification

Executed read-only against production `https://data.eegdash.org` (`database="eegdash"`) on `2026-12-30`:

| Public API Call | Before | After |
| --- | --- | --- |
| `eeg.count(task="rest")` | `9165` | `9165` |
| `eeg.count(task=re.compile("rest", re.I))` | `20919` | `20919` (2.28× exact) |
| `eeg.count({"task": re.compile("rest", re.I)})` | `TypeError` (not JSON serializable) | `20919` (exact parity) |
| `eeg.count({"$or": [{"task": re.compile("rest", re.I)}]})` | `TypeError` (not JSON serializable) | `20919` (exact parity) |
| `eeg.find({"task": re.compile("rest", re.I)}, limit=5)` | `TypeError` (not JSON serializable) | `5` records (`RestingState`) |
| `eeg.find_one({"task": re.compile("rest", re.I)})` | `TypeError` (not JSON serializable) | `1` record (`RestingState`) |
| `eeg.count(task=[re.compile("rest", re.I), "sleep"])` | `TypeError` (not JSON serializable) | `25855` |
| `eeg.count({"dataset": "ds002718", "task": {"$not": re.compile("rest", re.I)}})` | `TypeError` (not JSON serializable) | `18` |
| `eeg.count({"task": re.compile("rest", re.I)}, task="rest")` | `ValueError` (Conflicting constraints) | `9165` (exact intersection) |
| `eeg.find_datasets({"name": re.compile("face", re.I)}, limit=5)` | `TypeError` (not JSON serializable) | `5` datasets (`nm000193`, `nm000247`, ...) |
| `eeg.search_datasets(source=re.compile("openneuro", re.I), limit=5)` | `ValueError` (multi-path unsupported) | `5` rows (`ds003987`, `ds004770`, ...) |
| `eeg.search_datasets("epilepsy", limit=5)` | N/A | `5` rows (`ds004770`, `ds007445`, `nm000241`, `nm000253`, `nm000110`) |
| `eeg.search_datasets(re.compile("eeg\|meg", re.I), limit=5)` | N/A | `5` rows (`ds003987`, `ds004770`, `ds004940`, `ds005691`, `EEG2025r1`) |
| `eeg.find(task=re.compile("rest", re.VERBOSE), limit=1)` | Silently dropped `re.VERBOSE` | `ValueError` (unsupported flag) |
| `eeg.find(task=re.compile("rest", re.ASCII), limit=1)` | Silently dropped `re.ASCII` | `ValueError` (unsupported flag) |
