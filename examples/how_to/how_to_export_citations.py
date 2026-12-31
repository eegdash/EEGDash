"""Export citations and license notices for retained datasets
============================================================

A filtered analysis often keeps only a subset of the studies originally queried.
This offline recipe previews dataset terms before downloading and writes
machine-readable license notices (``notices.json``) and BibTeX citations
(``citations.bib``) beside your analysis output for the exact retained set.
"""

# %%
# 1. Start with a multi-study collection and apply an exclusion filter
# --------------------------------------------------------------------
import json
import tempfile
from pathlib import Path

from eegdash import export_citations, preview_notices

# Simulated records retained across two studies (plus one study that gets
# excluded during quality control). No network calls are made: metadata falls
# back to the packaged offline catalog summary.
all_records = [
    {
        "dataset": "ds000117",
        "subject": "01",
        "task": "facerecognition",
        "qc_pass": True,
    },
    {
        "dataset": "ds000117",
        "subject": "02",
        "task": "facerecognition",
        "qc_pass": True,
    },
    {"dataset": "ds000248", "subject": "01", "task": "audiovisual", "qc_pass": True},
    {"dataset": "nm000147", "subject": "01", "task": "visual", "qc_pass": False},
]

retained_records = [rec for rec in all_records if rec["qc_pass"]]

# %%
# 2. Preview licenses, DOIs, and review flags before downloading
# --------------------------------------------------------------
# Optional offline NEMAR data-paper mapping keeps dataset DOIs, associated
# data papers, and citing papers strictly separate.
nemar_papers = {
    "ds000117": {
        "data_papers": [
            {
                "doi": "10.1038/sdata.2015.1",
                "title": "A multi-subject, multi-modal human neuroimaging dataset",
                "journal": "Scientific Data",
                "year": 2015,
            }
        ]
    }
}

report = preview_notices(retained_records, nemar_citations=nemar_papers)
print(report.format_preview())

# %%
# 3. Save notices and BibTeX beside an analysis result
# ----------------------------------------------------
with tempfile.TemporaryDirectory() as tmpdir:
    result_dir = Path(tmpdir) / "analysis_run"
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "metrics.json").write_text(
        json.dumps({"accuracy": 0.87, "n_recordings": len(retained_records)}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    exported = export_citations(report, output_dir=result_dir)
    print(f"\nWrote notices: {exported.json_path}")
    print(f"Wrote BibTeX : {exported.bibtex_path}\n")
    print(exported.bibtex_path.read_text(encoding="utf-8"))
