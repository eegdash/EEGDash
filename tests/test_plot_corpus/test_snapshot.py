"""The committed data copy and the pages: hashes match the manifest, row counts are the corpus's, the pages describe
reve-v0 on four pages under a landing page, every page key and substitution exists, nothing names an unreleased store,
and the page's load and Dataset examples run.
"""

from __future__ import annotations

import collections
import json
import re
import subprocess
from pathlib import Path

import pytest
from plot_corpus import sync_data
from plot_corpus.data import (
    BLOCKED,
    CONVERTED,
    EXCLUDED,
    GATED,
    RECORDING_COLUMNS,
    STATUSES,
    TABLE,
    kpis,
    numbers,
    read_buckets,
    read_electrodes,
    read_optional,
    read_rows,
    read_table,
    read_unplaced,
    reason,
    v0_rows,
)
from plot_corpus.fragments import build_fragments

from .conftest import DOCS, REPO_ROOT, source_rows, table_rows, write_csv

DATA = DOCS / "plot_corpus" / "data"
RST = DOCS / "source" / "corpus"
PAGES = ["index", "introduction", "pretraining_reve", "reve_full_v0", "reve_v0"]
CODE_URL = "https://github.com/eegdash/eegdash-corpus"
TABLE_LINK = ":download:`eegdash-corpus-reve-v0.csv </_static/corpus_generated/eegdash-corpus-reve-v0.csv>`"
PIN = "62c26f9d"  # the EEGDash commit every install line names
GUARDED = "np.clip((x - mean) / np.where(sd > 1e-6, sd, np.inf), -15, 15)"  # REVE's normalisation, guarded
# The ten paradigm groups of reve-v0, as atlas.csv's paradigm column reads for its rows.
PARADIGMS = {
    "perception & emotion": 20,
    "BCI (MI & P300)": 16,
    "development (rest & tasks)": 9,
    "resting & consciousness": 9,
    "learning & reward": 9,
    "auditory & language": 6,
    "memory & cognition": 5,
    "SSVEP": 2,
    "clinical routine EEG": 1,
    "seizure": 1,
}
# A mention of a store that is not released (``v1.0.2`` versions and a ``(V3)`` agreement do not match).
DATE = r"20\d\d-\d\d-\d\d"  # a date of the work
V1 = re.compile(
    r"\bv1\b(?![.\d])|eegdash-corpus-v1|in_v1|development \(HBN\)|reve-public-nc"
)


def committed():
    """The committed data copy, read as the build reads it."""
    rows = read_rows(DATA / "atlas.csv")
    buckets = read_buckets(DATA / "eegdash-corpus-reve-v0-channels.csv")
    electrodes = read_electrodes(DATA / "electrodes.json")
    unplaced = read_unplaced(DATA / "electrodes.json")
    recordings = read_optional(
        DATA / "eegdash-corpus-reve-v0-recordings.csv", RECORDING_COLUMNS
    )
    return rows, buckets, electrodes, unplaced, recordings


def test_committed_data_matches_manifest():
    assert sync_data.check(DATA) == []


def test_committed_row_counts():
    rows, buckets, _, _, recordings = committed()
    assert (len(rows), len(v0_rows(rows)), len(buckets)) == (93, 78, 758)
    # every row counts: the union of REVE's paper (89) and its release card (70, 4 not in the paper)
    k = kpis(rows)
    assert (k["datasets"], k["paper"], k["card"], k["card_only"]) == (93, 89, 70, 4)
    # converted and released, blocked by the licence, gated by an access agreement, excluded
    assert {s: k[s] for s in STATUSES} == {
        CONVERTED: 78,
        BLOCKED: 8,
        GATED: 4,
        EXCLUDED: 3,
    }
    assert (k["out"], k["blocked_nd"]) == (12, 6)
    assert sorted(r["dataset_id"] for r in rows if r["status"] == GATED) == [
        "hms",
        "icare",
        "tdbrain",
        "tuh-eeg",
    ]
    assert all(
        reason(r) for r in rows if r["status"] != CONVERTED
    )  # every dataset out of the corpus says why
    assert {b["dataset"] for b in buckets} == {r["dataset_id"] for r in v0_rows(rows)}
    assert (
        sum(b["dataset"] == "ds003004" for b in buckets) == 34
    )  # PEERS's BioSemi-256 sets
    assert len(recordings) == 78 and all(int(r["tokens"]) > 0 for r in recordings)
    nums = numbers(rows, buckets, committed()[2], "x", recordings)
    assert nums["v0_tokens"] == "6.16 B"
    # NMT, Shin2017A and Weibo2014, recorded at 200 Hz: the converter caps their band at 0.45 x 200 Hz
    assert (nums["v0_capped"], nums["v0_capped_rates"], nums["v0_capped_band"]) == (
        "three",
        "200",
        "0.5–90",
    )
    assert (
        nums["check_bench_tasks"] == "seven"
        and "(0.273 against 0.325)" in nums["check_bench_gap"]
    )
    assert (nums["v0_samples"], nums["v0_files"], nums["v0_download"]) == (
        "4,966,388",
        "45,261",
        "3.75 TB",
    )
    assert re.fullmatch(r"[0-9a-f]{64}", nums["v0_files_sha256"])


def test_committed_corpus_table_is_reve_v0():
    """The downloadable corpus table: reve-v0's 78 datasets (56 OpenNeuro, 22 NEMAR), no internal note, every
    OpenNeuro id paired with the id EEGDash serves it under, one converted status; the copy EEGDash ships is the same
    file, and its datasets' files in the store add up, with the four files outside a bucket, to the download.
    """
    table = read_table(DATA / TABLE)
    rows = committed()[0]
    assert len(table) == 78
    assert {r["dataset_id"] for r in table} == {r["dataset_id"] for r in v0_rows(rows)}
    assert collections.Counter(r["dataset_id"][:2] for r in table) == {
        "ds": 56,
        "nm": 22,
    }
    assert all(r["eegdash_id"][2:] == r["dataset_id"][2:] and r["eegdash_id"][:2] in ("ds", "on", "nm")
               for r in table)  # fmt: skip
    assert {"note", "catalogue_snapshot"}.isdisjoint(table[0]) and list(table[0])[
        0
    ] == "dataset_id"
    assert {r["status"] for r in table} == {CONVERTED}
    assert (DATA / TABLE).read_bytes() == (
        REPO_ROOT / "eegdash" / "corpora" / TABLE
    ).read_bytes()
    zarr_tb = (
        sum(float(r["zarr_GB"]) for r in table) + 0.005431718
    ) / 1000  # + the root zarr.json and three tables
    assert f"{zarr_tb:.2f} TB" == numbers(rows, [], [], "x")["v0_download"]


def test_the_ten_paradigms_of_reve_v0():
    """reve-v0's paradigms are exactly the ten groups of the data; an unknown or renamed one fails here first."""
    rows, buckets, electrodes, unplaced, recordings = committed()
    v0 = v0_rows(rows)
    assert dict(collections.Counter(r["paradigm"] for r in v0)) == PARADIGMS
    frags = build_fragments(
        rows, buckets, electrodes, "x", recordings, unplaced=unplaced
    )
    chart = frags["paradigms"][0]
    shown = re.findall(r'text-anchor="end">([^<]+)</text>', chart)
    assert sorted(s.replace("&amp;", "&") for s in shown) == sorted(PARADIGMS)
    key = re.search(
        r'<ul class="corpus-key"[^>]*>(.*?)</ul>', frags["tokens"][0]
    ).group(1)
    assert sorted(re.findall(r"<b>([^<]+)</b>", key.replace("&amp;", "&"))) == sorted(
        PARADIGMS
    )
    assert frags["paradigms"][1].startswith("10 paradigms;")


def test_committed_electrodes_cover_the_buckets():
    """Every channel of the store is drawn or listed as placed from its dataset's own coordinates (the 12 names the
    bank lacks, ds002680's and the CB1/CB2 it shares with ds003690); the BioSemi-256 template names render.
    """
    from plot_corpus.electrodes import check_coverage, unplaced_note

    _, buckets, els, unplaced, _ = committed()
    check_coverage(els, buckets, unplaced)
    assert len(unplaced) == 12 and {d for u in unplaced for d in u["datasets"]} == {
        "ds002680",
        "ds003690",
    }
    assert unplaced_note(unplaced).startswith(
        " 12 electrodes of two datasets were placed"
    )
    assert sum(n.startswith("biosemi256_") for e in els for n in e["names"]) == 256
    assert all(set(e) == {"names", "xyz", "hours", "datasets", "buckets"} for e in els)


def test_nothing_names_an_unreleased_store():
    """One release: no v1 in the data files, their names and columns, the RST pages, the fragments or the numbers."""
    assert not [p.name for p in DATA.iterdir() if "v1" in p.name]
    manifest = json.loads((DATA / "MANIFEST.json").read_text())
    assert sorted(manifest["files"]) == sorted(
        ["atlas.csv", "eegdash-corpus-reve-v0-channels.csv", "eegdash-corpus-reve-v0-recordings.csv",
         "eegdash-corpus-demographics.csv", "eegdash-corpus-reve-v0.csv", "electrodes.json"]
    )  # fmt: skip
    texts = {p.name: p.read_text() for p in DATA.iterdir() if p.is_file()}
    texts |= {f"rst/{p.name}": p.read_text() for p in RST.glob("*.rst")}
    rows, buckets, electrodes, unplaced, recordings = committed()
    frags = build_fragments(
        rows, buckets, electrodes, "x", recordings, unplaced=unplaced
    )
    texts |= {f"fragment/{k}": body + cap for k, (body, cap) in frags.items()}
    texts["numbers"] = json.dumps(numbers(rows, buckets, electrodes, "x", recordings))
    hits = [
        f"{name}: {m.group(0)!r}" for name, t in texts.items() for m in V1.finditer(t)
    ]
    assert hits == []


def test_no_date_or_note_is_published():
    """The published data, the fragments and the numbers carry no date of the work and no internal note; the one date
    is the manifest's sync date (``synced``, the pages' "as of"), exempt by name.
    """
    texts = {
        p.name: p.read_text()
        for p in DATA.iterdir()
        if p.is_file() and p.name != "MANIFEST.json"
    }
    manifest = json.loads((DATA / "MANIFEST.json").read_text())
    texts["MANIFEST.json"] = json.dumps(
        {k: v for k, v in manifest.items() if k != "synced"}
    )
    rows, buckets, electrodes, unplaced, recordings = committed()
    frags = build_fragments(
        rows, buckets, electrodes, "x", recordings, unplaced=unplaced
    )
    texts |= {f"fragment/{k}": body + cap for k, (body, cap) in frags.items()}
    nums = numbers(rows, buckets, electrodes, "synced-date", recordings)
    texts["numbers"] = json.dumps(nums)
    assert [
        f"{n}: {m.group(0)}" for n, t in texts.items() for m in re.finditer(DATE, t)
    ] == []
    header = (DATA / "atlas.csv").read_text().splitlines()[0].split(",")
    assert "note" not in header and "in_v1" not in header and "reason" in header
    assert "Note" not in frags["table-all"][0] and "Note" not in frags["table-v0"][0]


def test_reason_on_exactly_the_fifteen_rows_out_of_the_corpus():
    rows = committed()[0]
    with_reason = [r["dataset_id"] for r in rows if r["reason"]]
    assert len(with_reason) == 15 and all(
        r["status"] != CONVERTED for r in rows if r["reason"]
    )
    assert all(r["reason"] for r in rows if r["status"] != CONVERTED)
    assert collections.Counter(r["reason"] for r in rows if r["reason"]) == {
        "No Derivatives licence (CC-BY-NC-ND-4.0)": 5,
        "No Derivatives licence (CC-BY-ND-4.0)": 1,
        "no licence stated": 2,
        "gated (application): redistribution forbidden": 2,
        "gated (registration): redistribution forbidden": 1,
        "gated (competition): redistribution forbidden": 1,
        "held out for evaluation (an OpenEEGBench test task)": 1,
        "an fMRI accession with no EEG": 1,
        "a release-card entry that names no dataset": 1,
    }


def test_five_pages_and_their_links():
    """Introduction, the reve-v0 and reve-full-v0 pages and the pretraining tutorial under the landing page; no page
    links a removed one (Coverage, whose table moved into the Introduction; the v0 page, now a redirect).
    """
    assert sorted(p.stem for p in RST.glob("*.rst")) == sorted(PAGES)
    index = (RST / "index.rst").read_text()
    toc = re.search(r"\.\. toctree::\n(?:\s+:\w+:.*\n)*\n((?:\s+.+\n?)+)", index).group(
        1
    )
    assert [line.strip() for line in toc.strip().splitlines()] == [
        "Introduction <introduction>", "reve-v0 Corpus (Public) <reve_v0>",
        "reve-full-v0 Corpus (Public + Private) <reve_full_v0>", "Pretraining REVE <pretraining_reve>"]  # fmt: skip
    assert re.findall(r":link: (\w+)", index) == [
        "introduction",
        "reve_v0",
        "reve_full_v0",
        "pretraining_reve",
    ]
    assert ".. grid:: 1 1 2 2" in index
    # the landing page: one link bar with four links
    assert re.findall(r'<nav class="corpus-[\w-]+"', index) == [
        '<nav class="corpus-pills"'
    ]
    assert re.findall(r'<a (?:class="[^"]+" )?href="([^"]+)">([^<]+)</a>', index.split("</nav>")[0]) == [
        ("reve_v0.html#corpus-download", "Download the corpus"), ("https://arxiv.org/abs/2611.06356", "Paper"),
        ("https://github.com/eegdash/eegdash-corpus", "Code"), ("#cite", "Cite")]  # fmt: skip
    # the share links close the landing page, after Cite; the Introduction has none
    assert index.index("\nCite\n====") < index.index('class="corpus-share"')
    assert "corpus-share" not in (RST / "introduction.rst").read_text()
    # its quick start is copied from the reve-v0 page: every code line is there as written
    reve = (RST / "reve_v0.rst").read_text()
    blocks = re.findall(
        r"^( *)\.\. code-block:: (?:bash|python)\n\n((?:(?:\1 +.*)?\n)+)", index, re.M
    )
    # a line left commented out (the whole store) is the page's line behind "# "
    lines = [
        ln.strip().removeprefix("# ")
        for _, b in blocks
        for ln in b.splitlines()
        if ln.strip()
    ]
    assert (
        "# corpus.download_zarr(accept_licences=True)" in index
        and len(blocks) == 2
        and all(ln in reve for ln in lines)
    ), [ln for ln in lines if ln not in reve]
    sources = list((DOCS / "source").rglob("*.rst")) + [DOCS / "source" / "conf.py"]
    stale = [str(p) for p in sources if re.search(r"corpus/(v0|v1|progress|coverage)\b|<(v0|progress|coverage)>|"
                                                     r"corpus-(progress|coverage)|`corpus-v0`|corpus-v1|:link: v0\n",
                                                     p.read_text(encoding="utf-8"))]  # fmt: skip
    assert stale == []
    assert (
        "\n.. _the-converted-store:\n" in reve
    )  # the old page's anchor, which the redirect keeps
    redirect = (DOCS / "source/_extra/corpus/v0.html").read_text()
    assert (
        'url=reve_v0.html"' in redirect
        and 'location.replace("reve_v0.html" + location.hash)' in redirect
    )


def test_one_release_named_and_no_hub_download():
    """The pages name the paper's corpus once, in the landing page's note, download nothing from Hugging Face or
    with a checksum tool (every download goes through EEGDash) and quote one size of reve-v0.
    """
    texts = {p.stem: p.read_text() for p in RST.glob("*.rst")}
    assert {
        k: t.count("eegdash-corpus-v0")
        for k, t in texts.items()
        if "eegdash-corpus-v0" in t
    } == {"index": 1}
    note = texts["index"].split("\n.. note::\n")[1].split("\nKey Takeaways\n")[0]
    assert (
        "``eegdash-corpus-v0``" in note
        and "Zhou2016" in note
        and "The paper's results, on that corpus, stand" in note
        and ":ref:`corpus-pretraining-reve`" in note
    )
    for word in (
        "huggingface",
        "hugging face",
        "hf download",
        "hf auth",
        "sha256sum",
        "hf_corpus",
    ):
        assert not [k for k, t in texts.items() if word in t.lower()], word
    # one size figure outside reve-full-v0, the download's (|v0_download|); reve-full-v0's header quotes its own
    # total and the 11 datasets' share, the table's GB totals in TB
    tb = lambda t: {m for m in re.findall(r"\d+\.\d+ TB", t)}  # noqa: E731
    assert set().union(*(tb(t) for k, t in texts.items() if k != "reve_full_v0")) == {
        numbers([], [], [], "x")["v0_download"]
    }
    full = texts["reve_full_v0"]
    assert (
        tb(full) == {"6.62 TB", "2.87 TB"}
        and '"**2,869.09**"' in full
        and '"**6,620.78**"' in full
    )


def test_one_install_pin_and_the_guarded_normalisation():
    """Every install line names the same EEGDash commit, and the normalisation appears only guarded (a zero standard
    deviation must not divide).
    """
    texts = [p.read_text() for p in RST.glob("*.rst")]
    pins = {
        m
        for t in texts
        for m in re.findall(r"git\+https://github\.com/eegdash/EEGDash\.git(@\w+)?", t)
    }
    assert pins == {f"@{PIN}"}
    norm = [m for t in texts for m in re.findall(r"np\.clip\(.*?, -15, 15\)", t)]
    assert norm and set(norm) == {GUARDED}
    assert not [t for t in texts if re.search(r"/ sd[,)]", t)]


def test_pretraining_page():
    """The tutorial is three numbered steps around the code repository's two scripts, in one environment, and a fourth
    section with the baseline's run time and scores and the paper's means; it downloads through EEGDash, trains with
    braindecode and EEGDash (no reve_eeg), names no cluster, and the reve-v0 page points to it.
    """
    page = (RST / "pretraining_reve.rst").read_text()
    assert "\n.. _corpus-pretraining-reve:\n" in page and CODE_URL in page
    steps = re.findall(r"\n(\d)\. (.+)\n=+\n", page)
    assert steps == [
        ("1", "Install"),
        ("2", "Download the corpus"),
        ("3", "Pretrain REVE"),
        ("4", "What you get"),
        ("5", "Settings of the scripts"),
    ]
    install = page.split("\n1. Install\n")[1].split("\n2. Download the corpus\n")[0]
    for line in (
        "git clone https://github.com/eegdash/eegdash-corpus.git",
        "python3.11 -m venv ../reve-env",
        "pip install -r requirements-training.txt --extra-index-url https://download.pytorch.org/whl/cu126",
    ):
        assert line in install, line
    download = page.split("\n2. Download the corpus\n")[1].split(
        "\n3. Pretrain REVE\n"
    )[0]
    for line in (
        "bash download.sh /data",
        "ACCEPT_LICENCES=1 bash download.sh /data",
        'corpus = EEGDashCorpus.from_server("eegdash-corpus-reve-v0")',
    ):
        assert line in download, line
    assert "venv" not in download  # one environment downloads and trains
    for line in (
        "DATA=/data/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr CKPT=/ckpt/reve-base-reve-v0 bash pretrain.sh",
        "-m training.train --config configs/reve-base.yaml",
        "NNODES=4 NODE_RANK=0 MAIN_HOST=node01",
        "- ``NNODES``:",
        "- ``NODE_RANK``:",
        "- ``MAIN_HOST``:",
    ):
        assert line in page, line
    assert not re.search(r"reve_eeg|apply_patches|reve-eeg-route|\btrain\.sh", page)
    results = page.split("\n4. What you get\n")[1].split(
        "\n5. Settings of the scripts\n"
    )[0]
    settings = page.split("\n5. Settings of the scripts\n")[1]
    for name in (
        "ACCEPT_LICENCES",
        "VERIFY",
        "JOBS",
        "DATA",
        "CKPT",
        "SEED",
        "GPUS",
        "NNODES",
        "NODE_RANK",
        "MAIN_HOST",
        "trainer.epochs",
        "optimizer.lr",
        "optimizer.betas",
        "data.tokens",
        "data.num_workers",
        "trainer.mixed_precision",
        "data.exclude",
        "data.datasets",
        "trainer.encoder_every",
        "trainer.keep_states",
    ):  # every setting of the two scripts, and the training settings most often changed
        assert f"\n   ``{name}``, " in settings, name
    # the two score grids (linear probe, fine-tuning): the means they compute are the ones the stat strip prints
    grids = re.findall(
        r"\.\. corpus-component:: score-grid\n.*\n\n   task, .*\n((?:   .+\n)+)",
        results,
    )
    means = [tuple(round(sum(c) / len(c), 3) for c in zip(*[map(float, r.split(", ")[1:]) for r in g.splitlines()]))
             for g in grids]  # fmt: skip
    assert means == [(0.333, 0.354), (0.325, 0.275)]
    assert "0.354, linear probe" in page and "0.275, full fine-tuning" in page
    for line in (
        "encoder.pth",
        "loss.csv",
        "REVE.from_pretrained",
        "averaged 0.331 with a linear probe and 0.273",
        "one pretraining seed",
        "CHB-MIT",
    ):
        assert line in results, line
    # the Slurm example is the repository's pretrain.sbatch (#581), named, not copied; nothing tied to one site
    assert (
        "sbatch pretrain.sbatch" in page
        and "srun" not in page
        and "scontrol" not in page
    )
    assert not re.search(r"--account|--partition|expanse|delta\b", page, re.I)
    assert ":ref:`corpus-pretraining-reve`" in (RST / "reve_v0.rst").read_text()


def test_every_rst_key_and_substitution_exists():
    rows, buckets, electrodes, unplaced, recordings = committed()
    traces = json.loads((DATA / "example_traces.json").read_text())
    frags = build_fragments(
        rows, buckets, electrodes, "x", recordings, unplaced=unplaced, traces=traces
    )
    used = {
        k
        for p in RST.glob("*.rst")
        for k in re.findall(r"^\s*\.\. corpus-figure:: (\S+)", p.read_text(), re.M)
    }
    assert used == set(frags), (
        sorted(used - set(frags)),
        sorted(set(frags) - used),
    )  # every view is on a page
    keys = re.findall(
        r"^\s*\.\. corpus-figure:: (\S+)", (RST / "reve_v0.rst").read_text(), re.M
    )
    assert keys.index("scatter") < keys.index("lengths") < keys.index("table-v0")
    intro = re.findall(
        r"^\.\. corpus-figure:: (\S+)", (RST / "introduction.rst").read_text(), re.M
    )
    assert intro[-2:] == [
        "licences",
        "table-all",
    ]  # the table of every dataset follows the licences
    assert not {"status", "flow"} & set(frags)
    # no page links the removed Coverage page ("electrode coverage" on the reve-v0 page is prose, not a link)
    links = (
        r"<coverage>|:link: coverage|:doc:`[^`]*coverage|corpus-coverage|coverage\.rst"
    )
    assert [p.name for p in RST.glob("*.rst") if re.search(links, p.read_text())] == []
    known = set(numbers(rows, buckets, electrodes, "x", recordings))
    # every file a page offers with :download: from the generated folder is one the build writes
    targets = {t for p in RST.glob("*.rst")
               for t in re.findall(r":download:`[^`<]*</_static/corpus_generated/([^>]+)>`", p.read_text())}  # fmt: skip
    assert targets == {TABLE}
    subs = {
        s for p in RST.glob("*.rst") for s in re.findall(r"\|(\w+)\|", p.read_text())
    }
    assert subs <= known, sorted(subs - known)
    assert {
        "universe",
        "excluded_prose",
        "montage_rows",
        "not_redistributable",
        "v0_licences",
        "v0_files_sha256",
    } <= subs


def test_download_section():
    """The reve-v0 page's download: the corpus table, one install line, no account, the licence step, a small first
    try with its size, the whole store, the hash check and the file list's SHA-256, then the load example, the
    Dataset and the raw download with the corpus object; the introduction carries the ways in short.
    """
    sources = {
        p.name: p.read_text()
        for p in RST.rglob("*")
        if p.suffix in (".rst", ".inc", ".txt")
    }
    assert sum(t.count("PLACEHOLDER") for t in sources.values()) == 0
    reve = sources["reve_v0.rst"]
    section = reve.split("\n2. Download\n===========\n")[1].split("\n3. Load\n")[0]
    for line in (
        TABLE_LINK,
        f'pip install "eegdash @ git+https://github.com/eegdash/EEGDash.git@{PIN}"',
        "Python 3.11 or newer",
        ":ref:`installation`",
        "No account",
        "``accept_licences=True``",
        "LicenceTermsNotAccepted",
        'corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")',
        'files = corpus.zarr_file_list(datasets=["nm000138"])',
        "print(len(files.files), files.total_bytes)        # 16 49441492",
        'corpus.download_zarr(datasets=["nm000138"], accept_licences=True)',
        "corpus.download_zarr(accept_licences=True)                          # everything, 3.75 TB",
        'corpus.download_zarr(verify="hash", accept_licences=True)',
        "python -m eegdash.corpus download-zarr eegdash-corpus-reve-v0 --cache-dir eegdash-cache "
        "--datasets nm000138 --accept-licences",
        "--licence-tier commercial --accept-licences",
        "|v0_download| in |v0_files| files",
        "|v0_files_sha256|",
        ":ref:`corpus-pretraining-reve`",
    ):
        assert line in section, line
    assert "44 MB" in section and section.index("A first try") < section.index(
        "The whole store"
    )
    assert (
        reve.index("\n3. Load\n")
        < reve.index("\n4. Your own model\n")
        < reve.index("\n5. The raw datasets\n")
    )
    raw = reve.split("\n5. The raw datasets\n")[1].split("\n6. Electrode coverage\n")[0]
    for line in (
        "python -m eegdash.corpus plan eegdash-corpus-reve-v0.csv --cache-dir eegdash-cache",
        "--n-jobs 16 --n-datasets 4 --time-budget 21600",
        "python -m eegdash.corpus verify eegdash-corpus-reve-v0.csv --cache-dir eegdash-cache --level hash",
        "python -m eegdash.corpus status eegdash-corpus-reve-v0.csv --cache-dir eegdash-cache",
        'corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")',
    ):
        assert line in raw, line
    load = reve.split("\n3. Load\n")[1].split("\n4. Your own model\n")[0]
    assert "mean and standard deviation of the whole processed recording" in load
    assert "eegdash-corpus-reve-v0-files.csv>`__" in section
    intro = (
        sources["introduction.rst"]
        .split("\n5. How to get it\n================\n")[1]
        .split("\n=====")[0]
    )
    for line in (
        f'pip install "eegdash @ git+https://github.com/eegdash/EEGDash.git@{PIN}"',
        "from eegdash import EEGDashCorpus",
        'corpus = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir="eegdash-cache")',
        'corpus.download_zarr(datasets=["nm000138"], accept_licences=True)',
        'EEGDashDataset(dataset="nm000138", cache_dir="eegdash-cache")',
        ":ref:`corpus-download`",
        ":ref:`corpus-reve-full-v0`",
    ):
        assert line in intro, line
    assert CODE_URL in sources["introduction.rst"]
    assert ".. _corpus-download:" in reve and ".. _corpus-raw:" in reve


def _blocks(section: str) -> list[str]:
    """The python code blocks of an RST section, dedented."""
    import textwrap

    found = re.findall(
        r"^\.\. code-block:: python\n\n((?:(?: {3}.*)?\n)+)", section, re.M
    )
    return [textwrap.dedent(b) for b in found]


def test_load_and_dataset_examples_run_on_a_store(tmp_path, monkeypatch):
    """The reve-v0 page's Load and Your own model blocks, run as written on a two-sample store of nm000138 whose
    signal is constant (a standard deviation of 0): every value is finite and 0, where the unguarded division gives
    NaN; ``meta.dataset()``'s batch is (N, C, 2000) float32 with (N, C, 3) positions, its raw read the stored
    values and its metadata the sample's dataset, bucket, session, row and file.
    """
    pytest.importorskip("torch")
    pytest.importorskip("zarr")
    import numpy as np

    from eegdash.corpus_convert import WINDOW, Bank, Prepared, ZarrGroupWriter
    from eegdash.corpus_merge import merge_parts

    names = ["Cz", "Pz"]
    bank = Bank(names, np.array([[0, 0, 0.1], [0, -0.05, 0.09]], "float32"))
    writer = ZarrGroupWriter(tmp_path / "part", "nm000138", bank, compress=False)
    signal = np.full((2 * WINDOW + 1, 2), 7.0, dtype="<f4")
    writer.append(
        Prepared(signal, names, [], 200.0, positions=bank.positions(names)), "x", {}
    )
    writer.finalize({})
    name = "eegdash-corpus-reve-v0"
    merge_parts([tmp_path / "part"], tmp_path / "eegdash-cache", name, link="copy",
                licences={"nm000138": "CC-BY-SA-4.0"})  # fmt: skip
    monkeypatch.chdir(tmp_path)
    reve = (RST / "reve_v0.rst").read_text()
    first = _blocks(reve.split("\n2. Download\n")[1].split("\n3. Load\n")[0])[0]
    setup = "\n".join(
        ln for ln in first.splitlines() if "import" in ln or ln.startswith("corpus = ")
    )
    load = _blocks(reve.split("\n3. Load\n")[1].split("\n4. Your own model\n")[0])
    model = _blocks(
        reve.split("\n4. Your own model\n")[1].split("\n5. The raw datasets\n")[0]
    )
    assert len(load) == len(model) == 1
    ns: dict = {}
    exec(setup + "\n" + load[0], ns)  # noqa: S102 (the page's own code)
    assert (
        ns["z"].shape == (2000, 2) and np.isfinite(ns["z"]).all() and not ns["z"].any()
    )
    with np.errstate(invalid="ignore"):
        assert np.isnan(
            (ns["x"] - ns["mean"]) / ns["sd"]
        ).all()  # what the guard prevents
    assert ns["cc0"] == [] and ns["pos"].shape == (2, 3)
    exec(model[0], ns)  # noqa: S102
    batch, positions = ns["x"], ns["pos"]
    assert tuple(batch.shape) == (2, 2, 2000) and str(batch.dtype) == "torch.float32"
    assert (
        tuple(positions.shape) == (2, 2, 3)
        and not batch.isnan().any()
        and not batch.any()
    )
    raw, info = ns["raw"], ns["info"]
    assert raw.normalize is False and len(raw) == 2
    assert not raw[0][0].any()  # the flat channel stored as zeros
    assert info == dict(
        dataset="nm000138", bucket=ns["bucket"], session=0, row=0, file="x", length=2000
    )  # a version-1 store: every window full
    assert ns["data"].n_chans.tolist() == [2, 2]


def test_reve_full_v0_table_adds_up():
    """The holder's page: 11 datasets in the corpus's order, their first buckets follow reve-v0's and each other, and
    the totals are the rows' sums, and with reve-v0 the full corpus's 1,190 buckets and 25,965,416 samples; no gated
    file, subject or session name is printed.
    """
    page = (RST / "reve_full_v0.rst").read_text()
    table = page.split(".. corpus-component:: table")[1].split("\n\n", 2)[1]
    head, *rows = [[c.strip().strip('"*`') for c in re.split(r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)", ln)]
                   for ln in table.strip().splitlines()]  # fmt: skip
    assert head[5:8] == ["BIDS files", "BIDS GB", "corpus GB"]
    data, totals = rows[:-2], rows[-2:]
    n = lambda c: int(c.replace(",", ""))  # noqa: E731
    assert [r[0] for r in data] == ["nm000118", "nm000135", "nm000140", "nm000144", "nm000169", "nm000188",
                                    "nm000189", "nm000231", "tdbrain-3.1", "tueg-2.0.1", "icare-2.0"]  # fmt: skip
    first = [n(r[1]) for r in data]
    assert first[0] == 758 and all(
        a + n(r[2]) == b for a, r, b in zip(first, data, first[1:])
    )
    assert n(totals[0][2]) == sum(n(r[2]) for r in data) == 432
    assert n(totals[0][4]) == sum(n(r[4]) for r in data) == 20_999_028
    assert (
        (n(totals[1][2]), n(totals[1][4]))
        == (758 + 432, 4_966_388 + 20_999_028)
        == (1_190, 25_965_416)
    )
    assert (
        "gated.csv" in page
        and "--base eegdash-cache/eegdash-corpus-reve-v0/eegdash-corpus-reve-v0.zarr"
        in page
    )
    assert not re.search(r"sub-|ses-|\.edf|\.bdf", page)
    assert (
        "HMS, the fourth\ngated dataset, is not converted" in page
        and "earlier-conversion figures" in page
    )
    assert (
        "ln -s $TDBRAIN_SRC $C/tdbrain-3.1" in page
        and "TUEG_SRC=" in page
        and "ICARE_SRC=" in page
    )


def test_scan_catches_internal_dated_and_unreleased_text():
    patterns = sync_data.DENY + sync_data.PUBLIC
    hits = sync_data.scan(
        {
            "a.csv": "ok\n$PROJECT/raw\n/home/someone/x\nme@example.org\na (V3) agreement, year 2021"
        },
        patterns,
    )
    assert len(hits) == 3
    hits = sync_data.scan(
        {
            "a.csv": "in eegdash-corpus-v1\nreve-public-nc\nfound 2026-10-09\ndevelopment (HBN)\nNEMAR v1.0.2"
        },
        patterns,
    )
    assert len(hits) == 5


def test_public_table_drops_the_note(rows):
    """The published corpus table keeps the source's columns in order, without the dated ``note`` and
    ``catalogue_snapshot``, and with one converted status.
    """
    import csv
    import io

    table = [dict(r, catalogue_snapshot="2026-11-18") for r in table_rows(rows)]
    table[0]["status"] = "Ingested and Converted (v0)"
    src = io.StringIO()
    w = csv.DictWriter(src, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    text = sync_data.public_table(src.getvalue())
    out = list(csv.DictReader(io.StringIO(text)))
    assert list(out[0]) == [
        c for c in table[0] if c not in ("note", "catalogue_snapshot")
    ]
    assert {r["status"] for r in out} == {CONVERTED}
    assert [r["dataset_id"] for r in out] == ["ds000001", "ds000002"] and not re.search(
        DATE, text
    )


def test_public_atlas_derives_reason_and_drops_note(rows):
    """The published atlas.csv has a derived ``reason`` in place of the internal ``note``, and no ``in_v1``."""
    import csv
    import io

    from .conftest import source_rows

    srows = source_rows(rows)
    srows[0]["status"] = (
        "Ingested and Converted (v0)"  # the source's label for the datasets of the paper's corpus
    )
    src = io.StringIO()
    w = csv.DictWriter(src, fieldnames=list(srows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(srows)
    text = sync_data.public_atlas(src.getvalue())
    out = list(csv.DictReader(io.StringIO(text)))
    assert [r["status"] for r in out] == [r["status"] for r in rows]
    assert (
        "note" not in out[0]
        and "in_v1" not in out[0]
        and list(out[0])[-2:] == ["reason", "link"]
    )
    assert [r["reason"] for r in out] == [r["reason"] for r in rows]
    assert not re.search(DATE, text)
    gated = dict(out[4], note="gated (competition): rules forbid it")
    assert (
        sync_data.derive_reason(gated)
        == "gated (competition): redistribution forbidden"
    )
    for note, words in (
        (
            "excluded from the corpus: OpenEEGBench test task (PhysioNet MI)",
            "held out for evaluation (an OpenEEGBench test task)",
        ),
        ("excluded from the corpus: fMRI, no EEG", "an fMRI accession with no EEG"),
        (
            "excluded from the corpus: names no dataset",
            "a release-card entry that names no dataset",
        ),
    ):
        assert sync_data.derive_reason(dict(out[5], note=note)) == words  # fmt: skip
    assert (
        sync_data.derive_reason(dict(out[2], licence="CC-BY-ND-4.0"))
        == "No Derivatives licence (CC-BY-ND-4.0)"
    )
    assert (
        sync_data.derive_reason(dict(out[2], licence="Custom"))
        == "licence Custom forbids a converted copy"
    )


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def source(tmp_path, rows, buckets, bank):
    """A throwaway source repository laid out as the real one."""
    src = tmp_path / "src"
    (src / sync_data.ATLAS).mkdir(parents=True)
    srows = source_rows(rows)
    write_csv(src / sync_data.SOURCES["atlas.csv"], srows, list(srows[0]))
    write_csv(
        src / sync_data.SOURCES["eegdash-corpus-reve-v0-channels.csv"],
        buckets,
        list(buckets[0]),
    )
    (src / sync_data.BANK).write_text(json.dumps(bank))
    write_csv(
        src / sync_data.SOURCES[TABLE],
        table_rows(rows),
        list(table_rows(rows)[0]),
    )
    _git(src, "init", "-q")
    _git(src, "add", ".")
    _git(
        src, "-c", "user.name=Ada Tester", "-c", "user.email=t@t", "commit", "-qm", "x"
    )
    return src


def test_sync_copies_scans_and_refuses_dirty(source, tmp_path):
    out = tmp_path / "data"
    m = sync_data.sync(
        source, out, allow_dirty=False, synced="2026-01-02", extra_deny=[]
    )
    assert (
        m["files"]["atlas.csv"]["rows"] == 6
        and m["files"]["electrodes.json"]["rows"] == 5
    )
    assert m["files"][TABLE] == {"source": "eegdash-corpus/eegdash-corpus-reve-v0.csv", "rows": 2,
                                 "sha256": sync_data.sha256(out / TABLE)}  # fmt: skip
    assert (
        "note" not in (out / TABLE).read_text().splitlines()[0]
    )  # the dated note is dropped, the scan passes
    assert sync_data.check(out) == []
    atlas = source / sync_data.SOURCES["atlas.csv"]
    atlas.write_text(atlas.read_text().replace("Dataset ds000001", "Dataset by Tester"))
    with pytest.raises(SystemExit, match="uncommitted"):
        sync_data.sync(
            source, out, allow_dirty=False, synced="2026-01-02", extra_deny=[]
        )
    with pytest.raises(
        SystemExit, match="Tester"
    ):  # an author name of the source repository
        sync_data.sync(
            source, out, allow_dirty=True, synced="2026-01-02", extra_deny=[]
        )
    atlas.write_text(
        atlas.read_text().replace("Dataset by Tester", "Dataset in reve-public-nc")
    )
    with pytest.raises(SystemExit, match="reve-public-nc"):
        sync_data.sync(
            source, out, allow_dirty=True, synced="2026-01-02", extra_deny=[]
        )


def test_sync_copies_optional_tables_when_present(source, tmp_path, recordings):
    write_csv(
        source / sync_data.SOURCES["eegdash-corpus-reve-v0-recordings.csv"],
        recordings,
        RECORDING_COLUMNS,
    )
    _git(source, "add", ".")
    _git(
        source,
        "-c",
        "user.name=Ada Tester",
        "-c",
        "user.email=t@t",
        "commit",
        "-qm",
        "y",
    )
    out = tmp_path / "data"
    m = sync_data.sync(
        source, out, allow_dirty=False, synced="2026-01-02", extra_deny=[]
    )
    assert m["files"]["eegdash-corpus-reve-v0-recordings.csv"]["rows"] == 2
    assert (
        "eegdash-corpus-demographics.csv" not in m["files"]
    )  # absent in the source: skipped
    assert sync_data.check(out) == []


def test_every_data_file_is_tracked_by_git():
    """The pages are built from docs/plot_corpus/data in CI: a file on disk that git ignores (the repository has
    blanket data/ and *.json rules) passes every other test locally and fails the build on GitHub.
    """
    try:
        tracked = subprocess.run(
            ["git", "-C", str(DATA), "ls-files", "--", "."],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("not a git checkout")
    on_disk = sorted(p.name for p in DATA.iterdir() if p.is_file())
    assert sorted(Path(t).name for t in tracked) == on_disk


def test_3d_script_on_the_reve_v0_page_only():
    text = (DOCS / "source/_extensions/corpus_figure.py").read_text()
    assert 'if pagename == "corpus/reve_v0":' in text and "corpus/v1" not in text
    assert REPO_ROOT.is_dir()
