"""The charts of the corpus pages. Each returns ``(html, caption)``; the caption is computed from the same rows.

Every chart takes the rows it shows (``rows`` already filtered to v0 or the
universe).
"""

from __future__ import annotations

import html
import math
import re

from .data import (
    BLOCKED,
    CONVERTED,
    EXCLUDED,
    GATED,
    MONTAGE_MIN,
    SHORT,
    SLUGS,
    STATUSES,
    STORE,
    TENTEN,
    WORDS,
    by_id,
    electrode_sets,
    fnum,
    hours_of,
    kpis,
    label_of,
    montage_names,
    name_of,
    status_summary,
    v0_rows,
)  # fmt: skip
from .electrodes import view
from .layout import sankey_flows, sankey_layout, squarify
from .svg import (
    LEFT,
    PITCH,
    axis_strip,
    dataset_bars,
    fill,
    grid_lines,
    hbars_svg,
    hscroll_frame,
    log_ticks,
    range_marks,
    range_rows,
    scroll_frame,
    svg_open,
    tick_text,
    value_axis,
)  # fmt: skip

e = html.escape
CHANNEL_BANDS = [(1, 16), (17, 32), (33, 64), (65, 128), (129, None)]
SUBJECT_BANDS = [(1, 10), (11, 30), (31, 100), (101, 300), (301, None)]


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.0f} %" if b else "0 %"


def median(vals: list[float]) -> float:
    s = sorted(vals)
    return s[len(s) // 2] if s else 0.0


# ------------------------------------------------------------------------------------------------------- numbers


def kpi_html(boxes: list[tuple[str, str, str | None]]) -> str:
    """KPI boxes: (number, label, status or None); a status box carries the status colour on its edge."""
    out = []
    for b, s, st in boxes:
        cls = f" corpus-bd-{SLUGS[st]}" if st else ""
        out.append(
            f'<div class="corpus-kpi{cls}"><b>{e(b)}</b><span>{e(s)}</span></div>'
        )
    return '<div class="corpus-kpis">' + "".join(out) + "</div>"


def kpis_universe(rows: list[dict[str, str]]) -> tuple[str, str]:
    """The corpus in numbers, over every dataset tracked (REVE's paper and its release card): what v0 holds, then
    what cannot be redistributed and what is excluded.
    """
    k = kpis(rows)
    boxes = [
        (f"{k['v0_datasets']}", "datasets converted and released (v0)", CONVERTED),
        (f"{k['v0_hours']:,.0f}", "hours (v0)", CONVERTED),
        (f"{k['v0_subjects']:,}", "subjects (v0)", CONVERTED),
        (f"{k[BLOCKED]}", "blocked (No Derivatives or no licence)", BLOCKED),
        (f"{k[GATED]}", "gated (distribution forbidden)", GATED),
        (f"{k[EXCLUDED]}", "excluded", EXCLUDED),
        (f"{k['datasets']}", "datasets tracked (REVE's paper and release card)", None),
    ]
    return kpi_html(boxes), status_summary(rows)


def kpis_intro(rows: list[dict[str, str]]) -> tuple[str, str]:
    """The Introduction's row: what the release holds, in three numbers, against the datasets tracked; the landing
    page breaks the rest down by status and the v0 page measures the store.
    """
    k = kpis(rows)
    boxes = [
        (f"{k['v0_datasets']}", "datasets released (v0)", CONVERTED),
        (f"{k['v0_hours']:,.0f}", "hours", CONVERTED),
        (f"{k['v0_subjects']:,}", "subjects", CONVERTED),
        (f"{k['datasets']}", "datasets tracked", None),
    ]
    cap = (f"EEGDash Corpus v0: {k['v0_datasets']} datasets, {k['v0_hours']:,.0f} h from {k['v0_subjects']:,} subjects, "
           f"of the {k['datasets']} datasets tracked.")  # fmt: skip
    return kpi_html(boxes), cap


def store_kpis(
    rows: list[dict[str, str]],
    buckets: list[dict[str, str]],
    electrodes: list[dict],
) -> tuple[str, str]:
    """The v0 store in numbers: ``rows`` are its datasets, ``buckets`` its channel sets."""
    rates = {round(fnum(r["native_sfreq"])) for r in rows if fnum(r["native_sfreq"])}
    paradigms = {r["paradigm"] for r in rows if r["paradigm"]}
    positions = sum(view(e)[0] > 0 for e in electrodes)
    hours, subjects = hours_of(rows), int(sum(fnum(r["n_subjects"]) or 0 for r in rows))
    boxes = [
        (f"{len(rows)}", "datasets", CONVERTED),
        (f"{hours:,.0f}", "hours", CONVERTED),
        (f"{subjects:,}", "subjects", None),
        (f"{int(sum(fnum(r['n_sessions']) or 0 for r in rows)):,}", "sessions", None),
        (f"{len(buckets):,}", "channel sets (buckets)", None),
        (f"{positions}", "electrode positions", None),
        (f"{len(rates)}", "native sampling rates", None),
        (f"{len(paradigms)}", "paradigms", None),
    ]
    cap = (f"Measured in the converted Zarr store: {len(rows)} datasets, {hours:,.0f} h from {subjects:,} subjects, "
           f"in {len(buckets):,} channel sets.")  # fmt: skip
    return kpi_html(boxes), cap


def _mini_bars(pairs):
    """A card's mini chart: labelled bars on one shared scale, LAION takeaway style."""
    top = max([v for _, v in pairs] + [0]) or 1
    return (
        '<span class="corpus-tk-minis">'
        + "".join(
            f'<span class="corpus-tk-mini"><span class="corpus-tk-mini-n">{e(n)}</span>'
            f'<span class="corpus-tk-mini-t"><span class="corpus-bar-anim" style="width:{100 * v / top:.0f}%"></span></span>'
            f'<span class="corpus-tk-mini-v">{v:,.0f}</span></span>'
            for n, v in pairs
        )
        + "</span>"
    )


def takeaways(rows, buckets, electrodes) -> tuple[str, str]:
    """Key-takeaway cards for the landing page (LAION-style): one big number, one claim, one line, one mini bar.

    Every value comes from the rows, buckets and electrodes the page already measures; the dark card is the
    retraining check (``CHECKS`` in data.py, the one stated fact the tables do not carry).
    """
    k = kpis(rows)
    v0 = [r for r in rows if r["status"] == CONVERTED]
    positions = sum(view(e)[0] > 0 for e in electrodes)
    sessions = int(sum(fnum(r["n_sessions"]) or 0 for r in v0))
    total = max(k["datasets"], 1)
    seg = "".join(
        f'<span class="corpus-tk-seg corpus-bar-anim corpus-bg-{SLUGS[st]}" style="width:{100 * k[st] / total:.1f}%" '
        f'title="{e(SHORT[st])}: {k[st]}"></span>'
        for st in STATUSES
        if k[st]
    )

    short_para = {
        "memory & cognition": "memory",
        "development (rest & tasks)": "development",
        "perception & emotion": "perception",
        "BCI (MI & P300)": "BCI",
        "clinical routine EEG": "clinical",
        "resting & consciousness": "resting",
        "auditory & language": "auditory",
        "learning & reward": "learning",
    }
    by_paradigm: dict[str, float] = {}
    for r in v0:
        lab = short_para.get(r["paradigm"], (r["paradigm"] or "other").split(" ")[0])
        by_paradigm[lab] = by_paradigm.get(lab, 0) + (fnum(r["hours"]) or 0)
    bands: dict[str, int] = {}
    for b in buckets:
        n = fnum(b["n_chans"]) or 0
        lab = next(
            (
                f"{lo}-{hi}" if hi else f"{lo}+"
                for lo, hi in CHANNEL_BANDS
                if lo <= n <= (hi or 10**9)
            ),
            "other",
        )
        bands[lab] = bands.get(lab, 0) + 1
    cards = [
        (
            "The release",
            f"{k['v0_datasets']}",
            "",
            "public datasets, converted once",
            f"Of the {k['datasets']} datasets REVE's paper and release card name, {k['v0_datasets']} are in v0; "
            f"{k[BLOCKED] + k[GATED]} cannot be redistributed and {k[EXCLUDED]} are excluded, each with its reason.",
            f'<span class="corpus-tk-bar" role="img" aria-label="status mix of tracked datasets">{seg}</span>'
            + '<span class="corpus-tk-legend">'
            + "".join(
                f'<span><i class="corpus-bg-{SLUGS[st]}"></i>{k[st]} {e(SHORT[st].split(" (")[0])}</span>'
                for st in STATUSES
                if k[st]
            )
            + "</span>",
            "introduction",
        ),
        (
            "The store",
            f"{k['v0_hours']:,.0f}",
            "h",
            "of EEG, ready to train on",
            f"{sessions:,} sessions, {STORE['v0_samples']} samples of 10 s at 200 Hz in one Zarr store "
            f"({STORE['v0_size']}); no unpacking, no per-dataset collation.",
            _mini_bars(
                sorted(by_paradigm.items(), key=lambda p: -p[1])[:4]
                + [
                    (
                        "others",
                        sum(
                            v
                            for _, v in sorted(
                                by_paradigm.items(), key=lambda p: -p[1]
                            )[4:]
                        ),
                    )
                ]
            ),
            "v0",
        ),
        (
            "Checked by retraining",
            "0.331",
            "",
            "linear probe, REVE-Base retrained on the corpus",
            "Released weights: 0.333, on the same seven OpenEEGBench tasks "
            "(chance-adjusted balanced accuracy).",
            '<span class="corpus-tk-scores">'
            + "".join(
                f'<span class="corpus-tk-score"><span>{lab}</span>'
                f'<span class="corpus-tk-score-t"><span class="corpus-bar-anim" style="width:{v / 0.4 * 100:.0f}%"></span></span>'
                f"<b>{v:.3f}</b></span>"
                for lab, v in SCORES_LP.items()
            )
            + "</span>",
            "pretraining_reve",
        ),
    ]
    out = ['<div class="corpus-tk-grid">']
    for kick, big, unit, head, line, fig, href in cards:
        out.append(
            f'<a class="corpus-tk-card" href="{href}.html">'
            f'<span class="corpus-tk-top"><span class="corpus-tk-kick">{e(kick)}</span>'
            f'<span class="corpus-tk-go" aria-hidden="true">&rarr;</span></span>'
            f'<span class="corpus-tk-big">{e(big)}<small>{e(unit)}</small></span>'
            f'<span class="corpus-tk-head">{e(head)}</span>'
            f'<span class="corpus-tk-line">{e(line)}</span>'
            + (fig if fig else "")
            + "</a>"
        )
    out.append("</div>")
    cap = (f"EEGDash Corpus v0: {k['v0_datasets']} datasets, {k['v0_hours']:,.0f} h, {positions} electrode "
           f"positions in {len(buckets):,} channel sets, checked by retraining REVE.")  # fmt: skip
    return "".join(out), cap


def pipeline(rows, buckets) -> tuple[str, str]:
    """The build as one flow (Fetch, Convert, Merge, Train), each step with the count it passes on."""
    k = kpis(rows)
    steps = [
        (
            "Track",
            f"{k['datasets']} datasets",
            "REVE's paper + release card, each with licence and status",
        ),
        (
            "Fetch",
            "plan, download, verify",
            "EEGDashCorpus over OpenNeuro and NEMAR, checksummed cache",
        ),
        (
            "Convert",
            "200 Hz, 0.5-99.5 Hz, 10 s",
            "one recipe per recording; drops reported, never silent",
        ),
        (
            "Merge",
            f"{len(buckets):,} buckets",
            "ordered parts into one Zarr store with bucket and session CSVs",
        ),
        (
            "Train",
            "REVE from scratch",
            "the same store the tutorial pretrains on, 1 or 16 GPUs",
        ),
    ]
    items = "".join(
        f'<li class="corpus-flow-step"><span class="corpus-flow-n">{i}</span>'
        f'<span class="corpus-flow-t">{e(t)}</span><span class="corpus-flow-big">{e(b)}</span>'
        f'<span class="corpus-flow-s">{e(s)}</span></li>'
        for i, (t, b, s) in enumerate(steps, 1)
    )
    cap = (f"From {k['datasets']} tracked datasets to one Zarr store of {len(buckets):,} channel sets: "
           "EEGDash fetches and verifies, one recipe converts, EEGDash merges, REVE trains.")  # fmt: skip
    return f'<ol class="corpus-flow">{items}</ol>', cap


def _sankey_rib(x0, y0, h0, x1, y1, h1, cls):
    m = (x0 + x1) / 2
    return (
        f'<path class="{cls}" d="M{x0},{y0:.1f} C{m},{y0:.1f} {m},{y1:.1f} {x1},{y1:.1f} '
        f'L{x1},{y1 + h1:.1f} C{m},{y1 + h1:.1f} {m},{y0 + h0:.1f} {x0},{y0 + h0:.1f} Z"/>'
    )


def _sankey_node(x, name, big, sub, top, height):
    return (
        f'<text class="corpus-sf-nt" x="{x}" y="16">{e(name)}</text>'
        f'<text class="corpus-sf-nb" x="{x}" y="48">{e(big)}</text>'
        f'<text class="corpus-sf-ns" x="{x}" y="64">{e(sub)}</text>'
        f'<rect class="corpus-sf-node" x="{x}" y="{top:.0f}" width="6" height="{height:.0f}"/>'
    )


def dataset_flow(rows, buckets) -> tuple[str, str]:
    """Sankey-style dataset flow (LAION Image 2, adapted): archives on the left, stages with big counts,
    drops named below each stage, the status mix on the right. Widths share one scale (datasets tracked).
    """
    k = kpis(rows)
    total = max(k["datasets"], 1)
    archives: dict[str, int] = {}
    for r in rows:
        if r["status"] == CONVERTED:
            archives[r["archive"] or "other"] = (
                archives.get(r["archive"] or "other", 0) + 1
            )
    # a true ribbon Sankey (LAION pipeline-flow geometry): band thickness is the count, sinks leave downwards
    sc = 150.0 / total  # px per dataset, the tracked band is 150 px thick
    top, x_src, x_trk, x_fet, x_con, x_store = 78.0, 205, 350, 585, 815, 1015

    out_n = k[BLOCKED] + k[GATED] + k[EXCLUDED]
    sinks, sy = [], top + k["v0_datasets"] * sc
    for j, st in enumerate((BLOCKED, GATED, EXCLUDED)):
        h = max(k[st] * sc, 2.5)
        ey = 246 + j * 27
        sinks.append(
            _sankey_rib(
                x_trk,
                sy,
                h,
                x_trk + 120,
                ey,
                h,
                f"corpus-fill-{SLUGS[st]} corpus-sf-sink",
            )
        )
        sinks.append(
            f'<text class="corpus-sf-sinkt" x="{x_trk + 128}" y="{ey + h + 4:.0f}">-{k[st]} {e(SHORT[st])}</text>'
        )
        sy += h
    svg = (
        f'<svg class="corpus-sf-svg" viewBox="0 0 1120 330" role="img" aria-label="Dataset flow from tracked to converted">'
        f'<text class="corpus-sf-src-t" x="0" y="{top + 40:.0f}">REVE&#x27;s paper</text>'
        f'<text class="corpus-sf-src-v" x="0" y="{top + 58:.0f}">{k["paper"]} datasets</text>'
        f'<text class="corpus-sf-src-t" x="0" y="{top + 118:.0f}">release card only</text>'
        f'<text class="corpus-sf-src-v" x="0" y="{top + 136:.0f}">{k["card_only"]} more</text>'
        + _sankey_rib(
            x_src, top, k["paper"] * sc, x_trk, top, k["paper"] * sc, "corpus-sf-band"
        )
        + _sankey_rib(
            x_src,
            top + (k["paper"] + 2) * sc,
            max(k["card_only"] * sc, 3),
            x_trk,
            top + k["paper"] * sc,
            max(k["card_only"] * sc, 3),
            "corpus-sf-band",
        )
        + _sankey_rib(
            x_trk + 6, top, total * sc, x_fet, top, total * sc, "corpus-sf-band"
        )
        + _sankey_rib(
            x_fet + 6,
            top,
            k["v0_datasets"] * sc,
            x_con,
            top,
            k["v0_datasets"] * sc,
            "corpus-sf-band-o",
        )
        + _sankey_rib(
            x_con + 6,
            top,
            k["v0_datasets"] * sc,
            x_store - 60,
            top,
            k["v0_datasets"] * sc,
            "corpus-sf-band-o",
        )
        + f'<line class="corpus-sf-break" x1="{x_store - 52}" y1="{top + 10:.0f}" x2="{x_store - 8}" y2="{top + 10:.0f}"/>'
        + f'<text class="corpus-sf-ns" x="{x_store - 54}" y="{top + k["v0_datasets"] * sc + 18:.0f}">split into channel sets</text>'
        + "".join(sinks)
        + f'<text class="corpus-sf-step" x="{(x_trk + x_fet) // 2}" y="{top + 22:.0f}">fetch &amp; verify</text>'
        + f'<text class="corpus-sf-step" x="{(x_fet + x_con) // 2}" y="{top + 22:.0f}">convert, one recipe</text>'
        + _sankey_node(
            x_trk,
            "Tracked",
            f"{k['datasets']}",
            "paper + release card",
            top,
            total * sc,
        )
        + _sankey_node(
            x_fet,
            "Fetched + verified",
            f"{k['datasets']}",
            "EEGDash cache, checksummed",
            top,
            total * sc,
        )
        + _sankey_node(
            x_con,
            "Converted (v0)",
            f"{k['v0_datasets']}",
            f"{k['v0_hours']:,.0f} h, {STORE['v0_samples']} samples",
            top,
            total * sc,
        )
        + f'<text class="corpus-sf-nt" x="{x_store}" y="16">One Zarr store</text>'
        + f'<text class="corpus-sf-nb" x="{x_store}" y="48">{len(buckets):,}</text>'
        + f'<text class="corpus-sf-ns" x="{x_store}" y="64">buckets, merged parts</text>'
        + "</svg>"
    )
    mix = "".join(
        f'<li><i class="corpus-bg-{SLUGS[st]}"></i>{e(SHORT[st])}<b>{k[st]}</b></li>'
        for st in STATUSES
    )
    alt = "".join(
        f"<li><b>{n}</b><span>{v}</span></li>"
        for n, v in [
            ("Tracked", f"{k['datasets']}"),
            ("Fetched + verified", f"{k['datasets']}"),
            ("Converted (v0)", f"{k['v0_datasets']}"),
            (
                "not in v0",
                f"-{out_n} ({k[BLOCKED]} blocked, {k[GATED]} gated, {k[EXCLUDED]} excluded)",
            ),
            ("One Zarr store", f"{len(buckets):,} buckets"),
        ]
    )
    body = (
        f'<div class="corpus-sf"><div class="corpus-sf-wrap"><canvas class="corpus-sf-canvas" aria-hidden="true"></canvas>{svg}</div>'
        f'<ul class="corpus-sf-alt">{alt}</ul>'
        f'<ul class="corpus-sf-mix"><li class="corpus-sf-mix-h">Of the tracked datasets</li>{mix}</ul></div>'
    )
    arch_txt = ", ".join(
        f"{n} from {a}" for a, n in sorted(archives.items(), key=lambda kv: -kv[1])
    )
    cap = (f"{k['datasets']} datasets tracked from REVE's paper and its release card; {k['v0_datasets']} converted "
           f"({arch_txt}) into {len(buckets):,} buckets, {k[BLOCKED] + k[GATED]} not redistributable "
           f"and {k[EXCLUDED]} excluded.")  # fmt: skip
    return body, cap


def _arch_block(num, title, sub, tip):
    return (
        f'<div class="corpus-arch-block" data-tip="{e(tip)}" tabindex="0">'
        f'<span class="corpus-arch-n">{num:02d}</span>'
        f'<span class="corpus-arch-bt">{e(title)}</span><span class="corpus-arch-bs">{e(sub)}</span>'
        f'<span class="corpus-arch-guarantee">{e(tip)}</span>'
        f'<span class="corpus-arch-glyph corpus-arch-g{num}"></span></div>'
    )


def store_arch() -> tuple[str, str]:
    """From-recording-to-model diagram (LAION Image 1, adapted): two lanes, hover a block for its detail.

    The window slider is wired in corpus.js: points = sampling rate x window, the recipe's own arithmetic.
    """
    _n = iter(range(1, 9))
    raw = (
        _arch_block(
            next(_n),
            "Recording",
            "EDF, BDF, EEGLAB, BrainVision",
            "The archive's own file, read through EEGDash/MNE; nothing is re-exported by hand.",
        )
        + '<span class="corpus-arch-arrow">&rarr;</span>'
        + _arch_block(
            next(_n),
            "BIDS + cache",
            "plan, download, verify",
            "EEGDashCorpus plans from the catalogue, downloads a few datasets at a time, verifies size or checksum.",
        )
        + '<span class="corpus-arch-arrow">&rarr;</span>'
        + _arch_block(
            next(_n),
            "Convert",
            "200 Hz, 0.5-99.5 Hz",
            "One recipe per recording: resample, band-pass, 10-s windows in microvolts, unnormalised; drops reported.",
        )
        + '<span class="corpus-arch-arrow">&rarr;</span>'
        + _arch_block(
            next(_n),
            "Shard parts",
            "ordered, fingerprinted",
            "Finished parts carry the electrode-bank fingerprint; parts that disagree are refused at merge.",
        )
    )
    store = (
        _arch_block(
            next(_n),
            "Zarr bucket",
            "data, stats, positions",
            "One bucket per dataset and exact channel set: samples (2000, C), per-session mean/SD, positions in metres.",
        )
        + '<span class="corpus-arch-arrow">&rarr;</span>'
        + _arch_block(
            next(_n),
            "Merge",
            "merge_parts()",
            "Ordered parts become one store with bucket and session CSVs, staged together or not at all.",
        )
        + '<span class="corpus-arch-arrow">&rarr;</span>'
        + _arch_block(
            next(_n),
            "Load + normalise",
            "clip to +/-15 SD",
            "REVE's normalisation at load: per-session mean/SD from the store, clipped; nothing baked in.",
        )
        + '<span class="corpus-arch-arrow">&rarr;</span>'
        + _arch_block(
            next(_n),
            "REVE",
            "pretrain from scratch",
            "The tutorial trains REVE-Base on this store, 1 machine or 16 GPUs; scores within the stated gap.",
        )
    )
    body = (
        '<div class="corpus-arch">'
        '<div class="corpus-arch-lane"><span class="corpus-arch-lane-t">Raw lane, EEGDash</span>'
        f'<div class="corpus-arch-row">{raw}</div></div>'
        '<div class="corpus-arch-join">ordered parts &#8595; merge into the store</div>'
        '<div class="corpus-arch-lane"><span class="corpus-arch-lane-t">Store lane, one Zarr store</span>'
        f'<div class="corpus-arch-row">{store}</div></div>'
        '<label class="corpus-arch-slider">Window <output id="corpus-win-out">10 s, 2,000 points at 200 Hz</output>'
        '<input type="range" id="corpus-win" min="1" max="30" step="1" value="10" '
        'aria-label="Window length in seconds"></label></div>'
    )
    return body, (
        "From one recording to REVE: EEGDash fetches, verifies and converts; the store carries "
        "samples, per-session statistics and positions; normalisation happens at load."
    )


def hero_wave(traces: dict) -> tuple[str, str]:
    """The hero traces: real EEG from one corpus recording, not a drawn waveform.

    ``traces`` is ``docs/plot_corpus/data/example_traces.json`` (the paper Fig. 2 example: Perceive/imagine,
    participant 1, 70-80 s). Six converted channels are stacked as in an EEG viewer, x is the 10 s window,
    one channel is picked out in the corpus orange; each lane is scaled to its own range, as viewers do.
    """
    conv = traces.get("converted") or {}
    chans = [c for c in "ABCDEF" if conv.get(c)]
    w, lane, amp = 1200, 27, 11.0
    lines = []
    for i, ch in enumerate(chans):
        raw_pts = conv[ch]
        pts = [
            (
                x,
                (
                    raw_pts[max(j - 1, 0)][1]
                    + y
                    + raw_pts[min(j + 1, len(raw_pts) - 1)][1]
                )
                / 3,
            )
            for j, (x, y) in enumerate(raw_pts)
        ]  # 3-point display smoothing only; the stored samples are untouched
        ymax = max([abs(y) for _, y in pts] + [1])
        cy = lane * i + lane / 2 + 4
        d = " ".join(
            f"{'M' if j == 0 else 'L'}{x / 1000 * w:.0f},{cy - y / ymax * amp:.1f}"
            for j, (x, y) in enumerate(pts)
        )
        cls = "corpus-trace corpus-trace-hot" if i == 2 else "corpus-trace"
        lines.append(
            f'<path class="{cls}" pathLength="100" style="animation-delay:{i * 0.18:.2f}s" d="{d}"/>'
        )
    body = (
        f'<svg class="corpus-hero-wave" viewBox="0 0 {w} {lane * len(chans) + 8}" role="img" '
        f'aria-label="Real EEG traces of one corpus recording, six channels over 10 seconds">{"".join(lines)}</svg>'
    )
    return body, (
        "Real traces, not a drawing: six channels of one corpus recording (Perceive/imagine, "
        "participant 1, seconds 70-80), converted at 200 Hz, as in the paper's Fig. 2."
    )


def _reve_block(bid, title, sub, detail, kv):
    return (
        f'<button type="button" class="corpus-reve-block" data-block="{bid}" data-detail="{e(detail)}" '
        f'data-kv="{e(kv)}"><span class="corpus-reve-bt">{e(title)}</span>'
        f'<span class="corpus-reve-bs">{e(sub)}</span><span class="corpus-reve-glyph corpus-reve-g-{bid}"></span></button>'
    )


def reve_arch(electrodes) -> tuple[str, str]:
    """The REVE figure (LAION architecture-section level): patches, block masking, encoder, decoder.

    Static skeleton; corpus.js owns the state (channels, mask ratio, model size, play) and builds the patch
    grid. Facts: REVE paper appendix tables (patch 1 s, stride 0.9 s, mask 55% in blocks Rs 3 cm / Rt 3 s,
    dropout 10%; Base 22 layers, 8 heads, dim 512, 69 M). Head dots are the corpus's most-used real positions.
    """
    shown_e = sorted(
        (e for e in electrodes if view(e)[0] > 0), key=lambda e: -view(e)[0]
    )[:62]
    dots = "".join(
        f'<circle class="corpus-reve-dot" cx="{60 + el["xyz"][0] * 520:.1f}" cy="{60 - el["xyz"][1] * 520:.1f}" r="2.6">'
        f"<title>{e(el['names'][0])}</title></circle>"
        for el in shown_e
    )

    body = f"""
<div class="corpus-reve" id="corpus-reve-root">
 <div class="corpus-reve-side">
  <h3>One sample, masked and rebuilt</h3>
  <p>REVE is a masked autoencoder: patches of the sample are hidden in blocks, the encoder reads only what
  remains, and a decoder rebuilds the raw EEG. The embedding it learns is what downstream models use.</p>
  <div class="corpus-reve-ctl">
   <span class="corpus-reve-lab">Channels in the bucket <output id="corpus-reve-c-out">62</output></span>
   <input type="range" id="corpus-reve-c" min="0" max="5" step="1" value="3" aria-label="Channels in the bucket">
   <div class="corpus-reve-ticks" id="corpus-reve-c-ticks"></div>
  </div>
  <div class="corpus-reve-ctl">
   <span class="corpus-reve-lab">Masking ratio <output id="corpus-reve-m-out">55% (REVE)</output></span>
   <input type="range" id="corpus-reve-m" min="25" max="75" step="5" value="55" aria-label="Masking ratio in percent">
   <div class="corpus-reve-ticks corpus-reve-ticks-m"><span>25%</span><span>55% &#9733;</span><span>75%</span></div>
  </div>
  <div class="corpus-reve-ctl">
   <span class="corpus-reve-lab">Encoder size</span>
   <div class="corpus-reve-sizes" id="corpus-reve-sizes"></div>
  </div>
  <button type="button" class="corpus-reve-play" id="corpus-reve-play" aria-pressed="false" aria-label="Play masking">&#9654;</button><span class="corpus-reve-play-lab">Play masking</span>
  <dl class="corpus-reve-read">
   <div><dt>tokens / sample</dt><dd id="corpus-reve-tok">682</dd></div>
   <div><dt>visible to encoder</dt><dd id="corpus-reve-vis">307</dd></div>
   <div><dt>masked tokens</dt><dd id="corpus-reve-mask">375</dd></div>
   <div><dt>encoder</dt><dd id="corpus-reve-enc">22 layers &middot; dim 512 &middot; 69 M</dd></div>
  </dl>
 </div>
 <div class="corpus-reve-main">
  <div class="corpus-reve-lane"><span class="corpus-reve-lane-t">Patches &middot; 11 per channel (1 s, every 0.9 s)</span>
   <div class="corpus-reve-gridwrap"><div class="corpus-reve-grid" id="corpus-reve-grid" role="img"
     aria-label="Patch grid: channels by 11 patches, block-masked cells hatched, dropped channels orange"></div>
   <div class="corpus-reve-legend"><span><i class="corpus-reve-sw corpus-reve-sw-v"></i>visible</span>
   <span><i class="corpus-reve-sw corpus-reve-sw-m"></i>block-masked</span>
   <span><i class="corpus-reve-sw corpus-reve-sw-d"></i>channel dropped</span></div></div></div>
  <div class="corpus-reve-lane"><span class="corpus-reve-lane-t">Encoder &middot; REVE-Base</span>
   <div class="corpus-reve-row">
    {_reve_block("patch", "Patch embedding", "200 points -> one token", "Each channel is cut into 1 s patches (200 points), a new one every 0.9 s, so neighbours share 0.1 s. Every patch is linearly embedded to one 512-d token; incomplete tail patches are dropped.", "w 1 s | stride 0.9 s | 11 patches/channel")}
    <span class="corpus-reve-arrow">&rarr;</span>
    {_reve_block("pos", "4D positions", "where + when, no table", "Electrode (x, y, z) from the bucket's positions array plus the patch index become Fourier features (no learned table to outgrow), with a learned correction. Added once, here, to visible tokens only.", "641 positions | 632 channel sets | noise 0.25 cm")}
    <span class="corpus-reve-arrow">&rarr;</span>
    {_reve_block("enc", "Transformer x22", "reads visible tokens only", "22 pre-norm blocks (RMSNorm, GEGLU, FlashAttention-2) mix all channels and patches at once. The encoder never sees masked patches: at 55% masking it reads 307 of 682 tokens.", "depth 22 | heads 8 | dim 512 | 69 M")}
    <span class="corpus-reve-arrow">&rarr;</span>
    {_reve_block("emb", "Embeddings", "the reusable output", "Output tokens are pooled into the embedding downstream models use frozen or fine-tuned. The same weights serve all 632 channel sets, because positions, not channel order, carry the geometry.", "one model | any cap | any length")}
   </div>
   <svg class="corpus-reve-head" viewBox="0 0 120 120" role="img" aria-label="Top view of the most-used electrode positions">
     <circle cx="60" cy="60" r="52" class="corpus-reve-head-o"/><path d="M54,10 L66,10 L60,2 Z" class="corpus-reve-head-o"/>{dots}</svg><span class="corpus-reve-headlab">62 most-used of 641 positions (top view)</span>
  </div>
  <div class="corpus-reve-lane"><span class="corpus-reve-lane-t">Decoder &middot; reconstruction (pretraining only)</span>
   <div class="corpus-reve-row">
    {_reve_block("ph", "Placeholders", "learned, reinserted", "One shared learned vector fills each masked position, with its position encoding, so the decoder knows what to rebuild where.", "1 vector | all masked tokens")}
    <span class="corpus-reve-arrow">&rarr;</span>
    {_reve_block("dec", "Decoder", "rebuilds raw EEG", "A light decoder predicts the raw signal of the masked patches. L1 loss on those patches only: EEG is noisy, and L1 does not chase outliers.", "L1 on masked | global token x0.1")}
    <span class="corpus-reve-arrow">&rarr;</span>
    {_reve_block("glob", "Global token", "one vector per sample", "A single global token, trained by attention pooling alongside, summarises the sample. This is the embedding released for downstream use.", "attention pooling | frozen or fine-tuned")}
   </div>
   <p class="corpus-reve-loss">Trained on this corpus: 2 seeds &times; 17 epochs, 23.5 h on 16 A40 GPUs; the loss falls
   3-4&times; in epoch 1, then halves again (paper Fig. 5, below).</p></div>
  <div class="corpus-reve-detail" id="corpus-reve-detail" aria-live="polite">
   <b id="corpus-reve-detail-t">One encoder, any cap</b><span id="corpus-reve-detail-b">Hover or tap a block: positions, not a fixed
   channel list, let one model read all 632 channel sets of the corpus.</span><span class="corpus-reve-kv" id="corpus-reve-detail-kv"></span></div>
 </div>
</div>"""
    return body, (
        "REVE on one corpus sample: 11 patches per channel, 55% hidden in spatio-temporal blocks, the encoder "
        "reads the visible tokens with their 4D positions, and the decoder rebuilds the raw EEG (L1)."
    )


SCORES_LP = {  # linear-probe means of the paper's Fig. 6: published, our rerun, retrained, untrained
    "published": 0.333,
    "rerun": 0.330,
    "retrained": 0.331,
    "untrained": 0.200,
}


def results_table() -> tuple[str, str]:
    """Results in depth (LAION benchmark chapter): both scoring modes, every task, with the mean bar.

    Values are the paper's (its Fig. 6 and the tutorial's tables): chance-adjusted balanced accuracy,
    0 = chance. Released scores are the OpenEEGBench leaderboard's; CHB-MIT is the released weights run
    through the same scoring, as the tutorial states.
    """
    tasks = [
        "PhysioNet-MI",
        "BCIC-IV-2a",
        "BCIC-2020-3",
        "FACED",
        "Mumtaz",
        "Zyma",
        "CHB-MIT",
    ]
    modes = [
        (
            "Linear probe",
            [0.377, 0.191, 0.088, 0.167, 0.681, 0.295, 0.529],
            [0.373, 0.230, 0.095, 0.159, 0.694, 0.340, 0.423],
        ),
        (
            "Full fine-tuning",
            [0.436, 0.352, 0.041, 0.183, 0.675, 0.323, 0.264],
            [0.379, 0.296, 0.041, 0.160, 0.667, 0.226, 0.144],
        ),
    ]
    out = [
        '<div class="corpus-results-wrap"><table class="corpus-results"><thead><tr><th>Model</th>'
    ]
    out += [f"<th>{e(t)}</th>" for t in tasks] + ["<th>mean</th></tr></thead><tbody>"]
    for mode, rel, ours in modes:
        out.append(
            f'<tr class="corpus-results-grp"><td colspan="{len(tasks) + 2}">{e(mode)}</td></tr>'
        )
        for lab, vals, cls in (
            ("released REVE-Base", rel, ""),
            ("pretrained on the corpus", ours, " corpus-results-ours"),
        ):
            mean = sum(vals) / len(vals)
            cells = (
                "".join(
                    f'<td class="{"corpus-results-best" if o >= r else ""}">{o:.3f}</td>'
                    if cls
                    else f"<td>{r:.3f}</td>"
                    for r, o in zip(rel, ours)
                )
                if cls
                else "".join(f"<td>{v:.3f}</td>" for v in vals)
            )
            if cls:
                cells = "".join(
                    f'<td class="{"corpus-results-best" if o > r else ""}">{o:.3f}</td>'
                    for r, o in zip(rel, ours)
                )
            bar = f'<span class="corpus-results-bar"><span style="width:{mean / 0.4 * 100:.0f}%"></span></span>{mean:.3f}'
            out.append(
                f'<tr class="{cls}"><td>{e(lab)}</td>{cells}<td class="corpus-results-mean">{bar}</td></tr>'
            )
        delta = "".join(f"<td>{o - r:+.3f}</td>" for r, o in zip(rel, ours))
        dmean = sum(ours) / len(ours) - sum(rel) / len(rel)
        out.append(
            f'<tr class="corpus-results-delta"><td>retrained - released</td>{delta}<td class="corpus-results-mean">{dmean:+.3f}</td></tr>'
        )
    out.append("</tbody></table></div>")
    return "".join(out), (
        "Chance-adjusted balanced accuracy (0 = chance) on seven public OpenEEGBench tasks: frozen, the "
        "retrained encoder matches the released one; fine-tuned, it trails it, as the paper reports."
    )


def paradigm_hours(rows, recordings) -> tuple[str, str]:
    """Hours by paradigm, the corpus chapter's table: datasets, hours, and shares of hours and tokens."""
    v0 = v0_rows(rows)
    tok: dict[str, float] = {}
    para_of = {r["dataset_id"]: (r["paradigm"] or "other") for r in v0}
    for q in recordings or []:
        if q["dataset_id"] in para_of:
            tok[para_of[q["dataset_id"]]] = tok.get(para_of[q["dataset_id"]], 0) + (
                fnum(q["tokens"]) or 0
            )
    tot_h = sum(fnum(r["hours"]) or 0 for r in v0) or 1
    tot_t = sum(tok.values()) or 1
    groups: dict[str, list] = {}
    for r in v0:
        g = groups.setdefault(r["paradigm"] or "other", [0, 0.0])
        g[0] += 1
        g[1] += fnum(r["hours"]) or 0
    body = [
        '<div class="corpus-results-wrap"><table class="corpus-results corpus-para"><thead><tr>'
        "<th>paradigm</th><th>datasets</th><th>hours</th><th>% hours</th><th>% tokens</th></tr></thead><tbody>"
    ]
    for name, (n, h) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        body.append(
            f"<tr><td>{e(name)}</td><td>{n}</td><td>{h:,.1f}</td><td>{100 * h / tot_h:.1f}%</td>"
            f"<td>{100 * tok.get(name, 0) / tot_t:.1f}%</td></tr>"
        )
    body.append(
        f'<tr class="corpus-results-total"><td>total</td><td>{len(v0)}</td><td>{tot_h:,.1f}</td><td>100</td><td>100</td></tr></tbody></table></div>'
    )
    return "".join(body), (
        f"Hours and tokens by paradigm over the {len(v0)} datasets of v0; one dataset, PEERS, "
        "holds most of both."
    )


def licence_hours(rows) -> tuple[str, str]:
    """Share of the hours under each licence, and the permissive subset (Fable corpus chapter)."""
    v0 = v0_rows(rows)
    tot = sum(fnum(r["hours"]) or 0 for r in v0) or 1
    by: dict[str, list] = {}
    for r in v0:
        g = by.setdefault(r["licence"] or "none stated", [0, 0.0])
        g[0] += 1
        g[1] += fnum(r["hours"]) or 0
    perm = {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}
    pn = sum(g[0] for lic, g in by.items() if lic in perm)
    ph = sum(g[1] for lic, g in by.items() if lic in perm)
    bars = "".join(
        f'<div class="corpus-lic-row"><span class="corpus-lic-n">{e(lic)}</span>'
        f'<span class="corpus-lic-t"><span class="corpus-bar-anim" style="width:{100 * g[1] / tot:.1f}%"></span></span>'
        f'<span class="corpus-lic-v">{g[0]} datasets &middot; {100 * g[1] / tot:.1f}%</span></div>'
        for lic, g in sorted(by.items(), key=lambda kv: -kv[1][1])
    )
    body = (
        f'<div class="corpus-lic">{bars}<p class="corpus-note">The permissive subset (CC0, CC BY, CC BY-SA) is '
        f"{pn} datasets and {100 * ph / tot:.1f}% of the hours. Each bucket carries its dataset's licence "
        "in its Zarr attributes; nothing is relicensed.</p></div>"
    )
    return body, (
        f"Share of the {tot:,.1f} hours by licence; the permissive subset is {pn} datasets, "
        f"{100 * ph / tot:.1f}% of the hours."
    )


HELD_OUT = [
    ("BCIC-IV-2a", "nm000139"),
    ("PhysioNet-MI", "ds004362"),
    ("BCIC-2020-3", "nm000113"),
    ("Mumtaz", "nm000114"),
    ("Zyma", "nm000109"),
    ("FACED", "nm000112"),
    ("CHB-MIT", "nm000110"),
    ("ISRUC", "not in EEGDash"),
]


def held_out() -> tuple[str, str]:
    """The eight benchmark tasks whose sources the conversion refused by id (the corpus chapter)."""
    chips = "".join(
        f'<span class="corpus-held-chip"><b>{e(t)}</b><span>{e(i)}</span></span>'
        for t, i in HELD_OUT
    )
    return f'<div class="corpus-held">{chips}</div>', (
        "Held out by design: the eight OpenEEGBench task sources, refused by id at conversion; "
        "ISRUC is not in EEGDash's catalogue and the corpus holds no sleep recordings."
    )


def task_deltas() -> tuple[str, str]:
    """Per-task released vs retrained (linear probe), with the untrained floor tick and the delta (Fable results)."""
    tasks = [
        ("PhysioNet-MI", "motor imagery", 0.377, 0.373, 0.352),
        ("BCIC-IV-2a", "motor imagery", 0.191, 0.230, 0.150),
        ("BCIC-2020-3", "imagined speech", 0.088, 0.095, 0.029),
        ("FACED", "emotion", 0.167, 0.159, 0.162),
        ("Mumtaz", "resting, clinical", 0.681, 0.694, 0.568),
        ("Zyma", "mental arithmetic", 0.295, 0.340, 0.111),
        ("CHB-MIT", "seizure detection", 0.529, 0.423, 0.029),
    ]
    rows = []
    for name, sub, rel, ours, floor in tasks:
        d = ours - rel
        rows.append(
            f'<div class="corpus-delta-row"><span class="corpus-delta-n">{e(name)}<small>{e(sub)}</small></span>'
            f'<span class="corpus-delta-track">'
            f'<span class="corpus-delta-bar corpus-delta-rel" style="width:{rel / 0.75 * 100:.0f}%"></span>'
            f'<span class="corpus-delta-bar corpus-delta-ours" style="width:{ours / 0.75 * 100:.0f}%"></span>'
            f'<span class="corpus-delta-floor" style="left:{floor / 0.75 * 100:.0f}%" title="untrained {floor:.3f}"></span></span>'
            f'<span class="corpus-delta-v {"corpus-delta-up" if d >= 0 else "corpus-delta-down"}">{d:+.3f}</span></div>'
        )
    body = (
        '<div class="corpus-delta"><div class="corpus-delta-legend"><span><i class="corpus-delta-sw corpus-delta-rel"></i>released</span>'
        '<span><i class="corpus-delta-sw corpus-delta-ours"></i>retrained on the corpus</span>'
        '<span><i class="corpus-delta-floor-s"></i>untrained floor</span></div>'
        + "".join(rows)
        + "</div>"
    )
    return body, (
        "Per task, released against retrained (linear probe, chance-adjusted balanced accuracy); "
        "the grey tick is the untrained floor, the number is retrained minus released."
    )


def sample_counted(traces: dict) -> tuple[str, str]:
    """One sample, counted (Fable pipeline chapter): formula chips and the 11 staggered patches over a real trace."""
    conv = traces.get("converted") or {}
    pts = conv.get("A") or []
    w, h = 1200, 54
    ymax = max([abs(y) for _, y in pts] + [1])
    d = " ".join(
        f"{'M' if j == 0 else 'L'}{x / 1000 * w:.0f},{h / 2 - y / ymax * (h / 2 - 4):.1f}"
        for j, (x, y) in enumerate(pts)
    )
    rects = "".join(
        f'<rect class="corpus-sample-p{i % 2}" x="{i * 0.9 / 10 * w:.0f}" y="{i % 2 * 10}" width="{w / 10:.0f}" height="16" rx="3">'
        f'</rect><text x="{i * 0.9 / 10 * w + w / 20:.0f}" y="{i % 2 * 10 + 12}" class="corpus-sample-n">{i + 1}</text>'
        for i in range(11)
    )
    body = (
        '<div class="corpus-sample"><div class="corpus-sample-chips"><span>10 s &times; 200 Hz</span><b>=</b>'
        "<span>2,000 points</span><span>&rarr;</span><span>11 patches / channel</span><span>&rarr;</span>"
        '<span class="corpus-sample-hot">C &times; 11 tokens</span></div>'
        f'<svg class="corpus-sample-svg" viewBox="0 0 {w} 92" role="img" aria-label="Eleven overlapping patches over one real channel">'
        f'<g>{rects}</g><path class="corpus-sample-trace" d="{d}" transform="translate(0,26)"/></svg>'
        '<div class="corpus-sample-axis"><span>0 s</span><span>10 s &middot; 2,000 points</span></div></div>'
    )
    return body, (
        "One sample, counted: 10 s at 200 Hz is 2,000 points; patches of 1 s every 0.9 s give 11 per channel, "
        "so C x 11 tokens per sample. The trace is the same real channel as the hero."
    )


def concept() -> tuple[str, str]:
    """The paper's check, as four rows (its Fig. 1): what each scored model changes against the row above.

    Blue is the released weights, orange the corpus (the paper's own palette), grey the floor; a boxed cell is
    what that row changes. The numbers are the paper's, stated there and in ``CHECKS``; the tasks are held out.
    """
    rows = [
        (
            "published",
            "corpus-pref",
            "REVE's pretraining data, 61,415 h",
            "released REVE-Base",
            "leaderboard",
            "the reference",
        ),
        (
            "our rerun",
            "corpus-pref-o",
            "same",
            "same",
            "benchmark package",
            "the scoring pipeline",
        ),
        (
            "retrained",
            "corpus-pours",
            "the corpus (this page)",
            "REVE's code, two seeds",
            "same",
            "the corpus",
        ),
        ("untrained", "corpus-pfloor", "none", "random init.", "same", "the floor"),
    ]
    body = [
        '<div class="corpus-concept">'
        '<div class="corpus-concept-row corpus-concept-head"><span></span><span>model</span>'
        "<span>pretraining data</span><span>weights</span><span>scoring</span><span>what it tests</span></div>"
    ]
    for lab, cls, a, b, c, d in rows:
        body.append(
            f'<div class="corpus-concept-row"><span class="corpus-concept-dot {cls}"></span>'
            f'<span class="corpus-concept-lab">{e(lab)}</span>'
            f"<span>{e(a)}</span><span>{e(b)}</span><span>{e(c)}</span>"
            f'<span class="corpus-concept-d">{e(d)}</span></div>'
        )
    body.append(
        '<p class="corpus-concept-foot">All rows: the same seven public OpenEEGBench tasks are scored; '
        "eight benchmark tasks in all were held out of the corpus, none of them in it.</p></div>"
    )
    return "".join(body), (
        "The paper's check (its Fig. 1): rerunning the released weights checks the scoring pipeline; "
        "retraining REVE-Base on the corpus tests the corpus."
    )


# ------------------------------------------------------------------------------------------- per-dataset bar lists


def _bar_items(rows: list[dict[str, str]], col: str, text) -> list[dict]:
    items = []
    for r in rows:
        v = fnum(r[col])
        if not v:
            continue
        items.append({
            "label": label_of(r), "name": name_of(r, 40), "value": v, "status": r["status"], "text": text(v),
            "keys": {"hours": fnum(r["hours"]) or "", "channels": fnum(r["mean_channels"]) or "",
                     "name": name_of(r, 60).lower()},
            "tip": f"{name_of(r, 60)} ({r['dataset_id']}) · {fnum(r['hours']) or 0:,.1f} h · "
                   f"{fnum(r['mean_channels']) or 0:,.1f} channels · {SHORT[r['status']]}",
        })  # fmt: skip
    return items


def hours_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    """Every dataset with hours, most first, on a log axis, in a scrolling frame with a pinned axis."""
    items = sorted(
        _bar_items(rows, "hours", lambda v: f"{v:,.1f} h"), key=lambda it: -it["value"]
    )
    body, _ = dataset_bars(
        items, log=True, unit=" h", label="hours per dataset, log scale"
    )
    vals = [it["value"] for it in items]
    tot, k, cum = sum(vals), 0, 0.0
    while cum < tot / 2:
        cum += vals[k]
        k += 1
    names = ", ".join(it["name"] for it in items[:k]) if k <= 3 else ""
    lead = (
        "The largest dataset" if k == 1 else f"The {WORDS.get(k, k)} largest datasets"
    )
    cap = (f"{lead}{f' ({names})' if names else ''} hold{'s' if k == 1 else ''} {100 * cum / tot:.0f} % of the "
           f"{tot:,.0f} h shown; the median dataset has {median(vals):,.1f} h.")  # fmt: skip
    return body, cap


def channels_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    """Mean channel count per dataset, same layout and order toggle as the hours chart."""
    items = sorted(
        _bar_items(rows, "hours", lambda v: ""), key=lambda it: -it["value"]
    )  # hours order by default
    for it in items:
        it["value"] = it["keys"]["channels"] or 0
        it["text"] = f"{it['value']:,.0f} ch" if it["value"] else ""
    items = [it for it in items if it["value"]]
    body, _ = dataset_bars(
        items, log=False, unit="", label="mean channel count per dataset", step=32
    )
    vals = [it["value"] for it in items]
    cap = (f"Median {median(vals):,.0f} channels; {pct(sum(v > 64 for v in vals), len(vals))} of the {len(vals)} "
           f"datasets have more than 64 channels and {sum(v <= 32 for v in vals)} have 32 or fewer.")  # fmt: skip
    return body, cap


# ---------------------------------------------------------------------------------------------- distributions


def band_label(lo: int, hi: int | None) -> str:
    return f"{lo}–{hi}" if hi else f">{lo - 1}"


def band_index(v: float, bands: list[tuple[int, int | None]]) -> int:
    """The band holding v (inclusive integer ranges; a mean of 19.7 channels rounds into one)."""
    v = round(v)
    return next(
        k for k, (lo, hi) in enumerate(bands) if v >= lo and (hi is None or v <= hi)
    )


def group_items(
    rows: list[dict[str, str]], key, measure: str, order=None
) -> list[dict]:
    """Rows grouped by key(row) (None = left out): segments are datasets or hours per status; the label says both."""
    groups: dict = {}
    for r in rows:
        k = key(r)
        if k is not None:
            groups.setdefault(k, []).append(r)
    keys = order if order is not None else sorted(groups, key=lambda k: (-sum(
        (fnum(r["hours"]) or 0) if measure == "hours" else 1 for r in groups[k]), str(k)))  # fmt: skip
    items = []
    for k in keys:
        g = groups.get(k, [])
        segs, tips = {}, {}
        for st in STATUSES:
            sub = [r for r in g if r["status"] == st]
            if sub:
                segs[st] = hours_of(sub) if measure == "hours" else len(sub)
                tips[st] = (
                    f"{len(sub)} dataset{'s' if len(sub) != 1 else ''}, {hours_of(sub):,.0f} h"
                )
        items.append({"key": k, "label": str(k), "segs": segs, "tips": tips, "n": len(g), "hours": hours_of(g),
                      "text": f"{len(g)} dataset{'s' if len(g) != 1 else ''} · {hours_of(g):,.0f} h"})  # fmt: skip
    return items


def channel_bands_buckets(buckets: list[dict[str, str]]) -> tuple[str, str]:
    """Hours of the converted Zarr store by channel-count band, measured per bucket (a dataset with several montages
    counts in each band it uses).
    """
    tot = sum(float(b["hours"]) for b in buckets)
    items = []
    for k, (lo, hi) in enumerate(CHANNEL_BANDS):
        sub = [
            b for b in buckets if band_index(float(b["n_chans"]), CHANNEL_BANDS) == k
        ]
        hrs, nd = sum(float(b["hours"]) for b in sub), len({b["dataset"] for b in sub})
        segs, tips = {}, {}
        if sub and hrs:
            segs[CONVERTED] = hrs
            tips[CONVERTED] = f"{nd} datasets, {len(sub)} channel sets, {hrs:,.0f} h"
        items.append({"label": f"{band_label(lo, hi)} channels", "segs": segs, "tips": tips,
                      "text": f"{nd} datasets · {hrs:,.0f} h ({pct(hrs, tot)})", "hours": hrs, "n": nd})  # fmt: skip
    top = max(items, key=lambda it: it["hours"])
    cap = (f"{pct(top['hours'], tot)} of the {tot:,.0f} converted hours come from "
           f"{top['label'].replace(' channels', '')}-channel recordings ({top['n']} datasets); a dataset recorded "
           f"with several montages counts in each band it uses.")  # fmt: skip
    return hbars_svg(items, "hours by channel-count band"), cap


def subjects_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    data = [r for r in rows if fnum(r["n_subjects"])]
    items = group_items(data, lambda r: band_index(float(r["n_subjects"]), SUBJECT_BANDS), "datasets",
                        order=list(range(len(SUBJECT_BANDS))))  # fmt: skip
    for it in items:
        it["label"] = f"{band_label(*SUBJECT_BANDS[it['key']])} subjects"
    tot = sum(it["hours"] for it in items)
    mode, big = max(items, key=lambda it: it["n"]), items[-1]
    over = SUBJECT_BANDS[-1][0] - 1
    tail = (f"the {big['n']} with more than {over} subjects hold {pct(big['hours'], tot)} of the hours" if big["n"]
            else f"none has more than {over} subjects")  # fmt: skip
    cap = f"Most datasets ({mode['n']} of {len(data)}) have {mode['label']}; {tail}."
    return hbars_svg(items, "datasets by subject count"), cap


def rates_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    data = [r for r in rows if fnum(r["native_sfreq"])]
    rates = sorted({round(float(r["native_sfreq"])) for r in data})
    items = group_items(
        data, lambda r: round(float(r["native_sfreq"])), "datasets", order=rates
    )
    for it in items:
        it["label"] = f"{it['key']:,} Hz"
    conv = [r for r in data if r["status"] == CONVERTED]
    res = [r for r in conv if round(float(r["native_sfreq"])) != 200]
    native = sorted({round(float(r["native_sfreq"])) for r in res})
    span = f", from {native[0]:,} to {native[-1]:,} Hz" if len(native) > 1 else ""
    left = len(conv) - len(res)
    cap = (f"The converter resampled {len(res)} of the {len(conv)} converted datasets to 200 Hz from "
           f"{len(native)} native rate{'s' if len(native) != 1 else ''}{span}; "
           f"{left} {'was' if left == 1 else 'were'} recorded at 200 Hz.")  # fmt: skip
    return hbars_svg(items, "datasets by native sampling rate"), cap


def paradigms_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    """Hours per paradigm, most first: every paradigm the rows carry, read from the data (no fixed list)."""
    items = group_items(rows, lambda r: r["paradigm"] or "unspecified", "hours")
    for it in items:
        it["label"] = it["key"]  # in full: the label column widens to fit
    tot = sum(it["hours"] for it in items)
    top, most = items[0], max(items, key=lambda it: (it["n"], -items.index(it)))
    cap = (f"{len(items)} paradigms; {top['key']} holds {pct(top['hours'], tot)} of the hours with {top['n']} "
           f"dataset{'s' if top['n'] != 1 else ''}; {most['key']} has the most datasets ({most['n']}).")  # fmt: skip
    return hbars_svg(items, "hours by paradigm"), cap


def licences_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    """Datasets by licence over the rows given, stacked by status (blocked licences show in the blocked colour)."""
    items = group_items(rows, lambda r: r["licence"] or "none stated", "datasets")
    top = items[0]
    v0 = [r for r in rows if r["status"] == CONVERTED]
    cond = [r for r in v0 if re.search(r"SA|NC|GPL", r["licence"] or "")]
    blk = sum(r["status"] == BLOCKED for r in rows)
    gat = sum(r["status"] == GATED for r in rows)
    cap = (f"{top['n']} of the {len(rows)} datasets are {top['key']}; of the {len(v0)} in v0, {len(cond)} carry "
           f"share-alike, non-commercial or copyleft terms, which a converted copy keeps; {blk} "
           f"dataset{'s are' if blk != 1 else ' is'} blocked by No Derivatives terms or no licence, and {gat} "
           f"{'are' if gat != 1 else 'is'} gated by an access agreement that forbids redistribution.")  # fmt: skip
    return hbars_svg(items, "datasets by licence"), cap


def scatter_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    """Subjects against hours, log-log, one point per dataset with both; the five largest by hours labelled, a group
    sharing its first word (the HBN releases) labelled once at its centre.
    """
    pts = [
        (fnum(r["n_subjects"]), fnum(r["hours"]), r)
        for r in rows
        if fnum(r["n_subjects"]) and fnum(r["hours"])
    ]
    xt = log_ticks(min(p[0] for p in pts), max(p[0] for p in pts))
    yt = log_ticks(min(p[1] for p in pts), max(p[1] for p in pts))
    left, top, w, h = 60, 14, 620, 330
    lx0, lx1, ly0, ly1 = (math.log10(v) for v in (xt[0], xt[-1], yt[0], yt[-1]))
    X = lambda v: left + (math.log10(v) - lx0) / (lx1 - lx0) * w  # noqa: E731
    Y = lambda v: top + h - (math.log10(v) - ly0) / (ly1 - ly0) * h  # noqa: E731
    parts = [
        svg_open(
            left + w + 30, top + h + 44, "subjects against hours, log-log", "760px"
        )
    ]
    for t in xt:
        parts.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{top + h}" stroke="currentColor" '
                     f'stroke-opacity="0.12"/><text x="{X(t):.1f}" y="{top + h + 16}" text-anchor="middle" '
                     f'opacity="0.7">{tick_text(t)}</text>')  # fmt: skip
    for t in yt:
        parts.append(f'<line x1="{left}" x2="{left + w}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="currentColor" '
                     f'stroke-opacity="0.12"/><text x="{left - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" '
                     f'opacity="0.7">{tick_text(t, " h")}</text>')  # fmt: skip
    parts.append(
        f'<text x="{left + w / 2}" y="{top + h + 36}" text-anchor="middle">subjects</text>'
    )
    for s_, hr, r in pts:
        parts.append(f'<circle cx="{X(s_):.1f}" cy="{Y(hr):.1f}" r="4.5" class="corpus-pt {fill(r["status"])}" '
                     f'fill-opacity="0.85" data-tip="{e(name_of(r, 60))} ({r["dataset_id"]}) · {s_:,.0f} subjects · '
                     f'{hr:,.1f} h"/>')  # fmt: skip
    groups: dict[str, list] = {}
    for p in sorted(pts, key=lambda p: -p[1])[:5]:
        groups.setdefault(name_of(p[2]).split()[0], []).append(p)
    for word, g in groups.items():
        cx = sum(X(p[0]) for p in g) / len(g)
        cy = sum(Y(p[1]) for p in g) / len(g)
        text = label_of(g[0][2]) if len(g) == 1 else f"{word} ×{len(g)}"
        anchor, dx = ("end", -8) if cx > left + w * 0.8 else ("start", 8)
        parts.append(f'<text class="corpus-lab" x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}" '
                     f'font-weight="600">{e(text)}</text>')  # fmt: skip
    parts.append("</svg>")
    per = sorted((hr / s_, r["dataset_id"], r) for s_, hr, r in pts)
    cap = (f"Median {per[len(per) // 2][0]:.1f} h per subject over {len(pts)} datasets; {name_of(per[-1][2], 60)} "
           f"records the most, {per[-1][0]:.1f} h per subject.")  # fmt: skip
    return "".join(parts), cap


# ------------------------------------------------------------------------------------- recordings, people, budget

MINUTE_TICKS = [
    0.1,
    1,
    10,
    60,
    600,
    6000,
]  # 0.1 min .. 100 h: a log axis read in minutes and hours


def missing(what: str) -> tuple[str, str]:
    """The fragment of a chart whose table the data copy does not carry yet (the page still builds)."""
    return (f'<p class="corpus-note">No {e(what)} in this data copy yet: the table arrives with the next sync of the '
            f"corpus tables.</p>", f"No {what} in this data copy yet.")  # fmt: skip


def joined(
    rows: list[dict[str, str]], table: list[dict[str, str]]
) -> list[tuple[dict, dict]]:
    """(atlas row, derived row) for each row of the page that the derived table describes."""
    t = by_id(table)
    return [(r, t[r["dataset_id"]]) for r in rows if r["dataset_id"] in t]


def fmt_minutes(m: float) -> str:
    if m < 10:
        return f"{m:.1f} min"
    return f"{m:.0f} min" if m < 90 else f"{m / 60:,.1f} h"


def minute_tick(m: float) -> str:
    """A tick of the minute axis: ``0.1 min``, ``1 min``, ``10 min``, ``1 h``, ``10 h``, ``100 h``."""
    return f"{m:g} min" if m < 60 else f"{m / 60:g} h"


def fmt_tokens(t: float) -> str:
    return (
        f"{t / 1e9:,.2f} B"
        if t >= 1e9
        else f"{t / 1e6:,.0f} M"
        if t >= 1e6
        else f"{t:,.0f}"
    )


def fmt_num(v: float) -> str:
    return f"{v:,.0f}" if v >= 10 or v == int(v) else f"{v:.1f}"


def weighted_median(pairs: list[tuple[float, float]]) -> float:
    """The value at half the total weight of (value, weight) pairs."""
    pairs = sorted(pairs)
    half, cum = sum(w for _, w in pairs) / 2, 0.0
    for v, w in pairs:
        cum += w
        if cum >= half:
            return v
    return pairs[-1][0] if pairs else 0.0


def lengths_chart(
    rows: list[dict[str, str]], recordings: list[dict[str, str]]
) -> tuple[str, str]:
    """Per dataset the recording lengths as quantiles (p10..p90 bar, quartile box, median tick, longest as a mark),
    longest median first, on a log minute axis. A summary of the quantiles, not a density: the per-recording
    lengths are not shipped.
    """
    pairs = [(r, q) for r, q in joined(rows, recordings) if fnum(q["minutes_p50"])]
    if not pairs:
        return missing("recording lengths")
    pairs.sort(key=lambda p: (-fnum(p[1]["minutes_p50"]), p[0]["dataset_id"]))
    items, vals = [], []
    for r, q in pairs:
        m = {
            k: fnum(q[f"minutes_{k}"])
            for k in ("p10", "p25", "p50", "p75", "p90", "max")
        }
        vals += [v for v in m.values() if v]
        items.append({
            "label": label_of(r), "status": r["status"], "text": fmt_minutes(m["p50"]),
            "q": {"lo": m["p10"], "q1": m["p25"], "mid": m["p50"], "q3": m["p75"], "hi": m["p90"], "top": m["max"]},
            "tip": f"{name_of(r, 60)} ({r['dataset_id']}) · {fmt_num(fnum(q['n_recordings']) or 0)} recordings · "
                   f"median {fmt_minutes(m['p50'])}"
                   + (f", middle half {fmt_minutes(m['p25'])}–{fmt_minutes(m['p75'])}" if m["p25"] and m["p75"] else "")
                   + (f", longest {fmt_minutes(m['max'])}" if m["max"] else "") + f" · {SHORT[r['status']]}",
        })  # fmt: skip
    ticks, frac = value_axis(vals, log=True, candidates=MINUTE_TICKS)
    panel = {"x0": LEFT, "width": 300, "ticks": ticks, "frac": frac, "fmt": minute_tick}
    body, _ = range_rows(items, panel, "recording length per dataset, log scale")
    med = weighted_median(
        [(fnum(q["minutes_p50"]), fnum(q["n_recordings"]) or 1) for _, q in pairs]
    )
    n_rec = sum(fnum(q["n_recordings"]) or 0 for _, q in pairs)
    lo, hi = pairs[-1], pairs[0]
    longest = max(
        pairs, key=lambda p: fnum(p[1]["minutes_max"]) or fnum(p[1]["minutes_p50"])
    )
    top = fnum(longest[1]["minutes_max"]) or fnum(longest[1]["minutes_p50"])
    cap = (f"The median recording lasts {fmt_minutes(med)} over {n_rec:,.0f} recordings of {len(pairs)} datasets "
           f"(per-dataset medians weighted by recordings); medians run from {fmt_minutes(fnum(lo[1]['minutes_p50']))} "
           f"({name_of(lo[0], 40)}) to {fmt_minutes(fnum(hi[1]['minutes_p50']))} ({name_of(hi[0], 40)}), and "
           f"{name_of(longest[0], 40)} has the longest recordings, up to {fmt_minutes(top)}. Bars span the 10th to "
           f"90th percentile, boxes the middle half, the tick is the median and the dot the longest recording.")  # fmt: skip
    return body, cap


def lollipop(v_mid: float | None, v_top: float | None, X, cls: str) -> str:
    """A dot at the median subject and a line to the subject with the most."""
    if v_mid is None:
        return ""
    out = ""
    if v_top is not None and v_top > v_mid:
        out += (f'<rect x="{X(v_mid):.1f}" y="7" width="{X(v_top) - X(v_mid):.1f}" height="2" class="{cls}" '
                f'fill-opacity="0.55"/><rect x="{X(v_top) - 1:.1f}" y="3" width="2" height="10" fill="currentColor" '
                f'fill-opacity="0.6"/>')  # fmt: skip
    return out + f'<circle cx="{X(v_mid):.1f}" cy="8" r="4" class="{cls}"/>'


def per_subject_chart(
    rows: list[dict[str, str]], recordings: list[dict[str, str]]
) -> tuple[str, str]:
    """Per dataset, recordings per subject and hours per subject (median subject as a dot, the subject with the
    most at the end of the line), two log panels sharing the rows, most hours per subject first.
    """
    pairs = [
        (r, q) for r, q in joined(rows, recordings) if fnum(q["hours_per_subject_p50"])
    ]
    if not pairs:
        return missing("recordings per subject")
    pairs.sort(key=lambda p: (-fnum(p[1]["hours_per_subject_p50"]), p[0]["dataset_id"]))
    get = lambda q, k: fnum(q[k])  # noqa: E731
    rec_vals = [
        v
        for _, q in pairs
        for v in (get(q, "rec_per_subject_p50"), get(q, "rec_per_subject_max"))
        if v
    ]
    hrs_vals = [
        v
        for _, q in pairs
        for v in (get(q, "hours_per_subject_p50"), get(q, "hours_per_subject_max"))
        if v
    ]
    rt, rf = value_axis(rec_vals or [1, 10], log=True)
    ht, hf = value_axis(hrs_vals, log=True)
    pa = {
        "x0": LEFT,
        "width": 220,
        "ticks": rt,
        "frac": rf,
        "fmt": tick_text,
        "title": "recordings per subject",
    }
    pb = {"x0": LEFT + 260, "width": 220, "ticks": ht, "frac": hf, "fmt": lambda v: tick_text(v, " h"),
          "title": "hours per subject"}  # fmt: skip
    XA = lambda v: pa["x0"] + rf(v) * pa["width"]  # noqa: E731
    XB = lambda v: pb["x0"] + hf(v) * pb["width"]  # noqa: E731
    W = pb["x0"] + pb["width"] + 70
    h = PITCH * len(pairs) + 4
    body = [svg_open(W, h, "recordings and hours per subject, log scales", cls="corpus-bars"),
            grid_lines([pa, pb], h)]  # fmt: skip
    for j, (r, q) in enumerate(pairs):
        cls = fill(r["status"])
        rm, rx, hm, hx = (get(q, k) for k in ("rec_per_subject_p50", "rec_per_subject_max", "hours_per_subject_p50",
                                              "hours_per_subject_max"))  # fmt: skip
        tip = (f"{name_of(r, 60)} ({r['dataset_id']}) · "
               + (f"median {fmt_num(rm)} recordings per subject" + (f" (most {fmt_num(rx)})" if rx else "") + " · "
                  if rm else "")
               + f"median {hm:,.2f} h per subject" + (f" (most {hx:,.1f} h)" if hx else ""))  # fmt: skip
        ends = [XB(v) for v in (hm, hx) if v]
        body.append(f'<g class="corpus-row" transform="translate(0,{j * PITCH})" data-tip="{e(tip)}">'
                    f'<text x="{LEFT - 6}" y="12" text-anchor="end">{e(label_of(r))}</text>'
                    f"{lollipop(rm, rx, XA, cls)}{lollipop(hm, hx, XB, cls)}"
                    f'<text x="{max(ends) + 7:.1f}" y="12" opacity="0.75">{hm:,.1f} h</text></g>')  # fmt: skip
    body.append("</svg>")
    html_ = scroll_frame(
        axis_strip(W, [pa, pb], "recordings and hours per subject"), "".join(body)
    )
    med_h = median([get(q, "hours_per_subject_p50") for _, q in pairs])
    med_r = median(
        [
            get(q, "rec_per_subject_p50")
            for _, q in pairs
            if get(q, "rec_per_subject_p50")
        ]
        or [0]
    )
    top_h, low_h = pairs[0], pairs[-1]
    most = max(pairs, key=lambda p: get(p[1], "rec_per_subject_max") or 0)
    cap = (f"The median dataset records {fmt_num(med_r)} recording{'s' if med_r != 1 else ''} and {med_h:,.1f} h per "
           f"subject; {name_of(top_h[0], 40)} records the most per subject ({get(top_h[1], 'hours_per_subject_p50'):,.1f} h "
           f"median), {name_of(low_h[0], 40)} the least ({get(low_h[1], 'hours_per_subject_p50'):,.2f} h), and "
           f"{name_of(most[0], 40)} has the most recordings for one subject "
           f"({fmt_num(get(most[1], 'rec_per_subject_max') or 0)}). Dots mark the median subject, lines reach the "
           f"subject with the most.")  # fmt: skip
    return html_, cap


def age_of(d: dict[str, str]) -> dict | None:
    """The age quantiles of a demographics row, or None when no age is known."""
    q = {"lo": fnum(d["age_min"]), "q1": fnum(d["age_p25"]), "mid": fnum(d["age_p50"]), "q3": fnum(d["age_p75"]),
         "hi": fnum(d["age_max"])}  # fmt: skip
    if q["mid"] is None and (q["lo"] is None or q["hi"] is None):
        return None
    return q


def sex_of(d: dict[str, str]) -> tuple[int, int] | None:
    m, f = int(fnum(d["n_male"]) or 0), int(fnum(d["n_female"]) or 0)
    return (m, f) if m + f else None


def people_chart(
    rows: list[dict[str, str]], demographics: list[dict[str, str]]
) -> tuple[str, str]:
    """Ages per dataset (min..max bar, quartile box, median tick), youngest median last, and beside it the female
    and male shares with their counts; datasets with neither are left out and counted in the caption.
    """
    pairs = [(r, d, age_of(d), sex_of(d)) for r, d in joined(rows, demographics)]
    pairs = [p for p in pairs if p[2] or p[3]]
    if not pairs:
        return missing("ages or sex of the subjects")
    mid = lambda a: a["mid"] if a["mid"] is not None else (a["lo"] + a["hi"]) / 2  # noqa: E731
    pairs.sort(
        key=lambda p: (
            p[2] is None,
            -mid(p[2]) if p[2] else 0,
            name_of(p[0], 60).lower(),
        )
    )
    ages = [v for p in pairs if p[2] for v in p[2].values() if v is not None]
    at, af = value_axis(ages or [100], log=False, step=20)
    pa = {
        "x0": LEFT,
        "width": 260,
        "ticks": at,
        "frac": af,
        "fmt": tick_text,
        "title": "age (years)",
    }
    sx0, sw = LEFT + 290, 120
    W = sx0 + sw + 110
    XA = lambda v: LEFT + af(v) * 260  # noqa: E731
    axis = axis_strip(W, [pa], "ages and sex per dataset").replace(
        "</svg>",
        f'<rect x="{sx0}" y="3" width="9" height="9" class="corpus-q2"/><text x="{sx0 + 13}" y="11">female</text>'
        f'<rect x="{sx0 + 62}" y="3" width="9" height="9" class="corpus-q6"/><text x="{sx0 + 75}" y="11">male</text>'
        f'<text x="{sx0 + sw / 2}" y="29" text-anchor="middle" opacity="0.7">share of subjects</text></svg>',
    )
    h = PITCH * len(pairs) + 4
    body = [
        svg_open(W, h, "ages and sex per dataset", cls="corpus-bars"),
        grid_lines([pa], h),
    ]
    for j, (r, d, a, sx) in enumerate(pairs):
        tip = [f"{name_of(r, 60)} ({r['dataset_id']})"]
        if a:
            tip.append(f"ages {fmt_num(a['lo'] or a['mid'])}–{fmt_num(a['hi'] or a['mid'])}"
                       + (f", median {fmt_num(a['mid'])}" if a["mid"] is not None else ""))  # fmt: skip
        else:
            tip.append("ages unknown")
        sex_svg = ""
        if sx:
            m, f = sx
            fw = sw * f / (m + f)
            sex_svg = (f'<rect x="{sx0}" y="3" width="{fw:.1f}" height="10" class="corpus-q2"/>'
                       f'<rect x="{sx0 + fw:.1f}" y="3" width="{sw - fw:.1f}" height="10" class="corpus-q6"/>'
                       f'<text x="{sx0 + sw + 6}" y="12" opacity="0.75">{f:,} F · {m:,} M</text>')  # fmt: skip
            tip.append(f"{f:,} female, {m:,} male")
        else:
            tip.append("sex unknown")
        if d.get("tasks"):
            tip.append(d["tasks"])
        body.append(f'<g class="corpus-row" transform="translate(0,{j * PITCH})" data-tip="{e(" · ".join(tip))}">'
                    f'<text x="{LEFT - 6}" y="12" text-anchor="end">{e(label_of(r))}</text>'
                    f"{range_marks(a, XA, fill(r['status'])) if a else ''}{sex_svg}</g>")  # fmt: skip
    body.append("</svg>")
    html_ = scroll_frame(axis, "".join(body))
    aged = [p for p in pairs if p[2]]
    sexed = [p[3] for p in pairs if p[3]]
    cap = f"Ages known for {len(aged)} of {len(rows)} datasets, sex for {len(sexed)}"
    if len(aged) == 1:
        cap += f"; median age {fmt_num(mid(aged[0][2]))} ({name_of(aged[0][0], 40)})"
    elif aged:
        y, o = aged[-1], aged[0]
        cap += (f"; median ages run from {fmt_num(mid(y[2]))} ({name_of(y[0], 40)}) to {fmt_num(mid(o[2]))} "
                f"({name_of(o[0], 40)})")  # fmt: skip
    if sexed:
        m, f = sum(s[0] for s in sexed), sum(s[1] for s in sexed)
        cap += f"; {pct(f, m + f)} of the {m + f:,} subjects with a recorded sex are female"
    cap += ". Datasets with neither are not shown."
    return html_, cap


# The share of the tokens (%) at which each shade of the green ramp starts: corpus-q0 below the first edge, q7 from
# the last (half decades, so the long tail of small datasets spreads over the light shades).
SHARE_EDGES = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]


def share_shade(share_pct: float) -> int:
    """The ramp step (0..7) of a share of the tokens, in percent."""
    return sum(share_pct >= edge for edge in SHARE_EDGES)


def share_legend(width: float) -> str:
    """The ramp's eight swatches with their share ranges, under the treemap."""
    labels = ([f"< {SHARE_EDGES[0]:g} %"] + [f"{a:g}–{b:g} %" for a, b in zip(SHARE_EDGES, SHARE_EDGES[1:])]
              + [f"≥ {SHARE_EDGES[-1]:g} %"])  # fmt: skip
    sw = min(96.0, (width - 120) / len(labels))
    parts = [svg_open(120 + sw * len(labels), 34, "share of the tokens, colour legend", f"{120 + sw * len(labels):g}px"),
             '<text x="0" y="13" opacity="0.8">share of the tokens</text>']  # fmt: skip
    for k, lab in enumerate(labels):
        x = 120 + k * sw
        parts.append(f'<rect x="{x:.1f}" y="3" width="{sw - 3:.1f}" height="12" class="corpus-q{k}"/>'
                     f'<text x="{x + (sw - 3) / 2:.1f}" y="29" text-anchor="middle" opacity="0.75">{e(lab)}</text>')  # fmt: skip
    return "".join(parts) + "</svg>"


def paradigm_key(order: list[str], tokens: dict[str, float], tot: float) -> str:
    """Every paradigm group of the treemap with its share of the tokens, in the treemap's order (the small groups
    have no room for a label inside the chart).
    """
    share = lambda v: f"{100 * v / tot:.1f} %" if 100 * v < tot else pct(v, tot)  # noqa: E731 (no "0 %" for a small group)
    items = "".join(
        f'<li data-group="{e(g)}"><b>{e(g)}</b> {share(tokens[g])}</li>' for g in order
    )
    return f'<ul class="corpus-key" aria-label="paradigms by share of the tokens">{items}</ul>'


def tokens_chart(
    rows: list[dict[str, str]], recordings: list[dict[str, str]]
) -> tuple[str, str]:
    """Tokens per epoch per dataset as a squarified treemap grouped by paradigm (group outlined, named when it has
    room), each tile shaded by its share of the tokens on the green ramp (legend under the chart), and every
    paradigm listed with its share under it.
    """
    pairs = [
        (r, fnum(q["tokens"])) for r, q in joined(rows, recordings) if fnum(q["tokens"])
    ]
    if not pairs:
        return missing("token counts")
    groups: dict[str, list] = {}
    for r, t in pairs:
        groups.setdefault(r["paradigm"] or "unspecified", []).append((r, t))
    order = sorted(groups, key=lambda g: (-sum(t for _, t in groups[g]), g))
    W, H = 960, 480
    tot = sum(t for _, t in pairs)
    parts = [
        svg_open(W, H, "tokens per dataset, grouped by paradigm"),
        '<g class="corpus-tm">',
    ]
    labels = []
    for g, (gx, gy, gw, gh) in zip(
        order, squarify([sum(t for _, t in groups[g]) for g in order], 0, 0, W, H)
    ):
        leaves = sorted(groups[g], key=lambda p: (-p[1], p[0]["dataset_id"]))
        gt = sum(t for _, t in leaves)
        for (r, t), (x, y, w, h) in zip(
            leaves, squarify([t for _, t in leaves], gx, gy, gw, gh)
        ):
            shade = share_shade(100 * t / tot)
            parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" class="corpus-q{shade}" '
                         f'data-tokens="{t:.0f}" data-tip="{e(name_of(r, 60))} ({r["dataset_id"]}) · {fmt_tokens(t)} '
                         f'tokens, {pct(t, tot)} · {e(g)} · {e(SHORT[r["status"]])}"/>')  # fmt: skip
            if w >= 64 and h >= 30:
                chars = int(w / 6.6)
                text = label_of(r, max(chars - len(r["dataset_id"]) - 3, 4))
                text = (
                    text if len(text) <= chars else name_of(r, chars)
                )  # no room for the id: the name alone
                ink = "corpus-ink-hi" if shade >= 4 else "corpus-ink-lo"
                labels.append(f'<text x="{x + w / 2:.1f}" y="{y + h / 2:.1f}" text-anchor="middle" class="{ink}">'
                              f'{e(text)}<tspan x="{x + w / 2:.1f}" dy="13" opacity="0.85">'
                              f"{pct(t, tot)}</tspan></text>")  # fmt: skip
        parts.append(f'<rect x="{gx:.2f}" y="{gy:.2f}" width="{gw:.2f}" height="{gh:.2f}" fill="none" '
                     f'stroke="currentColor" stroke-width="2" data-group="{e(g)}" data-tokens="{gt:.0f}"/>')  # fmt: skip
        if gw >= 110 and gh >= 44:
            labels.append(f'<text class="corpus-lab" x="{gx + 6:.1f}" y="{gy + 15:.1f}">'
                          f"{e(label_of({'short_name': g}, int(gw / 7)))}</text>")  # fmt: skip
    parts.append("</g>" + "".join(labels) + "</svg>")
    pairs.sort(key=lambda p: -p[1])
    top3 = pairs[:3]
    cap = (f"{fmt_tokens(tot)} tokens per epoch over {len(pairs)} datasets: {name_of(pairs[0][0], 40)} alone holds "
           f"{pct(pairs[0][1], tot)}, the three largest ({', '.join(name_of(r, 40) for r, _ in top3)}) "
           f"{pct(sum(t for _, t in top3), tot)}; areas are tokens, colour is each dataset's share of them (darker is "
           f"larger, legend below), outlines group the datasets by the {len(order)} paradigms listed below.")  # fmt: skip
    group_tokens = {g: sum(t for _, t in groups[g]) for g in order}
    return "".join(parts) + share_legend(W) + paradigm_key(
        order, group_tokens, tot
    ), cap


def sankey_svg(rows: list[dict[str, str]], measure: str) -> tuple[str, list, dict]:
    """Archive -> licence, flows in hours or datasets; returns the SVG, the node values and the links."""
    keys = [
        lambda r: r["archive"] or "unspecified",
        lambda r: r["licence"] or "none stated",
    ]
    value = (lambda r: fnum(r["hours"]) or 0) if measure == "hours" else (lambda r: 1)
    nodes, links = sankey_flows(rows, keys, value)
    orders = [sorted(c, key=lambda n, c=c: (-c[n], n)) for c in nodes]
    count = [{} for _ in keys]
    for r in rows:
        if value(r):
            for c, k in enumerate(keys):
                count[c][k(r)] = count[c].get(k(r), 0) + 1
    top, nw, height = 10, 12, 340
    spans, bands = sankey_layout(nodes, orders, links, height)
    xs = [190, 560]
    W = xs[-1] + nw + 230
    H = (
        top + max(max(s[1] for s in sp.values()) for sp in spans) + 26
    )  # room for the column titles
    parts = [svg_open(W, H, f"archive to licence, by {measure}")]
    for (c, s, t), (ys0, ys1, yt0, yt1) in bands.items():
        x0, x1 = xs[c] + nw, xs[c + 1]
        xm = (x0 + x1) / 2
        look = 'class="corpus-fill-converted" fill-opacity="0.45"'
        v = links[(c, s, t)]
        tip = f"{s} → {t}: " + (f"{v:,.0f} h" if measure == "hours" else plural_ds(v))
        parts.append(f'<path d="M{x0} {top + ys0:.1f}C{xm} {top + ys0:.1f} {xm} {top + yt0:.1f} {x1} {top + yt0:.1f}'
                     f'L{x1} {top + yt1:.1f}C{xm} {top + yt1:.1f} {xm} {top + ys1:.1f} {x0} {top + ys1:.1f}Z" {look} '
                     f'data-from="{c}:{e(s)}" data-to="{c + 1}:{e(t)}" data-v="{v:g}" data-tip="{e(tip)}"/>')  # fmt: skip
    for c, sp in enumerate(spans):
        for n, (y0, y1) in sp.items():
            v, k = nodes[c][n], count[c][n]
            name = n
            look = 'fill="currentColor" fill-opacity="0.6"'
            amount = f"{v:,.0f} h" if measure == "hours" else f"{k}"
            tip = f"{name}: {plural_ds(k)}" + (
                f", {v:,.0f} h" if measure == "hours" else ""
            )
            x, anchor = (xs[c] - 6, "end") if c == 0 else (xs[c] + nw + 6, "start")
            parts.append(f'<g data-node="{c}:{e(n)}" data-v="{v:g}" data-tip="{e(tip)}">'
                         f'<rect x="{xs[c]}" y="{top + y0:.1f}" width="{nw}" height="{y1 - y0:.1f}" {look}/>'
                         f'<text class="corpus-lab" x="{x}" y="{top + (y0 + y1) / 2 + 4:.1f}" text-anchor="{anchor}">'
                         f"{e(name)} · {amount}</text></g>")  # fmt: skip
    for c, title in enumerate(("archive", "licence")):
        parts.append(
            f'<text x="{xs[c] + nw / 2}" y="{H - 1}" text-anchor="middle" opacity="0.6">{title}</text>'
        )
    parts.append("</svg>")
    return "".join(parts), nodes, links


def plural_ds(n: float) -> str:
    return f"{n:,.0f} dataset{'s' if n != 1 else ''}"


def flow_licence_chart(rows: list[dict[str, str]]) -> tuple[str, str]:
    """The Sankey in hours (default) and in datasets, switched by the ``flow`` toggle (the electrode map's
    ``data-corpus-show`` mechanism, its own group so the map is not switched with it).
    """
    hs, hn, _ = sankey_svg(rows, "hours")
    ds, _, _ = sankey_svg(rows, "datasets")
    toggle = ('<div class="corpus-toggle" role="group" aria-label="Flow width by" data-corpus-group="flow">'
              '<span class="corpus-toggle-label">Width by</span>'
              '<button type="button" data-value="hours" aria-pressed="true">Hours</button>'
              '<button type="button" data-value="datasets" aria-pressed="false">Datasets</button></div>')  # fmt: skip
    body = (f'{toggle}<div data-corpus-group="flow" data-corpus-state="hours"><div data-corpus-show="hours">{hs}</div>'
            f'<div data-corpus-show="datasets">{ds}</div></div>')  # fmt: skip
    tot = sum(hn[0].values())
    with_h = sum(1 for r in rows if fnum(r["hours"]))
    arch = max(hn[0], key=hn[0].get)
    lic = max(hn[1], key=hn[1].get)
    cap = (f"{hours_of(rows):,.0f} h over {with_h} of the {len(rows)} datasets: {arch} hosts {pct(hn[0][arch], tot)} and "
           f"{lic} covers {pct(hn[1][lic], tot)}")  # fmt: skip
    if with_h < len(rows):
        n = len(rows) - with_h
        cap += f"; {n} dataset{'s' if n != 1 else ''} without hours show{'s' if n == 1 else ''} in the datasets view only"
    return body, cap + "."


def montage_bands(ds: list[str], n_of: dict[str, int]) -> list[tuple[str, list[str]]]:
    """The datasets in channel-count bands, most electrodes first: (label, datasets) per non-empty band; the top band
    reads up to its largest dataset (``129–265``).
    """
    out = []
    for k in reversed(range(len(CHANNEL_BANDS))):
        grp = [d for d in ds if band_index(n_of[d], CHANNEL_BANDS) == k]
        if grp:
            lo, hi = CHANNEL_BANDS[k]
            out.append((f"{lo}–{hi or max(n_of[d] for d in grp)}", grp))
    return out


def montage_chart(
    rows: list[dict[str, str]],
    buckets: list[dict[str, str]],
    electrodes: list[dict],
    min_datasets: int = MONTAGE_MIN,
) -> tuple[str, str]:
    """The 10-20 / 10-10 names that at least ``min_datasets`` datasets use (rows, front to back then left to right)
    x the datasets (columns, by their number n of distinct electrodes, most first, in channel-count bands with a
    bracket above each), a cell filled when one of the dataset's channel sets carries the electrode. A column's
    tooltip reads k of n: k of the dataset's n electrodes are among the rows (a net with its own naming, EGI's
    E1…E129, shows only the names that coincide). Each column is one path of merged runs, so the fragment stays
    small; the body scrolls sideways under the electrode names, pinned on the left.
    """
    have = electrode_sets(buckets, electrodes)
    names, uses = montage_names(have, electrodes, min_datasets)
    if not names:
        return missing("electrode names shared by enough datasets")
    meta = by_id(rows)
    ds = [d for d in have if d in meta] or list(have)
    n_of = {d: len(have[d]) for d in ds}
    on_of = {d: sum(n in have[d] for n in names) for d in ds}
    label = lambda d: label_of(meta[d], 20) if d in meta else d  # noqa: E731
    title = lambda d: f"{name_of(meta[d], 60)} ({d})" if d in meta else d  # noqa: E731
    ds.sort(key=lambda d: (-n_of[d], -on_of[d], label(d).lower(), d))
    bands = montage_bands(ds, n_of)
    cw, bar, pitch, gap, pad = (
        14,
        12,
        10,
        8,
        4,
    )  # column pitch and bar width, row pitch, gap between bands
    top, foot, pin_w = (
        42,
        150,
        40,
    )  # band labels and brackets above, dataset labels below, electrode names
    rows_h = pitch * len(names)
    H = top + rows_h + foot
    W = pad + cw * len(ds) + gap * (len(bands) - 1) + pad
    # region guides: a faint line where the name's region changes (Fp, AF, F, … front to back)
    region = [TENTEN.match(n).group(1).lower() for n in names]
    cuts = [j for j in range(1, len(names)) if region[j] != region[j - 1]]
    guide = lambda x0, x1: "".join(  # noqa: E731
        f'<line x1="{x0}" x2="{x1}" y1="{top + j * pitch - 0.5}" y2="{top + j * pitch - 0.5}" stroke="currentColor" '
        f'stroke-opacity="0.18"/>'
        for j in cuts
    )
    pin = [svg_open(pin_w, H, "electrode names", fixed=True), guide(0, pin_w)]
    for j, n in enumerate(names):
        pin.append(f'<text x="{pin_w - 5}" y="{top + j * pitch + 8}" text-anchor="end" font-size="8.5" '
                   f'data-tip="{e(n)} · used by {uses[n]} datasets">{e(n)}</text>')  # fmt: skip
    pin.append("</svg>")
    body = [svg_open(W, H, "electrodes per dataset", fixed=True), guide(0, W)]
    x, ends = (
        float(pad),
        [-1e9, -1e9],
    )  # the right end of the band labels on the lower and upper line
    for b, (span, grp) in enumerate(bands):
        x0, x1 = x, x + cw * len(grp) - (cw - bar)
        text = (
            f"{span} channels · {plural_ds(len(grp))}"
            if b == 0
            else f"{span} · {len(grp)}"
        )
        est = 5.6 * len(text)  # font-size 10
        start, anchor, ax = (
            (x0, "start", x0) if x0 + est <= W else (x1 - est, "end", x1)
        )
        line = 0 if start >= ends[0] + 6 else 1 if start >= ends[1] + 6 else 0
        ends[line] = start + est
        yb = top - 8
        body.append(f'<g data-band="{e(span)}" data-count="{len(grp)}">'
                    f'<path d="M{x0:g} {yb + 4}V{yb}H{x1:g}V{yb + 4}" fill="none" stroke="currentColor" '
                    f'stroke-opacity="0.55"/><text x="{ax:g}" y="{yb - 4 - 12 * line}" text-anchor="{anchor}" '
                    f'font-size="10" font-weight="600">{e(text)}</text></g>')  # fmt: skip
        for d in grp:
            on = [n in have[d] for n in names]
            runs, k = [], 0
            while k < len(on):
                if on[k]:
                    j = k
                    while j < len(on) and on[j]:
                        j += 1
                    runs.append(
                        f"M{x:g} {top + k * pitch}h{bar}v{(j - k) * pitch - 1}h{-bar}z"
                    )
                    k = j
                else:
                    k += 1
            tip = (f"{title(d)} · {on_of[d]} of its {n_of[d]} electrodes among the {len(names)} rows · "
                   f"{span} channels")  # fmt: skip
            lx = x + bar / 2 + 3
            body.append(f'<g class="corpus-col" data-tip="{e(tip)}" data-dataset="{e(d)}" data-on="{on_of[d]}" '
                        f'data-n="{n_of[d]}"><rect x="{x:g}" y="{top}" width="{bar}" height="{rows_h - 1}" '
                        f'fill="currentColor" fill-opacity="0.06"/>'
                        + (f'<path d="{"".join(runs)}" class="{fill(meta[d]["status"] if d in meta else CONVERTED)}"/>' if runs else "")
                        + f'<text transform="translate({lx:g},{top + rows_h + 4}) rotate(-90)" text-anchor="end" '
                        f'font-size="8" data-tip="{e(tip)}">{e(label(d))}</text></g>')  # fmt: skip
            x += cw
        x += gap
    body.append("</svg>")
    counts = sorted(on_of.values())
    top_name = max(names, key=lambda n: (uses[n], -names.index(n)))
    own = sum(2 * on_of[d] < n_of[d] for d in ds)
    cap = (f"Columns are the {len(ds)} datasets, most electrodes first, in channel-count bands; rows are the "
           f"{len(names)} 10-20 / 10-10 names that at least {min_datasets} datasets use, front to back. {top_name} is "
           f"the most shared ({uses[top_name]} datasets); the median dataset carries {counts[len(counts) // 2]} of the "
           f"{len(names)}, and {own} dataset{'s use their' if own != 1 else ' uses its'} own naming (fewer than half of "
           f"{'their' if own != 1 else 'its'} electrodes among the rows), so {'their columns show' if own != 1 else 'its column shows'} "
           f"only the names that coincide. Hover a column for its k of n: k of the dataset's n distinct electrodes "
           f"are among the rows.")  # fmt: skip
    return hscroll_frame("".join(pin), "".join(body)), cap
