"""Shared page components of the corpus pages: a stat strip, a data table, a score grid, a row of steps, a workflow of
lanes merging into shared nodes and a section opener. Each returns an HTML string; ``corpus.css`` styles them under ``.corpus`` and ``corpus.js`` reveals them
(count-up numerals, sliding dots).

The pages use them through ``.. corpus-component:: <kind>`` (``corpus_figure.py``), whose CSV content
``from_rst`` turns into a call; ``fragments.py`` may call the functions directly for data-driven fragments.
Cell text is escaped, keeping rst's ``code`` and **bold**.
"""

from __future__ import annotations

import csv
import html
import re
from functools import partial

from docutils.utils.smartquotes import educate_tokens

e = html.escape
_INLINE = re.compile(r"``(.+?)``|\*\*(.+?)\*\*")
_SUB = re.compile(r"\|([A-Za-z0-9_]+)\|")
# where a step's code line may break besides spaces: after "(" (not "()"), "," and a "/" inside a path
_BREAK, _WBR = re.compile(r"\((?!\))|,|(?<=\w)/"), r"\g<0><wbr>"
PALETTE = 6  # colour slots corpus-c0..5 for groups and models

# 24 x 24 stroke icons, drawn in currentColor
ICONS = {
    "install": '<path d="M3 7l9-4 9 4-9 4-9-4zm0 0v10l9 4 9-4V7M12 11v10"/>',
    "download": '<path d="M12 3v12m0 0l-5-5m5 5l5-5M4 17v3h16v-3"/>',
    "licence": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
    "convert": '<path d="M4 9a8 8 0 0114-4l2 2M20 15a8 8 0 01-14 4l-2-2M20 3v4h-4M4 21v-4h4"/>',
    "merge": '<path d="M6 3v18M6 9c0 4 4 6 12 6M15 12l3 3-3 3"/>',
    "data": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 '
    '3s8-1.3 8-3"/>',
    "train": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 '
    '9h4M18 15h4"/>',
    "score": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>',
    "code": '<path d="M8 6l-6 6 6 6M16 6l6 6-6 6"/>',
}


def smart(text: str) -> str:
    """Sphinx's default smartquotes (curly quotes, dashes, ellipses), as the page's own text gets them."""
    return "".join(educate_tokens([("text", text)], "qDe", "en"))


def inline(text: str) -> str:
    """Escape ``text``, turning rst's ````code```` into ``<code>`` and ``**bold**`` into ``<b>``; smartquotes on all
    but the code.
    """
    pieces = _INLINE.split(text)  # text, code, bold, text, code, bold, …
    kinds = ["literal" if i % 3 == 1 else "text" for i in range(len(pieces))]
    done = educate_tokens([(k, p or "") for k, p in zip(kinds, pieces)], "qDe", "en")
    tags = ("{}", "<code>{}</code>", "<b>{}</b>")
    return "".join(
        tags[i % 3].format(e(t))
        for i, (p, t) in enumerate(zip(pieces, done))
        if p is not None
    )


def number(text: str) -> float | None:
    """The value a cell shows: ``"**9,427**"`` -> 9427.0; blank or a dash -> None."""
    try:
        return float(re.sub(r"[*,\s]", "", text))
    except ValueError:
        return None


def stat_strip(stats: list[tuple[str, ...]]) -> str:
    """A page opener's band of big numbers: (value, label) or (value, label, note) each. A value starting with a
    numeral counts up on reveal (its suffix, such as ``" TB"``, stays); a long value shrinks to fit its cell.
    """
    cells = []
    for value, label, *note in stats:
        sub = (
            f'<span class="corpus-c-note">{inline(note[0])}</span>'
            if note and note[0]
            else ""
        )
        cells.append(f'<div class="corpus-c-stat"><b class="corpus-c-num" style="--corpus-c-len:{max(len(value), 4)}">{e(value)}</b>'
                     f'<span class="corpus-c-rule corpus-bar-anim"></span>'
                     f'<span class="corpus-c-lab">{inline(label)}</span>{sub}</div>')  # fmt: skip
    return f'<div class="corpus-c corpus-c-stats">{"".join(cells)}</div>'


def _cell(c: str, wrap: bool) -> str:
    """A wrapping column's cell is left-aligned text; elsewhere numbers, blanks and dashes are right-aligned."""
    if wrap:
        return f'<td class="corpus-c-wrap">{inline(c)}</td>'
    if number(c) is not None or c.strip() in ("", "—", "-"):
        return f'<td class="corpus-n">{inline(c)}</td>'
    return f"<td>{inline(c)}</td>"


def _table_row(cells: list[str], wraps: list[bool], cls: str = "") -> str:
    """The first cell heads the row."""
    first, *rest = cells
    tds = "".join(_cell(c, w) for c, w in zip(rest, wraps[1:]))
    return f'<tr{cls}><th scope="row">{inline(first)}</th>{tds}</tr>'


def data_table(
    header: list[str],
    rows: list[list[str]],
    *,
    group: str = "",
    foot: int = 0,
    wrap: list[str] | None = None,
    label: str = "",
) -> str:
    """A table in the paradigm summary's style (``corpus-paradigm-table``): the first column heads each row, numbers
    are right-aligned, the last ``foot`` rows are totals (bold, at the bottom). ``group`` names a column whose value
    labels a run of rows: it becomes a coloured group row and is not shown. ``wrap`` names the text columns that wrap
    (left-aligned, whatever their cells look like). Cells keep the text given.
    """
    wrap = wrap or []
    for name in wrap + ([group] if group else []):
        if name not in header:
            raise ValueError(f"column {name!r} is not in the header {header}")
    if any(len(r) != len(header) for r in rows):
        raise ValueError(f"every row needs {len(header)} cells")
    g = header.index(group) if group else None
    show = [j for j in range(len(header)) if j != g]
    wraps = [header[j] in wrap for j in show]
    body, tail = (rows[:-foot], rows[-foot:]) if foot else (rows, [])
    groups: list[str] = []
    tbodies: list[list[str]] = [
        []
    ]  # one per run of a group, so its rowgroup header scopes only it
    for i, r in enumerate(body):
        cls = ""
        if g is not None:
            if r[g] not in groups:
                groups.append(r[g])
            k = groups.index(r[g]) % PALETTE
            if i == 0 or r[g] != body[i - 1][g]:
                tbodies.append([f'<tr class="corpus-c-grp corpus-c-g{k}"><th scope="rowgroup" colspan="{len(show)}">'
                                f"<i></i>{inline(r[g])}</th></tr>"])  # fmt: skip
            cls = f' class="corpus-c-g{k}"'
        tbodies[-1].append(_table_row([r[j] for j in show], wraps, cls))
    tbody = "".join(f"<tbody>{''.join(t)}</tbody>" for t in tbodies if t)
    head = "".join(f'<th scope="col">{inline(header[j])}</th>' for j in show)
    tfoot = (
        f"<tfoot>{''.join(_table_row([r[j] for j in show], wraps) for r in tail)}</tfoot>"
        if tail
        else ""
    )
    return (f'<div class="corpus-table-wrap" tabindex="0" role="region" aria-label="{e(label or header[0])}">'
            f'<table class="corpus-table corpus-paradigm-table{" corpus-c-wrapped" if wrap else ""}"><thead><tr>{head}</tr></thead>'
            f"{tbody}{tfoot}</table></div>")  # fmt: skip


def _score_row(
    name: str, vals: list, models: list[str], lo: float, span: float, digits: int
) -> str:
    """One task's heat cells and dots; the best at the shown precision marked (all of a tie)."""
    shown = [None if v is None else round(v, digits) for v in vals]
    best = max((v for v in shown if v is not None), default=None)
    heat, dots = [], []
    for j, v in enumerate(vals):
        if v is None:
            heat.append('<td class="corpus-c-heat corpus-c-none">—</td>')
            continue
        mark = " corpus-c-best" if shown[j] == best else ""
        heat.append(
            f'<td class="corpus-c-heat{mark}" style="--v:{(v - lo) / span:.3f}">{v:.{digits}f}</td>'
        )
        dots.append(f'<span class="corpus-c-dot corpus-c-m{j % PALETTE}{mark}" style="--x:{(v - lo) / span:.3f}"'
                    f' data-tip="{e(models[j])}: {v:.{digits}f}"></span>')  # fmt: skip
    return (f'<tr><th scope="row">{inline(name)}</th>{"".join(heat)}'
            f'<td class="corpus-c-dots"><span class="corpus-c-axis"></span>{"".join(dots)}</td></tr>')  # fmt: skip


def _means(scores: list[list[float | None]], n: int) -> list[float | None]:
    """Each model's mean over the tasks; None for a model missing a task."""
    cols = list(zip(*scores)) if scores else [() for _ in range(n)]
    return [None if not c or None in c else sum(c) / len(c) for c in cols]


def score_grid(tasks: list[str], models: list[str], scores: list[list[float | None]], *, digits: int = 3,
               label: str = "Scores") -> str:  # fmt: skip
    """Per-task scores of several models (higher is better): a heat cell per score, a dot per model on a shared
    axis, the best of each row marked (ties at the shown precision all marked) and a mean row over the tasks (blank
    for a model missing a task). ``scores[i][j]`` is task ``i``, model ``j``; None is a missing score.
    """
    if len(scores) != len(tasks) or any(len(r) != len(models) for r in scores):
        raise ValueError(f"scores must be {len(tasks)} tasks x {len(models)} models")
    means = _means(scores, len(models))
    known = [v for r in scores for v in r if v is not None]
    lo, hi = min(known + [0.0]), max(known + [0.0])
    span = (hi - lo) or 1.0

    head = "".join(f'<th scope="col"><i class="corpus-c-sw corpus-c-m{j % PALETTE}"></i>{inline(m)}</th>'
                   for j, m in enumerate(models))  # fmt: skip
    body = "".join(
        _score_row(t, r, models, lo, span, digits) for t, r in zip(tasks, scores)
    )
    return (f'<div class="corpus-c corpus-c-gridwrap" role="region" tabindex="0" aria-label="{e(label)}">'
            f'<table class="corpus-c-grid"><thead><tr><th scope="col">Task</th>{head}'
            f'<th scope="col" class="corpus-c-dots-h">{lo:.{digits}f} … {hi:.{digits}f}</th></tr></thead>'
            f"<tbody>{body}</tbody><tfoot>{_score_row('mean', means, models, lo, span, digits)}</tfoot></table></div>")  # fmt: skip


def _icon(name: str) -> str:
    if name not in ICONS:
        raise ValueError(f"unknown icon {name!r}; known: {', '.join(ICONS)}")
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')  # fmt: skip


def steps(items: list[tuple[str, ...]]) -> str:
    """Numbered step cards with icons: (icon, title, text) or (icon, title, text, code) each; ``icon`` is a key of
    ``ICONS``. An arrow joins consecutive cards (downwards on a narrow screen). The code line breaks only at spaces and
    after ``(``, ``,`` and a ``/`` inside a path, so an identifier stays whole.
    """
    lis = []
    for k, (icon, title, text, *code) in enumerate(items, 1):
        svg = _icon(icon)
        tail = (
            f'<code class="corpus-c-step-code">{_BREAK.sub(_WBR, e(code[0]))}</code>'
            if code and code[0]
            else ""
        )
        lis.append(f'<li class="corpus-c-step"><span class="corpus-c-step-top"><span class="corpus-c-step-n">{k:02d}</span>'
                   f'<span class="corpus-c-ico">{svg}</span></span><b class="corpus-c-step-t">{inline(title)}</b>'
                   f'<span class="corpus-c-step-s">{inline(text)}</span>{tail}</li>')  # fmt: skip
    return f'<ol class="corpus-c corpus-c-steps" style="--corpus-c-n:{len(items)}">{"".join(lis)}</ol>'


def _flow_node(icon: str, title: str, detail: str, cls: str = "") -> str:
    sub = f'<span class="corpus-c-flow-s">{inline(detail)}</span>' if detail else ""
    return (f'<li class="corpus-c-flow-node{cls}"><span class="corpus-c-ico">{_icon(icon)}</span>'
            f'<b class="corpus-c-flow-t">{inline(title)}</b>{sub}</li>')  # fmt: skip


def flow(lanes: list[tuple[str, list[tuple[str, str, str]]]], join: list[tuple[str, str, str]],
         label: str = "Workflow") -> str:  # fmt: skip
    """A workflow: lanes of (icon, title, detail) nodes, one row each, left to right, converging into the shared
    ``join`` nodes on their right, the last emphasised; stacked on a narrow screen. Each lane is an ordered list named
    by its label (shown as an eyebrow); the connectors are drawn by the CSS, out of the accessibility tree.
    """
    cols = max(len(nodes) for _, nodes in lanes)
    rows = "".join(f'<div class="corpus-c-flow-lane"><p class="corpus-c-flow-lab" aria-hidden="true">'
                   f'{inline(name)}</p><ol class="corpus-c-flow-nodes" aria-label="{e(smart(name))}">'
                   f'{"".join(_flow_node(*n) for n in nodes)}</ol></div>'
                   for name, nodes in lanes)  # fmt: skip
    ends = "".join(
        _flow_node(*n, cls=" corpus-c-flow-end" if i == len(join) - 1 else "")
        for i, n in enumerate(join)
    )
    return (f'<div class="corpus-c corpus-c-flow" role="group" aria-label="{e(smart(label))}" style="--corpus-c-cols:{cols};'
            f'--corpus-c-lanes:{len(lanes)};--corpus-c-tpl:minmax(0,{cols}fr) minmax(0,{len(join)}fr)">{rows}'
            f'<ol class="corpus-c-flow-nodes corpus-c-flow-join" aria-label="then">{ends}</ol></div>')  # fmt: skip


def _flow_rows(rows: list[list[str]], lanes: str) -> tuple[list, list]:
    """The ``flow`` directive's CSV (header ``lane, icon, title, detail``) and ``:lanes:`` option (``key=label``, comma
    separated) as ``flow``'s lanes, in the option's order, and join nodes (lane ``join``).
    """
    if not rows or rows[0] != ["lane", "icon", "title", "detail"]:
        raise ValueError("the first row must be the header: lane, icon, title, detail")
    pairs = [
        kv.split("=", 1) for kv in re.split(r",\s*(?=[\w-]+\s*=)", lanes.strip()) if kv
    ]
    if not pairs or any(len(kv) != 2 for kv in pairs):
        raise ValueError(f":lanes: must be key=label, key=label; got {lanes!r}")
    labels = {k.strip(): v.strip() for k, v in pairs}
    nodes: dict[str, list] = {k: [] for k in [*labels, "join"]}
    for r in rows[1:]:
        if len(r) != 4:
            raise ValueError(f"every row needs lane, icon, title, detail: {r}")
        if r[0] not in nodes:
            raise ValueError(
                f"lane {r[0]!r} is not in :lanes: ({', '.join(labels)}) nor join"
            )
        _icon(r[1])
        nodes[r[0]].append(tuple(r[1:]))
    for k in nodes:
        if not nodes[k]:
            raise ValueError("no join row: the lanes must merge into a node of lane join" if k == "join"
                             else f"lane {k!r} of :lanes: has no row")  # fmt: skip
    return [(labels[k], nodes[k]) for k in labels], nodes["join"]


def section_opener(eyebrow: str, title: str, lede: str = "", level: int = 2) -> str:
    """Eyebrow label, big title, one-line lede. Placed right under a section heading, it replaces it on screen (the
    CSS hides that heading; the title is a heading of ``level`` for assistive technology, the TOC keeps the section).
    """
    sub = f'<p class="corpus-c-lede">{inline(lede)}</p>' if lede else ""
    return (
        f'<header class="corpus-c corpus-c-opener"><p class="corpus-c-eyebrow">{inline(eyebrow)}</p>'
        f'<p class="corpus-c-title" role="heading" aria-level="{int(level)}">{inline(title)}</p>{sub}</header>'
    )


def _parse(
    lines: list[str], options: dict, numbers: dict[str, str]
) -> tuple[list[list[str]], dict]:
    """The directive's CSV rows and options, ``|key|`` replaced by the corpus number of that key (``numbers.inc``)."""
    unknown = [
        k
        for k in _SUB.findall("\n".join(lines + [str(v) for v in options.values()]))
        if k not in numbers
    ]
    if unknown:
        raise ValueError(f"unknown number |{unknown[0]}|")
    sub = partial(_SUB.sub, lambda m: numbers[m[1]])
    rows = [
        [sub(c.strip()) for c in r]
        for r in csv.reader([ln for ln in lines if ln.strip()], skipinitialspace=True)
    ]
    return rows, {k: sub(v) if isinstance(v, str) else v for k, v in options.items()}


def from_rst(
    kind: str, lines: list[str], options: dict, numbers: dict[str, str]
) -> str:
    """The ``corpus-component`` directive's content (CSV lines) and options as one component's HTML. A table or grid
    without a caption is labelled by its ``section`` option (the directive passes the section title).
    """
    rows, opt = _parse(lines, options, numbers)
    label = opt.get("caption") or opt.get("section", "")
    if kind == "stats":
        return stat_strip([tuple(r) for r in rows])
    if kind == "steps":
        return steps([tuple(r) for r in rows])
    if kind == "flow":
        return flow(*_flow_rows(rows, opt.get("lanes", "")), label=label or "Workflow")
    if kind == "opener":
        return section_opener(
            opt.get("eyebrow", ""),
            opt["title"],
            opt.get("lede", ""),
            opt.get("level", 2),
        )
    if kind == "table":
        wrap = [w.strip() for w in opt["wrap"].split(",")] if opt.get("wrap") else None
        return data_table(rows[0], rows[1:], group=opt.get("group", ""), foot=opt.get("foot", 0), wrap=wrap,
                          label=label)  # fmt: skip
    if kind == "score-grid":
        scores = [[number(c) for c in r[1:]] for r in rows[1:]]
        return score_grid(
            [r[0] for r in rows[1:]], rows[0][1:], scores, label=label or "Scores"
        )
    raise ValueError(f"unknown component {kind!r}")


def _list_table(caption: str, rows: list[list[str]]) -> list[str]:
    out = [f".. list-table:: {caption}".rstrip(), "   :header-rows: 1", ""]
    for r in rows:
        out += [f"   * - {r[0]}".rstrip()] + [f"     - {c}".rstrip() for c in r[1:]]
    return out


def as_rst(kind: str, lines: list[str], options: dict, numbers: dict[str, str]) -> str:
    """The same component as plain rst, for builders other than HTML (the markdown pages and ``llms-full.txt``):
    numbers substituted, no icons; a table or grid as a list-table (the grid with its mean row, the best in bold).
    """
    rows, opt = _parse(lines, options, numbers)
    if kind == "opener":
        head = " · ".join(x for x in (opt.get("eyebrow"), opt.get("title")) if x)
        out = [f"**{head}.** {opt.get('lede', '')}".rstrip()]
    elif kind == "stats":
        out = [
            f"- **{r[0]}** {r[1]}" + (f" — {r[2]}" if len(r) > 2 and r[2] else "")
            for r in rows
        ]
    elif kind == "steps":
        out = [
            f"#. **{r[1]}**: {r[2]}" + (f" (``{r[3]}``)" if len(r) > 3 and r[3] else "")
            for r in rows
        ]
    elif kind == "flow":
        lanes, join = _flow_rows(rows, opt.get("lanes", ""))
        out = ([opt["caption"], ""] if opt.get("caption") else []) + [
            f"- **{name}**: "
            + " → ".join(t + (f" ({d})" if d else "") for _, t, d in ns)
            for name, ns in [*lanes, ("then", join)]
        ]
    elif kind == "table":
        out = _list_table(opt.get("caption", ""), rows)
    elif kind == "score-grid":
        scores = [[number(c) for c in r[1:]] for r in rows[1:]]
        body = [[r[0]] + list(v) for r, v in zip(rows[1:], scores)] + [
            ["mean"] + _means(scores, len(rows[0]) - 1)
        ]
        cells = [rows[0]]
        for name, *vals in body:
            best = max((round(v, 3) for v in vals if v is not None), default=None)
            cells.append([name] + ["—" if v is None else f"**{v:.3f}**" if round(v, 3) == best else f"{v:.3f}"
                                   for v in vals])  # fmt: skip
        out = _list_table(opt.get("caption", ""), cells)
    else:
        raise ValueError(f"unknown component {kind!r}")
    return "\n".join(out) + "\n"
