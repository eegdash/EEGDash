"""The shared page components: structure, escaping, best-in-row marks, groups and totals, the rst entry point."""

from __future__ import annotations

import re

import pytest
from plot_corpus.components import (
    as_rst,
    data_table,
    flow,
    from_rst,
    inline,
    score_grid,
    section_opener,
    stat_strip,
    steps,
)

from .conftest import DOCS


def test_text_is_escaped_keeping_code_and_bold():
    out = data_table(["dataset", "n"], [["``nm<1>``", "**1,190**"], ["<script>", "3"]])
    assert "<code>nm&lt;1&gt;</code>" in out and "<b>1,190</b>" in out
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "<b>&lt;x&gt;</b>" in stat_strip([("5", "**<x>**")])


def test_data_table_is_the_paradigm_style_with_totals_and_groups():
    rows = [["a", "blocked", "765", ""], ["b", "gated", "9,427", "19.56"], ["c", "gated", "—", "x"],
            ["**the 3**", "", "**10,192**", ""]]  # fmt: skip
    out = data_table(["dataset", "kind", "samples", "GB"], rows, group="kind", foot=1)
    assert 'class="corpus-table corpus-paradigm-table"' in out
    assert "corpus-c-bar" not in out and "width:" not in out  # no inline bars
    assert ">kind<" not in out  # the group column is not shown
    groups = re.findall(
        r'<tr class="corpus-c-grp corpus-c-g(\d)"><th scope="rowgroup" colspan="3"><i></i>(\w+)',
        out,
    )
    assert groups == [("0", "blocked"), ("1", "gated")]
    assert out.count('<tr class="corpus-c-g1"><th scope="row">') == 2
    assert re.search(r"<tfoot><tr><th scope=\"row\"><b>the 3</b></th>.*</tfoot>", out)
    # numbers, blanks and dashes right-aligned; text not
    assert (
        '<td class="corpus-n">9,427</td>' in out
        and '<td class="corpus-n">—</td>' in out
    )
    assert '<td class="corpus-n"></td>' in out and "<td>x</td>" in out
    with pytest.raises(ValueError, match="every row"):
        data_table(["a", "b"], [["1"]])


def test_wrap_columns_are_left_aligned_text():
    out = data_table(
        ["setting", "default", "meaning"],
        [["``JOBS``", "8", "files at a time, 12"]],
        wrap=["meaning"],
    )
    assert (
        '<td class="corpus-n">8</td>' in out
        and '<td class="corpus-c-wrap">files at a time, 12</td>' in out
    )
    assert "corpus-paradigm-table corpus-c-wrapped" in out
    rst = from_rst(
        "table", ["k, value, detail", "samples, 5, x"], {"wrap": "value, detail"}, {}
    )
    assert rst.count('class="corpus-c-wrap"') == 2
    with pytest.raises(ValueError, match="not in the header"):
        data_table(["a", "b"], [["1", "2"]], wrap=["c"])


def test_score_grid_marks_the_best_of_each_row_and_the_mean():
    out = score_grid(["T1", "T2"], ["released", "ours"], [[0.377, 0.391], [0.5, 0.5]])
    rows = re.findall(r"<tr>(.*?)</tr>", out)
    best = [
        re.findall(r'<td class="corpus-c-heat( corpus-c-best)?"', r) for r in rows[1:]
    ]
    assert best == [
        ["", " corpus-c-best"],
        [" corpus-c-best", " corpus-c-best"],
        ["", " corpus-c-best"],
    ]  # ties
    assert (
        '<tfoot><tr><th scope="row">mean</th>' in out
        and ">0.439<" in out
        and ">0.446<" in out
    )
    # dots on one axis from min(0, scores) to the largest score
    xs = [float(x) for x in re.findall(r"--x:([\d.]+)", rows[1])]
    assert xs == [
        pytest.approx(0.377 / 0.5, abs=1e-3),
        pytest.approx(0.391 / 0.5, abs=1e-3),
    ]
    missing = score_grid(["T1"], ["a", "b"], [[0.1, None]])
    assert (
        "corpus-c-none" in missing and missing.count("corpus-c-heat corpus-c-best") == 2
    )  # T1 and a's mean
    with pytest.raises(ValueError, match="tasks x"):
        score_grid(["T1"], ["a"], [[0.1, 0.2]])


def test_steps_and_opener():
    out = steps(
        [
            ("install", "Install", "pip", "pip install eegdash"),
            ("download", "Download", "the store"),
        ]
    )
    assert (
        re.findall(r'corpus-c-step-n">(\d+)<', out) == ["01", "02"]
        and "--corpus-c-n:2" in out
    )
    assert (
        out.count("<svg") == 2
        and '<code class="corpus-c-step-code">pip install eegdash</code>' in out
    )
    # identifiers stay whole: breaks only at spaces, after ( , and a / inside a path
    code = steps(
        [
            (
                "code",
                "a",
                "b",
                "bash patches/apply_patches.sh ../x /data f() x(a=True, b)",
            )
        ]
    )
    assert (
        "bash patches/<wbr>apply_patches.sh ../x /data f() x(<wbr>a=True,<wbr> b)"
        in code
    )
    css = (DOCS / "source/_static/css/corpus.css").read_text()
    step_css = re.search(r"\.corpus-c-step-code \{([^}]*)\}", css)[1]
    assert "overflow-wrap: normal" in step_css and "break-word" not in step_css
    # a long stat value shrinks with its length
    assert "--corpus-c-len:11" in stat_strip([("28 h 42 min", "training")])
    with pytest.raises(ValueError, match="unknown icon"):
        steps([("rocket", "a", "b")])
    op = section_opener("01 · Goal", "The data", "One line.", level=3)
    assert 'role="heading" aria-level="3">The data<' in op and "corpus-c-lede" in op


FLOW = ["lane, icon, title, detail", "private, download, Obtain, from NEDC", 'private, convert, Convert, "11, |n|"',
        "public, download, Download, reve-v0", "join, merge, Merge, onto a new corpus", "join, data, full-v0, 89"]  # fmt: skip
LANES = {
    "lanes": "private=Not redistributable · each holder, public=Public",
    "caption": "How it is built.",
}


def test_flow_lanes_merge_into_the_join():
    out = from_rst("flow", FLOW, LANES, {"n": "432"})
    lanes = re.findall(
        r'<ol class="corpus-c-flow-nodes" aria-label="([^"]+)">(.*?)</ol>', out
    )
    assert [name for name, _ in lanes] == [
        "Not redistributable · each holder",
        "Public",
    ]
    titles = [re.findall(r'corpus-c-flow-t">([^<]+)<', nodes) for _, nodes in lanes]
    assert titles == [["Obtain", "Convert"], ["Download"]] and "11, 432" in out
    join = re.search(
        r'<ol class="corpus-c-flow-nodes corpus-c-flow-join" aria-label="then">(.*?)</ol>',
        out,
    )[1]
    assert re.findall(r'<li class="corpus-c-flow-node( corpus-c-flow-end)?">.*?flow-t">([^<]+)<', join) == [
        ("", "Merge"), (" corpus-c-flow-end", "full-v0")]  # fmt: skip
    assert (
        'role="group" aria-label="How it is built."' in out and out.count("<svg") == 5
    )
    assert (
        "--corpus-c-cols:2;--corpus-c-lanes:2;" in out
        and '<p class="corpus-c-flow-lab" aria-hidden="true">Public' in out
    )
    assert (
        flow([("a", [("data", "x", "")])], [("data", "y", "")]).count("corpus-c-flow-s")
        == 0
    )


@pytest.mark.parametrize(
    ("lines", "lanes", "match"),
    [
        (FLOW[:1] + ["other, data, x, y"] + FLOW[1:], LANES["lanes"], "lane 'other' is not in :lanes:"),
        (FLOW[:1] + ["private, rocket, x, y"] + FLOW[1:], LANES["lanes"], "unknown icon"),
        (FLOW[:-2], LANES["lanes"], "no join row"),
        (FLOW, LANES["lanes"] + ", spare=Spare", "lane 'spare' of :lanes: has no row"),
        (FLOW, "", ":lanes: must be key=label"),
        (FLOW[1:], LANES["lanes"], "header"),
        (FLOW + ["join, data, x"], LANES["lanes"], "every row needs"),
    ],
)  # fmt: skip
def test_flow_input_is_checked(lines, lanes, match):
    for render in (from_rst, as_rst):
        with pytest.raises(ValueError, match=match):
            render("flow", lines, {"lanes": lanes}, {"n": "1"})


def test_from_rst_reads_csv_and_corpus_numbers():
    nums = {"v0_hours": "13,854", "v0_tokens": "6.16 B"}
    out = from_rst(
        "stats",
        ['|v0_hours|, hours, "public, CC"', "", "|v0_tokens|, tokens"],
        {},
        nums,
    )
    assert (
        re.findall(r'corpus-c-num"[^>]*>([^<]+)<', out) == ["13,854", "6.16 B"]
        and "public, CC" in out
    )
    grid = from_rst(
        "score-grid", ["task, released, ours", "FACED, 0.167, 0.178"], {}, {}
    )
    assert (
        '<td class="corpus-c-heat corpus-c-best" style="--v:1.000">0.178</td>' in grid
    )
    table = from_rst(
        "table", ["dataset, samples", "a, 1", "**all**, **1**"], {"foot": 1}, {}
    )
    assert "<tfoot>" in table
    with pytest.raises(ValueError, match="unknown number"):
        from_rst("stats", ["|nope|, x"], {}, nums)
    with pytest.raises(ValueError, match="unknown component"):
        from_rst("chart", ["a"], {}, {})


def test_components_are_revealed_and_styled():
    js = (DOCS / "source/_static/js/corpus.js").read_text()
    css = (DOCS / "source/_static/css/corpus.css").read_text()
    assert ".corpus-c-stat" in js and '".corpus-tk-big, .corpus-c-num"' in js
    section = css.split("shared page components")[1]
    assert (
        "prefers-reduced-motion" in section
        and 'html[data-theme="dark"] .corpus' in section
    )


def test_each_group_has_its_own_tbody_and_tables_are_labelled():
    rows = [["a", "x", "1"], ["b", "x", "2"], ["c", "y", "3"]]
    out = data_table(["id", "g", "n"], rows, group="g")
    bodies = re.findall(r"<tbody>(.*?)</tbody>", out)
    assert len(bodies) == 2 and all(
        b.startswith('<tr class="corpus-c-grp') for b in bodies
    )
    assert data_table(["id", "n"], [["a", "1"]]).count("<tbody>") == 1
    # no caption: the section title labels the region, so tables of one page differ
    one = from_rst(
        "table", ["setting, meaning", "a, b"], {"section": "5.1 download.sh"}, {}
    )
    assert 'aria-label="5.1 download.sh"' in one


def test_component_text_gets_the_page_smartquotes_but_code_does_not():
    out = inline("the store's \"root\" ``it's`` **don't** -- x...")
    assert out == "the store’s “root” <code>it&#x27;s</code> <b>don’t</b> – x…"


@pytest.mark.parametrize(
    ("kind", "lines", "options", "want"),
    [
        ("opener", [], {"eyebrow": "01 · Data", "title": "What it adds", "lede": "Eleven |n|."},
         "**01 · Data · What it adds.** Eleven 16."),
        ("opener", [], {"eyebrow": "01 · Data", "lede": "Eleven."}, "**01 · Data.** Eleven."),
        ("stats", ["|n|, GPUs, four machines", "17, epochs"], {}, "- **16** GPUs — four machines\n- **17** epochs"),
        ("steps", ["install, Install, EEGDash, pip install x", "train, Train, |n| GPUs"], {},
         "#. **Install**: EEGDash (``pip install x``)\n#. **Train**: 16 GPUs"),
        ("score-grid", ["task, a, b", "T1, 0.1, 0.2", "T2, 0.3, —"], {"caption": "S"},
         "   * - mean\n     - **0.200**\n     - —"),
        ("table", ["a, b", "x, ", "**t**, |n|"], {}, "   * - x\n     -\n   * - **t**\n     - 16"),
        ("flow", FLOW, LANES, "How it is built.\n\n- **Not redistributable · each holder**: Obtain (from NEDC) → "
         "Convert (11, 16)\n- **Public**: Download (reve-v0)\n- **then**: Merge (onto a new corpus) → full-v0 (89)"),
    ],
)  # fmt: skip
def test_other_builders_get_plain_rst_with_numbers_and_no_icons(
    kind, lines, options, want
):
    text = as_rst(kind, lines, options, {"n": "16"})
    assert want in text and "|n|" not in text and "install," not in text
