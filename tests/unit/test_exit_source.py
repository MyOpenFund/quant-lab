"""The table of exits as a file source: refusals, fingerprints, look-ahead wrappers."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from quant_lab.data.snapshot import catalog_fingerprint, collect_inputs
from quant_lab.errors import QuantLabError
from quant_lab.pit.view import PointInTimeView
from quant_lab.sources.files import FileExits
from quant_lab.sources.registry import Catalog, get_source

HEADER = "entity,exit_day,reason,return,basis,source\n"
GOOD = (
    "B,2024-03-01,takeover,0.02,measured,merger terms\n"
    "A,2024-02-01,failure,-1,measured,plan\n"
    "A,2023-02-01,move,0,assumed,notice\n"
    "C,2024-02-01,failure,-0.55,assumed,standard guess\n"
    "D,2024-02-01,unknown,,assumed,nothing found\n"
)


def write(tmp_path, body, name="exits.csv"):
    p = tmp_path / name
    p.write_text(HEADER + body, encoding="utf-8")
    return p


def test_rows_are_read_and_sorted(tmp_path):
    src = get_source("files", "exits", path=str(write(tmp_path, GOOD)))
    assert src.problems() == []
    rows = src.exit_rows()
    assert [(r.entity, r.exit_day) for r in rows[:3]] == [
        ("A", date(2023, 2, 1)),
        ("A", date(2024, 2, 1)),
        ("B", date(2024, 3, 1)),
    ]
    assert rows[1].ret == -1.0 and rows[2].ret == 0.02 and rows[4].ret is None
    assert rows[2].source == "merger terms"


def test_parquet_with_dates_and_missing_returns(tmp_path):
    p = tmp_path / "exits.parquet"
    pd.DataFrame(
        {
            "entity": ["A", "B"],
            "exit_day": [date(2024, 2, 1), date(2024, 3, 1)],
            "reason": ["takeover", "failure"],
            "return": [0.01, np.nan],
            "basis": ["measured", "assumed"],
            "source": ["x", "y"],
        }
    ).to_parquet(p)
    a, b = FileExits(p).exit_rows()
    assert (a.exit_day, a.ret, b.ret) == (date(2024, 2, 1), 0.01, None)


@pytest.mark.parametrize(
    ("line", "code", "word"),
    [
        (",2024-02-01,failure,,assumed,x", "bad_exit_row", "entity"),
        ("A,,failure,,assumed,x", "bad_exit_row", "exit_day"),
        ("A,01/02/2024,failure,,assumed,x", "bad_exit_row", "exit_day"),
        ("A,2024-02-01,merger,,assumed,x", "bad_exit_row", "reason"),
        ("A,2024-02-01,failure,,guess,x", "bad_exit_row", "basis"),
        ("A,2024-02-01,failure,,assumed,", "bad_exit_row", "source"),
        ("A,2024-02-01,failure,,measured,x", "bad_exit_row", "needs a return"),
        ("A,2024-02-01,failure,-30,measured,x", "bad_exit_row", "decimal"),
        ("A,2024-02-01,failure,nan,measured,x", "bad_exit_row", "finite"),
        ("A,2024-02-01,failure,inf,measured,x", "bad_exit_row", "finite"),
        ("A,2024-02-01,failure,abc,measured,x", "bad_exit_row", "number"),
        ("A,2024-02-01,failure,-0_5,measured,x", "bad_exit_row", "number"),
        ("A,2024-02-01,failure,-0.5,measured,x, and y", "bad_exit_row", "7 field(s)"),
        ("A,2024-02-01,failure,-0.5", "bad_exit_row", "4 field(s)"),
        ("A,2024-02-01,move,0.1,measured,x", "bad_exit_row", "move"),
        ("A,2024-02-01,unknown,0.1,measured,x", "bad_exit_row", "unknown"),
        ("A,2024-02-01,failure,,assumed,x\nA,2024-02-01,takeover,,assumed,x", "duplicate_exit", "twice"),
    ],
)
def test_refused_rows_are_named_and_the_source_refuses(tmp_path, line, code, word):
    src = FileExits(write(tmp_path, line + "\n"))
    (p,) = src.problems()
    assert p.startswith(f"{code}: exits.csv line ") and word in p
    with pytest.raises(QuantLabError, match=code):
        src.exit_rows()


def test_blank_lines_quotes_and_a_byte_order_mark(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text(
        "\ufeff" + HEADER + '\nA,2024-02-01,failure,-0.5,measured,"plan, page 3"\n\nB,,,,,\n',
        encoding="utf-8",
    )
    assert FileExits(p).problems() == ["bad_exit_row: e.csv line 5: no exit_day"]
    p.write_text("", encoding="utf-8")
    with pytest.raises(QuantLabError, match="missing_column"):
        FileExits(p).exit_rows()


def test_missing_column(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("entity,reason\nA,failure\n", encoding="utf-8")
    with pytest.raises(QuantLabError, match="missing_column"):
        FileExits(p).exit_rows()


def test_an_edited_file_is_refused_and_another_table_is_other_data(tmp_path):
    p = write(tmp_path, GOOD)
    cat = Catalog({"exits": FileExits(p)})
    before = catalog_fingerprint(cat)
    (inp,) = collect_inputs(cat)
    assert (inp.name, inp.rows, inp.max_known_at) == ("exits/exits.csv", 5, None)
    p.write_text(HEADER + GOOD.replace("0.02", "0.03"), encoding="utf-8")
    with pytest.raises(QuantLabError, match="source_changed"):
        catalog_fingerprint(cat)
    assert catalog_fingerprint(Catalog({"exits": FileExits(p)})) != before


def test_the_wrappers_cut_and_change_the_rows_from_the_cut_day(tmp_path):
    src = FileExits(write(tmp_path, GOOD))
    cat = Catalog({"exits": src})
    t = datetime(2024, 2, 2, 1, tzinfo=UTC)  # the evening of Feb 1 in New York
    assert [r.entity for r in cat.truncated(t).get("exits").exit_rows()] == ["A", "A", "C", "D"]
    cut = cat.truncated(t, exits_before=date(2024, 2, 1)).get("exits")
    assert [r.exit_day for r in cut.exit_rows()] == [date(2023, 2, 1)]
    fut = cat.with_future_rows(t, np.random.default_rng(1), exits_before=date(2024, 2, 1)).get("exits")
    old, new = src.exit_rows(), fut.exit_rows()
    assert [(r.entity, r.exit_day) for r in new] == [(r.entity, r.exit_day) for r in old]
    for a, b in zip(old, new, strict=True):
        if a.exit_day < date(2024, 2, 1):
            assert a == b
        else:
            assert a.reason != b.reason and b.basis == "measured" and -1 < b.ret != a.ret
    prints = {catalog_fingerprint(Catalog({"exits": s})) for s in (src, cut, fut)}
    assert len(prints) == 3
    assert src.exit_rows() == old


def test_the_view_never_serves_it(tmp_path):
    v = PointInTimeView(
        Catalog({"exits": FileExits(write(tmp_path, GOOD))}), datetime(2025, 1, 1, tzinfo=UTC)
    )
    for read in (
        lambda: v.series("exits", "exits"),
        lambda: v.panel("exits", "exits"),
        lambda: v.documents("exits"),
        lambda: v.chunks("exits", ["A"]),
        lambda: v.events("exits", "takeover"),
        lambda: v.vectors("exits", ["A"]),
    ):
        with pytest.raises(QuantLabError):
            read()
    assert v.access_log == [] and v.ex_post_metadata == []
