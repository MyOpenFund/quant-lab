"""The short answer and the report's first section, on real run directories."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import date

import pytest
import yaml

from brief_world import IDEAS, freeze, rule
from quant_lab.backtest import validate_sheet
from quant_lab.backtest.sheet import build_sheet_catalog
from quant_lab.brief import NEVER_TRADED, answer_markdown, complete, recap, short_answer, write_sheet
from quant_lab.cli import main
from quant_lab.errors import QuantLabError
from quant_lab.report import backtest as rb

SHORT = {"start": "2017-01-03", "end": "2017-05-31"}
REASON = "Prices | come back.\n# to the average"


def cli_run(draft, frozen, out, ledger, idea="idea"):
    sheet = complete(draft, frozen, idea_id=idea)
    said = recap(sheet, frozen, ledger=ledger)
    argv = ["backtest", "run", str(write_sheet(sheet, frozen)), "--out", str(out), "--ledger", str(ledger),
            "--degraded-ok", "--no-lookahead"]  # fmt: skip
    assert main(argv) == 0
    return said


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Two versions of an idea run one after the other: (folder, frozen, the recaps)."""
    d = tmp_path_factory.mktemp("runs")
    frozen = freeze(d)
    one = IDEAS["reversal"] | {
        "period": SHORT,
        "brief": {"reason": REASON, "asked_for": ["sortino", "hit_rate"]},
    }
    two = rule(long_when="close > average(close, 20)") | {"period": SHORT}
    return d, frozen, (cli_run(one, frozen, d / "one", d / "led"), cli_run(two, frozen, d / "two", d / "led"))


def result(run_dir):
    return json.loads((run_dir / "result.json").read_text(encoding="utf-8"))


# --- the short answer


def test_the_short_answer_is_the_engine_s(world):
    d, _, recaps = world
    for k, name in enumerate(("one", "two")):
        a, r = short_answer(d / name), result(d / name)
        for x in (*a["asked"], a["worst_fall"]):
            assert x["value"] == r["metrics"][x["metric"]]
        assert a["gain"] == r["plain"]["gain_text"] and a["conclusion"] == r["plain"]["conclusion_text"]
        assert a["next"] == r["conclusion"]["next"] and all(x["plain"] for x in a["next"])
        assert a["try_number"] == k + 1 == recaps[k].try_number
        assert a["never_traded"] is False and a["sentence"] is None
    assert [x["metric"] for x in short_answer(d / "one")["asked"]] == ["sortino", "hit_rate"]
    assert [x["metric"] for x in short_answer(d / "two")["asked"]] == ["cagr", "volatility"]
    assert short_answer(d / "two")["worst_fall"]["metric"] == "max_drawdown"


def test_the_same_version_asked_twice_keeps_its_count(world):
    d, frozen, _ = world
    ledger = d / "led2"
    shutil.copytree(d / "led", ledger)
    draft = rule(long_when="close>average( close,20 )") | {
        "period": SHORT
    }  # the same rule, spelled otherwise
    said = cli_run(draft, frozen, d / "again", ledger)
    assert (said.try_number, said.new_try) == (2, False) and short_answer(d / "again")["try_number"] == 2


def test_a_rule_that_never_fires(tmp_path, capsys):
    frozen = freeze(tmp_path)
    cli_run(
        rule(long_when="close > 5 * average(close, 20)") | {"period": SHORT},
        frozen,
        tmp_path / "r",
        tmp_path / "l",
    )
    capsys.readouterr()
    assert main(["backtest", "answer", str(tmp_path / "r")]) == 0
    a = json.loads(capsys.readouterr().out)
    assert a["never_traded"] is True and a["sentence"] == NEVER_TRADED


def test_the_words_on_late_prices_are_true(tmp_path):
    """Without the margin the rule holds nothing, as the recap says; with it, it trades."""
    frozen = freeze(tmp_path, late=45)
    draft = rule(long_when="close > average(close, 20)") | {"period": SHORT}
    sees = complete(draft, frozen, idea_id="idea")
    blind = sees.model_copy(update={"schedule": sees.schedule.model_copy(update={"close_margin": 0})})
    for sheet, never in ((blind, True), (sees, False)):
        assert (recap(sheet, frozen, ledger=False).warning is not None) is never
        out = tmp_path / str(never)
        assert main(["backtest", "run", str(write_sheet(sheet, frozen)), "--out", str(out), "--ledger", str(tmp_path / "l"),
                     "--degraded-ok", "--no-lookahead"]) == 0  # fmt: skip
        assert short_answer(out)["never_traded"] is never


C20 = "close > average(close, 20)"
HELD = {
    "slots": rule({"slots": {}}, long_when=C20, short_when="close < average(close, 20)"),
    "slots_long": rule({"slots": {}}, long_when=C20),
    "slots_long_only": rule(
        {"slots": {}, "long_only": True}, long_when=C20, short_when="close < average(close, 20)"
    ),
    "slots_short": rule({"slots": {}}, short_when=C20),
    "slots_score": rule({"slots": {}}, score="change(close, 20)"),
    "slots_score_both": rule({"slots": {}, "long_only": False}, score="change(close, 20)"),
    "conditions_threshold": rule({"threshold": {"long_above": 0.5}}, long_when=C20),
    "conditions_score": rule({"score": {}}, long_when=C20, short_when="close < average(close, 20)"),
    "quantile": rule({"quantile": {"n": 2}}, score="change(close, 20)"),
    "quantile_both": rule({"quantile": {"n": 2, "short": "bottom"}}, score="change(close, 20)"),
    "quantile_reversed": rule({"quantile": {"n": 2, "long": "bottom"}}, score="change(close, 20)"),
    "quantile_short": rule({"quantile": {"n": 2, "long": "none", "short": "top"}}, score="change(close, 20)"),
    "quantile_long_only": rule(
        {"quantile": {"n": 2, "short": "bottom"}, "long_only": True}, score="change(close, 20)"
    ),
    "top_k": rule({"top_k": {"k": 1}}, score="change(close, 20)"),
    "top_k_both": rule({"top_k": {"k": 1, "short_k": 1}}, score="change(close, 20)"),
    "top_k_all": rule({"top_k": {"k": 9, "short_k": 1}}, score="change(close, 20)"),
    "threshold": rule({"threshold": {"long_above": 0.0}}, score="change(close, 20)"),
    "threshold_both": rule({"threshold": {"long_above": 0.0, "short_below": 0.0}}, score="change(close, 20)"),
    "rank": rule({"rank": {}}, score="change(close, 20)"),
    "rank_both": rule({"rank": {}, "long_only": False}, score="change(close, 20)"),
    "rank_net": rule({"rank": {}, "net": 0.4}, score="change(close, 20)"),
    "score": rule({"score": {}}, score="change(close, 20)"),
    "score_both": rule({"score": {}, "long_only": False}, score="change(close, 20)"),
    "cap": rule({"top_k": {"k": 2}, "max_weight": 0.3}, score="change(close, 20)"),
    "top_k_overlap": rule({"top_k": {"k": 3, "short_k": 2}}, score="change(close, 20)"),
    "gross": rule({"top_k": {"k": 2}, "gross": 1.5}, score="change(close, 20)"),
}


@pytest.fixture(scope="module")
def four(tmp_path_factory):
    d = tmp_path_factory.mktemp("held")
    return d, freeze(d, ("AAA", "BBB", "CCC", "DDD"))


@pytest.mark.parametrize("name", HELD)
def test_what_is_held_is_what_the_recap_says(name, four):
    """Every portfolio rule, on a real run: the sides, and the most money on each."""
    d, frozen = four
    said = cli_run(HELD[name] | {"period": SHORT}, frozen, d / name, d / "led", idea=name.replace("_", "-"))
    lines = [json.loads(x) for x in (d / name / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    books = [x["target"]["weights"] for x in lines]
    most = [
        max(sum(w for w in b.values() if w > 0) for b in books),
        max(-sum(w for w in b.values() if w < 0) for b in books),
    ]
    positions = next(x.choice for x in said.rows if x.what == "Positions")
    direction = next(x.choice for x in said.details if x.what == "Direction")
    buys, sells = (m > 0 for m in most)
    assert (
        direction
        == {
            (True, True): "buys and sells short",
            (True, False): "buys only",
            (False, True): "sells short only",
        }[(buys, sells)]
    )
    text = said.sentence.lower()
    assert ("buy " in text or "hold an equal share" in text) is buys
    assert ("sell short" in text or (name == "slots_score_both")) is sells
    assert ("sells short" in positions or "sold short" in positions) is sells and any(
        "borrowing" in x.what.lower() for x in said.details
    ) is (name == "gross")
    if "score" in name and name.startswith("slots"):
        assert max(most) < 0.5  # a share times a small score, as the row says
        assert "up to 100 % of the money, by the size of the score" in positions
    elif name.startswith("slots"):
        assert "100 % of the money in all" in positions and max(most) <= 1.0 + 1e-9
    else:
        shares = [float(x) / 100 for x in re.findall(r"with (?:up to )?([\d.]+) %", positions)]
        assert shares == pytest.approx([m for m in most if m > 0])
    count = {
        "top_k": 1,
        "top_k_both": 2,
        "top_k_all": 4,
        "gross": 2,
        "quantile": 2,
        "quantile_both": 4,
        "quantile_short": 2,
    }
    if name in count:
        assert max(len(b) for b in books) == count[name]


def test_a_decision_in_the_morning_uses_the_day_before(tmp_path):
    frozen = freeze(tmp_path)
    draft = rule(long_when=C20) | {"period": SHORT, "schedule": {"time": "10:00"}}
    said = cli_run(draft, frozen, tmp_path / "r", tmp_path / "l")
    assert "on the previous session's close, done at that session's close" in next(
        x.choice for x in said.rows if x.what == "Trades"
    )
    lines = [
        json.loads(x) for x in (tmp_path / "r" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    traded = [(x["t_d"], t["session"]) for x in lines for t in x["trades"]]
    assert traded and all(at[:10] == session for at, session in traded)
    assert all(x["max_known_at"]["prices"][:10] < x["t_d"][:10] for x in lines)


# --- the warning before the figures


def edited(run_dir, out, **change):
    """A run whose stored result says something else (``short_answer`` reads the result, the journal stays whole)."""
    shutil.copytree(run_dir, out)
    r = result(out)
    for k, v in change.items():
        r[k] = {**(r[k] or {}), **v} if v is not None else None
    (out / "result.json").write_text(json.dumps(r), encoding="utf-8")
    return out


def test_a_sound_run_has_no_warning(world):
    a = short_answer(world[0] / "two")
    assert a["warning"] is None and "Warning" not in answer_markdown(a)


def test_a_bankruptcy_and_a_run_off_the_ledger_come_first(four, capsys):
    d, frozen = four
    draft = rule(
        {"slots": {}, "gross": 60.0},
        long_when="close > average(close, 5)",
        short_when="close < average(close, 5)",
    )
    sheet = complete(draft | {"period": SHORT}, frozen, idea_id="broke")
    argv = ["backtest", "run", str(write_sheet(sheet, frozen)), "--out", str(d / "broke"), "--ledger", "off", "--degraded-ok",
            "--no-lookahead"]  # fmt: skip
    assert main(argv) == 0
    a = short_answer(d / "broke")
    assert (
        "went bankrupt on 2017-" in a["warning"]
        and "not recorded" in a["warning"]
        and a["try_number"] is None
    )
    capsys.readouterr()
    assert main(["backtest", "answer", str(d / "broke"), "--format", "md"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("**Warning: ") and text.index("Warning") < text.index(a["worst_fall"]["text"])


def test_a_conclusion_that_cannot_answer_is_a_warning(world, tmp_path):
    from quant_lab.backtest.conclusion import REASONS

    text = REASONS["nothing_to_judge"][0]
    reason = {"code": "nothing_to_judge", "text": text, "field": None, "fix": "-"}
    block = {"status": "cannot_answer", "case": "nothing_to_judge"}
    a = short_answer(world[0] / "one")  # nothing of its decision is degraded
    assert a["warning"] == f"{text[0].upper()}{text[1:]}."
    assert answer_markdown(a).startswith("**Warning: The judged series cannot be measured")
    # a run that only waits for its shuffle test can be trusted so far: no warning
    waits = {"code": "nulls_not_run", "text": REASONS["nulls_not_run"][0], "field": None, "fix": "-"}
    waiting = {"status": "cannot_answer", "case": "nulls_not_run", "reasons": [waits]}
    assert short_answer(edited(world[0] / "one", tmp_path / "waits", conclusion=waiting))["warning"] is None
    few = "null_draws_too_few_to_pass"  # or for enough draws of it
    waits = {"code": few, "text": REASONS[few][0], "field": None, "fix": "-"}
    waiting = {"status": "cannot_answer", "case": few, "reasons": [waits]}
    held = edited(
        world[0] / "one", tmp_path / "few", conclusion=waiting, decision={"degraded_reasons": [few]}
    )
    assert short_answer(held)["warning"] is None
    # beside another reason, each is said once
    both = [reason, {"code": "not_recorded", "text": "off the ledger", "field": None, "fix": "-"}]
    a = short_answer(
        edited(world[0] / "one", tmp_path / "off", search=None, conclusion=block | {"reasons": both})
    )
    assert text in a["warning"] and "not recorded" in a["warning"] and "off the ledger" not in a["warning"]


def test_a_killed_run_is_not_said_to_be_running(world, tmp_path):
    from quant_lab.backtest.jobs import STATUS_FILE

    d = edited(world[0] / "one", tmp_path / "killed")
    status = json.loads((d / STATUS_FILE).read_text(encoding="utf-8")) | {"state": "running"}
    (d / STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(QuantLabError, match="was stopped before its end") as e:
        short_answer(d)
    assert e.value.code == "run_not_completed"


def test_the_tries_are_those_of_the_run(world):
    d = world[0]
    assert "2 tries of this idea counted at this run." in answer_markdown(short_answer(d / "two"))
    assert "so far" not in answer_markdown(short_answer(d / "two"))


def test_the_printed_run_directory_is_the_next_command_s(tmp_path, monkeypatch, capsys):
    frozen = freeze(tmp_path)
    sheet = write_sheet(complete(rule(long_when=C20) | {"period": SHORT}, frozen, idea_id="acme-dip"), frozen)
    more = ["--ledger", str(tmp_path / "l"), "--no-lookahead", "--degraded-ok"]
    (tmp_path / "beside").mkdir()
    for cwd, given, shown in (
        (tmp_path, f"data/{sheet.name}", "data/runs/backtest/acme-dip"),
        (tmp_path, str(sheet), "data/runs/backtest/acme-dip"),
        (tmp_path / "beside", f"../data/{sheet.name}", "../data/runs/backtest/acme-dip"),
    ):
        monkeypatch.chdir(cwd)
        capsys.readouterr()
        assert main(["backtest", "run", given, *more]) == 0
        assert json.loads(capsys.readouterr().out)["run_dir"] == shown
        assert main(["backtest", "answer", shown]) == 0


def test_a_failed_look_ahead_test_comes_first(world, tmp_path, monkeypatch):
    import types

    from quant_lab import brief

    out = edited(world[0] / "one", tmp_path / "ahead", lookahead_test={"status": "failed"})
    monkeypatch.setattr(brief, "check_journal", lambda d: types.SimpleNamespace(ok=True, checks={}))
    a = short_answer(out)
    assert a["warning"].startswith("The look-ahead test failed") and answer_markdown(a).startswith(
        "**Warning: The look-ahead"
    )


def test_no_answer_from_a_run_that_cannot_be_trusted(world, tmp_path):
    d, _, _ = world
    bad = tmp_path / "bad"
    shutil.copytree(d / "two", bad)
    lines = (bad / "journal.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (bad / "journal.jsonl").write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(QuantLabError) as e:
        short_answer(bad)
    assert e.value.code == "journal_check_failed"
    status = json.loads((bad / "status.json").read_text(encoding="utf-8"))
    (bad / "status.json").write_text(json.dumps(status | {"state": "running"}), encoding="utf-8")
    with pytest.raises(QuantLabError):
        short_answer(bad)


# --- the report's first section


def rows_after(text, title):
    """The first table after ``title``, without its two heading lines."""
    lines = text[text.index(title) :].splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("|"))
    end = next((i for i, x in enumerate(lines) if i > start and not x.startswith("|")), len(lines))
    return lines[start + 2 : end]


def test_the_report_starts_with_what_was_asked(world):
    d, _, recaps = world
    for name, said in zip(("one", "two"), recaps, strict=True):
        text = rb.render_backtest_report(d / name)
        assert text.index("## What was tested") < text.index("## The answer")
        shown = rows_after(said.to_markdown(), "**On")
        assert shown[-1].startswith("| Try |")
        *rows, tries = rows_after(text, "## What was tested")
        assert rows == [x.replace("| You will see |", "| You asked to see |") for x in shown[:-1]]
        assert tries.startswith(f"| Tries | {said.try_number} tr")
        assert "Shall I run it" not in text and "approved" not in text.lower()
        assert "Dividends are not in the file" in text  # the notes on the data travel with the run
    one, two = (rb.render_backtest_report(d / n) for n in ("one", "two"))
    assert "Run without an economic reason." in two and "Run without an economic reason." not in one
    assert "Prices \\| come back. # to the average" in one
    html = rb.render_backtest_report(d / "one", "html")
    assert "What was tested" in html and "Prices | come back." in html


def test_a_run_without_brief_keeps_its_report(world, tmp_path, monkeypatch):
    d, _, _ = world
    plain = tmp_path / "plain"
    shutil.copytree(d / "two", plain)
    raw = yaml.safe_load((plain / "sheet.yaml").read_text(encoding="utf-8"))
    del raw["brief"]
    (plain / "sheet.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    now = [rb.render_backtest_report(plain, f) for f in rb.FORMATS]
    monkeypatch.setattr(rb._Sections, "asked", lambda self: None)
    assert now == [rb.render_backtest_report(plain, f) for f in rb.FORMATS]


def test_an_edited_sheet_is_not_restated(world, tmp_path):
    d, _, _ = world
    edited = tmp_path / "edited"
    shutil.copytree(d / "two", edited)
    raw = yaml.safe_load((edited / "sheet.yaml").read_text(encoding="utf-8"))
    raw["instruments"]["asset"]["cost_bp"] = 0
    (edited / "sheet.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    body = rb.write_backtest_report_summary(edited, tmp_path / "out")
    assert "brief" in body["missing"]
    text = rb.render_backtest_report(edited)
    assert (
        "Not shown: sheet.yaml is not the sheet this run was made with." in text and "| Costs |" not in text
    )


def test_notes_about_other_data_are_left_out(world, tmp_path):
    d, _, _ = world
    other = tmp_path / "other"
    shutil.copytree(d / "two", other)
    body = json.loads((other / "freeze.json").read_text(encoding="utf-8"))
    body["files"]["prices.parquet"]["sha256"] = "0" * 64
    (other / "freeze.json").write_text(json.dumps(body), encoding="utf-8")
    assert "About the data" not in rb.render_backtest_report(other)


def test_a_run_with_a_brief_ends_with_its_hashes_and_shows_its_questions(world):
    d, _, _ = world
    text = rb.render_backtest_report(d / "one")
    sha = hashlib.sha256((d / "one" / "result.json").read_bytes()).hexdigest()
    headings = [x for x in text.splitlines() if x.startswith("## ")]
    assert headings[0] == "## What was tested" and headings[-1] == "## How to find this run again"
    assert text.splitlines()[2].startswith("Status: ")
    assert text.count(sha) == 1 and text.index(headings[-1]) < text.index(sha)
    r = result(d / "one")
    answer = text[text.index("## The answer") :]
    order = [
        answer.index(x)
        for x in (
            *(y for x in r["conclusion"]["gain"]["questions"] for y in (f"### {x['question']}", x["text"])),
            "### Can we conclude?",
        )
    ]
    assert order == sorted(order)


# --- the next steps in plain words


def test_the_answer_shows_the_two_questions(world):
    a = short_answer(world[0] / "one")
    text = answer_markdown(a)
    said = [y for x in a["questions"] for y in (f"**{x['question']}**", x["text"])]
    assert said[0] == "**Does it make money?**" and len(said) in (2, 4)
    order = [text.index(x) for x in (*said, "**Can we conclude?**", a["conclusion"])]
    assert order == sorted(order)
    for step in a["next"]:
        assert f"- {step['plain'][0].upper()}{step['plain'][1:]}." in text


def test_steps_written_before_they_had_plain_words(world, tmp_path, monkeypatch):
    """An older result keeps its own sentence, and nothing is claimed for it."""
    import types

    from quant_lab import brief

    old = {
        "action": "use a longer period",
        "field": "period.start",
        "new_try": True,
        "why": "more years shrink the noise",
    }
    out = edited(world[0] / "one", tmp_path / "old", conclusion={"next": [old]})
    monkeypatch.setattr(brief, "check_journal", lambda d: types.SimpleNamespace(ok=True, checks={}))
    a = short_answer(out)
    assert a["next"] == [old | {"plain": "use a longer period: more years shrink the noise"}]
    assert "- use a longer period (`period.start`): more years shrink the noise" in rb.render_backtest_report(
        out
    )


def test_a_run_too_short_for_the_shuffle_test_records_it(world):
    r = result(world[0] / "one")
    assert r["conclusion"]["numbers"]["shuffle"] == {"kind": "time_shift", "years_needed": 14, "names": 1}
    text = rb.render_backtest_report(world[0] / "one")
    for step in r["conclusion"]["next"]:
        assert f"- {step['plain']}" in text


# --- a rule that must beat a benchmark


@pytest.fixture(scope="module")
def versus(tmp_path_factory):
    d = tmp_path_factory.mktemp("versus")
    return d, freeze(d, ("AAA", "BBB", "SPY"), last={"SPY": date(2017, 5, 31)})


@pytest.mark.parametrize(
    ("traded", "name"),
    [(None, "others"), (["AAA"], "one"), (["SPY"], "itself")],
    ids=["others", "one", "itself"],
)
def test_beat_a_benchmark_from_the_draft_to_the_answer(traded, name, versus):
    d, frozen = versus
    draft = rule(long_when=C20) | {"period": {"start": "2017-01-03"}, "hypothesis": {"benchmark": "SPY"}}
    if traded:
        draft["universe"] = {"static": {"entities": traded}}
    sheet = complete(draft, frozen, idea_id=name)
    h = sheet.hypothesis
    assert (h.quantity, h.direction, h.benchmark.entity) == ("active_return", "greater", "SPY")
    assert sheet.brief.decided["hypothesis.quantity"] == "person"  # naming the benchmark asks the question
    assert sheet.universe.static.entities == (traded or ["AAA", "BBB"])  # compared with, not traded
    assert sheet.period.end == date(2017, 5, 31)
    v = validate_sheet(sheet, catalog=build_sheet_catalog(sheet, frozen.folder))
    assert v.ok and v.questions == ()
    said = cli_run(draft, frozen, d / name, d / "led", idea=name)
    rows = {x.what: x for x in said.rows}
    assert rows["The question"].choice == "does it beat SPY?" and rows["The question"].by == "you"
    assert rows["Compared with"].choice.startswith("SPY held all the time; a gain under 1 %")
    only = {
        "others": "AAA, BBB (SPY: only to compare, not bought; to buy it too, list it among the instruments)",
        "one": "AAA (SPY: only to compare)",
        "itself": "SPY",
    }
    assert rows["Instruments"].choice == only[name]
    assert rows["Instruments"].by == ("you" if traded else "default")
    assert len(said.rows) <= 12 and not any("SPY is in the data and is not part" in n for n in said.notes)
    a, r = short_answer(d / name), result(d / name)
    first, second = a["questions"]
    assert (first["question"], second["question"]) == ("Does it beat SPY?", "Does it make money?")
    assert first["answer"] in ("yes", "no", "even") and "a year (SPY " in first["text"]
    g = r["conclusion"]["gain"]
    lead = round(100 * g["compounded"], 1) - round(100 * g["benchmark_compounded"], 1)
    assert (first["answer"] == "yes") is (lead > 0.05)
    assert f"by {abs(lead):.1f} % a year" in first["text"]
    text = answer_markdown(a)
    assert (
        text.index("**Does it beat SPY?**")
        < text.index("**Does it make money?**")
        < text.index("**Can we conclude?**")
    )
    report = rb.render_backtest_report(d / name)
    assert report.index("### Does it beat SPY?") < report.index("### Does it make money?")
    # the conclusion is about what was asked, SPY itself, and never about SPY at another position
    assert g["reference"] == "benchmark" and r["decision"]["analytic_leg"] == "registered"
    assert "average position" not in g["text"] + a["conclusion"]
    assert r["conclusion"]["numbers"]["longest_period"] is False  # the person chose the start
    if first["answer"] == "no":
        assert "this lead over" not in a["conclusion"] or "average day is ahead" in first["text"]


def test_a_listed_benchmark_stays_bought(versus):
    _, frozen = versus
    draft = rule(long_when=C20) | {"hypothesis": {"benchmark": "SPY"},
                                   "universe": {"static": {"entities": ["AAA", "BBB", "SPY"]}}}  # fmt: skip
    r = recap(complete(draft, frozen, idea_id="i"), frozen, ledger=False)
    rows = {x.what: x for x in r.rows}
    assert (rows["Instruments"].choice, rows["Instruments"].by) == ("AAA, BBB, SPY", "you")
    assert rows["The question"].choice == "does it beat SPY?"


def test_a_benchmark_without_prices_is_refused(versus):
    _, frozen = versus
    draft = rule(long_when=C20) | {"hypothesis": {"benchmark": "QQQ"}}
    with pytest.raises(QuantLabError, match="no price was frozen for QQQ, which the rule must beat"):
        complete(draft, frozen, idea_id="i")


def test_a_younger_benchmark_moves_the_start_and_the_recap_says_so(tmp_path):
    frozen = freeze(tmp_path, ("AAA", "SPY"), first={"SPY": date(2016, 3, 1)})
    sheet = complete(rule(long_when=C20) | {"hypothesis": {"benchmark": "SPY"}}, frozen, idea_id="i")
    assert sheet.period.start == date(2016, 3, 1)
    notes = recap(sheet, frozen, ledger=False).notes
    assert any("the first day of prices of SPY, which it is compared with" in n for n in notes)
