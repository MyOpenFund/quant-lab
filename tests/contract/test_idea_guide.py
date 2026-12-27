"""Contract of the guide from an idea to a test: what it tells a client to write is what the engine reads.

Every formula is read by ``parse_rule`` and has the unit its place asks for, every sheet field exists, every
sheet block is accepted. Where a formula is looked for: an inline code holding a bracket or the word ``close``,
and the ``signal`` parameters of the YAML blocks.
"""

import importlib
import importlib.util
import re
from importlib.resources import files

import pytest
import yaml

from quant_lab.backtest.sheet import SHEET_EXAMPLES, PortfolioSpec, StrategySheet

GUIDE = files("quant_lab").joinpath("guides", "from_idea_to_test.md").read_text(encoding="utf-8")
FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
FRAGMENTS = [yaml.safe_load(body) for lang, body in FENCE.findall(GUIDE) if lang == "yaml"]
PROSE = FENCE.sub("", GUIDE)
INLINE = re.findall(r"`([^`\n]+)`", PROSE)

RULES = "quant_lab.backtest.rules"
RULE_MODEL = "quant_lab.backtest.models.rule"
PENDING = {"brief", "portfolio.slots"} - (
    ({"brief"} if "brief" in StrategySheet.model_fields else set())
    | ({"portfolio.slots"} if "slots" in PortfolioSpec.model_fields else set())
)
"""The sheet fields the guide names that this version of the sheet does not have yet."""
OTHER_BLOCKS = {"can_conclude", "conclusion", "plain"}
"""First words of dotted names that belong to a result or to ``validate``, not to the sheet."""
CONDITIONS = ("long_when", "short_when", "exit_when")


def absent(module: str) -> bool:
    return importlib.util.find_spec(module) is None


def rule_params() -> list[dict]:
    return [f["signal"]["model"]["params"] for f in FRAGMENTS if "signal" in f]


def inline_formulas() -> list[str]:
    return [c for c in INLINE if "(" in c or re.search(r"\bclose\b", c)]


def field_exists(path: str) -> bool:
    """Whether a dotted path is in the sheet's JSON schema (``<class>`` or any name under a free-key block)."""
    path = path.removeprefix("brief.decided.")  # its keys are themselves paths of the sheet
    schema = StrategySheet.model_json_schema(by_alias=True)

    def walk(node: dict, parts: list[str]) -> bool:
        if "$ref" in node:
            node = schema["$defs"][node["$ref"].rsplit("/", 1)[1]]
        if not parts:
            return True
        for key in ("anyOf", "oneOf", "allOf"):
            if any(walk(n, parts) for n in node.get(key, ())):
                return True
        head, *rest = parts
        if head in node.get("properties", {}):
            return walk(node["properties"][head], rest)
        more = node.get("additionalProperties", False)
        return more is True or (isinstance(more, dict) and walk(more, rest))

    return walk(schema, path.split("."))


def leaves(node: object, prefix: str = "") -> list[str]:
    if not isinstance(node, dict) or not node:
        return [prefix]
    return [p for k, v in node.items() for p in leaves(v, f"{prefix}.{k}" if prefix else str(k))]


def pending(path: str) -> bool:
    return any(path == p or path.startswith(p + ".") for p in PENDING)


def test_the_walk_tells_a_field_from_a_typo():
    assert field_exists("evaluation.useful_gain") and field_exists("instruments.<class>.cost_bp")
    assert not field_exists("evaluation.useful_gains") and not field_exists("instruments.<class>.cost")


def test_every_sheet_field_exists():
    dotted = [c for c in INLINE if re.fullmatch(r"[a-z_]+(\.[a-z_<>]+)+", c)]
    named = [c for c in dotted if c.split(".")[0] not in OTHER_BLOCKS]
    written = [p for f in FRAGMENTS for p in leaves(f)]
    assert named and written
    assert [p for p in named + written if not pending(p) and not field_exists(p)] == []


@pytest.mark.skipif(bool(PENDING), reason=f"the sheet has no {sorted(PENDING)} yet")
def test_every_sheet_block_is_accepted():
    for fragment in FRAGMENTS:  # a draft may name its benchmark alone: ``complete`` writes the rest
        h = fragment.get("hypothesis", {})
        if isinstance(h.get("benchmark"), str):
            ref = {"instrument": "stock", "entity": h["benchmark"]}
            fragment = {
                **fragment,
                "hypothesis": {"quantity": "active_return", "direction": "greater", "benchmark": ref},
            }
        StrategySheet.model_validate({**SHEET_EXAMPLES[0], **fragment})


def test_every_draft_of_the_guide_is_completed(tmp_path):
    """What the guide tells a client to write becomes a sheet and a recap."""
    from brief_world import freeze
    from quant_lab.brief import complete, recap

    frozen = freeze(tmp_path, ("QQQ", "IWM", "SPY"))
    for fragment in (f for f in FRAGMENTS if "signal" in f):
        r = recap(complete(fragment, frozen, idea_id="idea"), frozen, ledger=False)
        assert ("does it beat SPY?" in r.to_markdown()) is ("hypothesis" in fragment)


@pytest.mark.skipif(absent(RULES), reason="the formula reader is not in this version yet")
def test_every_formula_is_read():
    rules = importlib.import_module(RULES)
    formulas = inline_formulas()
    assert len(formulas) >= 10
    for text in formulas:
        rules.parse_rule(text)
    for params in rule_params():
        names: dict = {}
        for name, text in params.get("define", {}).items():
            names[name] = rules.parse_rule(text, names)
        for key in (*CONDITIONS, "score"):
            if key in params:
                node = rules.parse_rule(params[key], names)
                assert rules.unit(node) == ("number" if key == "score" else "condition"), params[key]


@pytest.mark.skipif(absent(RULE_MODEL), reason="the rule model is not in this version yet")
def test_every_signal_is_accepted_by_the_rule_model():
    model = importlib.import_module(RULE_MODEL)
    for params in rule_params():
        model.RuleParams.model_validate(params)


def test_the_guide_is_short_and_has_six_examples():
    assert len(GUIDE.split()) <= 2000
    examples = re.findall(r"^### \d\. ", GUIDE, re.MULTILINE)
    assert len(examples) == 6
    assert len(rule_params()) >= 5
    assert all(f["signal"]["model"]["name"] == "rule" for f in FRAGMENTS if "signal" in f)


def test_the_guide_keeps_its_rules():
    low = " ".join(GUIDE.lower().split())
    for said in (
        "nothing runs before a yes",
        "does this look right? shall i run it? (yes / no)",
        "test it anyway",
        "no second warning",
        "one question at a time",
        "126 sessions",
        "40 instruments",
        "economic reason",
    ):
        assert said in low, said
    assert "—" not in GUIDE and re.findall(r"\b(?:MUST|NEVER|ALWAYS|IMPORTANT|NOT)\b", GUIDE) == []
    private = r"spec §|\bplan\b|\btask[ -]\d|\blane\b|chantier|\bphase \d"
    assert re.findall(private, low) == []


def test_the_commands_of_the_guide_are_those_of_the_command_line():
    """The first example has the ``id`` a draft needs, and its freeze command reads a file such as example 4's."""
    from quant_lab.cli import _parser

    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", FRAGMENTS[0]["id"])
    (command,) = [body for lang, body in FENCE.findall(GUIDE) if lang == "sh"]
    args = _parser().parse_args(command.split()[1:])
    assert args.instruments and dict(args.columns) == {"close": "Dernier"}
