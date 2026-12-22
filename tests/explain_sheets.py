"""Sheets for the ``explain`` tests: the price example, a text sheet, and variants that set every optional field
(alpha, ``less``, one-entity ``signal_link``)."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from backtest_world import sheet_dict
from quant_lab.backtest import parse_sheet

ROOT = Path(__file__).resolve().parents[1]
PRICE_EXAMPLE = ROOT / "examples" / "price_momentum" / "strategy.yaml"

TEXT_PARAMS = {
    "measure": "novelty.terms",
    "measure_params": {"part": "text"},
    "text_source": "text",
    "doc_type": "filing",
}


def price_dict() -> dict:
    return yaml.safe_load(PRICE_EXAMPLE.read_text(encoding="utf-8"))


def text_dict() -> dict:
    return {
        "schema": "quant-lab/strategy/v1",
        "id": "text-novelty",
        "label": "Filing novelty",
        "question": "Do firms whose filings change most beat those whose filings change least?",
        "seed": 7,
        "period": {"start": "2023-03-01", "end": "2023-06-30", "as_of": "2025-06-30T00:00:00Z"},
        "sources": {
            "mkt": {"kind": "files", "name": "series", "config": {"path": "data/series.csv"}},
            "text": {"kind": "files", "name": "documents", "config": {"path": "data/documents.jsonl"}},
        },
        "instruments": {"idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "tr"}},
        "universe": {"members": {"source": "mkt", "series_id": "members"}},
        "schedule": {"weekly": "tue"},
        "signal": {"model": {"name": "measure_score", "version": "1", "params": copy.deepcopy(TEXT_PARAMS)}},
        "portfolio": {"quantile": {"n": 3, "long": "top", "short": "bottom"}},
        "hypothesis": {"quantity": "signal_link", "direction": "greater"},
        "evaluation": {
            "baselines": [
                "equal_weight",
                {"encoder_free": {"measure": "novelty.terms", "measure_params": {}}},
            ],
            "nulls": {"draws": 200},
        },
    }


def alpha_dict() -> dict:
    """Every optional field set away from its default, with an alpha hypothesis on ``spx``."""
    return sheet_dict(
        family="momentum",
        seed=11,
        instruments={
            "stock": {
                "kind": "price",
                "source": "mkt",
                "currency": "USD",
                "close": "close",
                "dividends": "dividends",
                "splits": "splits",
                "dividend_basis": "pre_split",
                "cost_bp": 5,
                "entities": ["A", "B", "C"],
                "rebase_min_sessions": 30,
                "rebase_tolerance": 1e-5,
                "non_session_rows": "drop",
            },
            "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level", "cost_bp": 1.5},
        },
        cash={
            "rate": {"source": "mkt", "series_id": "rate", "entity": "cash", "units": "decimal"},
            "short_borrow_bp": 30,
            "financing_spread_bp": 60,
            "initial_equity": 100.0,
        },
        universe={
            "static": {"entities": ["A", "B", "C"], "selected_at": "2019-12-31T00:00:00Z"},
            "min_size": 2,
            "delisting": {"stale_sessions": 4, "delisting_return": {"long": -0.5, "short": 0.1}},
        },
        schedule={"calendar": "XNYS", "monthly": "last", "roll": "previous", "time": "15:30"},
        signal={
            "model": {"name": "momentum", "version": "1", "params": {"lookback": 126, "skip": 21}},
            "inputs": ["close"],
            "refit": {"every": 4},
        },
        portfolio={
            "top_k": {"k": 2, "short_k": 1},
            "weighting": "inverse_vol",
            "vol_lookback": 42,
            "max_weight": 0.4,
            "gross": 1.5,
            "net": 0.5,
            "long_only": False,
        },
        execution={"availability": {"cutoff_local": "15:00", "lag_sessions": 1}, "executor": "default"},
        hypothesis={
            "quantity": "alpha",
            "direction": "greater",
            "benchmark": {"instrument": "idx", "entity": "spx"},
        },
        evaluation={
            "metrics": ["sharpe_naive", "max_drawdown"],
            "baselines": ["equal_weight"],
            "nulls": {"draws": 199, "kind": "relabel", "random_text": "off"},
            "predictive_se": "ewc",
            "lookahead_check": "on",
            "lookahead_cuts": 5,
        },
    )


def less_dict() -> dict:
    """An excess-return hypothesis in the ``less`` direction, with a threshold rule and a reporting benchmark
    unused (no benchmark beside a hypothesis), long only."""
    return sheet_dict(
        universe={"static": {"entities": ["A", "B", "C", "D"]}},
        schedule={"daily": True},
        portfolio={"threshold": {"long_above": 0.25, "short_below": -0.25}, "weighting": "score"},
        hypothesis={"quantity": "excess_return", "direction": "less", "threshold": 0.0002},
        evaluation={
            "nulls": {"draws": 50, "kind": "time_shift", "random_text": "auto", "random_text_draws": 40},
            "lookahead_check": "off",
        },
    )


def one_entity_dict() -> dict:
    return sheet_dict(
        id="spy-timing",
        label="SPY timing",
        question="Does the score predict SPY's next return?",
        instruments={"etf": {"kind": "return", "source": "mkt", "currency": "USD", "returns": "returns"}},
        universe={"static": {"entities": ["SPY"], "selected_at": "2019-12-31T00:00:00Z"}},
        schedule={"monthly": "first"},
        signal={"model": {"name": "constant", "version": "1", "params": {"value": 1.0}}},
        portfolio={"score": {}, "long_only": True},
        hypothesis={"quantity": "signal_link", "direction": "two_sided"},
        evaluation={"nulls": {"draws": 200}, "predictive_se": "ewc"},
    )


def active_dict() -> dict:
    return sheet_dict(
        instruments={
            "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
            "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
        },
        portfolio={"rank": {}, "long_only": True},
        hypothesis={
            "quantity": "active_return",
            "direction": "greater",
            "threshold": 0.0001,
            "benchmark": {"instrument": "idx", "entity": "spx"},
        },
    )


def no_hypothesis_dict() -> dict:
    return sheet_dict(
        instruments={
            "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close"},
            "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
        },
        portfolio={"quantile": {"n": 3, "long": "top", "short": "none"}},
        evaluation={"benchmark": {"instrument": "idx", "entity": "spx"}},
    )


SHEET_DICTS = {
    "price": price_dict,
    "text": text_dict,
    "alpha": alpha_dict,
    "less": less_dict,
    "one_entity": one_entity_dict,
    "active": active_dict,
    "no_hypothesis": no_hypothesis_dict,
}


def example_sheet(name: str):
    return parse_sheet(SHEET_DICTS[name]())
