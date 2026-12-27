"""Build hook: the wheel ships the synthetic examples as ``quant_lab/examples/<name>/``.

A hook, not the static ``force-include`` table, because that table also applies to an editable install. There it
writes ``quant_lab/`` files into site-packages, which makes ``importlib.metadata`` attribute the ``quant_lab``
package to its distribution, so the ``model_code_version`` a run of a source checkout records (its result, the
search ledger, the null checkpoints) would change, and an unchanged rerun would count as another variant. Only files directly in an example's folder are taken: what its
``generate.py`` and its runs write goes to sub-folders and never reaches a wheel.
"""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

SUFFIXES = {".md", ".py", ".yaml"}


class ExamplesHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if version != "standard":
            return
        root = Path(self.root) / "examples"
        files = sorted(p for p in root.glob("*/*") if p.is_file() and p.suffix in SUFFIXES)
        if not files:
            raise RuntimeError("no example found: the wheel must ship them")
        for path in files:
            build_data["force_include"][str(path)] = f"quant_lab/examples/{path.relative_to(root).as_posix()}"
