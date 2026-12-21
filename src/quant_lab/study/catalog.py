"""The catalog a study file describes: its ``sources`` block built through the source registry.

``build_catalog(spec, base_dir) -> Catalog`` builds every source of ``spec.sources`` with
``get_source(kind, name, **config)`` and names it by its key in the study. Relative paths in a source's
``config`` are resolved against ``base_dir`` (normally the study file's folder), so a study and its data
can move together: the values of the keys in ``PATH_KEYS`` that are relative paths are joined to
``base_dir``; absolute paths and other keys are passed unchanged. Host paths should come through
``${ENV}`` placeholders, which ``load_study`` resolves; neither the config nor the resolved paths reach
the analysis hash or the result (sources appear there by their names, data inputs by file names).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from quant_lab.errors import QuantLabError
from quant_lab.sources.registry import Catalog, get_source
from quant_lab.study.spec import SourceSpec, StudySpec

__all__ = ["PATH_KEYS", "build_catalog", "build_sources"]

PATH_KEYS = ("path", "directory", "exclusions")
"""Config keys holding a file or directory path (the built-in file sources' arguments)."""


def _absolute(value: str) -> bool:
    return PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute() or value.startswith("~")


def _resolve(config: dict[str, Any], base: Path) -> dict[str, Any]:
    out = dict(config)
    for key in PATH_KEYS:
        value = out.get(key)
        if isinstance(value, str) and value and not _absolute(value):
            out[key] = str(base / value)
        elif isinstance(value, str) and value.startswith("~"):
            out[key] = str(Path(value).expanduser())
    return out


def build_catalog(spec: StudySpec, base_dir: str | Path) -> Catalog:
    """Build the study's sources (see the module documentation). A source that cannot be built is
    refused with its own code (``[unknown_source]``, ``[source_not_found]``...); a config the source does
    not accept is ``[bad_config]``."""
    if not isinstance(spec, StudySpec):
        raise QuantLabError("bad_study", f"spec must be a StudySpec, got {type(spec).__name__}")
    return build_sources(spec.sources, base_dir)


def build_sources(sources_spec: Mapping[str, SourceSpec], base_dir: str | Path) -> Catalog:
    """Build named sources from their specs (studies and strategy sheets share it)."""
    base = Path(base_dir)
    sources = {}
    for key, src in sources_spec.items():
        try:
            sources[key] = get_source(src.kind, src.name, **_resolve(src.config, base))
        except TypeError as e:
            raise QuantLabError("bad_config", f"source {key!r} ({src.kind}.{src.name}): {e}") from None
        except FileNotFoundError as e:
            raise QuantLabError(
                "source_not_found", f"source {key!r}: {Path(str(e.filename)).name!r}"
            ) from None
    return Catalog(sources)
