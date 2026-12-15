"""Projections extractor: each example's flowsheet as units, streams and plants.

Reads ``examples/*/config.json`` (flex-pse flowsheet spec, schema 0.2.x) as plain
JSON -- no flex-pse import, no install -- and returns an ``architecture/v0``
extraction:

* each spec file and each ``plant`` / ``network`` is a ``module`` that
  ``contains`` what it holds, drawn as a labelled boundary;
* each ``unit`` is a card, with its class, the set it's indexed over and the
  logic elements (status, ramp, parallel_group...) that act on it as badges;
* each ``Connection`` is a ``stream`` arrow from its unit to the unit it names;
* model-wide elements (time, costing, objective...) go on one ``model`` card.

An indexed unit or connection stays one card or arrow, with the set as a badge.
``$source`` data and fix/unfix values are not read: this draws structure only.

Run by Projections (see .github/projections/flowsheet/projection.json); the
extraction logic is ``extract`` so tests can call it without Projections.
"""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

SPECS = "examples/*/config.json"
CONTAINERS = ("plant", "network")
# Elements drawn as badges on the unit(s) they name.
LOGIC = (
    "status", "startup_shutdown", "startup_delay", "dwell", "bypass", "ramp",
    "conditional", "parallel_group", "degradation", "surrogate",
)  # fmt: skip
# Elements summarised on the model card: names where they have one, else a count.
MODEL = ("time", "property_package", "costing", "objective", "extension")
COUNTED = ("dispatch", "fix", "unfix")


def _find_unit(units, path: str):
    """``(unit name, port path)`` for the longest unit name prefixing ``path``.

    Same rule as ``flexcore.config.spec.find_unit``: the name must be followed
    by ``.`` or ``[`` (or end the path).
    """
    for name in sorted(units, key=len, reverse=True):
        if path == name or path.startswith((f"{name}.", f"{name}[")):
            return name, path[len(name) :].lstrip(".")
    return None


def _line(text: str, name: str) -> int:
    """1-based line of the element ``name`` in the spec text (1 if not found)."""
    needle = f'"name": {json.dumps(name)}'
    for number, line in enumerate(text.splitlines(), 1):
        if needle in line:
            return number
    return 1


def _spec(path: str, text: str):
    """Entities, relationships and warnings for one spec file."""
    data = json.loads(text)
    version = str(data.get("schema_version", ""))
    spec_id = f"spec:{path}"
    entities = {
        spec_id: {
            "kind": "module",
            "label": Path(path).parent.name,
            "data": {"model": data.get("name", ""), "schemaVersion": version},
            "evidence": [{"kind": "file", "source": path}],
        }
    }
    if not version.startswith("0.2."):
        return (
            entities,
            [],
            [
                f"{path}: schema {version!r} is not 0.2.x, so its flowsheet is not drawn."
            ],
        )

    elements = data.get("elements", [])
    relationships: list[dict] = []
    warnings: list[str] = []

    def eid(name: str) -> str:
        return f"{path}#{name}"

    def evidence(name: str) -> list[dict]:
        return [
            {"kind": "file", "source": path, "location": {"line": _line(text, name)}}
        ]

    def contain(parent: str, child: str) -> None:
        relationships.append(
            {"id": f"contains:{child}", "kind": "contains", "from": parent, "to": child}
        )

    containers = sorted(e["name"] for e in elements if e.get("kind") in CONTAINERS)
    sets = {
        e["name"]: len(e.get("values", [])) for e in elements if e.get("kind") == "set"
    }
    units = {e["name"]: e for e in elements if e.get("kind") == "unit"}

    def parent(name: str) -> tuple[str, str]:
        """Entity id of the innermost container of ``name``, and ``name`` relative to it."""
        holders = [c for c in containers if c != name and name.startswith(f"{c}.")]
        if not holders:
            return spec_id, name
        holder = max(holders, key=len)
        return eid(holder), name[len(holder) + 1 :]

    for name in containers:
        kind = next(
            e["kind"]
            for e in elements
            if e.get("name") == name and e.get("kind") in CONTAINERS
        )
        holder, label = parent(name)
        entities[eid(name)] = {
            "kind": "module",
            "label": label,
            "data": {"element": kind},
            "evidence": evidence(name),
        }
        contain(holder, eid(name))

    logic: dict[str, set[str]] = {name: set() for name in units}
    model: dict[str, list[str] | int] = {}
    for element in elements:
        kind = element.get("kind")
        if kind in LOGIC:
            targets = [element.get("unit")] + (
                element["units"] if isinstance(element.get("units"), list) else []
            )
            for target in filter(None, targets):
                found = _find_unit(units, target)
                if found:
                    logic[found[0]].add(kind)
                else:
                    warnings.append(
                        f"{path}: {kind} names {target!r}, which is not a unit."
                    )
        elif kind in MODEL:
            names = model.setdefault(kind, [])
            names.append(element.get("name", kind))
        elif kind in COUNTED:
            model[kind] = model.get(kind, 0) + 1

    for name, unit in units.items():
        holder, label = parent(name)
        info: dict = {"class": unit.get("unit_model_class", "")}
        if unit.get("index"):
            info["index"] = f"{unit['index']} ({sets.get(unit['index'], '?')})"
        if logic[name]:
            info["logic"] = sorted(logic[name])
        entities[eid(name)] = {
            "kind": "unit",
            "label": label,
            "data": info,
            "evidence": evidence(name),
        }
        contain(holder, eid(name))

        for connection in unit.get("connections", []):
            port, to = connection.get("port", ""), connection.get("to", "")
            found = _find_unit(units, to)
            if found:
                # An indexed destination's "[{i}].inlet" is drawn as "inlet"; the index is a badge.
                target, to_port = eid(found[0]), re.sub(r"^\[[^\]]*\]\.?", "", found[1])
            else:
                target, to_port = f"{path}#external:{to}", ""
                entities.setdefault(target, {"kind": "external", "label": to})
                contain(spec_id, target)
                warnings.append(
                    f"{path}: {name}.{port} connects to {to!r}, which is not a unit."
                )
            stream: dict = {"ports": f"{port} -> {to_port}" if to_port else port}
            index = connection.get("index") or unit.get("index")
            if index and "{i}" in port + to:
                stream["index"] = f"{index} ({sets.get(index, '?')})"
            if connection.get("directed") is False:
                stream["directed"] = False
            for field in ("name", "doc"):
                if connection.get(field):
                    stream[field] = connection[field]
            relationships.append(
                {
                    "id": f"stream:{path}#{name}.{port}->{to}",
                    "kind": "stream",
                    "from": eid(name),
                    "to": target,
                    "label": stream["ports"],
                    "data": stream,
                    "evidence": evidence(name),
                }
            )

    if model:
        entities[eid("model")] = {
            "kind": "model",
            "label": "model",
            "data": {
                k: sorted(v) if isinstance(v, list) else v
                for k, v in sorted(model.items())
            },
        }
        contain(spec_id, eid("model"))
    return entities, relationships, warnings


def extract(root: str | Path, files) -> tuple[dict, list[dict], list[str]]:
    """Entities (by id), relationships and warnings for every spec in ``files``.

    Args:
        root: Directory the repository-relative ``files`` are read from.
        files: Repository-relative, ``/``-separated file names.
    """
    entities: dict = {}
    relationships: list[dict] = []
    warnings: list[str] = []
    for path in sorted(f for f in files if fnmatch.fnmatch(f, SPECS)):
        found, linked, warned = _spec(
            path, (Path(root) / path).read_text(encoding="utf-8")
        )
        entities.update(found)
        relationships += linked
        warnings += warned
    return entities, relationships, warnings


if __name__ == "__main__":
    from projections import request, result, warn  # put on PYTHONPATH by Projections

    entities, relationships, warnings = extract(request.root, request.files())
    for message in warnings:
        warn(message)
    result(entities=entities, relationships=relationships, schema="architecture/v0")
