"""tools/flowsheet_projection.py: what the Projections flowsheet extractor draws."""

import json
import subprocess
from pathlib import Path

from tools.flowsheet_projection import extract

ROOT = Path(__file__).resolve().parents[1]


def _spec(tmp_path, elements, version="0.2.1"):
    path = tmp_path / "examples" / "demo" / "config.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {"schema_version": version, "name": "demo", "elements": elements}, indent=2
        )
    )
    return extract(tmp_path, ["examples/demo/config.json", "examples/demo/other.json"])


def test_every_example_draws_without_warnings():
    files = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    entities, relationships, warnings = extract(ROOT, files)
    assert warnings == []
    ids = set(entities)
    assert all(r["from"] in ids and r["to"] in ids for r in relationships)

    desal = "examples/desalination_scheduling/config.json#"
    ro = entities[desal + "plant.ro"]
    assert ro["data"]["class"] == "ReverseOsmosis"
    assert ro["data"]["index"] == "plant.trains (3)"
    assert {"parallel_group", "startup_shutdown", "status"} <= set(ro["data"]["logic"])
    bypass = next(
        r
        for r in relationships
        if r["id"].endswith(
            "plant.train_split.outlet_bypass->plant.outfall.inlet_bypass_{i}"
        )
    )
    assert (bypass["from"], bypass["to"], bypass["label"]) == (
        desal + "plant.train_split",
        desal + "plant.outfall",
        "outlet_bypass -> inlet_bypass_{i}",
    )


def test_units_streams_and_containers(tmp_path):
    entities, relationships, warnings = _spec(
        tmp_path,
        [
            {"kind": "plant", "name": "p"},
            {"kind": "set", "name": "p.trains", "values": [0, 1]},
            {"kind": "unit", "name": "p.pump", "unit_model_class": "Pump",
             "connections": [{"port": "outlet", "to": "p.ro[{i}].inlet", "index": "p.trains"}]},
            {"kind": "unit", "name": "p.ro", "unit_model_class": "ReverseOsmosis", "index": "p.trains"},
            {"kind": "status", "unit": "p.ro[0]", "variable": "x"},
            {"kind": "ramp", "unit": "p.pump", "variable": "x", "units": "kW/h"},
            {"kind": "fix", "variable": "p.pump.x"},
            {"kind": "objective", "name": "obj"},
        ],
    )  # fmt: skip
    base = "examples/demo/config.json#"
    assert warnings == []
    assert entities[base + "p"]["kind"] == "module"
    assert entities[base + "p.ro"]["label"] == "ro"
    assert entities[base + "p.ro"]["data"] == {
        "class": "ReverseOsmosis",
        "index": "p.trains (2)",
        "logic": ["status"],
    }
    assert entities[base + "p.pump"]["data"]["logic"] == [
        "ramp"
    ]  # "kW/h" is not a unit name
    assert entities[base + "model"]["data"] == {"fix": 1, "objective": ["obj"]}
    (stream,) = [r for r in relationships if r["kind"] == "stream"]
    assert (stream["to"], stream["label"], stream["data"]["index"]) == (
        base + "p.ro",
        "outlet -> inlet",
        "p.trains (2)",
    )
    contained = {r["to"]: r["from"] for r in relationships if r["kind"] == "contains"}
    assert contained[base + "p.ro"] == base + "p"
    assert contained[base + "p"] == "spec:examples/demo/config.json"
    assert entities[base + "p.ro"]["evidence"][0]["location"]["line"] > 1


def test_unknown_destination_is_an_external_card_and_a_warning(tmp_path):
    entities, _relationships, warnings = _spec(
        tmp_path,
        [
            {
                "kind": "unit",
                "name": "a",
                "unit_model_class": "Feed",
                "connections": [{"port": "outlet", "to": "grid.inlet"}],
            }
        ],
    )
    assert (
        entities["examples/demo/config.json#external:grid.inlet"]["kind"] == "external"
    )
    assert warnings == [
        "examples/demo/config.json: a.outlet connects to 'grid.inlet', which is not a unit."
    ]


def test_other_schema_versions_are_skipped_with_a_warning(tmp_path):
    entities, relationships, warnings = _spec(
        tmp_path, [{"kind": "unit", "name": "a"}], version="0.1.1"
    )
    assert list(entities) == ["spec:examples/demo/config.json"]
    assert relationships == []
    assert "not 0.2.x" in warnings[0]
