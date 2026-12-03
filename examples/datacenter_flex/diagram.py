"""The data center flowsheet as a diagram: units on a grid, lines between ports.

Rendered by flex_pse_examples.diagrams -- live in notebook.py, and into
public/datacenter_flex/flowsheet.svg for the WebAssembly page by
tools/render_diagrams.py. Keep it in step with the blocks model.py wires.
"""

NODES = [
    {"id": "battery", "icon": "battery", "c": 0, "r": 1, "label": "Battery"},
    {"id": "house", "icon": "server", "c": 1, "r": 0, "label": "House load"},
    {"id": "grid", "icon": "grid", "c": 1, "r": 1, "label": "Grid (capped)"},
    {"id": "crah", "icon": "heat-exchanger", "c": 2, "r": 0, "label": "CRAHs (air)"},
    {"id": "halls", "icon": "server", "c": 2, "r": 1, "label": "Data halls x4, on/off"},
    {"id": "chiller", "icon": "chiller", "c": 3, "r": 1, "label": "Chiller (liquid)"},
]

EDGES = [
    ("grid.w", "battery.e", "electricity"),
    ("grid.n", "house.s", "electricity"),
    ("grid.e", "halls.w", "electricity"),
    ("house.e", "crah.w", "heat"),
    ("halls.n", "crah.s", "heat"),
    ("halls.e", "chiller.w", "heat"),
]
