# flex-pse-examples

Example problems built with [flex-pse](https://github.com/flex-pse/flex-pse).

**Browse them at [flex-pse.github.io/flex-pse-examples](https://flex-pse.github.io/flex-pse-examples/).**
Every example has a page that runs in your browser, nothing to install.

| Example | Question | Page | Solver |
| --- | --- | --- | --- |
| [Pump scheduling](examples/pump_scheduling/) | Bigger battery, or flexible pumps? | [open](https://flex-pse.github.io/flex-pse-examples/notebooks/pump_scheduling.html) | HiGHS |
| [Desalination scheduling](examples/desalination_scheduling/) | How does a monthly water target change the cost per acre-foot? | [open](https://flex-pse.github.io/flex-pse-examples/notebooks/desalination_scheduling.html) | HiGHS |
| [Data center flexibility](examples/datacenter_flex/) | Is energizing sooner worth living under a grid cap, and how much battery covers it? | [open](https://flex-pse.github.io/flex-pse-examples/notebooks/datacenter_flex.html) | HiGHS |

What each example shows off in flex-pse:

| | Pump scheduling | Desalination scheduling | Data center flexibility |
| --- | --- | --- | --- |
| Spec (`config.json`) | emitted with `flexops.emit_model`, schema 0.2.0; one `extension` element | emitted with `flexops.emit_model`, schema 0.2.0; one `extension` element (`recovery_window`) | emitted with `flexops.emit_model`, schema 0.2.0; two `extension` elements (`cooling_loads`, `compute_revenue`) |
| `Feed` / `Product` | raw-water `Feed` carries the suction pressure; customer `Product` holds delivery to a 24-value per-hour `min_demand` series | seawater `Feed`, an outfall `Product`, and a potable `Product` with a horizon-basis volume obligation | none: `Server` and `SpaceCooling` units on a `PlantBlock`, with a `GridConnection` whose `max_import` is the cap series |
| Costing | EECO tariff, plus `add_degradation` wear (pump starts/stops, battery throughput) and battery capital annualized with `capital_recovery_factor` | EECO tariff, plus `add_degradation` membrane wear per skid restart | EECO tariff, compute revenue as a negative `register_scalar_cost`; battery sized with `flexdesign` over two planning years |
| Storage | cyclic `Tank` and cyclic `BatteryModel` | none | cyclic `BatteryModel`, fixed or sized (free start for design) |
| Solve | HiGHS, direct | HiGHS through flex-pse's `RelaxAndFix` strategy; time-indexed RO recovery as an exact linear window | HiGHS through `RelaxAndFix`; data hall on/off through `Server`'s `unit_commitment.status` |

The solvers don't run in a browser, so each model is solved ahead of time over a
range of one input, and the results are committed as Parquet under
`examples/<name>/public/`. The pages read those files.

## Setup

```bash
pip install -e ".[notebooks]"
pip install --group dev   # only for the tests
```

flex-pse is pinned to a release tag (currently `0.4.0`) in `pyproject.toml`. To try
an unreleased flex-pse:

```bash
pip install --force-reinstall --no-deps "flex-pse[solvers] @ git+https://github.com/flex-pse/flex-pse.git@main"
```

## Running an example

```bash
marimo run examples/pump_scheduling/notebook.py   # as an app
python examples/pump_scheduling/notebook.py       # as a script
python examples/pump_scheduling/model.py          # text summary, no charts
```

Or from Python:

```python
from flex_pse_examples import list_examples, load_model

m = load_model("pump_scheduling")
model = m.build_model(m.load_inputs())
m.solve_model(model)
```

## Building the site

```bash
python tools/sweep.py examples/<name>     # re-solve and rewrite an example's data
python tools/site/build.py --out _site    # needs uv on PATH
python -m http.server --directory _site 8000
```

The pages won't load over `file://`, so you do need the local server. The build
checks every example first and fails if, for example, a page imports something
that can't run in a browser.

## Tests

```bash
pytest
```

`test_sweep_data.py` and `test_wasm_notebooks.py` only need pandas. They check the
committed data and that the pages are browser-safe. The other tests solve real
models and need flex-pse installed. CI also re-runs the solves weekly against the
pinned flex-pse release.

## Layout

```
examples/<name>/
  example.toml    site + sweep metadata
  model.py        the model, built in code
  config.json     the flex-pse spec model.py emits (generated)
  tariff.json     the tariff it names
  notebook.py     marimo notebook that builds and solves it
  sweep.py        sweep adapter for tools/sweep.py
  explore.py      the browser page (browser-safe imports only)
  public/<name>/  solved results (generated, committed)
tools/
  sweep.py        solve an example across its sweep
  check_drift.py  check a committed sweep still reproduces
  site/build.py   validate and build the site
tests/
```

To add an example, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

See [LICENSE](LICENSE).
