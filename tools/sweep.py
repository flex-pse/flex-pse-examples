"""Run an example's model across its sweep and write the site's data files.

Every example on the site ships a *sweep*: the same model solved at a range of
values of one knob, reduced to a few small CSVs that the WebAssembly notebook
replays in a browser. The optimization itself cannot run in a browser -- Pyomo,
IDAES and HiGHS/Gurobi have no WebAssembly build -- so this script is the bridge
between the two halves of an example, and its output is committed to the
repository.

This module is the *generic* half. Everything that is the same for every
example lives here: the loop, the timing, the provenance, the column pruning,
the view reduction, the CSV formatting and the size discipline. Everything that
is specific to an example lives in that example's ``sweep.py`` adapter, which
supplies three names and nothing else::

    points()               -> list of point dicts, each with a "label" key
    setup()                -> whatever solve_point() needs, built once
    solve_point(ctx, pt)   -> (results DataFrame, summary dict)

The knob is declared in Python rather than in ``example.toml`` because choosing
a sensible range usually means asking the model a question first -- the
desalination sweep spans fractions of ``model.max_product_af()``, which is not
knowable until the flowsheet is built.

Usage::

    python tools/sweep.py examples/pump_scheduling
    python tools/sweep.py examples/desalination_scheduling --smoke --jobs 4

Points are independent, so ``--jobs`` solves them in parallel worker processes
with joblib. Each worker calls ``setup()`` once and reuses its context for every
point it is handed, exactly as the serial loop does -- so an adapter whose
context is a built model (the desalination month, retargeted per point) builds
it once per worker, not once per point.

The output layout, which :mod:`tools.site.build` validates and the WebAssembly
notebooks read::

    examples/<name>/public/<name>/
        provenance.parquet   # key/value -- one row per fact about the run
        summary.parquet      # one row per sweep point
        <view>.parquet       # every point's rows for that view, keyed by sweep_id

Parquet, and one file per *view* rather than one per point. Pyodide ships DuckDB,
so the notebooks query these with SQL rather than parsing text, which buys three
things CSV could not: the whole sweep arrives in one fetch per view instead of one
per selection (the browser fetches synchronously on its worker thread, so that is
a stall, not just a download); ``timestamp`` stays a timestamp; and the files are
about a ninth of the size -- the desalination sweep is 17 KB across four Parquet
files against 162 KB across sixteen CSVs.

Parquet *files*, though, not a DuckDB database file. DuckDB's storage allocates in
fixed 256 KB blocks, so that same sweep costs 1.3 MB inside a ``.duckdb`` -- 75x the
Parquet -- and it would be opaque to every other tool, at a storage version that has
to match. Nothing is lost by keeping the container plain: DuckDB is still what reads
them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent


def _display(path: Path) -> str:
    """Return ``path`` relative to the repository when it is inside it.

    Sweeps normally write into the repository, but tests run them into a
    temporary directory, and ``Path.relative_to`` raises rather than falling
    back when the path is elsewhere.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


#: Parquet codec. zstd is the best-compressing codec Pyodide's DuckDB reads
#: without an extension, and this data is repetitive enough to care.
COMPRESSION = "ZSTD"

#: A view file above this is a sign someone is dumping a raw results frame
#: rather than a reduced view. The browser fetches it synchronously on the worker
#: thread, so it is a stall as well as a download. ``tools/site/build.py``
#: refuses to publish one, so fail here first, where the person who can fix it is
#: still watching. Generous: a reduced view is ~10 KB.
MAX_VIEW_BYTES = 2 * 1024 * 1024


# --------------------------------------------------------------------------
# Loading the example


def load_manifest(example_dir: Path) -> dict:
    """Return the parsed ``example.toml`` for ``example_dir``.

    Args:
        example_dir: An example directory under ``examples/``.

    Returns:
        The parsed manifest.

    Raises:
        FileNotFoundError: If the example has no ``example.toml``.
    """
    path = example_dir / "example.toml"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- every example needs a manifest; see CONTRIBUTING.md"
        )
    return tomllib.loads(path.read_text())


def load_module(example_dir: Path, stem: str = "model"):
    """Import ``<example_dir>/<stem>.py`` under a name unique to that example.

    Every example has a ``model.py``, and every notebook and adapter imports it
    as the bare name ``model``. Inside one notebook that is fine -- one example
    per process. It is not fine anywhere that touches two examples: the first
    ``import model`` wins ``sys.modules`` and every later example silently gets
    the wrong flowsheet, which surfaces as ``AttributeError`` on whichever
    function the two models do not share.

    Args:
        example_dir: An example directory under ``examples/``.
        stem: The module file's name without ``.py``.

    Returns:
        The imported module, cached under ``<example>.<stem>``.

    Raises:
        FileNotFoundError: If the example has no such module.
    """
    path = example_dir / f"{stem}.py"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")

    qualified = f"{example_dir.name}.{stem}"
    if qualified in sys.modules:
        return sys.modules[qualified]

    if str(example_dir) not in sys.path:
        sys.path.insert(0, str(example_dir))

    spec = importlib.util.spec_from_file_location(qualified, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


def load_adapter(example_dir: Path):
    """Import an example's ``sweep.py`` adapter.

    Args:
        example_dir: An example directory under ``examples/``.

    Returns:
        The imported adapter module.

    Raises:
        FileNotFoundError: If the example has no ``sweep.py``.
        AttributeError: If the adapter is missing a required name.
    """
    path = example_dir / "sweep.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- an example needs a sweep adapter; see CONTRIBUTING.md"
        )
    if str(example_dir) not in sys.path:
        sys.path.insert(0, str(example_dir))

    # Bind *this* example's flowsheet to the bare name the adapter imports,
    # immediately before executing it. Without this, sweeping two examples in one
    # process hands the second one the first one's model -- see load_module.
    sys.modules["model"] = load_module(example_dir, "model")

    spec = importlib.util.spec_from_file_location(
        f"{example_dir.name}.sweep", path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    for name in ("points", "setup", "solve_point"):
        if not hasattr(module, name):
            raise AttributeError(
                f"{path} must define {name}() -- see the contract in tools/sweep.py"
            )
    return module


# --------------------------------------------------------------------------
# Reducing a results frame to a view


def reduce_view(frame, view: dict, columns: list[str] | None):
    """Reduce a full results frame to one of the views the site ships.

    A month at 15-minute resolution is ~2,976 rows and unreadable as a line
    chart; shipping it would cost megabytes per sweep point for detail no reader
    can see. Each view is a different honest answer to "what does the chart
    actually draw".

    Args:
        frame: A results DataFrame indexed by timestamp.
        view: A ``[[sweep.views]]`` table. ``kind`` is one of ``window`` (the
            first ``days`` days starting at ``start``, or a window centred in
            the horizon), ``diurnal`` (averaged onto a single day by time of
            day), or ``full`` (every row, for horizons short enough).
        columns: Columns to keep, or None for all of them. Names absent from
            the frame are ignored, so an example may declare one column list
            across views that do not all carry every column.

    Returns:
        The reduced DataFrame.

    Raises:
        ValueError: If ``kind`` is not a known view kind.
    """
    kind = view.get("kind", "full")

    if kind == "full":
        out = frame
    elif kind == "window":
        days = float(view.get("days", 3))
        span = frame.index[-1] - frame.index[0]
        start = view.get("start")
        if start is None:
            # Centre the window rather than taking the head: the first days of a
            # horizon are dominated by the initial condition, not by the tariff.
            offset = max((span - _days(days)) / 2, _days(0))
            start = frame.index[0] + offset
        else:
            import pandas as pd

            start = pd.Timestamp(start)
        out = frame.loc[start : start + _days(days)]
        if out.empty:
            raise ValueError(
                f"view {view.get('name')!r}: window starting {start} is outside the "
                f"horizon {frame.index[0]}..{frame.index[-1]}"
            )
    elif kind == "diurnal":
        keyed = frame.groupby(
            [frame.index.hour, frame.index.minute], sort=True
        ).mean(numeric_only=True)
        out = keyed.set_axis(
            [f"{h:02d}:{m:02d}" for h, m in keyed.index], axis=0
        ).rename_axis("time_of_day")
    else:
        raise ValueError(
            f"unknown view kind {kind!r} -- expected 'window', 'diurnal' or 'full'"
        )

    if columns:
        keep = [c for c in columns if c in out.columns]
        out = out[keep]
    return _shrink(out)


def _days(n: float):
    """Return ``n`` days as a pandas Timedelta."""
    import pandas as pd

    return pd.Timedelta(days=n)


def _shrink(frame):
    """Narrow dtypes so the CSV serializes tersely.

    Status and startup indicators are the bulk of a scheduling frame's columns
    and are 0/1 by construction, but arrive as floats from ``pyo.value``. Cast
    them so they land as ``0`` and ``1`` rather than ``0.0`` and ``1.0`` -- a
    third of the bytes, and it reads as the decision it is. Anything fractional
    is left alone, which is what happens under the LP relaxation.
    """
    import numpy as np

    out = frame.copy()
    for name in out.columns:
        col = out[name]
        if col.dtype.kind != "f" or col.isna().any():
            continue
        if np.array_equal(col.to_numpy(), col.to_numpy().astype(np.int8)):
            out[name] = col.astype(np.int8)
    return out


# --------------------------------------------------------------------------
# Provenance


def _flexpse_provenance() -> dict[str, str]:
    """Return the installed flex-pse version and, if resolvable, its commit.

    ``pyproject.toml`` installs flex-pse from a git tag, and a local install may
    point anywhere (``@main``, a branch). Without the resolved commit a committed
    sweep cannot be reproduced or dated against upstream, so dig it out of the
    ``direct_url.json`` pip leaves behind for a VCS install.
    """
    import importlib.metadata as md

    out = {"flexpse_version": "", "flexpse_commit": ""}
    try:
        dist = md.distribution("flex-pse")
    except md.PackageNotFoundError:
        return out
    out["flexpse_version"] = dist.version
    try:
        raw = dist.read_text("direct_url.json")
        if raw:
            out["flexpse_commit"] = (
                json.loads(raw).get("vcs_info", {}).get("commit_id", "")
            )
    except (OSError, json.JSONDecodeError):
        pass
    return out


def _git(*args: str) -> str:
    """Return the output of a git command, or "" if git is unavailable."""
    try:
        return subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def build_provenance(
    rows: list[dict], *, smoke: bool, wall: float, jobs: int = 1, setup: float = 0.0
) -> dict[str, str]:
    """Return the run-level facts written to ``provenance.parquet``."""
    solvers = sorted({str(r.get("solver", "")) for r in rows} - {""})
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": "tools/sweep.py",
        "examples_commit": _git("rev-parse", "HEAD"),
        "examples_dirty": "yes" if _git("status", "--porcelain") else "no",
        **_flexpse_provenance(),
        "python_version": platform.python_version(),
        "platform": platform.platform(terse=True),
        "solver": ", ".join(solvers),
        "n_points": str(len(rows)),
        "total_wall_seconds": f"{wall:.1f}",
        # Summed over workers, each of which runs setup() once.
        "setup_seconds": f"{setup:.1f}",
        "jobs": str(jobs),
        "smoke": "yes" if smoke else "no",
        "notes": (
            "REDUCED INSTANCE -- not the published sweep"
            if smoke
            else "Solved at full size; see summary.parquet for the per-point gap."
        ),
    }


# --------------------------------------------------------------------------
# The sweep

#: This process's adapter and ``setup()`` context, keyed by the run that made
#: them. A joblib worker outlives one ``Parallel`` call -- loky keeps its pool
#: warm -- so the key is a per-run token: a later run, even of the same example,
#: never inherits a context an earlier one left mutated.
_WORKER_STATE: dict = {}


def _solve_one(run_id: str, example_dir: Path, smoke: bool, point: dict):
    """Solve one point, building this process's context on first use.

    Module-level so joblib can ship it to a worker process. Returns the
    adapter's ``(frame, summary)`` and the seconds spent in ``setup()`` (zero
    after a worker's first point) and in ``solve_point()``, timed apart so
    ``wall_seconds`` stays the solve alone.
    """
    setup_seconds = 0.0
    if _WORKER_STATE.get("run_id") != run_id:
        t0 = perf_counter()
        adapter = load_adapter(example_dir)
        _WORKER_STATE.clear()
        _WORKER_STATE.update(
            run_id=run_id, adapter=adapter, ctx=adapter.setup(smoke=smoke)
        )
        setup_seconds = perf_counter() - t0
    t0 = perf_counter()
    frame, summary = _WORKER_STATE["adapter"].solve_point(_WORKER_STATE["ctx"], point)
    return frame, summary, setup_seconds, perf_counter() - t0


def run(
    example_dir: Path,
    *,
    smoke: bool = False,
    out_dir: Path | None = None,
    jobs: int = 1,
) -> Path:
    """Solve one example across its sweep and write the site's data files.

    Args:
        example_dir: An example directory under ``examples/``.
        smoke: Pass ``smoke=True`` through to the adapter, which is expected to
            shrink the instance to something a CI runner can finish. The output
            is marked as reduced in ``provenance.parquet`` so it can never be
            mistaken for a publishable sweep.
        out_dir: Override the output directory. Defaults to the
            ``public/<name>/`` the WebAssembly notebook reads.
        jobs: Worker processes to solve points in, joblib-style: ``1`` solves
            them one after another in this process, ``-1`` uses every core.
            Never more workers than points. Each worker pays for one
            ``setup()``, and a solver that is itself multithreaded (Gurobi
            takes every core by default) competes with the other workers for
            them, so more jobs is not always faster.

    Returns:
        The directory written to.

    Raises:
        ValueError: If the adapter returns no points, or a view file exceeds
            :data:`MAX_VIEW_BYTES`.
    """
    import uuid

    import duckdb
    import pandas as pd
    from joblib import Parallel, delayed, effective_n_jobs

    example_dir = example_dir.resolve()
    name = example_dir.name
    manifest = load_manifest(example_dir)
    sweep_cfg = manifest.get("sweep", {})
    adapter = load_adapter(example_dir)

    axis = sweep_cfg.get("axis", "value")
    columns = sweep_cfg.get("columns")
    views = sweep_cfg.get("views") or [{"name": "series", "kind": "full"}]
    out = out_dir or (example_dir / "public" / name)

    points = list(adapter.points(smoke=smoke))
    if not points:
        raise ValueError(f"{name}: points() returned nothing to sweep")

    jobs = min(effective_n_jobs(jobs), len(points))
    label = "reduced sweep" if smoke else "sweep"
    print(
        f"{name}: {label} over {len(points)} point(s) of {axis!r}"
        f"{f' in {jobs} workers' if jobs > 1 else ''}",
        flush=True,
    )

    out.mkdir(parents=True, exist_ok=True)
    # One file per view holding every point, so views accumulate here rather than
    # being written per point. The whole sweep is a couple of thousand rows.
    collected: dict[str, list] = {view["name"]: [] for view in views}

    started = perf_counter()
    rows: list[dict] = []
    setup_seconds = 0.0

    # In point order, as each one is ready: a generator yields results in the
    # order the points went in, so sweep ids and the progress lines line up
    # with points() however the workers finish.
    run_id = uuid.uuid4().hex
    solved = Parallel(n_jobs=jobs, return_as="generator")(
        delayed(_solve_one)(run_id, example_dir, smoke, point) for point in points
    )
    for i, (point, (frame, summary, setup_s, elapsed)) in enumerate(
        zip(points, solved)
    ):
        sweep_id = f"s{i:02d}"
        setup_seconds += setup_s

        for view in views:
            # `sweep_id` first, and the view's own index promoted to a real
            # column: Parquet has no index concept, and the notebooks filter on
            # `sweep_id` and order by whatever the index was.
            reduced = reduce_view(frame, view, columns).reset_index()
            reduced.insert(0, "sweep_id", sweep_id)
            collected[view["name"]].append(reduced)

        rows.append(
            {
                "sweep_id": sweep_id,
                "label": point["label"],
                axis: point.get(axis),
                **summary,
                "wall_seconds": round(elapsed, 2),
            }
        )
        print(
            f"  {sweep_id}  {point['label']:<34}  {elapsed:6.1f}s", flush=True
        )

    wall = perf_counter() - started

    provenance = pd.DataFrame(
        build_provenance(
            rows, smoke=smoke, wall=wall, jobs=jobs, setup=setup_seconds
        ).items(),
        columns=["key", "value"],
    )
    tables = {
        "summary": pd.DataFrame(rows),
        "provenance": provenance,
        **{name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()},
    }

    # DuckDB writes the Parquet, so this needs no pyarrow -- which matters,
    # because pandas' own `to_parquet` has no engine without it and pyarrow is a
    # heavy dependency to add for four small files.
    con = duckdb.connect()
    try:
        for table, frame_out in tables.items():
            path = out / f"{table}.parquet"
            con.register("_frame", frame_out)
            con.execute(
                f"COPY _frame TO '{path}' (FORMAT PARQUET, COMPRESSION {COMPRESSION})"
            )
            con.unregister("_frame")
            if table in collected and path.stat().st_size > MAX_VIEW_BYTES:
                raise ValueError(
                    f"{_display(path)} is {path.stat().st_size / 1e6:.1f} MB, over "
                    f"the {MAX_VIEW_BYTES / 1e6:.0f} MB view limit. Reduce it with a "
                    f"narrower [[sweep.views]] or a shorter sweep.columns."
                )
    finally:
        con.close()

    total = sum(p.stat().st_size for p in out.glob("*.parquet"))
    print(
        f"{name}: wrote {len(rows)} point(s) to "
        f"{_display(out)} ({total / 1024:.0f} KB) in {wall:.1f}s",
        flush=True,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Run an example's sweep and write its site data files."
    )
    parser.add_argument("example", type=Path, help="path to an examples/<name> directory")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="solve a reduced instance (CI-sized); output is marked as reduced",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write here instead of the example's public/<name>/",
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=1,
        help="worker processes to solve points in (-1: every core; default 1)",
    )
    args = parser.parse_args(argv)
    run(args.example, smoke=args.smoke, out_dir=args.out, jobs=args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
