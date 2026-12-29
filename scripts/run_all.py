"""Run the notebooks end to end, in order, each in its own process.

The active dataset comes from MASFACE_DATASET ("kinect" | "lffd") or --dataset.
Executed copies are written to notebooks/runs/<dataset>/ by default, so the
source notebooks stay output-free and the two datasets never overwrite each
other.

    python scripts/run_all.py --dataset kinect        # 01 -> 05 on Kinect
    python scripts/run_all.py --dataset lffd          # 01 -> 05 on LFFD
    python scripts/run_all.py --dataset kinect --with-stress   # run 08 first
    python scripts/run_all.py --dataset kinect --from 03       # resume from 03
    python scripts/run_all.py --dataset kinect --only 05       # just one
    python scripts/run_all.py --dry-run               # print the plan and stop

One process per notebook: a Jupyter kernel holds its CUDA allocations until the
process exits, so running everything in one kernel loads the models once and
never releases them, which exhausts a small GPU. Each notebook gets its own
`nbconvert` process, and the runner pauses between notebooks to let the driver
reclaim the memory.

Notebook 01 must run before 02-05: it builds the split, the identity templates
and the quality scale, and the scale is fitted on faces degraded at the severities
in config.AGENTS, so any change of severity requires rerunning 01. The runner
enforces that ordering and warns when it is skipped.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"

# Execution order. 01 must run first; 02-05 all read its artefacts.
PIPELINE = [
    ("01_baseline_clean.ipynb", "split, templates, quality scale, clean reference"),
    ("02_agent_blur.ipynb", "branch 1 — blur"),
    ("03_agent_lighting.ipynb", "branch 2 — lighting and sensor noise"),
    ("04_agent_occlusion.ipynb", "branch 3 — occlusion"),
    ("05_multi_agent_fusion.ipynb", "fusion benchmark and significance tests"),
]
STRESS = ("08_stress_test_validation.ipynb",
          "severity selection on the validation split (writes selected_agents.json)")


def gpu_free_mb():
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.mem_get_info()[0] / 1e6)
    except Exception:
        return None


def preflight(plan):
    """Fail fast on the things that waste twenty minutes before erroring."""
    problems, warnings = [], []

    for name, _ in plan:
        if not (NOTEBOOKS / name).exists():
            problems.append(f"missing notebook: {name}")

    try:
        sys.path.insert(0, str(ROOT))
        from masface import config
        if not config.MAGFACE_WEIGHTS.exists():
            problems.append(f"MagFace weights not found at {config.MAGFACE_WEIGHTS}")
        if not config.DATA_DIR.exists():
            problems.append(f"data directory not found at {config.DATA_DIR}")
        print(f"  dataset          : {config.DATASET}")
        print(f"  severities from  : {config.AGENTS_SOURCE}")
        print("  branches         : " + ", ".join(
            f"{n.replace('agent_', '')}@{a['severity']:.2f}" for n, a in config.AGENTS.items()))
        if "DEFAULT" in config.AGENTS_SOURCE and not any(
                p[0].startswith("08") for p in plan):
            warnings.append("severities are hard-coded defaults — run notebook 08 "
                            "for this dataset first (--with-stress) so they come "
                            "from the validation split")
        calib = config.ARTIFACTS_DIR / "quality_calibrator.json"
        first = plan[0][0]
        if not first.startswith("01") and not first.startswith("08"):
            if not calib.exists():
                problems.append("quality_calibrator.json is missing: notebook 01 must run first")
            else:
                warnings.append("starting past notebook 01: make sure the calibrator matches "
                                "the current severities, or the fusion weights will be wrong")
    except Exception as e:
        problems.append(f"could not import masface.config: {e}")

    try:
        import nbconvert  # noqa: F401
    except ImportError:
        problems.append("nbconvert is not installed — run: pip install nbconvert ipykernel")

    free = gpu_free_mb()
    if free is not None:
        print(f"  GPU free         : {free} MB")
        if free < 1500:
            warnings.append(f"only {free} MB free on the GPU — close any running kernels first")
    else:
        warnings.append("no CUDA device visible; this will run on CPU and take hours")

    return problems, warnings


def run_one(name, timeout, out_dir, allow_errors):
    """Execute one notebook in a fresh nbconvert process."""
    src = NOTEBOOKS / name
    cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
           f"--ExecutePreprocessor.timeout={timeout}", str(src)]
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        cmd += ["--output-dir", str(out_dir), "--output", name]
    else:
        cmd += ["--inplace"]
    if allow_errors:
        cmd += ["--allow-errors"]

    env = dict(os.environ)
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env,
                          capture_output=True, text=True, errors="replace")
    return proc, round(time.time() - t0, 1)


def first_error(proc, name, out_dir):
    """Pull the real traceback out, not nbconvert's own stack.

    Without --allow-errors nbconvert aborts and never writes the notebook, so the
    useful message is in stderr inside a CellExecutionError block. With it, the
    notebook is written and carries an error output instead. Handle both.
    """
    import re
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    err = ansi.sub("", proc.stderr or "")

    marker = "An error occurred while executing the following cell"
    if marker in err:
        block = err[err.index(marker):]
        # the cell source sits between two dashed rules; keep it plus the exception
        parts = block.split("------------------")
        source = parts[1].strip() if len(parts) > 2 else ""
        tail = parts[-1].strip().splitlines()
        tail = [l for l in tail if l.strip()][-6:]
        return ("failing cell:\n" + "\n".join(source.splitlines()[:12])
                + "\n\n" + "\n".join(tail))

    path = Path(out_dir or NOTEBOOKS) / name
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(nb.get("cells", [])):
            for out in cell.get("outputs", []):
                if out.get("output_type") == "error":
                    tb = ansi.sub("", "\n".join(out.get("traceback", [])))
                    return f"cell {i}:\n{tb[-1500:]}"
    except Exception:
        pass
    return err.strip()[-1200:]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("kinect", "lffd"),
                    default=os.environ.get("MASFACE_DATASET", "kinect"),
                    help="which dataset to run (default: MASFACE_DATASET or kinect)")
    ap.add_argument("--with-stress", action="store_true",
                    help="run 08 (severity selection on validation) before the pipeline")
    ap.add_argument("--from", dest="start", metavar="NN",
                    help="resume from this notebook number, e.g. 03")
    ap.add_argument("--only", metavar="NN", help="run just this notebook number")
    ap.add_argument("--timeout", type=int, default=7200,
                    help="per-cell timeout in seconds (default 7200)")
    ap.add_argument("--out-dir", default=None,
                    help="write executed copies here instead of overwriting in place")
    ap.add_argument("--continue-on-error", action="store_true",
                    help="keep going after a notebook fails")
    ap.add_argument("--allow-errors", action="store_true",
                    help="let a notebook finish even if a cell raises")
    ap.add_argument("--pause", type=int, default=5,
                    help="seconds between notebooks, for the driver to reclaim VRAM")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args()

    os.environ["MASFACE_DATASET"] = args.dataset
    if args.out_dir is None:
        args.out_dir = str(NOTEBOOKS / "runs" / args.dataset)

    plan = ([STRESS] if args.with_stress or args.only == "08" else []) + PIPELINE
    if args.only:
        plan = [p for p in plan if p[0].startswith(args.only)]
    elif args.start:
        idx = next((i for i, p in enumerate(plan) if p[0].startswith(args.start)), None)
        if idx is None:
            sys.exit(f"no notebook starting with {args.start!r}")
        plan = plan[idx:]
    if not plan:
        sys.exit("nothing to run")

    print(f"\n  pipeline — {len(plan)} notebook(s)")
    print(f"  root             : {ROOT}")
    print(f"  output           : {args.out_dir}")
    problems, warnings = preflight(plan)
    print()
    for w in warnings:
        print(f"  ! {w}")
    for p in problems:
        print(f"  x {p}")
    if problems:
        sys.exit("\naborting — fix the above and re-run\n")
    print()
    for i, (name, what) in enumerate(plan, 1):
        print(f"  {i}. {name:<42s} {what}")
    if args.dry_run:
        print("\n  dry run — nothing executed\n")
        return

    results, t_start = [], time.time()
    for i, (name, what) in enumerate(plan, 1):
        free = gpu_free_mb()
        print(f"\n{'=' * 78}\n[{i}/{len(plan)}] {name}"
              + (f"   (GPU free: {free} MB)" if free is not None else ""))
        print(f"{'=' * 78}", flush=True)

        proc, secs = run_one(name, args.timeout, args.out_dir, args.allow_errors)
        ok = proc.returncode == 0
        results.append((name, ok, secs))
        print(f"  {'done' if ok else 'FAILED'} in {secs / 60:.1f} min")

        if not ok:
            print("\n  --- first error in this notebook ---")
            print("  " + first_error(proc, name, args.out_dir).replace("\n", "\n  "))
            if not args.continue_on_error:
                print("\n  stopping. Fix it and resume with:")
                print(f"     python scripts/run_all.py --dataset {args.dataset} --from {name[:2]}\n")
                break
        if i < len(plan) and args.pause:
            time.sleep(args.pause)

    print(f"\n{'=' * 78}\n  Summary — total {(time.time() - t_start) / 60:.1f} min\n{'=' * 78}")
    for name, ok, secs in results:
        print(f"  {'OK   ' if ok else 'FAIL '} {name:<44s} {secs / 60:6.1f} min")
    skipped = [n for n, _ in plan if n not in {r[0] for r in results}]
    for n in skipped:
        print(f"  ---   {n:<44s}    skipped")

    failed = [n for n, ok, _ in results if not ok]
    if failed:
        sys.exit(1)
    print("\n  All notebooks completed. Results in results/<dataset>/, "
          "fusion summary in fusion_summary.csv\n")


if __name__ == "__main__":
    main()
