"""
Automate one round-trip of the auto-research pipeline through Kaggle.

What it does
------------
1. Stage the four pipeline files (notebook + three .py) into a temp build dir
   together with a freshly-generated `kernel-metadata.json`.
2. `kaggle kernels push` — uploads & starts the kernel.
3. Poll `kaggle kernels status` until the run reaches a terminal state.
4. `kaggle kernels output` — pulls output files (including the run log).
5. Parse the `RESULT_JSON {...}` line emitted by `train.py` and print metrics.

Prerequisites
-------------
* `pip install kaggle`
* `~/.kaggle/kaggle.json` with API credentials (chmod 600).
* A Kaggle dataset named `<owner>/starembed` containing the parquet splits at
  `StarEmbed_final_{train,val,test}.parquet`. By default the script attaches
  `ionnia/starembed`; override with `--dataset`.

GPU note
--------
The accelerator is pinned via `kaggle kernels push --accelerator <name>`.
Default is `NvidiaTeslaT4` (verified working). Other names accepted by the
backend include `NvidiaTeslaP100`. Dual-T4 (`NvidiaTeslaT4x2`) was rejected
silently in our testing — Kaggle fell back to its default accelerator. To
override, pass `--accelerator <name>`; pass an empty string to skip pinning
entirely (and let the kernel keep whatever was last set in the UI).

Usage
-----
    python run_on_kaggle.py --username <kaggle-user>
    python run_on_kaggle.py --username <kaggle-user> --slug my-experiment --poll 30
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PIPELINE_FILES = ("auto_research_main.ipynb", "train.py", "feature_engineering.py", "model.py")
NOTEBOOK_FILE = "auto_research_main.ipynb"
BUNDLED_PY_FILES = ("feature_engineering.py", "model.py", "train.py")
RESULT_RE = re.compile(r"RESULT_JSON\s+(\{.*\})\s*$")
TERMINAL_STATUSES = {"complete", "error", "cancelrequested", "cancelacknowledged"}


def _run(cmd: list[str], check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, capture_output=capture, text=True)
    if capture and res.stdout:
        sys.stdout.write(res.stdout)
    if capture and res.stderr:
        sys.stderr.write(res.stderr)
    if check and res.returncode != 0:
        raise SystemExit(f"command failed (exit {res.returncode}): {' '.join(cmd)}")
    return res


def _bundle_notebook(src_dir: Path, build_dir: Path) -> None:
    """Inject a setup cell that writes the .py files to /kaggle/working/.

    Kaggle's `kernels push` API only uploads the notebook itself, not adjacent
    .py files. We materialize them at runtime by prepending a code cell that
    writes their contents to disk before any other cell imports them.
    """
    nb_src = src_dir / NOTEBOOK_FILE
    nb = json.loads(nb_src.read_text())

    parts: list[str] = [
        "import os, textwrap\n",
        "os.makedirs('/kaggle/working', exist_ok=True)\n",
        "_BUNDLED_PY = {\n",
    ]
    for name in BUNDLED_PY_FILES:
        body = (src_dir / name).read_text()
        # Use a triple-quoted r-string-ish form via repr() to embed verbatim.
        parts.append(f"    {name!r}: {body!r},\n")
    parts.append("}\n")
    parts.append(
        "for _name, _body in _BUNDLED_PY.items():\n"
        "    with open(f'/kaggle/working/{_name}', 'w') as _f:\n"
        "        _f.write(_body)\n"
        "import sys\n"
        "if '/kaggle/working' not in sys.path:\n"
        "    sys.path.insert(0, '/kaggle/working')\n"
        "print('[bundle] wrote', list(_BUNDLED_PY))\n"
    )

    setup_cell = {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": parts,
    }
    nb["cells"].insert(0, setup_cell)
    (build_dir / NOTEBOOK_FILE).write_text(json.dumps(nb, indent=1))


def _stage_build_dir(src_dir: Path, build_dir: Path, metadata: dict) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    for name in BUNDLED_PY_FILES:
        if not (src_dir / name).exists():
            raise SystemExit(f"missing pipeline file: {src_dir / name}")
    if not (src_dir / NOTEBOOK_FILE).exists():
        raise SystemExit(f"missing notebook: {src_dir / NOTEBOOK_FILE}")
    _bundle_notebook(src_dir, build_dir)
    (build_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))


def _build_metadata(args: argparse.Namespace) -> dict:
    # Kaggle slugifies the title; if title's slug differs from `args.slug` it
    # silently retitles the kernel. Default title to the slug so they match.
    title = args.title if args.title is not None else args.slug
    return {
        "id": f"{args.username}/{args.slug}",
        "title": title,
        "code_file": NOTEBOOK_FILE,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true" if args.private else "false",
        "enable_gpu": "true" if args.gpu else "false",
        "enable_internet": "true" if args.internet else "false",
        "dataset_sources": [args.dataset],
        "kernel_sources": [],
        "competition_sources": [],
    }


def _poll_status(kernel_id: str, poll_seconds: int, timeout_seconds: int) -> str:
    t0 = time.monotonic()
    last = None
    while True:
        res = _run(["kaggle", "kernels", "status", kernel_id], check=False)
        out = (res.stdout or "") + (res.stderr or "")
        # Output looks like: '<kernel_id> has status "running"'
        m = re.search(r'status\s+"([^"]+)"', out)
        raw = m.group(1) if m else "unknown"
        # Normalise: kaggle CLI returns either "running" or "KernelWorkerStatus.RUNNING".
        status = raw.split(".")[-1].lower().replace("_", "")
        if status != last:
            print(f"[poll] status={status}", flush=True)
            last = status
        if status in TERMINAL_STATUSES:
            return status
        if time.monotonic() - t0 > timeout_seconds:
            raise SystemExit(f"timed out after {timeout_seconds}s waiting for kernel (last status: {status})")
        time.sleep(poll_seconds)


def _iter_log_lines(log_path: Path):
    """Yield individual stdout/stderr lines from a kaggle kernel log.

    Kaggle's log file is a JSON array of event dicts ({stream, time, data}).
    Older formats may be plain text; fall back to splitlines for those.
    """
    raw = log_path.read_text(errors="replace")
    try:
        events = json.loads(raw)
        if isinstance(events, list):
            for e in events:
                if isinstance(e, dict):
                    yield from str(e.get("data", "")).splitlines()
            return
    except json.JSONDecodeError:
        pass
    yield from raw.splitlines()


def _parse_result_log(log_path: Path) -> dict | None:
    if not log_path.exists():
        return None
    last = None
    for line in _iter_log_lines(log_path):
        m = RESULT_RE.search(line)
        if m:
            last = m.group(1)
    if last is None:
        return None
    try:
        return json.loads(last)
    except json.JSONDecodeError as e:
        print(f"[warn] failed to parse RESULT_JSON line: {e}", file=sys.stderr)
        return None


def _find_log_file(out_dir: Path, slug: str) -> Path | None:
    candidates = list(out_dir.glob("*.log")) + list(out_dir.glob(f"{slug}*.log"))
    return candidates[0] if candidates else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True, help="Kaggle username (kernel owner).")
    parser.add_argument("--slug", default="starembed-lstm-research",
                        help="Kernel slug (lowercase, hyphenated).")
    parser.add_argument("--title", default=None,
                        help="Kernel title. Defaults to the slug so kaggle won't rename it.")
    parser.add_argument("--dataset", default="ionnia/starembed",
                        help="Kaggle dataset to attach (owner/slug).")
    parser.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--accelerator", default="NvidiaTeslaT4",
                        help="Pinned via `kaggle kernels push --accelerator`. "
                             "Verified working: NvidiaTeslaT4. "
                             "Pass empty string to skip pinning (preserves UI selection).")
    parser.add_argument("--internet", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--poll", type=int, default=20, help="Status poll interval (seconds).")
    parser.add_argument("--timeout", type=int, default=70 * 60,
                        help="Hard wall-clock timeout for the whole run (seconds).")
    parser.add_argument("--runs-dir", default="runs",
                        help="Where per-run outputs are stored (relative to this script).")
    args = parser.parse_args()

    if shutil.which("kaggle") is None:
        raise SystemExit("kaggle CLI not found. Install with: pip install kaggle")

    src_dir = Path(__file__).resolve().parent
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = src_dir / args.runs_dir / stamp
    build_dir = run_dir / "build"
    out_dir = run_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = _build_metadata(args)
    _stage_build_dir(src_dir, build_dir, metadata)
    print(f"[stage] build_dir={build_dir}")

    kernel_id = metadata["id"]
    push_cmd = ["kaggle", "kernels", "push", "-p", str(build_dir)]
    if args.accelerator:
        push_cmd += ["--accelerator", args.accelerator]
    _run(push_cmd)

    final_status = _poll_status(kernel_id, args.poll, args.timeout)
    print(f"[done] final status: {final_status}")

    _run(["kaggle", "kernels", "output", kernel_id, "-p", str(out_dir)], check=False)

    log_path = _find_log_file(out_dir, args.slug)
    if log_path is None:
        print("[warn] no log file found in output", file=sys.stderr)
        return 1 if final_status != "complete" else 0

    print(f"[log] {log_path}")
    result = _parse_result_log(log_path)
    if result is None:
        print("[warn] RESULT_JSON not found in log — check the log file for errors.", file=sys.stderr)
        return 1 if final_status != "complete" else 2

    result_path = run_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2))
    print(f"[result] saved to {result_path}")

    print("\n=== Validation metrics ===")
    for k, v in result["metrics_val"].items():
        print(f"  {k:20s} {v:.4f}")
    print("\n=== Test metrics ===")
    for k, v in result["metrics_test"].items():
        print(f"  {k:20s} {v:.4f}")
    print(f"\nstopped_reason   = {result['stopped_reason']}")
    print(f"epochs_completed = {result['epochs_completed']}")
    print(f"train_seconds    = {result['train_seconds']:.1f}")

    return 0 if final_status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
