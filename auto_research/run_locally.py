"""
Run the auto-research pipeline on a local GPU and produce outputs that are
shape-compatible with `run_on_kaggle.py`.

Layout produced (matches the Kaggle path, minus the `build/` notebook bundle):

    runs/<UTC stamp>/
        output/
            feature_engineering.py    # snapshot of the source files used
            model.py
            train.py
            <slug>.log                # JSON-array of {stream_name,time,data}
        result.json                   # parsed RESULT_JSON payload

The log format mirrors what `kaggle kernels output` writes, so the same
`_parse_result_log` / `_iter_log_lines` helpers in `run_on_kaggle.py` work
on it unchanged.

Usage
-----
    python run_locally.py
    python run_locally.py --base-path ./dataset --slug my-experiment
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

BUNDLED_PY_FILES = ("feature_engineering.py", "model.py", "train.py")
RESULT_RE = re.compile(r"RESULT_JSON\s+(\{.*\})\s*$")


def _snapshot_sources(src_dir: Path, out_dir: Path) -> None:
    for name in BUNDLED_PY_FILES:
        path = src_dir / name
        if not path.exists():
            raise SystemExit(f"missing pipeline file: {path}")
        shutil.copy2(path, out_dir / name)


def _runner_script(base_path: str, num_epochs: int | None, max_train_seconds: int | None) -> str:
    # Run inside a fresh interpreter rooted at the source directory so it
    # imports the same modules the Kaggle kernel would.
    return (
        "import sys, os\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        "import train\n"
        f"train.run(base_path={base_path!r}, num_epochs={num_epochs!r}, "
        f"max_train_seconds={max_train_seconds!r})\n"
    )


def _stream_to_log(src_dir: Path, base_path: str, log_path: Path,
                   num_epochs: int | None, max_train_seconds: int | None) -> int:
    """Run train.run() in a subprocess; tee stdout/stderr to console + log."""
    cmd = [sys.executable, "-u", "-c", _runner_script(base_path, num_epochs, max_train_seconds)]
    print(f"$ {' '.join(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd=str(src_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    events: list[dict] = []
    t0 = time.monotonic()

    # Drain both pipes concurrently via threads so neither blocks the other.
    import threading

    def _drain(stream, name, sink):
        for line in stream:
            sink.write(line)
            sink.flush()
            events.append({
                "stream_name": name,
                "time": time.monotonic() - t0,
                "data": line,
            })

    th_out = threading.Thread(target=_drain, args=(proc.stdout, "stdout", sys.stdout))
    th_err = threading.Thread(target=_drain, args=(proc.stderr, "stderr", sys.stderr))
    th_out.start()
    th_err.start()
    rc = proc.wait()
    th_out.join()
    th_err.join()

    log_path.write_text(json.dumps(events))
    return rc


def _iter_log_lines(log_path: Path):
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-path", default=None,
                        help="Directory containing StarEmbed_final_{train,val,test}.parquet. "
                             "Defaults to <script_dir>/dataset.")
    parser.add_argument("--slug", default="starembed-auto-research",
                        help="Used to name the log file (matches Kaggle slug).")
    parser.add_argument("--runs-dir", default="runs",
                        help="Where per-run outputs are stored (relative to this script).")
    parser.add_argument("--num-epochs", type=int, default=None,
                        help="Override model.NUM_EPOCHS (smoke tests).")
    parser.add_argument("--max-train-seconds", type=int, default=None,
                        help="Override model.MAX_TRAIN_SECONDS (smoke tests).")
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    base_path = args.base_path or str(src_dir / "dataset")
    if not Path(base_path).is_dir():
        raise SystemExit(f"base-path not found: {base_path}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = src_dir / args.runs_dir / stamp
    out_dir = run_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    _snapshot_sources(src_dir, out_dir)
    print(f"[stage] out_dir={out_dir}")

    log_path = out_dir / f"{args.slug}.log"
    rc = _stream_to_log(src_dir, base_path, log_path, args.num_epochs, args.max_train_seconds)
    print(f"[done] exit={rc}")
    print(f"[log] {log_path}")

    result = _parse_result_log(log_path)
    if result is None:
        print("[warn] RESULT_JSON not found in log — check the log file for errors.", file=sys.stderr)
        return 1 if rc != 0 else 2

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

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
