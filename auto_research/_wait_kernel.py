"""Robust waiter for a Kaggle kernel run (workaround for the flaky status API).

Polls the OUTPUT endpoint every `interval` seconds and classifies each poll:
  - committed log contains RESULT_JSON            -> SUCCESS (parse + write result.json)
  - committed log contains a failure signature    -> FAILURE (print cause tail)
  - no committed output yet                        -> still running (heartbeat)

Committed output only appears once the kernel TERMINATES, so a non-empty log is
already terminal; we then classify it. This detects BOTH success and failure
within one interval, unlike a RESULT_JSON-only check.

Usage: python _wait_kernel.py <run_dir> [--kernel ionnia/starembed-auto-research]
                              [--interval 60] [--max-min 90]
Exit codes: 0 success, 2 failure, 3 timeout.
"""
from __future__ import annotations
import argparse, json, re, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

RESULT_RE = re.compile(r"RESULT_JSON\s+(\{.*\})\s*$")
FAIL_SIGNS = ("DeadKernelError", "Kernel died", "MemoryError",
              "CUDA out of memory", "RuntimeError", "Traceback (most recent call last)")


def _log_text(log_path: Path) -> str:
    raw = log_path.read_text(errors="replace")
    try:
        events = json.loads(raw)
        if isinstance(events, list):
            return "\n".join(str(e.get("data", "")) for e in events if isinstance(e, dict))
    except json.JSONDecodeError:
        pass
    return raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--kernel", default="ionnia/starembed-auto-research")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--max-min", type=int, default=90)
    a = ap.parse_args()

    out_dir = Path(a.run_dir) / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "starembed-auto-research.log"

    for i in range(1, a.max_min + 1):
        subprocess.run(["kaggle", "kernels", "output", a.kernel, "-p", str(out_dir)],
                       capture_output=True, text=True)
        now = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
        if log_path.exists():
            txt = _log_text(log_path)
            m = [l for l in txt.splitlines() if RESULT_RE.search(l)]
            if m:
                result = json.loads(RESULT_RE.search(m[-1]).group(1))
                (Path(a.run_dir) / "result.json").write_text(json.dumps(result, indent=2))
                print(f"[waiter min {i} {now}] SUCCESS — RESULT_JSON parsed -> result.json")
                v = result["metrics_val"]
                print("VAL " + json.dumps({k: round(x, 4) for k, x in v.items()}))
                return 0
            hit = next((s for s in FAIL_SIGNS if s in txt), None)
            if hit:
                print(f"[waiter min {i} {now}] FAILURE — '{hit}' in committed log. Tail:")
                for line in txt.splitlines()[-15:]:
                    print("  " + line.rstrip())
                return 2
        print(f"[waiter min {i} {now}] still running (committed output: "
              f"{'present' if log_path.exists() else 'empty'})", flush=True)
        time.sleep(a.interval)
    print(f"[waiter] TIMEOUT after {a.max_min} min")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
