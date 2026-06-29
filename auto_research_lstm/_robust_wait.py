"""Robust Kaggle waiter: polls `kaggle kernels output` (the status API 500s) and
greps the downloaded log for RESULT_JSON. Writes result.json on success.

Usage: python _robust_wait.py <run_dir> [--interval 90] [--max-min 50]
Exit: 0 success (result.json written), 2 failure (kernel error in log), 3 timeout.
"""
import subprocess, sys, time, os, re, json, glob

run = sys.argv[1].rstrip('/\\')
interval = 90
max_min = 50
if '--interval' in sys.argv:
    interval = int(sys.argv[sys.argv.index('--interval') + 1])
if '--max-min' in sys.argv:
    max_min = int(sys.argv[sys.argv.index('--max-min') + 1])

KERNEL = 'ionnia/starembed-lstm-research'
outdir = os.path.join(run, 'output')
os.makedirs(outdir, exist_ok=True)
deadline = max_min * 60 / interval


def harvest():
    """Pull output, return (status, logtext). status in {success,failure,running,none}."""
    subprocess.run(['kaggle', 'kernels', 'output', KERNEL, '-p', outdir],
                   capture_output=True, text=True)
    logs = glob.glob(os.path.join(outdir, '*.log'))
    if not logs:
        return 'none', ''
    log = open(logs[0], encoding='utf-8', errors='replace').read()
    if 'RESULT_JSON ' in log:
        return 'success', log
    low = log.lower()
    if 'traceback' in low or 'deadkernelerror' in low or 'error:' in low:
        return 'failure', log
    return 'running', log


def extract(log):
    i = log.index('RESULT_JSON ')
    frag = log[i + len('RESULT_JSON '):]
    end = frag.index('\\n"}')
    raw = frag[:end].replace('\\"', '"').replace('\\\\', '\\')
    obj = json.loads(raw)
    json.dump(obj, open(os.path.join(run, 'result.json'), 'w'), indent=2)
    return obj


n = 0
while n < deadline:
    n += 1
    status, log = harvest()
    stamp = f'[robust_wait poll {n} ~{n*interval//60}m]'
    if status == 'success':
        obj = extract(log)
        v, t = obj['metrics_val'], obj['metrics_test']
        print(f'{stamp} SUCCESS')
        for k in v:
            print(f'  {k:20s} val={v[k]:.4f} test={t[k]:.4f}')
        print(f"  epochs={obj['epochs_completed']} train_s={obj['train_seconds']:.1f} {obj['stopped_reason']}")
        sys.stdout.flush()
        sys.exit(0)
    if status == 'failure':
        print(f'{stamp} FAILURE — log tail:')
        print('\n'.join(log.splitlines()[-25:]))
        sys.stdout.flush()
        sys.exit(2)
    print(f'{stamp} still running (no RESULT_JSON yet)')
    sys.stdout.flush()
    time.sleep(interval)

print(f'[robust_wait] TIMEOUT after {max_min} min')
sys.exit(3)
