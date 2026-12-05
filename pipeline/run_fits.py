"""
Fits the WebPPL model for every participant over a 5x5 grid of transfer weights for 
operators (wOp) and features (wDim)

One WebPPL process per participant runs every (wOp, wDim) setting on that person's exact
trial sequence and saves the click probabilities (P_choose) for every trial. 

The grid includes 0 for both weights, so it covers all four model types we are testing:
- independent = (0, 0)
- feature = (0, wDim)
- operator = (wOp, 0)
- joint = (wOp, wDim)
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WEBPPL = os.path.join(ROOT, 'node_modules', '.bin', 'webppl')
WEIGHTS = [0, 0.1, 0.3, 1, 3]   # transfer-weight grid for wOp and wDim


def run_one(session, out_dir, table):
    """
    Run models for one participant (25 diff settings)
    """
    pid = session['participant_id']
    out = os.path.join(out_dir, f'{pid}.json')
    if os.path.exists(out):
        return pid, 'skipped', 0.0 # skips if already ran for this person
    
    settings = [{'wOp': a, 'wDim': b} for a in WEIGHTS for b in WEIGHTS]
    inp = os.path.join(out_dir, f'_{pid}.in.json')
    with open(inp, 'w') as f:
        json.dump({'table': table, 'participant_id': pid, 'rules': session['rules'], 'settings': settings}, f)
    tmp = out + '.part'
    t0 = time.time()
    # runs the webppl model
    res = subprocess.run([WEBPPL, os.path.join(ROOT, 'model', 'model.wppl'),
                          '--require', os.path.join(ROOT, 'node_modules', 'webppl-json'),
                          '--', '--input', inp, '--output', tmp],
                         cwd=ROOT, capture_output=True, text=True)
    os.remove(inp)
    if res.returncode != 0 or not os.path.exists(tmp):
        return pid, 'FAILED: ' + res.stderr.strip()[-300:], time.time() - t0
    os.replace(tmp, out)
    return pid, 'ok', time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sessions')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'fits'))
    ap.add_argument('--table', default=os.path.join(ROOT, 'data', 'rule_table.json'))
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sessions = json.load(open(args.sessions))[:args.limit]
    print(f'{len(sessions)} participants x {len(WEIGHTS) ** 2} settings, {args.workers} workers -> {args.out}')
    
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:   # several participants at once
        futures = [pool.submit(run_one, s, args.out, args.table) for s in sessions]
        for n, future in enumerate(as_completed(futures), 1):
            pid, status, secs = future.result()
            print(f'[{n}/{len(sessions)}] {pid}: {status} ({secs:.0f}s); '
                  f'total {(time.time() - start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
