"""Reproduce the queue-expanded GMF (Q-GMF) benchmark tables in QUEUE_GMF_PAPER.md
from the bundled Kalshi recordings in data/kalshi/.

    python tools/bench_queue.py [--data data/kalshi] [--out results/queue_benchmark.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from oracle import books, queue_lattice as QLT  # noqa: E402

METALS = ['KXGOLD15M', 'KXGOLDH', 'KXGOLDD', 'KXGOLDW', 'KXGOLDMON',
          'KXSILVER15M', 'KXSILVERH', 'KXSILVERD', 'KXSILVERW', 'KXSILVERMON']
ENERGY = ['KXWTI15M', 'KXWTIH', 'KXWTI', 'KXWTIW', 'KXBRENT15M', 'KXBRENTD', 'KXBRENTW', 'KXBRENTMON',
          'KXNATGAS15M', 'KXNATGASD', 'KXNATGASW', 'KXNATGASMON']
CROSS = ['KXINX', 'KXNASDAQ100', 'KXGOLD15M', 'KXSILVER15M', 'KXWTI15M', 'KXBRENT15M', 'KXNATGAS15M',
         'KXCOPPER15M', 'KX10YRRATE15M', 'KX2YRRATE15M', 'KX5YRRATE15M', 'KX30YRRATE15M', 'KXGOLDD', 'KXWTI']

WINDOWS = [
    dict(
        name='metals_1415_1s',
        desc='Gold + silver, 14:13:30-14:16:30 UTC, 1 s (14:15 settlement)',
        series=METALS,
        start='2026-11-12T14:13:30Z',
        end='2026-11-12T14:16:30Z',
        step=1.0,
        horizon=60,
        stakes=(1.0, 100.0, 500.0, 2500.0),
    ),
    dict(
        name='cross_open_5s',
        desc='Indices, rates, metals, energy, 14:20-14:50 UTC, 5 s (stock open)',
        series=CROSS,
        start='2026-11-12T14:20:00Z',
        end='2026-11-12T14:50:00Z',
        step=5.0,
        horizon=24,
        stakes=(1.0, 100.0, 500.0, 2500.0),
    ),
    dict(
        name='energy_15_5s',
        desc='Oil + natural gas, 15:00-15:20 UTC, 5 s',
        series=ENERGY,
        start='2026-11-12T15:00:00Z',
        end='2026-11-12T15:20:00Z',
        step=5.0,
        horizon=24,
        stakes=(1.0, 100.0, 500.0, 2500.0),
    ),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, 'data', 'kalshi'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'queue_benchmark.json'))
    ap.add_argument('--include-3h', action='store_true', help='also run the full 3-hour all-39-series marginal comparison')
    a = ap.parse_args()

    try:
        solve = QLT._default_solver()
    except ImportError:
        solve = None
        print('warning: gmaxflow >= 0.4 not installed; running marginal comparisons only', file=sys.stderr)

    results = {}
    for w in WINDOWS:
        t0 = time.time()
        tape = books.build(a.data, books.iso_us(w['start']), books.iso_us(w['end']), int(w['step'] * 1e6), w['series'])
        t_build = time.time() - t0
        t1 = time.time()
        full_marg = QLT.compare(tape, j0=0, stakes=(), solve=None)
        cap_res = QLT.compare(tape, j0=0, stakes=w['stakes'], horizon=w['horizon'], solve=solve)
        rel_err = None
        if solve is not None:
            n, s, t, f, to, cap, g = QLT.problem(tape, 0, 1e-6, horizon=w['horizon'], atomic_reprice=True)
            mf_small = solve(n, s, t, f, to, cap, g) / 1e-6
            dp_small = float(np.exp(cap_res['marginal']['qgmf_atomic_reprice_log_v']))
            rel_err = abs(mf_small - dp_small) / max(dp_small, 1e-12)
        results[w['name']] = dict(
            desc=w['desc'],
            build_s=round(t_build, 2),
            solve_s=round(time.time() - t1, 2),
            full_window_marginal=full_marg['marginal'],
            full_window_resting_queue_reprice_uplift=full_marg['resting_queue_reprice_uplift'],
            full_window_graph_size=full_marg['graph_size'],
            horizon_compare=cap_res,
            dp_vs_gmf_rel_err_1e6=rel_err,
        )
        print('%s: build=%.1fs solve=%.1fs dp_err=%s' % (w['name'], t_build, time.time() - t1, rel_err))

    if a.include_3h:
        t0 = time.time()
        tape3h = books.build(a.data, books.iso_us('2026-11-12T14:00:00Z'), books.iso_us('2026-11-12T17:00:00Z'), 15_000_000)
        t_b3 = time.time() - t0
        t1 = time.time()
        rep3h = QLT.compare(tape3h, j0=0, stakes=(), solve=None)
        t_s3 = time.time() - t1
        results['all39_3h_15s'] = dict(
            desc='All 39 series, 14:00-17:00 UTC, 15 s (same tape as WHITEPAPER §5)',
            build_s=round(t_b3, 2),
            solve_s=round(t_s3, 2),
            marginal=rep3h['marginal'],
            resting_queue_reprice_uplift=rep3h['resting_queue_reprice_uplift'],
            graph_size=rep3h['graph_size'],
        )
        print('all39_3h_15s: build=%.1fs solve=%.1fs' % (t_b3, t_s3))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(results, fh, indent=1)
        fh.write('\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
