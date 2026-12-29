"""Exactness and physics tests for the queue-expanded cross-market lattice (oracle.queue_lattice).

Run: python -m pytest -q tests
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oracle import books, lattice as LT, queue_lattice as QLT, regret as R  # noqa: E402

K = books.K
T0 = 1_800_000_000_000_000
STEP = 1_000_000


def _book(bids=(), asks=()):
    out = np.zeros((4, K), np.float32)
    for i, (p, q) in enumerate(bids):
        out[0, i], out[1, i] = p, q
    for i, (p, q) in enumerate(asks):
        out[2, i], out[3, i] = p, q
    return out


def _prints(buys=(), sells=()):
    """buys: taker BOUGHT YES -> mb; sells: taker SOLD YES -> ms."""
    out = np.zeros((4, K), np.float32)
    for i, (p, q) in enumerate(buys):
        out[0, i], out[1, i] = p, q
    for i, (p, q) in enumerate(sells):
        out[2, i], out[3, i] = p, q
    return out


def _synthetic(seed=0, layers=8, markets=3, prints=True, results=(1.0, 0.0, 1.0)):
    rnd = np.random.default_rng(seed)
    rows, settle = [], {}
    for m in range(markets):
        tk = 'QM%d' % m
        close = T0 + STEP * (layers - (m % 2))
        settle[tk] = dict(result=results[m % len(results)], settle_us=close + STEP // 2, close_us=close)
        mid = rnd.uniform(0.25, 0.75)
        for j in range(layers):
            t = T0 + STEP * j
            if t >= close:
                break
            mid = float(np.clip(mid + rnd.normal(0, 0.03), 0.10, 0.90))
            b0 = round(mid - 0.01, 2)
            a0 = round(mid + 0.01, 2)
            bk = _book(
                [(b0, rnd.uniform(1, 25)), (round(b0 - 0.01, 2), rnd.uniform(1, 25))],
                [(a0, rnd.uniform(1, 25)), (round(a0 + 0.01, 2), rnd.uniform(1, 25))],
            )
            pr = np.zeros((4, K), np.float32)
            if prints and rnd.random() < 0.65:
                pr = _prints([(a0, rnd.uniform(2, 30))], [(b0, rnd.uniform(2, 30))])
            rows.append([j, tk, 'S%d' % (m % 2), bk, pr])
    times = T0 + STEP * np.arange(layers + 1, dtype=np.int64)
    return books._assemble(rows, times, STEP, settle)


def _get_solver():
    gmaxflow = pytest.importorskip('gmaxflow')
    if not hasattr(gmaxflow, 'max_flow_arrays'):
        pytest.skip('gmaxflow without the array interface')
    return gmaxflow.max_flow_arrays


@pytest.mark.parametrize('atomic_reprice', [False, True])
def test_queue_lattice_is_strict_dag_with_positive_gains(atomic_reprice):
    tape = _synthetic(1)
    A, L = QLT.arcs(tape, atomic_reprice=atomic_reprice)
    key = L.node_keys(tape)
    assert np.all(key[A['to']] > key[A['frm']])
    assert np.all(A['gain'] > 0.0)


@pytest.mark.parametrize('seed', range(4))
def test_theorem2_monotonicity_marginal(seed):
    """Taker-only <= Q-GMF (no reprice) <= Q-GMF (atomic reprice) <= Standard instant-maker."""
    tape = _synthetic(seed, layers=10, markets=3)
    V_tk, _, L_tk = R.values(tape, maker=False)
    V_qnr, _, L_qnr = QLT.values(tape, atomic_reprice=False)
    V_qar, _, L_qar = QLT.values(tape, atomic_reprice=True)
    V_std, _, L_std = R.values(tape, maker=True)
    for j in range(tape.J):
        v_tk = V_tk[L_tk.usd(j)]
        v_qnr = V_qnr[L_qnr.usd(j)]
        v_qar = V_qar[L_qar.usd(j)]
        v_std = V_std[L_std.usd(j)]
        assert v_tk <= v_qnr + 1e-12
        assert v_qnr <= v_qar + 1e-12
        assert v_qar <= v_std + 1e-12


def test_pfill_print_volume_conservation_across_buckets_and_rungs():
    """Total fills across multiple queue buckets and swept rungs cannot exceed actual print volume."""
    solve = _get_solver()
    # Layer 0: bid 0.50 (size 10 -> bucket b=2, Q_lower=6) and bid 0.49 (size 1 -> bucket b=1, Q_lower=1).
    # Layer 1: bid 0.50 drops to size 0 (wait: joins at 0 landed at b=2 for 0.50 and b=1 for 0.49).
    #          A 10-contract sell-YES print occurs at 0.49 -> sweeps 0.50 (Q_eff=0) and overflows 0.49 (10 - 1 = 9).
    #          Without cross-rung PFILL conservation, 0.50 + 0.49 could fill 10 + 9 = 19 contracts!
    #          With PFILL(pr=0.49) capped at 10 contracts, max YES contracts delivered is strictly 10.
    # Ask at 0.99 (+1c fee = $1.00, zero taker profit) so only maker fills contribute profit.
    rows = [
        [0, 'M', 'S', _book([(0.50, 10), (0.49, 1)], [(0.99, 10)]), np.zeros((4, K), np.float32)],
        [1, 'M', 'S', _book([(0.50, 10), (0.49, 1)], [(0.99, 10)]), _prints(sells=[(0.49, 10)])],
        [2, 'M', 'S', _book([(0.50, 10), (0.49, 1)], [(0.99, 10)]), np.zeros((4, K), np.float32)],
    ]
    times = T0 + STEP * np.arange(4, dtype=np.int64)
    settle = {'M': dict(result=1.0, settle_us=T0 + 4 * STEP, close_us=T0 + 3 * STEP)}
    tape = books._assemble(rows, times, STEP, settle)

    # Stake $100: at best fills 10 contracts at 0.49 (9 contracts) + 1 contract at 0.50 = $4.91 spent -> $10 settled
    # Total terminal wealth = (100 - 4.91) + 10 = $105.09 (strictly conserving 10 printed contracts!)
    stake = 100.0
    n, s, t, f, to, cap, g = QLT.problem(tape, 0, stake, atomic_reprice=False)
    got = solve(n, s, t, f, to, cap, g)
    expected = (stake - 9.0 * 0.49 - 1.0 * 0.50) + 10.0
    assert got == pytest.approx(expected, rel=1e-9)


def test_atomic_reprice_beats_two_layer_cancel_rejoin():
    """1-layer atomic Cancel-Replace catches a print at a newly shifted rung one layer earlier."""
    solve = _get_solver()
    # Layer 0: join bid 0.50 (Q_ahead = 100 -> b=4).
    # Layer 1: touch shifts up to 0.52 (Q_ahead = 0.5 -> b=0, front of queue).
    #          Atomic reprice moves from 0.50 -> 0.52 at layer 1 -> 2 in 1 step.
    #          Cancel-rejoin must cancel 0.50 -> USD_2 (1 step) and join 0.52 at layer 2 -> 3 (too late!).
    # Layer 2: 5-contract sell-YES print at 0.52 (market settles YES = $1.00).
    rows = [
        [0, 'R', 'S', _book([(0.50, 100)], [(0.95, 10)]), np.zeros((4, K), np.float32)],
        [1, 'R', 'S', _book([(0.52, 0.5), (0.50, 100)], [(0.95, 10)]), np.zeros((4, K), np.float32)],
        [2, 'R', 'S', _book([(0.52, 0.5)], [(0.95, 10)]), _prints(sells=[(0.52, 5)])],
        [3, 'R', 'S', _book([(0.52, 0.5)], [(0.95, 10)]), np.zeros((4, K), np.float32)],
    ]
    times = T0 + STEP * np.arange(5, dtype=np.int64)
    settle = {'R': dict(result=1.0, settle_us=T0 + 5 * STEP, close_us=T0 + 4 * STEP)}
    tape = books._assemble(rows, times, STEP, settle)

    # Force first move: JOIN_BUY_YES at layer 0 (rung 0.50) so the agent is resting at 0.50 entering layer 1.
    stake = 1.0
    act = (QLT.JOIN_BUY_YES, 0, 5000)
    n1, s1, t1, f1, to1, c1, g1 = QLT.problem(tape, 0, stake, forced=act, atomic_reprice=False)
    n2, s2, t2, f2, to2, c2, g2 = QLT.problem(tape, 0, stake, forced=act, atomic_reprice=True)
    v_no_rep = solve(n1, s1, t1, f1, to1, c1, g1) / stake
    v_reprice = solve(n2, s2, t2, f2, to2, c2, g2) / stake
    ask_95 = float(np.float32(0.95))
    assert v_no_rep == pytest.approx(1.0 / (ask_95 + 0.01), rel=1e-7)
    assert v_reprice == pytest.approx(1.0 / 0.52, rel=1e-7)
    assert v_reprice > v_no_rep + 0.5


def test_mirror_no_queue_fill_exact():
    """Resting BUY NO on the YES ask ladder fills cleanly against a taker BUY YES print."""
    solve = _get_solver()
    # Layer 0: YES ask at 0.60 (so NO bid at 0.40) with size 0.5 (bucket b=0).
    # Layer 1: taker BOUGHT YES at 0.60 (size 10) -> fills resting BUY NO at 0.40; settles NO ($1.00).
    rows = [
        [0, 'N', 'S', _book([(0.10, 10)], [(0.60, 0.5)]), np.zeros((4, K), np.float32)],
        [1, 'N', 'S', _book([(0.10, 10)], [(0.60, 0.5)]), _prints(buys=[(0.60, 10)])],
        [2, 'N', 'S', _book([(0.10, 10)], [(0.60, 0.5)]), np.zeros((4, K), np.float32)],
    ]
    times = T0 + STEP * np.arange(4, dtype=np.int64)
    settle = {'N': dict(result=0.0, settle_us=T0 + 4 * STEP, close_us=T0 + 3 * STEP)}
    tape = books._assemble(rows, times, STEP, settle)

    V, _, L = QLT.values(tape)
    assert np.exp(V[L.usd(0)]) == pytest.approx(1.0 / 0.40, rel=1e-12)
    stake = 1.0
    n, s, t, f, to, cap, g = QLT.problem(tape, 0, stake)
    assert solve(n, s, t, f, to, cap, g) / stake == pytest.approx(1.0 / 0.40, rel=1e-9)


def test_non_cash_destroying_forced_action_on_shallow_book():
    """Forcing a $500 stake into a $26 shallow taker book retains $474 as cash instead of destroying it."""
    solve = _get_solver()
    # Ask at 0.50 (+2c fee = 0.52) for 50 contracts ($26 depth); settles YES = $1.00.
    rows = [
        [0, 'D', 'S', _book([(0.48, 50)], [(0.50, 50)]), np.zeros((4, K), np.float32)],
        [1, 'D', 'S', _book([(0.48, 50)], [(0.50, 50)]), np.zeros((4, K), np.float32)],
    ]
    times = T0 + STEP * np.arange(3, dtype=np.int64)
    settle = {'D': dict(result=1.0, settle_us=T0 + 3 * STEP, close_us=T0 + 2 * STEP)}
    tape = books._assemble(rows, times, STEP, settle)

    stake = 500.0
    act = (QLT.TAKE_YES, 0)
    # Non-cash-destroying: $26 buys 50 contracts -> $50; $474 held -> $474 (or buys at layer 1 -> another $24 profit).
    # Restrict horizon=1 so layer 1 cannot trade: exact return = (50 + 474) / 500 = 524 / 500 = 1.048.
    n, s, t, f, to, cap, g = QLT.problem(tape, 0, stake, forced=act, horizon=1, non_cash_destroying=True)
    q_safe = solve(n, s, t, f, to, cap, g) / stake
    n_bad, s_b, t_b, f_b, to_b, c_b, g_b = QLT.problem(tape, 0, stake, forced=act, horizon=1, non_cash_destroying=False)
    q_bad = solve(n_bad, s_b, t_b, f_b, to_b, c_b, g_b) / stake

    assert q_safe == pytest.approx(524.0 / 500.0, rel=1e-9)
    assert q_bad == pytest.approx(50.0 / 500.0, rel=1e-9)


@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('atomic_reprice', [False, True])
def test_marginal_dp_equals_generalized_max_flow_at_small_stake(seed, atomic_reprice):
    solve = _get_solver()
    tape = _synthetic(seed, layers=8, markets=3)
    V, A, L = QLT.values(tape, atomic_reprice=atomic_reprice)
    for j0 in (0, 2):
        stake = 1e-6
        n, s, t, f, to, cap, g = QLT.problem(tape, j0, stake, None, atomic_reprice=atomic_reprice)
        mf = solve(n, s, t, f, to, cap, g) / stake
        assert mf == pytest.approx(np.exp(V[L.usd(j0)]), rel=1e-9)
        for r in QLT.decisions(tape, V, A, L, j0):
            act = ('wait',) if r['kind'] == 'wait' else (QLT.KIND_NAMES.index(r['kind']), r['cell'])
            n, s, t, f, to, cap, g = QLT.problem(tape, j0, stake, act, atomic_reprice=atomic_reprice)
            q = solve(n, s, t, f, to, cap, g) / stake
            assert q == pytest.approx(np.exp(r['q']), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize('seed', range(3))
def test_theorem2_monotonicity_capacitated(seed):
    solve = _get_solver()
    tape = _synthetic(seed, layers=8, markets=3)
    rep = QLT.compare(tape, j0=0, stakes=(1.0, 50.0, 500.0), solve=solve)
    assert 'resting_queue_reprice_uplift' in rep
    assert rep['resting_queue_reprice_uplift']['shared_queue_nodes'] >= 0
    for st, d in rep['capacitated'].items():
        assert d['taker_only'] <= d['qgmf_no_reprice'] * (1.0 + 1e-6) + 1e-7
        assert d['qgmf_no_reprice'] <= d['qgmf_atomic_reprice'] * (1.0 + 1e-6) + 1e-7
        assert d['qgmf_atomic_reprice'] <= d['standard_instant'] * (1.0 + 1e-6) + 1e-7


def test_bundled_kalshi_history_builds_and_solves_queue_lattice():
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'kalshi')
    if not os.path.isdir(root) or not os.listdir(root):
        pytest.skip('no bundled kalshi data')
    tape = books.build(
        root,
        books.iso_us('2026-11-12T14:13:30Z'),
        books.iso_us('2026-11-12T14:16:30Z'),
        5_000_000,
        series=['KXGOLD15M', 'KXSILVER15M'],
    )
    V_tk, _, L_tk = R.values(tape, maker=False)
    V_qnr, _, L_qnr = QLT.values(tape, atomic_reprice=False)
    V_qar, _, L_qar = QLT.values(tape, atomic_reprice=True)
    V_std, _, L_std = R.values(tape, maker=True)
    assert V_tk[L_tk.usd(0)] <= V_qnr[L_qnr.usd(0)] + 1e-12
    assert V_qnr[L_qnr.usd(0)] <= V_qar[L_qar.usd(0)] + 1e-12
    assert V_qar[L_qar.usd(0)] <= V_std[L_std.usd(0)] + 1e-12
    assert len(L_qar.queue_nodes) > 0
