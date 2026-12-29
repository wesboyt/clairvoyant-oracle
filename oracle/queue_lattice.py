"""Queue-expanded cross-market lattice (Q-GMF): FIFO maker queues, rolling touch-local rungs,
1-layer atomic Cancel-Replace repricing, CLOB price-through sweep clearing, and print-volume
conservation funnels on top of the shared-USD lattice in oracle.lattice.

The standard lattice (oracle.lattice) grants instant front-of-queue maker fills directly from USD_j
against any print in (t_j, t_{j+1}]. This module closes that queue-position gap while preserving
strict DAG solvability (backward log-DP == gmaxflow.max_flow_arrays to machine precision).

Nodes
    S, T                     source and sink
    USD_j                    shared dollars at layer j (j = j0..j1)
    YES_c, NO_c              contracts held in cell c = (layer j, market m)
    YESend_m, NOend_m        position still open when market m stops trading (settles)
    BQ_YES(m, p, b, j)       resting buy-YES order at fixed tick p, remaining queue bucket b (locks USD)
    BQ_NO(m, p, b, j)        resting buy-NO order at YES ask tick p (NO price 1 - p), bucket b (locks USD)
    SQ_YES(m, p, b, j)       resting sell-YES order at fixed tick p, bucket b (commits YES)
    SQ_NO(m, p, b, j)        resting sell-NO order at YES bid tick p (NO price 1 - p), bucket b (commits NO)
    PFILL(m, j, dir, pr)     per-direction print-volume conservation funnel at layer key j + 0.5

Prices are keyed in exact integer basis points (p_bp = round(p * 10_000), matching klob1's PRICE_ONE)
so both 1c (100 bp) and sub-cent 0.1c (10 bp) Kalshi books align without floating-point mismatch.

Every arc points strictly forward under topological node keys:
    key(S) = -1,  key(layer j) = j,  key(PFILL_j) = j + 0.5,  key(end_m) = last_m + 0.75,  key(T) = inf.
"""
from __future__ import annotations

import bisect
import numpy as np

from . import lattice as LT

PRICE_ONE = 10_000
QUEUE_BUCKETS = (0.0, 1.0, 6.0, 21.0, 81.0, 300.0, 1000.0)
NEG = -np.inf

(
    WAIT,
    TAKE_YES,
    TAKE_NO,
    JOIN_BUY_YES,
    JOIN_BUY_NO,
    HOLD,
    SELL_YES,
    SELL_NO,
    JOIN_SELL_YES,
    JOIN_SELL_NO,
    QUEUE_ADV,
    QUEUE_CANCEL,
    QUEUE_REPRICE,
    QUEUE_FILL_IN,
    QUEUE_FILL_OUT,
    SETTLE,
    SINK,
    SOURCE,
) = range(18)

KIND_NAMES = [
    'wait', 'take_yes', 'take_no', 'join_buy_yes', 'join_buy_no',
    'hold', 'sell_yes', 'sell_no', 'join_sell_yes', 'join_sell_no',
    'queue_adv', 'queue_cancel', 'queue_reprice', 'queue_fill_in', 'queue_fill_out',
    'settle', 'sink', 'source',
]
ENTRY_KINDS = (TAKE_YES, TAKE_NO, JOIN_BUY_YES, JOIN_BUY_NO)


def _to_bp(px: float) -> int:
    return int(round(float(px) * PRICE_ONE))


def _bucket_index(q_ahead: float, buckets: tuple[float, ...]) -> int:
    """Largest bucket index b with buckets[b] <= q_ahead (conservative lower bound)."""
    if q_ahead <= 0.0:
        return 0
    return bisect.bisect_right(buckets, q_ahead) - 1


class QueueLayout:
    """Node numbering and topological keys for a queue-expanded lattice."""

    def __init__(self, tape, j0: int, j1: int):
        self.J, self.C, self.M = int(tape.J), len(tape.mkt), len(tape.tickers)
        self.j0, self.j1 = int(j0), int(j1)
        self.S, self.T = 0, 1
        self.usd0 = 2
        self.cell0 = self.usd0 + self.J + 1
        self.end0 = self.cell0 + 2 * self.C
        self.F = self.end0 + 2 * self.M
        self.dyn0 = self.F + 1
        self.num_nodes = self.dyn0
        self._dyn_keys: list[float] = []
        self.queue_nodes: dict[tuple[int, int, int, int, int], int] = {}
        self.pfill_nodes: dict[tuple[int, int, int, int], int] = {}

    def usd(self, j):
        return self.usd0 + np.asarray(j)

    def yes(self, c):
        return self.cell0 + 2 * np.asarray(c)

    def no(self, c):
        return self.cell0 + 2 * np.asarray(c) + 1

    def yes_end(self, m):
        return self.end0 + 2 * np.asarray(m)

    def no_end(self, m):
        return self.end0 + 2 * np.asarray(m) + 1

    def get_queue(self, m: int, side: int, p_bp: int, b: int, j: int) -> int:
        """side: 0=BQ_YES, 1=SQ_NO, 2=SQ_YES, 3=BQ_NO."""
        k = (m, side, p_bp, b, j)
        nid = self.queue_nodes.get(k)
        if nid is None:
            nid = self.num_nodes
            self.num_nodes += 1
            self.queue_nodes[k] = nid
            self._dyn_keys.append(float(j))
        return nid

    def get_pfill(self, m: int, j: int, side: int, pr_bp: int) -> tuple[int, bool]:
        k = (m, j, side, pr_bp)
        nid = self.pfill_nodes.get(k)
        if nid is None:
            nid = self.num_nodes
            self.num_nodes += 1
            self.pfill_nodes[k] = nid
            self._dyn_keys.append(float(j) + 0.5)
            return nid, True
        return nid, False

    def node_keys(self, tape) -> np.ndarray:
        """Topological key per node: every arc satisfies key[to] > key[frm]."""
        key = np.full(self.num_nodes, np.inf, dtype=np.float64)
        key[self.S] = -1.0
        key[self.T] = np.inf
        js = np.arange(self.j0, self.j1 + 1)
        key[self.usd(js)] = js.astype(np.float64)
        key[self.yes(np.arange(self.C))] = tape.layer.astype(np.float64)
        key[self.no(np.arange(self.C))] = tape.layer.astype(np.float64)
        last = np.full(self.M, -1.0, dtype=np.float64)
        np.maximum.at(last, tape.mkt, np.minimum(tape.layer, self.j1).astype(np.float64))
        key[self.yes_end(np.arange(self.M))] = last + 0.75
        key[self.no_end(np.arange(self.M))] = last + 0.75
        if self._dyn_keys:
            key[self.dyn0:self.num_nodes] = np.asarray(self._dyn_keys, dtype=np.float64)
        return key


def _extract_book(px_row: np.ndarray, sz_row: np.ndarray) -> dict[int, float]:
    out: dict[int, float] = {}
    for p, q in zip(px_row, sz_row):
        qf = float(q)
        pf = float(p)
        if qf > 0.0 and 0.0 < pf < 1.0:
            bp = _to_bp(pf)
            if 0 < bp < PRICE_ONE:
                out[bp] = out.get(bp, 0.0) + qf
    return out


def arcs(
    tape,
    j0: int = 0,
    j1: int | None = None,
    trade_end: int | None = None,
    *,
    atomic_reprice: bool = True,
    alpha_cancel: float = 0.25,
    rung_depth: int = 2,
    band_bp: int = 400,
    allow_improve: bool = False,
    queue_buckets: tuple[float, ...] = QUEUE_BUCKETS,
    prune_silent: bool = True,
):
    """Build the queue-expanded cross-market lattice on layers j0..j1.

    Parameters
    ----------
    tape : oracle.books.Tape
        Multi-market Kalshi tape replayed from bundled klob1 history.
    j0, j1 : int
        Layer bounds (inclusive; default 0..tape.J).
    trade_end : int | None
        No new trading (taker entries, joins, or reprices) at layers >= trade_end;
        resting queues unwind cleanly to USD / position nodes, positions hold to settlement.
    atomic_reprice : bool
        If True, emit 1-layer atomic Cancel-Replace arcs Q(p1, b, j) -> Q(p2, b0(p2), j+1).
        If False, repricing requires cancelling to USD/POS at j+1 and re-joining at j+1 -> j+2.
    alpha_cancel : float
        Conservative fraction of inferred non-print depth cancellations credited to queue advance.
    rung_depth : int
        Number of live top-of-book bid and ask rungs activated at each layer.
    band_bp : int
        Rolling touch-local price band in basis points (400 bp = +/-4c) for keeping active queues.
    allow_improve : bool
        If True, also activate 1-cent price-improvement rungs inside spreads >= 2c (Q_ahead = 0).
    queue_buckets : tuple[float, ...]
        Monotone lower bounds of conservative remaining-queue buckets (contracts ahead).
    prune_silent : bool
        If True (exact), skip allocating maker queue nodes on market-sides that have zero prints
        anywhere in [j0, trade_end); such queues can never fill and are dominated by WAIT/HOLD.

    Returns
    -------
    (A, L) where A is a dict of parallel arrays (frm, to, cap, gain, kind, cell, rung_bp, bucket)
    and L is the QueueLayout.
    """
    j1 = int(tape.J) if j1 is None else int(j1)
    t_end = j1 if trade_end is None else min(j1, int(trade_end))
    buckets = tuple(float(x) for x in queue_buckets)
    L = QueueLayout(tape, j0, j1)

    lay, mkt, nxt = tape.layer, tape.mkt, tape.nxt
    live = (lay >= j0) & (lay <= j1)
    c_all = np.nonzero(live)[0]
    trade = c_all[lay[c_all] < t_end]

    last = nxt.copy()
    last[(nxt >= 0) & (lay >= j1)] = -1
    yes_next = np.where(last >= 0, L.yes(np.maximum(last, 0)), L.yes_end(mkt))
    no_next = np.where(last >= 0, L.no(np.maximum(last, 0)), L.no_end(mkt))

    # Vectorized chunks for base lattice (taker, holds, settle, sink)
    chunks = {k: [] for k in ('frm', 'to', 'cap', 'gain', 'kind', 'cell', 'rung_bp', 'bucket')}

    def add_vec(frm, to, cap, gain, kind, cell, rung_bp=-1, bucket=-1):
        n = len(frm)
        if n == 0:
            return
        chunks['frm'].append(np.asarray(frm, np.int64))
        chunks['to'].append(np.asarray(to, np.int64))
        chunks['cap'].append(np.broadcast_to(np.asarray(cap, np.float64), (n,)))
        chunks['gain'].append(np.broadcast_to(np.asarray(gain, np.float64), (n,)))
        chunks['kind'].append(np.full(n, kind, np.int8))
        chunks['cell'].append(np.broadcast_to(np.asarray(cell, np.int64), (n,)))
        chunks['rung_bp'].append(np.broadcast_to(np.asarray(rung_bp, np.int32), (n,)))
        chunks['bucket'].append(np.broadcast_to(np.asarray(bucket, np.int8), (n,)))

    # 1. Taker arcs (identical to oracle.lattice)
    c = trade
    usd_now, usd_next = L.usd(lay[c]), L.usd(lay[c] + 1)
    K = tape.ask_px.shape[1]
    for k in range(K):
        a, na = tape.ask_px[c, k].astype(np.float64), tape.ask_sz[c, k].astype(np.float64)
        b, nb = tape.bid_px[c, k].astype(np.float64), tape.bid_sz[c, k].astype(np.float64)
        fa, fb = LT.taker_fee(a), LT.taker_fee(b)
        m = (na > 0) & (a > 0) & (a < 1)
        a_bp = np.rint(a[m] * PRICE_ONE).astype(np.int32)
        add_vec(usd_now[m], yes_next[c][m], na[m] * (a[m] + fa[m]), 1.0 / (a[m] + fa[m]), TAKE_YES, c[m], a_bp)
        g = 1.0 - a - fa
        m2 = m & (g > 0)
        a_bp2 = np.rint(a[m2] * PRICE_ONE).astype(np.int32)
        add_vec(L.no(c)[m2], usd_next[m2], na[m2], g[m2], SELL_NO, c[m2], a_bp2)

        m = (nb > 0) & (b > 0) & (b < 1)
        b_bp = np.rint(b[m] * PRICE_ONE).astype(np.int32)
        add_vec(usd_now[m], no_next[c][m], nb[m] * (1.0 - b[m] + fb[m]), 1.0 / (1.0 - b[m] + fb[m]), TAKE_NO, c[m], b_bp)
        g = b - fb
        m2 = m & (g > 0)
        b_bp2 = np.rint(b[m2] * PRICE_ONE).astype(np.int32)
        add_vec(L.yes(c)[m2], usd_next[m2], nb[m2], g[m2], SELL_YES, c[m2], b_bp2)

    # 2. Holds, settlement, sink
    js = np.arange(j0, j1)
    add_vec(L.usd(js), L.usd(js + 1), np.inf, 1.0, WAIT, -1)
    add_vec(L.yes(c_all), yes_next[c_all], np.inf, 1.0, HOLD, c_all)
    add_vec(L.no(c_all), no_next[c_all], np.inf, 1.0, HOLD, c_all)

    ms = np.unique(mkt[c_all])
    last_m = np.full(L.M, -1, dtype=np.int64)
    np.maximum.at(last_m, mkt[c_all], np.minimum(lay[c_all], j1))
    s = np.maximum(LT.settle_layer(tape)[ms], last_m[ms] + 1)
    dest = np.where(s > j1, L.T, L.usd(np.minimum(s, j1)))
    res = tape.result[ms]
    m_y = res == 1.0
    add_vec(L.yes_end(ms[m_y]), dest[m_y], np.inf, 1.0, SETTLE, -1)
    m_n = res == 0.0
    add_vec(L.no_end(ms[m_n]), dest[m_n], np.inf, 1.0, SETTLE, -1)
    add_vec([L.usd(j1)], [L.T], np.inf, 1.0, SINK, -1)

    # 3. Queue-expanded maker DAG (exact forward-reachable state allocation per active market)
    # Identify markets with any prints in [j0 + 1, t_end) (a queue joined at j >= j0 can only fill at layer >= j + 1)
    q_frm: list[int] = []
    q_to: list[int] = []
    q_cap: list[float] = []
    q_gain: list[float] = []
    q_kind: list[int] = []
    q_cell: list[int] = []
    q_rung: list[int] = []
    q_bkt: list[int] = []

    def add_q(u: int, v: int, cap: float, gain: float, kind: int, cell_id: int, rbp: int, bkt: int):
        q_frm.append(u)
        q_to.append(v)
        q_cap.append(cap)
        q_gain.append(gain)
        q_kind.append(kind)
        q_cell.append(cell_id)
        q_rung.append(rbp)
        q_bkt.append(bkt)

    # Group live cells by market in ascending layer order
    if len(c_all) > 0:
        order = np.lexsort((lay[c_all], mkt[c_all]))
        c_ord = c_all[order]
        m_ord = mkt[c_ord]
        splits = np.flatnonzero(np.diff(m_ord)) + 1
        mkt_groups = np.split(c_ord, splits)
    else:
        mkt_groups = []

    # Pre-check print presence per market for exact silent-side pruning
    if prune_silent and len(c_all) > 0:
        in_fill_window = (lay >= j0 + 1) & (lay < t_end)
        has_ms = np.zeros(L.M, dtype=bool)
        has_mb = np.zeros(L.M, dtype=bool)
        if in_fill_window.any():
            fw = np.nonzero(in_fill_window)[0]
            ms_any = (tape.ms_sz[fw] > 0).any(axis=1)
            mb_any = (tape.mb_sz[fw] > 0).any(axis=1)
            if ms_any.any():
                has_ms[mkt[fw[ms_any]]] = True
            if mb_any.any():
                has_mb[mkt[fw[mb_any]]] = True
    else:
        has_ms = np.ones(L.M, dtype=bool)
        has_mb = np.ones(L.M, dtype=bool)

    bid_px, bid_sz = tape.bid_px, tape.bid_sz
    ask_px, ask_sz = tape.ask_px, tape.ask_sz
    ms_px, ms_sz = tape.ms_px, tape.ms_sz
    mb_px, mb_sz = tape.mb_px, tape.mb_sz

    for cells_m in mkt_groups:
        m = int(mkt[cells_m[0]])
        do_bid_q = bool(has_ms[m])   # taker sold YES -> fills BQ_YES (side 0) and SQ_NO (side 1)
        do_ask_q = bool(has_mb[m])   # taker bought YES -> fills SQ_YES (side 2) and BQ_NO (side 3)
        if not (do_bid_q or do_ask_q):
            continue

        # Map layer -> cell index for this market
        lay_to_c = {int(lay[cid]): int(cid) for cid in cells_m}
        # Reachable queue states at current layer j: sets of (p_bp, b) for bid-side (sides 0,1) and ask-side (sides 2,3)
        active_bid_q: set[tuple[int, int]] = set()
        active_ask_q: set[tuple[int, int]] = set()

        for cid in cells_m:
            cid = int(cid)
            j = int(lay[cid])
            nxt_c = int(last[cid])
            y_nxt = int(yes_next[cid])
            n_nxt = int(no_next[cid])
            u_now = int(L.usd(j))
            y_now = int(L.yes(cid))
            n_now = int(L.no(cid))
            u_nxt = int(L.usd(j + 1)) if j < j1 else L.T

            # Extract books at t_j and t_{j+1} (for cancel tracking)
            bids_now = _extract_book(bid_px[cid], bid_sz[cid])
            asks_now = _extract_book(ask_px[cid], ask_sz[cid])
            if nxt_c >= 0:
                bids_nxt = _extract_book(bid_px[nxt_c], bid_sz[nxt_c])
                asks_nxt = _extract_book(ask_px[nxt_c], ask_sz[nxt_c])
            else:
                bids_nxt, asks_nxt = {}, {}

            best_bid = max(bids_now) if bids_now else None
            best_ask = min(asks_now) if asks_now else None

            # Determine live touch-local joinable rungs at layer j
            live_bid_rungs: list[int] = sorted(bids_now.keys(), reverse=True)[:rung_depth]
            live_ask_rungs: list[int] = sorted(asks_now.keys())[:rung_depth]
            if allow_improve and best_bid is not None and best_ask is not None and (best_ask - best_bid) >= 200:
                imp_b = best_bid + 100
                imp_a = best_ask - 100
                if imp_b not in live_bid_rungs:
                    live_bid_rungs.insert(0, imp_b)
                if imp_a not in live_ask_rungs:
                    live_ask_rungs.insert(0, imp_a)

            can_trade = j < t_end
            can_stay_alive = (nxt_c >= 0) and (j + 1 <= j1)
            next_bid_q: set[tuple[int, int]] = set()
            next_ask_q: set[tuple[int, int]] = set()

            # ---- BID-SIDE QUEUES: BQ_YES (side 0, USD -> YES) & SQ_NO (side 1, NO -> USD) ----
            if do_bid_q:
                # A. Transitions out of existing resting queues at layer j
                if active_bid_q:
                    if not can_trade:
                        # Trading stopped (horizon reached or terminal layer j1): unwind cleanly
                        for p_bp, b in active_bid_q:
                            add_q(L.get_queue(m, 0, p_bp, b, j), u_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                            add_q(L.get_queue(m, 1, p_bp, b, j), n_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                    else:
                        sell_prints = _extract_book(ms_px[cid], ms_sz[cid])
                        for p_bp, b in active_bid_q:
                            u_bq = L.get_queue(m, 0, p_bp, b, j)
                            u_sq = L.get_queue(m, 1, p_bp, b, j)
                            p_dol = p_bp / PRICE_ONE
                            no_dol = (PRICE_ONE - p_bp) / PRICE_ONE

                            # 1. Cancel back to USD_{j+1} / NO_{next}
                            add_q(u_bq, u_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                            add_q(u_sq, n_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)

                            # 2. Print fills & CLOB price-through sweep clearing via PFILL funnels
                            v_same = sell_prints.get(p_bp, 0.0)
                            v_through = sum(v for pr, v in sell_prints.items() if pr < p_bp)
                            v_eff = v_same + v_through
                            q_eff = 0.0 if v_through > 0.0 else buckets[b]

                            if v_eff > q_eff:
                                for pr_bp, v_pr in sell_prints.items():
                                    if pr_bp > p_bp or v_pr <= 0.0:
                                        continue
                                    # Same-price print uses q_eff; swept print (< p_bp) has q_eff == 0
                                    ov = v_pr - (q_eff if pr_bp == p_bp else 0.0)
                                    if ov <= 0.0:
                                        continue
                                    pf_y, is_new_y = L.get_pfill(m, j, 0, pr_bp)
                                    if is_new_y:
                                        add_q(pf_y, y_nxt, v_pr, 1.0, QUEUE_FILL_OUT, cid, pr_bp, -1)
                                    add_q(u_bq, pf_y, ov * p_dol, 1.0 / p_dol, QUEUE_FILL_IN, cid, p_bp, b)

                                    pf_n, is_new_n = L.get_pfill(m, j, 1, pr_bp)
                                    if is_new_n:
                                        pr_no_dol = (PRICE_ONE - pr_bp) / PRICE_ONE
                                        add_q(pf_n, u_nxt, v_pr * pr_no_dol, 1.0, QUEUE_FILL_OUT, cid, pr_bp, -1)
                                    add_q(u_sq, pf_n, ov, no_dol, QUEUE_FILL_IN, cid, p_bp, b)

                            # 3. Queue advance (stay resting at p_bp if still within rolling +/-band_bp)
                            in_band = (best_bid is None) or (abs(p_bp - best_bid) <= band_bp)
                            if can_stay_alive and in_band:
                                q_now = bids_now.get(p_bp, 0.0)
                                q_nxt = bids_nxt.get(p_bp, 0.0)
                                v_cancel = max(0.0, q_now - q_nxt - v_same)
                                q_rem = max(0.0, q_eff - v_eff - alpha_cancel * v_cancel)
                                b_nxt = _bucket_index(q_rem, buckets)
                                add_q(u_bq, L.get_queue(m, 0, p_bp, b_nxt, j + 1), np.inf, 1.0, QUEUE_ADV, cid, p_bp, b_nxt)
                                add_q(u_sq, L.get_queue(m, 1, p_bp, b_nxt, j + 1), np.inf, 1.0, QUEUE_ADV, cid, p_bp, b_nxt)
                                next_bid_q.add((p_bp, b_nxt))

                            # 4. 1-layer atomic Cancel-Replace reprice to another active bid rung p2 != p_bp
                            if atomic_reprice and can_stay_alive:
                                for p2 in live_bid_rungs:
                                    if p2 == p_bp:
                                        continue
                                    b2 = _bucket_index(bids_now.get(p2, 0.0), buckets)
                                    add_q(u_bq, L.get_queue(m, 0, p2, b2, j + 1), np.inf, 1.0, QUEUE_REPRICE, cid, p2, b2)
                                    add_q(u_sq, L.get_queue(m, 1, p2, b2, j + 1), np.inf, 1.0, QUEUE_REPRICE, cid, p2, b2)
                                    next_bid_q.add((p2, b2))

                # B. Fresh JOIN arcs from USD_j / NO_c into live bid rungs (land at layer j+1, zero instant fill)
                if can_trade and can_stay_alive:
                    for p_bp in live_bid_rungs:
                        b0 = _bucket_index(bids_now.get(p_bp, 0.0), buckets)
                        add_q(u_now, L.get_queue(m, 0, p_bp, b0, j + 1), np.inf, 1.0, JOIN_BUY_YES, cid, p_bp, b0)
                        add_q(n_now, L.get_queue(m, 1, p_bp, b0, j + 1), np.inf, 1.0, JOIN_SELL_NO, cid, p_bp, b0)
                        next_bid_q.add((p_bp, b0))

            # ---- ASK-SIDE QUEUES: SQ_YES (side 2, YES -> USD) & BQ_NO (side 3, USD -> NO) ----
            if do_ask_q:
                if active_ask_q:
                    if not can_trade:
                        for p_bp, b in active_ask_q:
                            add_q(L.get_queue(m, 2, p_bp, b, j), y_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                            add_q(L.get_queue(m, 3, p_bp, b, j), u_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                    else:
                        buy_prints = _extract_book(mb_px[cid], mb_sz[cid])
                        for p_bp, b in active_ask_q:
                            u_sq = L.get_queue(m, 2, p_bp, b, j)
                            u_bq = L.get_queue(m, 3, p_bp, b, j)
                            p_dol = p_bp / PRICE_ONE
                            no_dol = (PRICE_ONE - p_bp) / PRICE_ONE

                            # 1. Cancel back to YES_{next} / USD_{j+1}
                            add_q(u_sq, y_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                            add_q(u_bq, u_nxt, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)

                            # 2. Print fills & CLOB price-through sweep clearing via PFILL funnels
                            v_same = buy_prints.get(p_bp, 0.0)
                            v_through = sum(v for pr, v in buy_prints.items() if pr > p_bp)
                            v_eff = v_same + v_through
                            q_eff = 0.0 if v_through > 0.0 else buckets[b]

                            if v_eff > q_eff:
                                for pr_bp, v_pr in buy_prints.items():
                                    if pr_bp < p_bp or v_pr <= 0.0:
                                        continue
                                    ov = v_pr - (q_eff if pr_bp == p_bp else 0.0)
                                    if ov <= 0.0:
                                        continue
                                    pf_y, is_new_y = L.get_pfill(m, j, 2, pr_bp)
                                    if is_new_y:
                                        pr_dol = pr_bp / PRICE_ONE
                                        add_q(pf_y, u_nxt, v_pr * pr_dol, 1.0, QUEUE_FILL_OUT, cid, pr_bp, -1)
                                    add_q(u_sq, pf_y, ov, p_dol, QUEUE_FILL_IN, cid, p_bp, b)

                                    pf_n, is_new_n = L.get_pfill(m, j, 3, pr_bp)
                                    if is_new_n:
                                        add_q(pf_n, n_nxt, v_pr, 1.0, QUEUE_FILL_OUT, cid, pr_bp, -1)
                                    add_q(u_bq, pf_n, ov * no_dol, 1.0 / no_dol, QUEUE_FILL_IN, cid, p_bp, b)

                            # 3. Queue advance
                            in_band = (best_ask is None) or (abs(p_bp - best_ask) <= band_bp)
                            if can_stay_alive and in_band:
                                q_now = asks_now.get(p_bp, 0.0)
                                q_nxt = asks_nxt.get(p_bp, 0.0)
                                v_cancel = max(0.0, q_now - q_nxt - v_same)
                                q_rem = max(0.0, q_eff - v_eff - alpha_cancel * v_cancel)
                                b_nxt = _bucket_index(q_rem, buckets)
                                add_q(u_sq, L.get_queue(m, 2, p_bp, b_nxt, j + 1), np.inf, 1.0, QUEUE_ADV, cid, p_bp, b_nxt)
                                add_q(u_bq, L.get_queue(m, 3, p_bp, b_nxt, j + 1), np.inf, 1.0, QUEUE_ADV, cid, p_bp, b_nxt)
                                next_ask_q.add((p_bp, b_nxt))

                            # 4. 1-layer atomic Cancel-Replace reprice
                            if atomic_reprice and can_stay_alive:
                                for p2 in live_ask_rungs:
                                    if p2 == p_bp:
                                        continue
                                    b2 = _bucket_index(asks_now.get(p2, 0.0), buckets)
                                    add_q(u_sq, L.get_queue(m, 2, p2, b2, j + 1), np.inf, 1.0, QUEUE_REPRICE, cid, p2, b2)
                                    add_q(u_bq, L.get_queue(m, 3, p2, b2, j + 1), np.inf, 1.0, QUEUE_REPRICE, cid, p2, b2)
                                    next_ask_q.add((p2, b2))

                if can_trade and can_stay_alive:
                    for p_bp in live_ask_rungs:
                        b0 = _bucket_index(asks_now.get(p_bp, 0.0), buckets)
                        add_q(y_now, L.get_queue(m, 2, p_bp, b0, j + 1), np.inf, 1.0, JOIN_SELL_YES, cid, p_bp, b0)
                        add_q(u_now, L.get_queue(m, 3, p_bp, b0, j + 1), np.inf, 1.0, JOIN_BUY_NO, cid, p_bp, b0)
                        next_ask_q.add((p_bp, b0))

            # If there is a gap before the next cell of this market, unwind any queues scheduled for j+1
            if (j + 1) not in lay_to_c:
                if next_bid_q:
                    u_after = int(L.usd(j + 2)) if (j + 1) < j1 else L.T
                    for p_bp, b in next_bid_q:
                        add_q(L.get_queue(m, 0, p_bp, b, j + 1), u_after, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                        add_q(L.get_queue(m, 1, p_bp, b, j + 1), int(L.no_end(m)), np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                    next_bid_q = set()
                if next_ask_q:
                    u_after = int(L.usd(j + 2)) if (j + 1) < j1 else L.T
                    for p_bp, b in next_ask_q:
                        add_q(L.get_queue(m, 2, p_bp, b, j + 1), int(L.yes_end(m)), np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                        add_q(L.get_queue(m, 3, p_bp, b, j + 1), u_after, np.inf, 1.0, QUEUE_CANCEL, cid, p_bp, b)
                    next_ask_q = set()

            active_bid_q = next_bid_q
            active_ask_q = next_ask_q

    if q_frm:
        chunks['frm'].append(np.asarray(q_frm, np.int64))
        chunks['to'].append(np.asarray(q_to, np.int64))
        chunks['cap'].append(np.asarray(q_cap, np.float64))
        chunks['gain'].append(np.asarray(q_gain, np.float64))
        chunks['kind'].append(np.asarray(q_kind, np.int8))
        chunks['cell'].append(np.asarray(q_cell, np.int64))
        chunks['rung_bp'].append(np.asarray(q_rung, np.int32))
        chunks['bucket'].append(np.asarray(q_bkt, np.int8))

    A = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in chunks.items()}
    return A, L


def values(tape, j0: int = 0, j1: int | None = None, trade_end: int | None = None, **kwargs):
    """Exact backward log-DP over the queue-expanded DAG (zero-stake optimum).

    Returns (V [num_nodes] log value, A arcs dict with 'q' = log gain + V[to], L QueueLayout).
    """
    j1 = int(tape.J) if j1 is None else int(j1)
    A, L = arcs(tape, j0, j1, trade_end=trade_end, **kwargs)
    key = L.node_keys(tape)
    kf, kt = key[A['frm']], key[A['to']]
    assert np.all(kt > kf), 'queue-expanded lattice must be a strict DAG ordered by key'
    lg = np.log(A['gain'])
    V = np.full(L.num_nodes, NEG, dtype=np.float64)
    V[L.T] = 0.0
    order = np.argsort(-kf, kind='stable')
    kf_sorted = kf[order]
    bounds = np.flatnonzero(np.diff(kf_sorted)) + 1
    for g in np.split(order, bounds):
        q = lg[g] + V[A['to'][g]]
        np.maximum.at(V, A['frm'][g], q)
    A['q'] = lg + V[A['to']]
    return V, A, L


def decisions(tape, V, A, L: QueueLayout, j: int, cash: bool = True):
    """Decision table of USD_j (cash=True) or of every open position node at layer j (cash=False)."""
    if cash:
        sel = A['frm'] == L.usd(j)
    else:
        cells = np.arange(tape.ptr[j], tape.ptr[j + 1])
        nodes = np.concatenate([L.yes(cells), L.no(cells)])
        sel = np.isin(A['frm'], nodes)
    idx = np.flatnonzero(sel)
    best: dict[tuple[int, int, int], int] = {}
    for i in idx:
        k = (int(A['frm'][i]), int(A['kind'][i]), int(A['cell'][i]))
        if k not in best or A['q'][i] > A['q'][best[k]]:
            best[k] = i
    rows = []
    for (node, kind, cell), i in best.items():
        q = float(A['q'][i])
        rho = 1.0 - np.exp(q - V[node]) if np.isfinite(V[node]) and np.isfinite(q) else 1.0
        rows.append(dict(
            node=node,
            kind=KIND_NAMES[kind],
            cell=cell,
            ticker=str(tape.tickers[tape.mkt[cell]]) if cell >= 0 else '',
            rung_bp=int(A['rung_bp'][i]),
            bucket=int(A['bucket'][i]),
            gain=float(A['gain'][i]),
            q=q,
            rho=float(max(rho, 0.0)),
        ))
    rows.sort(key=lambda r: (r['node'], r['rho']))
    return rows


def relative_regret_table(tape, j0: int = 0, j1: int | None = None, trade_end: int | None = None, **kwargs):
    """Relative regret of every action at every cash decision node USD_j, j0 <= j < j1."""
    V, A, L = values(tape, j0, j1, trade_end=trade_end, **kwargs)
    j1 = int(tape.J) if j1 is None else int(j1)
    usd_frm = (A['frm'] >= L.usd0) & (A['frm'] < L.usd0 + tape.J + 1)
    i = np.flatnonzero(usd_frm & (A['frm'] < L.usd(j1)))
    layer = A['frm'][i] - L.usd0
    kind, cell, q = A['kind'][i], A['cell'][i], A['q'][i]
    o = np.lexsort((-q, cell, kind, layer))
    layer, kind, cell, q = layer[o], kind[o], cell[o], q[o]
    first = np.ones(len(o), bool)
    first[1:] = (layer[1:] != layer[:-1]) | (kind[1:] != kind[:-1]) | (cell[1:] != cell[:-1])
    layer, kind, cell, q = layer[first], kind[first], cell[first], q[first]
    v = V[L.usd(layer)]
    with np.errstate(invalid='ignore', over='ignore'):
        rho = np.where(np.isfinite(q), 1.0 - np.exp(q - v), 1.0)
    return dict(layer=layer, kind=kind, cell=cell, q=q, v=v, rho=np.clip(rho, 0.0, 1.0)), V, L


def problem(
    tape,
    j0: int,
    stake: float,
    forced=None,
    j1: int | None = None,
    horizon: int | None = None,
    *,
    non_cash_destroying: bool = True,
    **kwargs,
):
    """Arrays for gmaxflow.max_flow_arrays: `stake` dollars enter at USD_{j0}.

    forced : None (free), ('wait',), (kind, cell), or (kind, cell, rung_bp)
        Forces the first move at USD_{j0}. When `non_cash_destroying=True` (default), if the
        forced action's immediate capacity C < stake, min(stake, C) enters the forced action and
        max(0, stake - C) is retained intact at USD_{j0 + 1} rather than stranded at F.

    Returns (num_nodes, S, T, frm, to, cap, gain) with cap < 0 meaning unbounded.
    """
    j1_eff = int(tape.J) if j1 is None else int(j1)
    t_end = None if horizon is None else int(j0) + int(horizon)
    A, L = arcs(tape, j0, j1_eff, trade_end=t_end, **kwargs)
    frm = A['frm'].copy()
    to = A['to'].copy()
    cap = A['cap'].copy()
    gain = A['gain'].copy()
    src = int(L.usd(j0))
    hold_next = int(L.usd(j0 + 1)) if j0 < j1_eff else L.T

    extra_frm: list[int] = []
    extra_to: list[int] = []
    extra_cap: list[float] = []
    extra_gain: list[float] = []

    if forced is None:
        extra_frm.append(L.S)
        extra_to.append(src)
        extra_cap.append(float(stake))
        extra_gain.append(1.0)
    elif forced[0] == 'wait':
        extra_frm.append(L.S)
        extra_to.append(hold_next)
        extra_cap.append(float(stake))
        extra_gain.append(1.0)
    else:
        if len(forced) == 2:
            kind, cell = forced
            sel = (A['kind'] == kind) & (A['cell'] == cell) & (A['frm'] == src)
        else:
            kind, cell, rung_bp = forced
            sel = (A['kind'] == kind) & (A['cell'] == cell) & (A['rung_bp'] == rung_bp) & (A['frm'] == src)
        if not sel.any():
            raise ValueError('forced action not available at USD_%d' % j0)
        sel_caps = A['cap'][sel]
        frm = np.concatenate([frm, np.full(int(sel.sum()), L.F, dtype=np.int64)])
        to = np.concatenate([to, A['to'][sel]])
        cap = np.concatenate([cap, sel_caps])
        gain = np.concatenate([gain, A['gain'][sel]])

        if non_cash_destroying and np.all(np.isfinite(sel_caps)):
            avail = float(sel_caps.sum())
            in_act = min(float(stake), avail)
            rem = max(0.0, float(stake) - in_act)
        else:
            in_act = float(stake)
            rem = 0.0

        if in_act > 0.0:
            extra_frm.append(L.S)
            extra_to.append(L.F)
            extra_cap.append(in_act)
            extra_gain.append(1.0)
        if rem > 0.0:
            extra_frm.append(L.S)
            extra_to.append(hold_next)
            extra_cap.append(rem)
            extra_gain.append(1.0)

    frm = np.concatenate([frm, np.asarray(extra_frm, dtype=np.int64)])
    to = np.concatenate([to, np.asarray(extra_to, dtype=np.int64)])
    cap = np.concatenate([cap, np.asarray(extra_cap, dtype=np.float64)])
    gain = np.concatenate([gain, np.asarray(extra_gain, dtype=np.float64)])
    cap = np.where(np.isinf(cap), -1.0, cap)

    used, inv = np.unique(np.concatenate([[L.S, L.T], frm, to]), return_inverse=True)
    inv = inv[2:]
    n = len(frm)
    return len(used), 0, 1, inv[:n].astype(np.int32), inv[n:].astype(np.int32), cap, gain


def _default_solver():
    import gmaxflow
    if hasattr(gmaxflow, 'max_flow_arrays'):
        return gmaxflow.max_flow_arrays
    raise ImportError('generalized-maxflow >= 0.4 (with max_flow_arrays) is required for capacitated solves')


def capacitated(
    tape,
    j0: int,
    stake: float,
    actions,
    j1: int | None = None,
    solve=None,
    horizon: int | None = None,
    non_cash_destroying: bool = True,
    **kwargs,
):
    """Capacitated values and relative regrets at USD_{j0} for a finite `stake`.

    Returns (V_E, Q_E [len(actions)], rho_E) in dollars returned per dollar staked.
    """
    if solve is None:
        solve = _default_solver()
    n, s, t, f, to, cap, g = problem(
        tape, j0, stake, None, j1=j1, horizon=horizon,
        non_cash_destroying=non_cash_destroying, **kwargs,
    )
    v = float(solve(n, s, t, f, to, cap, g)) / float(stake)
    q = np.empty(len(actions), dtype=np.float64)
    for i, a in enumerate(actions):
        n, s, t, f, to, cap, g = problem(
            tape, j0, stake, a, j1=j1, horizon=horizon,
            non_cash_destroying=non_cash_destroying, **kwargs,
        )
        q[i] = float(solve(n, s, t, f, to, cap, g)) / float(stake)
    best = max(float(q.max()) if len(q) else 0.0, 1e-300)
    return v, q, 1.0 - q / best


def compare(
    tape,
    j0: int = 0,
    j1: int | None = None,
    stakes=(1.0, 100.0, 500.0),
    horizon: int | None = None,
    solve=None,
    **kwargs,
):
    """Compare Taker-Only, Q-GMF (no reprice), Q-GMF (atomic reprice), and Standard Instant-Maker GMF
    on the same Tape and window, reporting marginal log V and capacitated V_E across stakes.
    """
    from . import regret as R

    j1_eff = int(tape.J) if j1 is None else int(j1)
    t_end = None if horizon is None else int(j0) + int(horizon)

    V_tk, A_tk, L_tk = R.values(tape, j0, j1_eff, maker=False, trade_end=t_end)
    v_tk_log = float(V_tk[L_tk.usd(j0)])
    del V_tk, A_tk, L_tk

    V_std, A_std, L_std = R.values(tape, j0, j1_eff, maker=True, trade_end=t_end)
    v_std_log = float(V_std[L_std.usd(j0)])
    std_arcs = int(len(A_std['frm']))
    del V_std, A_std, L_std

    V_qnr, A_qnr, L_qnr = values(tape, j0, j1_eff, trade_end=t_end, atomic_reprice=False, **kwargs)
    v_qnr_log = float(V_qnr[L_qnr.usd(j0)])
    qnr_nodes, qnr_arcs = int(L_qnr.num_nodes), int(len(A_qnr['frm']))
    del A_qnr

    V_qar, A_qar, L_qar = values(tape, j0, j1_eff, trade_end=t_end, atomic_reprice=True, **kwargs)
    v_qar_log = float(V_qar[L_qar.usd(j0)])
    qar_nodes, qar_arcs = int(L_qar.num_nodes), int(len(A_qar['frm']))
    qar_q_nodes, qar_pf_nodes = int(len(L_qar.queue_nodes)), int(len(L_qar.pfill_nodes))
    del A_qar

    # Resting-queue atomic-reprice uplift across shared resting queue nodes (BQ/SQ)
    shared_keys = set(L_qnr.queue_nodes.keys()) & set(L_qar.queue_nodes.keys())
    diffs = [
        float(V_qar[L_qar.queue_nodes[k]] - V_qnr[L_qnr.queue_nodes[k]])
        for k in shared_keys
        if np.isfinite(V_qnr[L_qnr.queue_nodes[k]]) and np.isfinite(V_qar[L_qar.queue_nodes[k]])
    ]
    if diffs:
        da = np.asarray(diffs, dtype=np.float64)
        pos = da > 1e-9
        reprice_q_stats = dict(
            shared_queue_nodes=int(len(da)),
            strictly_improved_nodes=int(pos.sum()),
            strictly_improved_share=float(pos.mean()),
            median_positive_log_gain=float(np.median(da[pos])) if pos.any() else 0.0,
            max_log_gain=float(da.max()),
        )
    else:
        reprice_q_stats = dict(
            shared_queue_nodes=0,
            strictly_improved_nodes=0,
            strictly_improved_share=0.0,
            median_positive_log_gain=0.0,
            max_log_gain=0.0,
        )
    del V_qnr, L_qnr, V_qar, L_qar

    out = dict(
        tape=tape.describe(),
        j0=int(j0),
        j1=int(j1_eff),
        horizon=None if horizon is None else int(horizon),
        marginal=dict(
            taker_only_log_v=v_tk_log,
            qgmf_no_reprice_log_v=v_qnr_log,
            qgmf_atomic_reprice_log_v=v_qar_log,
            standard_instant_log_v=v_std_log,
        ),
        resting_queue_reprice_uplift=reprice_q_stats,
        graph_size=dict(
            standard_arcs=std_arcs,
            qgmf_no_reprice_nodes=qnr_nodes,
            qgmf_no_reprice_arcs=qnr_arcs,
            qgmf_atomic_reprice_nodes=qar_nodes,
            qgmf_atomic_reprice_arcs=qar_arcs,
            qgmf_queue_nodes=qar_q_nodes,
            qgmf_pfill_nodes=qar_pf_nodes,
        ),
        capacitated={},
    )

    if solve is None:
        try:
            solve = _default_solver()
        except ImportError:
            solve = None

    if solve is not None and stakes:
        for st in stakes:
            st = float(st)
            v_tk = float(solve(*LT.problem(tape, j0, st, None, j1_eff, maker=False, horizon=horizon))) / st
            v_std = float(solve(*LT.problem(tape, j0, st, None, j1_eff, maker=True, horizon=horizon))) / st
            v_qnr = float(solve(*problem(tape, j0, st, None, j1=j1_eff, horizon=horizon, atomic_reprice=False, **kwargs))) / st
            v_qar = float(solve(*problem(tape, j0, st, None, j1=j1_eff, horizon=horizon, atomic_reprice=True, **kwargs))) / st
            haircut_ar = (1.0 - v_qar / v_std) if v_std > 0 else 0.0
            haircut_nr = (1.0 - v_qnr / v_std) if v_std > 0 else 0.0
            maker_excess_std = max(v_std - v_tk, 0.0)
            maker_kept_ar = (max(v_qar - v_tk, 0.0) / maker_excess_std) if maker_excess_std > 1e-12 else 1.0
            out['capacitated'][str(int(st) if st.is_integer() else st)] = dict(
                taker_only=v_tk,
                qgmf_no_reprice=v_qnr,
                qgmf_atomic_reprice=v_qar,
                standard_instant=v_std,
                queue_haircut_atomic_reprice=haircut_ar,
                queue_haircut_no_reprice=haircut_nr,
                reprice_uplift=v_qar - v_qnr,
                maker_edge_retained_share=maker_kept_ar,
            )
    return out
