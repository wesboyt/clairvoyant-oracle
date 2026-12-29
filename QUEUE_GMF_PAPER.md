# Queue-expanded generalized maximum flow: FIFO execution queues, atomic repricing, and print-volume conservation on cross-market event-contract books

*Closing the maker queue-position gap of the clairvoyant cross-market lattice ([WHITEPAPER.md](WHITEPAPER.md) §5.5) while preserving strict DAG solvability, exact print-volume conservation across buckets and swept rungs, and machine-precision agreement with `generalized-maxflow`.*

---

## Abstract

The cross-market Kalshi lattice in [WHITEPAPER.md](WHITEPAPER.md) (§5, `oracle/lattice.py`) connects every live binary event contract through one shared dollar node $`\text{USD}_j`$ per time layer. As §5.5 notes explicitly, its maker arcs are clairvoyant about queue priority: any print in $`(t_j, t_{j+1}]`$ grants an instant maker fill directly from $`\text{USD}_j`$ with zero prior resting time, zero cash-locking duration, and zero queue depletion ahead.

This paper specifies and implements the **Queue-Expanded Generalized Maximum Flow (`Q-GMF`)** lattice (`oracle/queue_lattice.py`) directly over the bundled Kalshi order-book and trade history (`data/kalshi/`):

1. **FIFO queues remain a strict DAG** (Proposition 1, Theorem 1). At a fixed price tick $`p`$, remaining queue depth ahead $`Q_{\text{rem}} \ge 0`$ is a Markovian sufficient statistic of FIFO fill eligibility and queue progression. Expanding passive resting orders into $`K_q = 7`$ conservative log-spaced remaining-queue buckets (`[0, 1, 6, 21, 81, 300, 1000]` contracts ahead) across **rolling touch-local fixed rungs** on both `YES` and mirror `NO` ladders, with **1-layer atomic Cancel-Replace reprice arcs**, **CLOB price-through sweep clearing**, and **per-direction, per-print-price `PFILL` conservation funnels**, keeps every arc strictly forward in topological key order. Exact $`O(|E|)`$ backward log-DP and C++ `generalized-maxflow` (`max_flow_arrays`) agree to **`< 10⁻¹⁵`** on real multi-series Kalshi recordings.
2. **Global print-volume conservation and exact monotonicity** (Theorems 1–2). Routing every eligible bucket and swept rung through per-print-price `PFILL` bottlenecks guarantees that buy-maker fills cannot exceed $`v_{\text{pr}}`$ printed contracts and sell-maker fills cannot exceed $`v_{\text{pr}} \cdot p_{\text{print}}`$ of taker dollar spend—eliminating multi-bucket and cross-rung double-counting. For every finite stake $`E > 0`$ and every order-book trace,
   ```math
   V_E^{\text{taker}}(v) \;\le\; V_E^{\text{Q-GMF, no-reprice}}(v) \;\le\; V_E^{\text{Q-GMF, atomic-reprice}}(v) \;\le\; V_E^{\text{standard-instant}}(v).
   ```
3. **Non-cash-destroying capacitated forced-action regret** (§2.5). When forcing a finite stake $`E`$ through a shallow taker action of depth $`C < E`$, routing $`\min(E, C)`$ into the forced action and retaining $`\max(0, E - C)`$ intact at $`\text{USD}_{j+1}`$ prevents artificial destruction of unfillable cash and restores exact capacitated action ordering.
4. **Empirical measurements on the bundled Kalshi recordings** (§3). Across the three canonical bundled Kalshi windows (`metals_1415_1s`, `cross_open_5s`, `energy_15_5s`, all on `2026-11-12`), instant-maker GMF overstates finite-stake returns by **47–95 %** at \$1, **20–63 %** at \$100, **9–37 %** at \$500, and **2.5–17 %** at \$2,500—and FIFO queues retain only **2.7–58 %** of the instant-maker excess over taker-only. Furthermore, while a clairvoyant starting in free cash $`\text{USD}_0`$ can wait in cash until the layer before a print (yielding equal $`V[\text{USD}_0]`$ with or without atomic repricing), **2.6–5.5 %** of resting queue states on 1–2 minute trading horizons (**12,711** resting states over 30 minutes of `cross_open_5s`) strictly gain from 1-layer atomic Cancel-Replace repricing (`+2.4 %` to `+5.2 %` median positive gain per improved resting state).

---

## 1. Motivation: Five Physical Gaps in Instant-Maker GMF

In [WHITEPAPER.md](WHITEPAPER.md) §5.1 (`oracle/lattice.py`), every print $`(p, v)`$ inside $`(t_j, t_{j+1}]`$ emits an immediate maker arc $`\text{USD}_j \to \text{YES}_{j+1}`$ with gain $`1/p`$ and capacity $`v p`$ (and mirror arcs for `NO` and maker sells). As a first-order upper bound that is exact, but it breaks five physical laws of limit-order-book execution:

1. **Front-of-queue teleportation.** Cash sitting at $`\text{USD}_j`$ fills immediately against a 1-contract print behind a 500-contract resting wall without having rested in the queue beforehand or waiting for queue ahead to clear.
2. **Zero resting-bid collateral duration.** On Kalshi, a passive buy order encumbers $`q \cdot p`$ dollars of free cash *before* it fills; an idle bid resting off touch ties up shared cross-market bankroll until it fills or cancels. Instant-maker GMF locks cash only after a fill occurs.
3. **2-layer cancel-rejoin lag vs. atomic repricing.** Real venues support atomic Cancel-Replace: moving a resting order from price $`p_1`$ to $`p_2`$ in one step (forfeiting queue priority at $`p_1`$ and joining the back of $`p_2`$). Modeling repricing only via `cancel -> USD_{j+1}` followed by `join -> Q_{j+2}` imposes an artificial two-layer dead time.
4. **Static rung blindness under repricing.** On 15-minute event contracts (`KXGOLD15M`, `KXSILVER15M`, `KXWTI15M`, `KX10YRRATE15M`), prices routinely drift 10¢–25¢ within two minutes. Fixing a static set of price rungs over a whole window leaves later layers without active maker rungs near the live touch.
5. **Cash destruction on shallow forced actions.** In `oracle/lattice.py::problem()`, forcing a finite stake $`E`$ into a single bottleneck node $`F`$ whose immediate book depth is $`C < E`$ strands $`E - C`$ dollars at $`F`$ (worth \$0 instead of staying intact in cash), artificially collapsing $`Q_E(v, a)`$ whenever $`E > C`$.

---

## 2. The Queue-Expanded Shared-USD Generalized Max-Flow DAG (`Q-GMF`)

### 2.1 Proposition 1 (Markovian Sufficiency of Remaining Queue Depth)

**Proposition 1.** *Fix a contract $`m`$, side (buy or sell), and fixed limit tick $`p`$. Under strict FIFO price-time priority with exogenous prints $`V_{\text{print}}`$ and non-print cancellations $`V_{\text{cancel}}`$, the scalar remaining queue depth ahead $`Q_{\text{rem}} \ge 0`$ is a Markovian sufficient statistic for fill eligibility and queue progression:*
```math
Q_{\text{rem}}(j+1) \;=\; \max\!\big(0,\; Q_{\text{rem}}(j) - V_{\text{print,eff}}(j, p) - \alpha_c\, V_{\text{cancel}}(j, p)\big),
```
*and a resting order at $`p`$ fills on layer $`j`$ if and only if $`V_{\text{print,eff}}(j, p) > Q_{\text{rem}}(j)`$ (or a strictly better price-through sweep clears rung $`p`$), with fill volume bounded by the overflow $`V_{\text{print,eff}}(j, p) - Q_{\text{rem}}(j)`$.*

Because $`Q_{\text{rem}}`$ is Markovian and every transition advances strictly forward in time ($`j \to j+1`$), discretizing $`Q_{\text{rem}}`$ into $`K_q`$ conservative lower-bound buckets embeds FIFO queue priority **directly inside a generalized max-flow DAG** with no path-history state explosion.

### 2.2 Price Ticks, Conservative Queue Buckets, Rolling Rungs & Exact Reachability

1. **Exact integer-tick pricing (`PRICE_ONE = 10,000`).** Every book and print price is keyed in integer basis points $`p_{\text{bp}} = \text{round}(10{,}000 \cdot p)`$ (matching `klob1`'s native `PRICE_ONE`), supporting both 1¢ (`100 bp`) and sub-cent 0.1¢ (`10 bp`) Kalshi books with zero floating-point key mismatch.
2. **7 conservative log-spaced remaining-queue buckets ($`K_q = 7`$):**
   ```math
   Q_{\text{lower}} \;=\; [\,0,\; 1,\; 6,\; 21,\; 81,\; 300,\; 1000\,] \quad (\text{contracts ahead}).
   ```
   A joining order facing $`Q_{\text{ahead}}(t_j, p)`$ contracts enters bucket $`b_0 = \max\{b : Q_{\text{lower}}[b] \le Q_{\text{ahead}}(t_j, p)\}`$. Bucket $`b = 0`$ is front-of-queue ($`Q_{\text{rem}} = 0`$). Non-print cancellations between consecutive snapshots $`t_j, t_{j+1}`$ are inferred conservatively per rung as
   ```math
   V_{\text{cancel}}(j, p) \;=\; \max\!\big(0,\; Q(t_j, p) - Q(t_{j+1}, p) - V_{\text{print}}(j, p)\big),
   ```
   and credited at conservative fraction $`\alpha_c = 0.25`$ (configurable via `--alpha-cancel`).
3. **Rolling touch-local active rungs.** At each layer $`j`$, each active market activates its live top `rung_depth` (`2`) bid levels and top `rung_depth` (`2`) ask levels (plus optional 1¢ inside-spread price-improvement rungs with $`Q_{\text{ahead}} = 0`$ when `allow_improve=True`), and retains any previously joined resting rung within a $`\pm 4\text{¢}`$ (`band_bp = 400`) band around the live touch. Any resting rung drifting outside $`\pm 4\text{¢}`$ unwinds cleanly to $`\text{USD}_{j+1}`$ (or $`\text{YES/NO}_{\text{next}}`$) with gain `1.0`.
4. **Exact forward-reachable allocation and silent-side pruning.** A market-side with zero prints anywhere in $`[j_0 + 1, t_{\text{end}})`$ can never emit a fill arc, so any resting queue on it has maximum return `1.0` (dominated by `WAIT`/`HOLD`). Skipping silent market-sides (`prune_silent=True`) and allocating only queue states $`(p_{\text{bp}}, b)`$ reachable from `JOIN`, `QUEUE_ADV`, or `QUEUE_REPRICE` is **100 % mathematically exact** while shrinking real multi-series Kalshi graphs by an order of magnitude.

### 2.3 Nodes, Mirror YES/NO Queues, Sweep Clearing & `PFILL` Conservation Funnels

For each layer $`j \in \{j_0, \dots, j_1\}`$ and active market $`m`$:
- **Core nodes** (topological key $`j`$): shared $`\text{USD}_j`$, plus cell holding nodes $`\text{YES}_c, \text{NO}_c`$, and terminal settlement nodes $`\text{YESend}_m, \text{NOend}_m`$ (key $`\text{last}_m + 0.75`$).
- **Queue nodes** ($`j \in \{j_0 + 1, \dots, j_1\}`$, key $`j`$):
  - On bid-side YES tick $`p`$ (NO ask $`1 - p`$): **`BQ_YES(m, p, b, j)`** (resting buy YES locking USD) and mirror **`SQ_NO(m, p, b, j)`** (resting sell NO committing NO at price $`1 - p`$).
  - On ask-side YES tick $`p`$ (NO bid $`1 - p`$): **`SQ_YES(m, p, b, j)`** (resting sell YES committing YES) and mirror **`BQ_NO(m, p, b, j)`** (resting buy NO locking USD at price $`1 - p`$).
- **Per-print conservation funnels** (allocated only when a print occurs, key $`j + 0.5`$): for each printed price $`p_{\text{pr}}`$ with volume $`v_{\text{pr}} > 0`$, separate per-direction bottleneck nodes **`PFILL(m, j, dir, p_pr)`** for `BQ_YES` (`dir=0`), `SQ_NO` (`dir=1`), `SQ_YES` (`dir=2`), and `BQ_NO` (`dir=3`).

**CLOB Price-Through Sweep Rule.** Under CLOB price-time priority, a taker selling YES at $`p_{\text{pr}} < p`$ clears the entire resting buy queue at $`p`$ first. For resting buy-YES (and mirror sell-NO) at tick $`p`$:
```math
V_{\text{through}}(j, p) \;=\; \sum_{p_{\text{pr}} < p} V_{\text{sell-YES}}(j, p_{\text{pr}}),
\qquad
q_{\text{eff}}(b) \;=\; \begin{cases} 0 & \text{if } V_{\text{through}}(j, p) > 0,\\ Q_{\text{lower}}[b] & \text{otherwise.} \end{cases}
```
Symmetrically, resting sell-YES (and mirror buy-NO) at tick $`p`$ clears whenever $`V_{\text{through}}(j, p) = \sum_{p_{\text{pr}} > p} V_{\text{buy-YES}}(j, p_{\text{pr}}) > 0`$.

| arc family | from → to | gain | capacity & exact physics |
|---|---|---|---|
| **Join Buy Queue** (`YES` / `NO`) | $`\text{USD}_j \to \text{BQ}_{p, b_0, j+1}`$ | $`1`$ | enters at $`b_0 = \text{bucket}(Q_{\text{ahead}}(t_j, p))`$; locks USD, zero instant fill |
| **Join Sell Queue** (`YES` / `NO`) | $`\text{YES/NO}_c \to \text{SQ}_{p, b_0, j+1}`$ | $`1`$ | enters at $`b_0 = \text{bucket}(Q_{\text{ahead}}(t_j, p))`$; commits contract |
| **Queue Advance** | $`Q_{p, b, j} \to Q_{p, b', j+1}`$ | $`1`$ | conservative depletion $`b' = \text{bucket}(\max(0, q_{\text{eff}} - V_{\text{eff}} - \alpha_c V_{\text{cancel}}))`$ |
| **Queue Cancel** | $`\text{BQ} \to \text{USD}_{j+1}`$; $`\text{SQ} \to \text{POS}_{\text{next}}`$ | $`1`$ | releases locked USD / committed contract; forfeits queue priority |
| **1-Layer Atomic Reprice** | $`Q_{p_1, b, j} \to Q_{p_2, b_0(p_2), j+1}`$ ($`p_2 \ne p_1`$) | $`1`$ | atomic Cancel-Replace in 1 layer; forfeits $`p_1`$ priority, lands at back of $`p_2`$ |
| **Buy Fill → Funnel** (`YES` / `NO`) | $`\text{BQ\_YES}_{p,b,j} \to \text{PFILL}(p_{\text{pr}})`$ ($`p_{\text{pr}} \le p`$) | $`1/p`$ | overflow $`\text{ov} = v_{\text{pr}} - \mathbb{I}[p_{\text{pr}} = p] q_{\text{eff}}`$; cap $`\text{ov} \cdot p`$ \$ (mirror `NO`: $`1/(1-p)`$) |
| **Buy Funnel Bottleneck** | $`\text{PFILL}(p_{\text{pr}}) \to \text{YES/NO}_{\text{next}}`$ | $`1`$ | **cap $`v_{\text{pr}}`$ contracts** across all buckets and all swept rungs $`p \ge p_{\text{pr}}`$ |
| **Sell Fill → Funnel** (`YES` / `NO`) | $`\text{SQ\_YES}_{p,b,j} \to \text{PFILL}(p_{\text{pr}})`$ ($`p_{\text{pr}} \ge p`$) | $`p`$ | cap $`\text{ov}`$ contracts; delivers exact limit-price dollars (mirror `NO`: $`1-p`$) |
| **Sell Funnel Bottleneck** | $`\text{PFILL}(p_{\text{pr}}) \to \text{USD}_{j+1}`$ | $`1`$ | **cap $`v_{\text{pr}} \cdot p_{\text{pr}}`$ \$** (mirror `NO`: $`v_{\text{pr}}(1 - p_{\text{pr}})`$ \$) across all buckets and rungs |
| **Taker Book Arcs** | $`\text{USD}_j \leftrightarrow \text{YES/NO}_{\text{next}}`$ | $`1/(a+f)`$ / $`b-f`$ | top-$`K`$ levels with exact Kalshi fee $`f(P) = \lceil 7P(1-P)\rceil\text{¢}`$ |
| **Settlement / Sink** | $`\text{YES/NOend}_m \to \text{USD}_s`$ (or $`T`$); $`\text{USD}_{j_1} \to T`$ | $`1`$ | identical to `oracle/lattice.py`; resting queues unwind cleanly at $`t_{\text{end}}`$ / $`j_1`$ |

### 2.4 Theorem 1 & Theorem 2 (Exact DAG, Global Print Conservation, and Monotonicity)

**Theorem 1 (Strict DAG & Global Print-Volume Conservation).**
1. *Assign topological keys $`\text{key}(S) = -1`$, $`\text{key}(\text{USD}_j) = \text{key}(\text{YES}_c) = \text{key}(\text{NO}_c) = \text{key}(Q_{\cdot,j}) = j`$, $`\text{key}(\text{PFILL}_j) = j + 0.5`$, $`\text{key}(\text{YES/NOend}_m) = \text{last}_m + 0.75`$, and $`\text{key}(T) = \infty`$. Because settlement arrives strictly after a market's last live layer ($`s \ge \text{last}_m + 1`$), every arc $`(u, v)`$ satisfies $`\text{key}(v) > \text{key}(u)`$. Hence `Q-GMF` is a strict DAG whose zero-stake ($`E \to 0`$) optimum is solved exactly in one $`O(|E|)`$ backward log-DP pass.*
2. *For every print $`(p_{\text{pr}}, v_{\text{pr}})`$, total buy-maker contracts delivered across all 7 queue buckets and all swept rungs $`p \ge p_{\text{pr}}`$ cannot exceed $`v_{\text{pr}}`$, and total sell-maker dollar proceeds cannot exceed $`v_{\text{pr}} \cdot p_{\text{pr}}`$ (for `YES`, or $`v_{\text{pr}}(1 - p_{\text{pr}})`$ for `NO`). Keeping separate per-direction `PFILL` nodes prevents illegal zero-position `USD -> USD` shortcuts.*

**Theorem 2 (Exact Monotonicity Across All Stakes).**
*For every stake $`E > 0`$, every decision node $`v`$, and every order-book and print trace:*
```math
V_E^{\text{taker}}(v) \;\le\; V_E^{\text{Q-GMF, no-reprice}}(v) \;\le\; V_E^{\text{Q-GMF, atomic-reprice}}(v) \;\le\; V_E^{\text{standard-instant}}(v).
```
*Proof.* (i) `Q-GMF` contains every taker, hold, and settlement arc of the taker-only lattice, yielding the first inequality. (ii) Enabling `QUEUE_REPRICE` strictly adds edges without modifying any existing capacity or gain, yielding the second inequality. (iii) Consider any feasible flow in `Q-GMF (atomic-reprice)`. Every dollar entering a `BQ_YES` chain at $`\text{USD}_{j_a}`$ and filling at layer $`j_b > j_a`$ against print $`(p_{\text{pr}}, v_{\text{pr}})`$ at resting tick $`p \ge p_{\text{pr}}`$ earns gain $`1/p \le 1/p_{\text{pr}}`$ and contributes at most $`v_{\text{pr}}`$ contracts to `YES_{j_b+1}`—which is strictly dominated by waiting in `USD` from $`j_a`$ to $`j_b`$ and taking the instant-maker arc $`\text{USD}_{j_b} \to \text{YES}_{j_b+1}`$ (gain $`1/p_{\text{pr}}`$, delivering up to $`v_{\text{pr}}`$ contracts). Likewise, every contract entering `SQ_YES` at $`j_a`$ and filling at $`j_b > j_a`$ at $`p \le p_{\text{pr}}`$ extracts at most $`v_{\text{pr}} p_{\text{pr}}`$ dollars at rate $`p \le p_{\text{pr}}`$, strictly dominated by holding `YES` until $`j_b`$ and taking the instant-maker sell arc (rate $`p_{\text{pr}}`$, cap $`v_{\text{pr}}`$ contracts). Mirror arguments hold identically for `BQ_NO` and `SQ_NO`. ∎

### 2.5 Non-Cash-Destroying Capacitated Forced-Action Regret

When computing capacitated action value $`Q_E(v, a)`$ at a finite stake $`E`$ for a forced first move $`a`$ whose immediate outgoing capacity is $`C(a) = \sum_{e \in a} \text{cap}(e)`$, injecting all $`E`$ into a single forced bottleneck node $`F`$ strands $`\max(0, E - C(a))`$ dollars whenever $`C(a) < E`$. Instead, `oracle/queue_lattice.py::problem(..., non_cash_destroying=True)` splits the source injection:
```math
\text{cap}(S \to F) \;=\; \min(E,\; C(a)), \qquad \text{cap}(S \to \text{USD}_{j_0+1}) \;=\; \max(0,\; E - C(a)).
```
The policy commits all available book depth into $`a`$ and retains the unfillable balance intact in cash for subsequent layers, preserving exact capacitated relative regret $`\rho_E(v, a) = 1 - Q_E(v, a) / \max_b Q_E(v, b)`$ across all stakes (e.g., on a \$26 ask book at a \$500 stake over horizon 1, $`Q_E = 524/500 = 1.048`$ instead of the cash-destroying $`50/500 = 0.100`$).

---

## 3. Exactness Verification & Measurements on the Bundled Kalshi History

### 3.1 Exactness Test Suite (`tests/test_queue_lattice.py` + `tests/test_oracle.py`)

All **47/47** tests pass under `generalized-maxflow 0.4.0` (exact Truemper/Onaga without gain-scaling approximation), verifying:
- Strict DAG ordering (`key[to] > key[frm]`) and positive gains across synthetic and real bundled `data/kalshi` tapes;
- Exact agreement between marginal backward log-DP and `gmaxflow.max_flow_arrays` at $`E = 10^{-6}`$ on every cash node and every forced first action (`wait`, `take_yes`, `take_no`, `join_buy_yes`, `join_buy_no`);
- Exact cross-rung and multi-bucket `PFILL` print-volume conservation (`$105.09` exact on a 10-contract sweep across two resting bids);
- Exact mirror `NO` queue fill (`1 / 0.40 = 2.50` exact);
- Exact 1-layer atomic Cancel-Replace dominance over 2-layer cancel-rejoin on a forced resting queue (`1.9231` vs. `1.0417`);
- Exact non-cash-destroying capacitated forced-action regret (`1.048` vs. `0.100`);
- Theorem 2 monotonicity across both marginal and finite-stake (`$1`, `$50`, `$500`) solves.

### 3.2 Bundled Kalshi Benchmarks (`data/kalshi/`, 2026-11-12)

Reproduced directly from the bundled recordings via `python tools/bench_queue.py` (`results/queue_benchmark.json`). On every real multi-series Kalshi window, backward log-DP and C++ `max_flow_arrays` agree to **`< 10⁻¹⁵`** at $`E = 10^{-6}`$:

#### Full-Window Marginal Comparison (`log V(USD_0)`) & Graph Compactness

| bundled Kalshi window | exactness (`E = 10⁻⁶`, horizon) | Taker-Only `log V` | Q-GMF `log V` | Standard Instant `log V` | Std → Q-GMF arcs | `Q` / `PFILL` nodes |
|---|---|---|---|---|---:|---:|
| `metals_1415_1s` (10 series, 14:13:30–14:16:30, 1 s) | **`1.71 × 10⁻¹⁶`** (`h=60`) | `4.421` | **`8.415`** | `23.336` | `1.35M → 1.69M` | `88.3k / 1.9k` |
| `cross_open_5s` (14 series, 14:20–14:50, 5 s) | **`9.67 × 10⁻¹⁶`** (`h=24`) | `22.312` | **`38.522`** | `99.762` | `1.26M → 3.24M` | `519.5k / 13.1k` |
| `energy_15_5s` (12 series, 15:00–15:20, 5 s) | **`2.30 × 10⁻¹⁶`** (`h=24`) | `7.517` | **`14.479`** | `38.725` | `1.60M → 2.59M` | `264.8k / 3.0k` |

#### Capacitated Multi-Stake Queue Haircut (`V_E` dollars returned per dollar staked)

| window (trading horizon) | stake $`E`$ | Taker-Only | Q-GMF | Standard Instant | Queue Haircut (`1 - Q/Std`) | Maker Edge Retained (`(Q-Tk)/(Std-Tk)`) |
|---|---:|---:|---:|---:|---:|---:|
| **`metals_1415_1s`** (`h=60`, 1 min) | \$1 | `10.609` | **`20.585`** | `378.658` | **94.6 %** | 2.7 % |
| | \$100 | `9.683` | **`14.096`** | `37.824` | **62.7 %** | 15.7 % |
| | \$500 | `7.870` | **`9.958`** | `15.899` | **37.4 %** | 26.0 % |
| | \$2,500 | `5.915` | **`6.754`** | `8.119` | **16.8 %** | 38.1 % |
| **`cross_open_5s`** (`h=24`, 2 min) | \$1 | `26.540` | **`44.107`** | `441.031` | **90.0 %** | 4.2 % |
| | \$100 | `20.071` | **`24.826`** | `55.241` | **55.1 %** | 13.5 % |
| | \$500 | `16.635` | **`18.638`** | `26.705` | **30.2 %** | 19.9 % |
| | \$2,500 | `14.759` | **`15.250`** | `17.209` | **11.4 %** | 20.1 % |
| **`energy_15_5s`** (`h=24`, 2 min) | \$1 | `23.307` | **`30.870`** | `58.240` | **47.0 %** | 21.7 % |
| | \$100 | `21.878` | **`27.024`** | `33.951` | **20.4 %** | 42.6 % |
| | \$500 | `18.769` | **`21.566`** | `23.744` | **9.2 %** | 56.2 % |
| | \$2,500 | `16.068` | **`16.671`** | `17.102` | **2.5 %** | 58.3 % |

#### Free-Start Cash vs. Resting-Queue Atomic Repricing

A striking structural property appears in the measurements above: **starting from free cash $`\text{USD}_0`$, `Q-GMF (no reprice)` and `Q-GMF (atomic reprice)` achieve identical values** on all three windows. Because a clairvoyant starting in free cash knows when prints arrive, it waits in $`\text{USD}`$ until the layer immediately preceding a print on rung $`p_2`$ and joins $`p_2`$ directly, rarely needing to rest at $`p_1`$ first.

By contrast, **conditioned on an order already resting in a queue** (`BQ`/`SQ` decision states), 1-layer atomic Cancel-Replace repricing strictly dominates 2-layer cancel-rejoin whenever the touch shifts and prints on the next layer (`results/queue_benchmark.json`):

| bundled Kalshi window | horizon (`h`) resting `Q` improved | median positive log-gain (`h`) | full-window resting `Q` improved | median / max positive log-gain (full) |
|---|---:|---:|---:|---:|
| `metals_1415_1s` | `343 / 8,034` (**4.27 %**) | `+0.0241` | `1,374 / 87,750` (1.57 %) | `+0.0258` / `+5.011` |
| `cross_open_5s` | `587 / 10,603` (**5.54 %**) | `+0.0471` | `12,711 / 504,730` (2.52 %) | `+0.0506` / `+5.257` |
| `energy_15_5s` | `126 / 4,897` (**2.57 %**) | `+0.0319` | `3,207 / 264,203` (1.21 %) | `+0.0408` / `+3.241` |

---

## 4. Limitations

- **Fractional splitting.** Linear generalized maximum flow can still split a finite stake fractionally across multiple price rungs or markets simultaneously; single-order integer lot constraints are not enforced.
- **Arrival-time clairvoyance.** `Q-GMF` eliminates *queue-position* clairvoyance (joining at front-of-queue with zero resting time), but the oracle still knows future print arrival times and settlements.
- **Cancel-depletion parameter $`\alpha_c`$.** Queue advancement conservatively credits inferred non-print cancels at $`\alpha_c = 0.25`$ (since snapshot deltas cannot distinguish cancels ahead of vs. behind a resting order); setting `--alpha-cancel 0.0` gives the strict worst-case print-only queue lower bound.
- **Discrete layer sampling.** Books and queue depths are sampled at grid times $`t_j`$, and prints are aggregated over $`(t_j, t_{j+1}]`$, matching `oracle/books.py`.

---

## 5. Reproduce

```bash
python -m pytest -q tests                              # 47 exactness tests (DP = generalized max flow)
python -m oracle build --start 2026-11-12T14:20:00Z --end 2026-11-12T14:50:00Z --step 5 \
       --series KXINX KXNASDAQ100 KXGOLD15M KXSILVER15M KXWTI15M KXBRENT15M KXNATGAS15M \
                KXCOPPER15M KX10YRRATE15M KX2YRRATE15M KX5YRRATE15M KX30YRRATE15M KXGOLDD KXWTI \
       --out cross.npz
python -m oracle queue --tape cross.npz --horizon 24 --stakes 1 100 500 2500
python tools/bench_queue.py                            # reproduces results/queue_benchmark.json
```
