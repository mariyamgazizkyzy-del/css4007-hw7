# HW7 submission — Learn Blackjack four ways

**CSS-4007 · Artificial Intelligence · Fall 2026**

## AI-use declaration

> **EDIT THIS before submitting so it states exactly what you did yourself.**

The paper calculations (Parts A and B) are my own handwriting; the scans are in `scans/` (committed before I started the learning code).
I used **Claude (Anthropic)** in a chat session to [list what you really used it for: e.g. check my paper numbers against the program output,
help structure and word this file]. I checked the results and I am responsible for the submission.

## Setup and reproduction

Python 3.12.3, `numpy==2.5.4`, `pandas==3.0.6`, `matplotlib==3.11.2`, `gymnasium==<RUN: pip show gymnasium>` (environment: `Blackjack-v1`, `natural=False`, `sab=False`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install gymnasium numpy pandas matplotlib

python replay.py        # Part C: fixed paper histories -> outputs/paper-replay/replay_output.txt
python d1_collect.py    # Part D1: 10,000 fixed-policy games per seed 11/22/33 -> outputs/fixed_policy_logs/
python d1_estimate.py   # model-based, Monte Carlo, TD(0) on the saved games -> outputs/fixed_policy_estimates/
python d1_tables.py     # value tables by sum/dealer card, with and without usable ace
python d2_qlearn.py     # Q-learning, 50,000 games, eps 0.2 and 0.0 -> outputs/qlearning/
python d3_eval.py       # frozen greedy tables vs baseline, 10,000 games each -> outputs/evaluation/
python plots.py         # outputs/plots/
```

Parameters: discount 1.0, learning rate 0.1, tables initialised to zero. Fixed policy: hit below 20, stick on 20 or 21.
Gymnasium actions: 0 = stick, 1 = hit.

## States, actions, rewards, termination (in my own words)

The player sees only **(player sum, dealer showing card, usable ace)**. Actions are **hit** (draw a card) and **stick** (stop drawing).
A nonterminal hit gives reward 0. The episode ends when the player sticks or goes over 21 (bust). Final reward: +1 win, -1 loss, 0 draw.

The usable-ace flag must be part of the state because the same sum means different things with and without it: a hand of 17 with a usable ace
can hit with no risk of busting (the ace can drop from 11 to 1), while a hard 17 can bust on any card above 4. The best action and the future return differ,
so the two cases cannot share one table entry.

## Part A — How many states and actions?

### 1. Blackjack

- **Observation entries:** player sums 12–21 give 10 values, dealer showing 1–10 gives 10 values, usable ace yes/no gives 2 values.
  `10 × 10 × 2 = 200` (exact for this restricted observation table).
- **Action labels:** 2 (0 = stick, 1 = hit). **Q-table entries:** `200 × 2 = 400`.
- This count does **not** include sums below 12 or the terminal marker `END`, and it is not the whole environment's state space: it counts only the
  restricted table of decision observations, not the hidden cards or the dealer's later draws.
- **Same observation, different situations:** (a) the player holds 10 + 8 = 18; (b) the player holds 5 + 6 + 7 = 18. Both give (18, dealer card, no ace).
  The learner must not receive the dealer's hidden card because the player cannot see it in the real game, and the task is to learn from the observation the
  player actually has.

### 2. Durak (two players, 36 cards, non-transfer)

- **Six-card hands:** `C(36,6) = 36! / (6! · 30!) = 1,947,792`. Order is ignored because a hand is a set of cards, and the cards in hand are not ordered.
  A hand alone is **not** a game state: the table, trump, stock, discard pile, phase and whose turn it is also matter. So 1,947,792 is a count of only one component.
- **Opponent hands consistent with my observation:** my 6 cards and the exposed trump are known, so `36 - 6 - 1 = 29` cards remain for the opponent's 6:
  `C(29,6) = 475,020`. This still does not count the full hidden states, because the order of the remaining stock affects future draws.
- **Opening actions** on an empty table with six distinct cards: **6** (one per card).
- **Concrete defense** (hearts are trumps, attack 10♣, hand 6♣, 9♣, A♣, 7♥, Q♥, 8♠):
  - 6♣ and 9♣: same suit but not higher than 10 → illegal;
  - **A♣**: higher card of the same suit → legal;
  - **7♥** and **Q♥**: trumps against a non-trump attack → legal;
  - 8♠: wrong suit, not a trump → illegal;
  - **pick up** → legal.

  Legal actions: A♣, 7♥, Q♥, pick up → `3 + 1 = 4`.
- **Full simulator state** stores both hands, the attack/defense pairs on the table, the trump card/suit, the stock (including its order), the discard pile,
  the game phase and whose turn it is. The player observes only their own hand, the table, the trump, the stock size, the discard pile and the turn.
  The same visible table can hide different opponent hands, and so lead to different future outcomes.
- I do not give a single number for all reachable Durak states.

### 3. Tic-tac-toe

- **Board encodings:** each of 9 squares is empty, X or O: `3^9 = 19,683`. This is **not** the exact number of legal reachable positions, for two reasons:
  (1) many encodings can never occur, for example a board with five X and one O, since X and O alternate and X moves first so `#X - #O` is 0 or 1;
  (2) play stops at the first win, so boards where both players have a winning line, or where play continued after a win, are not reachable.
- **Action labels:** 9 (one per square). For the board

  ```text
  X O X
  . O .
  . . .
  ```
  there are 2 X and 2 O, so equal counts and it is **X's turn**. Five squares are empty, so **5 legal placements**.
- Board contents determine the turn in a legal game (equal counts → X moves, X has one more → O moves), so multiplying every encoding by two does not
  count legal states: it would double count and add impossible turn/board combinations.

### 4. Nim (piles 2, 3, 4)

- **Pile configurations:** `(2+1)(3+1)(4+1) = 60`. With player to move (2 options): `60 × 2 = 120`. This is an **encoding count**, not a reachable-state count:
  pile sizes can never increase, so not every encoding is reachable from (2,3,4) with the specified starting player.
- **Actions** are (pile, number removed). At (2,3,4): `2 + 3 + 4 = 9`. At (0,1,2): `0 + 1 + 2 = 3`. At the terminal position (0,0,0): **0**.
- "Choose a pile" alone is incomplete because the move also needs the number of stones. If piles were unlabeled, piles with the same size would be the same
  and the count of distinct states and actions would shrink.

### Comparison table

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (player sum 12–21, dealer card 1–10, usable ace) | 10 × 10 × 2 = 200 | exact for the restricted observation table | hit / stick (2 labels; 400 Q entries) | 2 | dealer's hidden card, later draws |
| Durak | hands, table, trump, stock, discard, phase, turn | C(36,6) = 1,947,792 (one component only) | partial count (one component) | play a card / pick up / end attack | 4 in the concrete defense | opponent's hand, stock order |
| Tic-tac-toe | 9 squares, each empty/X/O | 3^9 = 19,683 | upper bound (encodings, not reachable positions) | place at one of 9 squares | 5 | none |
| Nim | 3 labeled piles + player to move | 3 × 4 × 5 × 2 = 120 | encoding count | (pile, number removed) | 9 at (2,3,4) | none |

**Which games need an especially large Q-table?** Durak: its states include hands, table, stock order and phase, and the actions depend on many card combinations.
**Why the number of action labels need not equal the legal actions now:** labels list all possible action types in the implementation, legal actions depend on the current
state. In Nim, removing 4 stones is a valid label, but it is legal only from a pile with at least 4 stones. In tic-tac-toe there are 9 labels but only 5 are legal in the example.

## Part B — Four methods on paper

Original handwritten calculations: **`scans/01…09_photo_*.jpg`** (committed before the learning code).

Histories (dealer shows 6 throughout; states A=(18,no ace), B=(20,no), C=(17,ace), D=(17,no), E=(21,no)):

| Game | Steps |
| --- | --- |
| 1 | A –hit→ B (0); B –stick→ END (+1) |
| 2 | A –hit→ END (-1) |
| 3 | C –hit→ D (0); D –hit→ E (0); E –stick→ END (0) |
| 4 | A –hit→ B (0); B –stick→ END (-1) |

### 1. Model-based learning

Rules: `P(s'|s,a) = N(s,a,s') / N(s,a)`, `R(s,a,s') = (sum of observed rewards) / N(s,a,s')`,
`V_{k+1}(s) = Σ_{s'} P(s'|s,π(s)) [R + γ V_k(s')]`.

| (s,a) | s' | count | P | mean R |
| --- | --- | ---: | ---: | ---: |
| (A,hit) | B | 2 | 2/3 | 0 |
| (A,hit) | END | 1 | 1/3 | -1 |
| (B,stick) | END | 2 | 1 | (+1 − 1)/2 = 0 |
| (C,hit) | D | 1 | 1 | 0 |
| (D,hit) | E | 1 | 1 | 0 |
| (E,stick) | END | 1 | 1 | 0 |

Sweep 1 (V0 = 0): `V1(A) = 2/3(0+0) + 1/3(-1+0) = -0.333`; `V1(B) = 0` (both outcomes of sticking at B average to 0);
`V1(C) = 0 + V0(D) = 0`; `V1(D) = 0 + V0(E) = 0`; `V1(E) = 0`.
Sweep 2 (only V1): `V2(A) = 2/3(0 + V1(B)) + 1/3(-1) = -0.333`; `V2(B) = 0`; `V2(C) = V1(D) = 0`; `V2(D) = V1(E) = 0`; `V2(E) = 0`.

| State | V1 | V2 |
| --- | ---: | ---: |
| A | -0.3333 | -0.3333 |
| B | 0 | 0 |
| C | 0 | 0 |
| D | 0 | 0 |
| E | 0 | 0 |

The sample probabilities need not match the true game probabilities because only 4 constructed games are observed: A was seen 3 times, so 2/3 and 1/3 are just sample frequencies.

### 2. Direct evaluation (every-visit Monte Carlo, γ = 1)

Returns from each visit: Game 1: A = +1, B = +1. Game 2: A = -1. Game 3: C = 0, D = 0, E = 0. Game 4: A = -1, B = -1.

| State | Returns | N | V |
| --- | --- | ---: | ---: |
| A | +1, -1, -1 | 3 | **-1/3 = -0.3333** |
| B | +1, -1 | 2 | 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

> **Correction:** on the scan (`scans/06_…`) I wrote `V(A) = (1 + (-1) + (-1)) / 3 = 0.33`. The sum is -1, so the result is **-0.33**; the sign was a slip. The original line is left in the scan.

### 3. TD(0)

`V(s) ← V(s) + α [r + γ V(s') − V(s)]`, α = 0.1, γ = 1, `V(END) = 0`. Every update (pass 1, then pass 2 without reset):

| Pass | Game/step | Update | Old V | r | V(s') | Target | New V |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | A→B | 0 | 0 | 0 | 0 | 0 |
| 1 | 1/2 | B→END | 0 | +1 | 0 | 1 | 0.1 |
| 1 | 2/1 | A→END | 0 | -1 | 0 | -1 | -0.1 |
| 1 | 3/1 | C→D | 0 | 0 | 0 | 0 | 0 |
| 1 | 3/2 | D→E | 0 | 0 | 0 | 0 | 0 |
| 1 | 3/3 | E→END | 0 | 0 | 0 | 0 | 0 |
| 1 | 4/1 | A→B | -0.1 | 0 | 0.1 | 0.1 | -0.08 |
| 1 | 4/2 | B→END | 0.1 | -1 | 0 | -1 | -0.01 |
| 2 | 1/1 | A→B | -0.08 | 0 | -0.01 | -0.01 | -0.073 |
| 2 | 1/2 | B→END | -0.01 | +1 | 0 | 1 | 0.091 |
| 2 | 2/1 | A→END | -0.073 | -1 | 0 | -1 | -0.1657 |
| 2 | 3/1 | C→D | 0 | 0 | 0 | 0 | 0 |
| 2 | 3/2 | D→E | 0 | 0 | 0 | 0 | 0 |
| 2 | 3/3 | E→END | 0 | 0 | 0 | 0 | 0 |
| 2 | 4/1 | A→B | -0.1657 | 0 | 0.091 | 0.091 | -0.14003 |
| 2 | 4/2 | B→END | 0.091 | -1 | 0 | -1 | -0.0181 |

Final TD(0): A = -0.14003, B = -0.0181, C = D = E = 0.

### 4. Q-learning

`Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]`, fresh zero table, maximum over both hit and stick, `max Q(END,·) = 0`.

| Pass | Game/step | (s,a) | Old Q | r | max Q(s',·) | Target | New Q |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | (A,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 1/2 | (B,stick) | 0 | +1 | 0 | 1 | 0.1 |
| 1 | 2/1 | (A,hit) | 0 | -1 | 0 | -1 | -0.1 |
| 1 | 3/1 | (C,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 3/2 | (D,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 3/3 | (E,stick) | 0 | 0 | 0 | 0 | 0 |
| 1 | 4/1 | (A,hit) | -0.1 | 0 | 0.1 | 0.1 | -0.08 |
| 1 | 4/2 | (B,stick) | 0.1 | -1 | 0 | -1 | -0.01 |
| 2 | 1/1 | (A,hit) | -0.08 | 0 | 0 | 0 | -0.072 |
| 2 | 1/2 | (B,stick) | -0.01 | +1 | 0 | 1 | 0.091 |
| 2 | 2/1 | (A,hit) | -0.072 | -1 | 0 | -1 | -0.1648 |
| 2 | 3/1 | (C,hit) | 0 | 0 | 0 | 0 | 0 |
| 2 | 3/2 | (D,hit) | 0 | 0 | 0 | 0 | 0 |
| 2 | 3/3 | (E,stick) | 0 | 0 | 0 | 0 | 0 |
| 2 | 4/1 | (A,hit) | -0.1648 | 0 | 0.091 | 0.091 | -0.13922 |
| 2 | 4/2 | (B,stick) | 0.091 | -1 | 0 | -1 | -0.0181 |

| State | Q(hit) | Q(stick) | Greedy |
| --- | ---: | ---: | --- |
| A | -0.13922 | 0 | stick |
| B | 0 | -0.0181 | hit |
| C | 0 | 0 | tie |
| D | 0 | 0 | tie |
| E | 0 | 0 | tie |

**Why an untried action's zero does not show it is good:** zero is just the initial value. It means the action has not been updated, not that its outcomes are neutral; more experience is needed. (For example B's untried "hit" is 0 only because it was never tried, while the tried "stick" is -0.0181 after real experience.)

### Why the four tables differ

The methods use different information and different amounts of processing: the model-based method estimates a model and does two sweeps; Monte Carlo averages complete returns of all games once;
TD(0) updates after each transition, with α = 0.1, and keeps its estimates from the previous pass; Q-learning learns action values using the maximum successor action value. The dataset (4 games) is also very small.

| Method | What it learns | Main idea |
| --- | --- | --- |
| Model-based | transition probabilities, rewards, then state values for a given policy | learns a model and evaluates the policy |
| Monte Carlo | state values | averages complete game returns |
| TD(0) | state values | updates after each transition |
| Q-learning | action values | learns which actions are better |

Prescribed replay checks the updates; it does not test action selection or exploration.

## Part C — Reproduction in code

Command: `python replay.py`  →  `outputs/paper-replay/replay_output.txt` (the program loads `data/paper-games.csv` and `data/states.csv` as fixed input).

| Method | State / pair | Sweep / pass / update | Paper | Program | Difference |
| --- | --- | --- | ---: | ---: | ---: |
| Model-based | A | V1 | -0.3333 | -0.333333 | 0 |
| Model-based | A | V2 | -0.3333 | -0.333333 | 0 |
| Model-based | B, C, D, E | V1 and V2 | 0 | 0 | 0 |
| Monte Carlo | A | mean of 3 returns | 0.33 (**sign slip**) → corrected -0.3333 | -0.333333 | 0.6667 before correction, 0 after |
| Monte Carlo | B, C, D, E | mean | 0 | 0 | 0 |
| TD(0) | A | after pass 1 | -0.08 | -0.080000 | 0 |
| TD(0) | B | after pass 1 | -0.01 | -0.010000 | 0 |
| TD(0) | A | pass 2, final | -0.14003 | -0.140030 | 0 |
| TD(0) | B | pass 2, final | -0.0181 | -0.018100 | 0 |
| Q-learning | (A,hit) | pass 1, final | -0.08 | -0.080000 | 0 |
| Q-learning | (B,stick) | pass 1, final | -0.01 | -0.010000 | 0 |
| Q-learning | (A,hit) | pass 2, final | -0.13922 | -0.139220 | 0 |
| Q-learning | (B,stick) | pass 2, final | -0.0181 | -0.018100 | 0 |

All other individual updates in the two TD and two Q-learning passes also agree with the program output (see `outputs/paper-replay/replay_output.txt`; the one TD/Q difference is that after pass 2 game 2,
TD gives -0.1657 and Q-learning gives -0.1648, because Q-learning takes the maximum over both actions at B (max Q(B,·) = 0, since untried hit is 0 and stick is -0.01) while TD(0) uses V(B) = -0.01 — both match my paper tables).
The only discrepancy was my sign error in Monte Carlo V(A); the original scan is kept and the correction is marked above.

## Part D — Simulated games

### Fixed policy (hit below 20), seeds 11, 22, 33, 10,000 games each

The same saved games (`outputs/fixed_policy_logs/games_seed*.csv`) were fed to the learned model, every-visit Monte Carlo and TD(0). Estimates were saved after 100, 1,000 and 10,000 games
(`outputs/fixed_policy_estimates/seed*_games*.csv`; tables by player sum and dealer card, separately with and without usable ace, with visit counts, in `tables_seed*_ace.md` / `_noace.md`).

**Model-based convergence** (tolerance 0.000001, max 10,000 sweeps): all 9 runs converged, in 5–12 sweeps (`model_based_convergence.csv`).

**Unobserved pairs.** States never seen are kept as missing (not filled from the game rules, and not shown as observed zeros). In the final tables there are 280 states with estimates at 10,000 games for each seed
and no state missing among those visited. With few games (100), many states are unvisited and therefore missing, and a value for a state whose successors were never observed depends on a successor with no estimate.

**Mean absolute difference between methods** (over states with estimates; from `d1_summary.md`):

| Seed | Games | States with estimates | MB vs MC | MB vs TD | MC vs TD |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 100 | 96 | 0.1804 | 0.6224 | 0.7116 |
| 11 | 1,000 | 243 | 0.2666 | 0.3268 | 0.4195 |
| 11 | 10,000 | 280 | 0.1029 | 0.1257 | 0.1649 |
| 22 | 100 | 116 | 0.0506 | 0.7473 | 0.7799 |
| 22 | 1,000 | 245 | 0.2466 | 0.4072 | 0.4886 |
| 22 | 10,000 | 280 | 0.1109 | 0.1278 | 0.1769 |
| 33 | 100 | 118 | 0.1032 | 0.7740 | 0.8282 |
| 33 | 1,000 | 247 | 0.2551 | 0.4045 | 0.4731 |
| 33 | 10,000 | 280 | 0.1097 | 0.1194 | 0.1604 |

**Frequently visited states** (seed 11, no ace, dealer 10; values after 100 / 1,000 / 10,000 games):

| State | Visits | Model-based | Monte Carlo | TD(0) |
| --- | ---: | --- | --- | --- |
| (20,10,no) | 606 | +0.333 / +0.467 / +0.416 | +0.333 / +0.467 / +0.416 | +0.173 / +0.511 / +0.439 |
| (19,10,no) | 447 | -0.295 / -0.665 / -0.729 | -0.286 / -0.689 / -0.736 | -0.279 / -0.775 / -0.723 |
| (18,10,no) | 415 | -0.178 / -0.647 / -0.759 | 0.000 / -0.581 / -0.737 | -0.161 / -0.819 / -0.943 |

**Rarely visited states** (seed 11):

| State | Visits | Model-based | Monte Carlo | TD(0) |
| --- | ---: | --- | --- | --- |
| (4,5,no) | 2 | - / - / -0.554 | - / - / -1.000 | - / - / -0.032 |
| (4,9,no) | 1 | - / -0.653 / -0.488 | - / +1.000 / +1.000 | - / 0.000 / 0.000 |
| (12,8,ace) | 1 | - / - / -0.114 | - / - / -1.000 | - / - / -0.007 |

**What I see.** For states with many visits the three methods agree more closely as games increase and values settle (e.g. (19,10,no) ≈ -0.73 in all three at 10,000 games).
For rare states the methods disagree a lot: Monte Carlo just averages the one or two returns it saw (-1.000 or +1.000), TD(0) with α = 0.1 moves only 10% from its zero start
(so it stays close to 0 after few visits), and the model-based value mixes the sample transitions with the values of successor states, which are better estimated.
The average gaps between methods at 1,000 games are larger than at 10,000 because many states have only a few visits. No exact reference is supplied, so these gaps show disagreement between estimates, not error against the truth.

### Q-learning, 50,000 games per seed, α = 0.1, γ = 1

Seeds 11, 22, 33 with ε = 0.2 and again with ε = 0 (random tie-breaking with a seeded generator). Saved: Q-values, visit counts and greedy hit/stick tables by usable-ace flag in `outputs/qlearning/`;
training mean reward per block of 1,000 games in `learning_curve.csv`; plots in `outputs/plots/`.

**Evaluation of frozen tables** (10,000 new games, greedy, no updates; training seed paired with evaluation seeds 1011 / 1022 / 1033; no cut-offs occurred):

| Policy | Training seed | Eval seed | Wins | Losses | Draws | Mean reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-learning ε = 0.2 | 11 | 1011 | 4244 | 4920 | 836 | -0.0676 |
| Q-learning ε = 0.2 | 22 | 1022 | 4236 | 4897 | 867 | -0.0661 |
| Q-learning ε = 0.2 | 33 | 1033 | 4074 | 5031 | 895 | -0.0957 |
| Q-learning ε = 0 | 11 | 1011 | 4192 | 4856 | 952 | -0.0664 |
| Q-learning ε = 0 | 22 | 1022 | 4142 | 4902 | 956 | -0.0760 |
| Q-learning ε = 0 | 33 | 1033 | 4103 | 5000 | 897 | -0.0897 |
| Baseline hit-below-20 | – | 1011 | 2962 | 6462 | 576 | -0.3500 |
| Baseline hit-below-20 | – | 1022 | 2935 | 6481 | 584 | -0.3546 |
| Baseline hit-below-20 | – | 1033 | 2950 | 6496 | 554 | -0.3546 |

The program also evaluated every trained table on all three evaluation seeds (`outputs/evaluation/eval_results.csv`); the other 12 rows give the same picture
(Q-learning between -0.066 and -0.096, baseline between -0.350 and -0.355).

**Did Q-learning improve on the baseline?** Yes, in all six training runs (3 seeds × 2 values of ε), the mean reward is about -0.07 to -0.10 compared with about -0.35 for the baseline.
The learned tables stick on many hard sums of 13–17 (especially against weak dealer cards) instead of hitting every sum below 20, which busts too often (see the `greedy_*` tables).
The difference between ε = 0.2 and ε = 0 is small (over the three paired runs about -0.077 for ε = 0.2 vs -0.077 for ε = 0, which is within the sampling noise of 10,000 games: the standard error of one mean reward is about 0.01),
so these runs do not show that exploration helped. Finite training does not guarantee improvement, but none of my 6 runs failed to improve.

### Explanations

- **Which method learns what:** model-based learns a model (transition probabilities and rewards) and then evaluates a given policy; Monte Carlo and TD(0) learn state values for a supplied policy; Q-learning learns action values and chooses actions.
- **Terminal transitions:** at a terminal transition the successor value is set to 0 (`END`), so the target is just the final reward; for Monte Carlo the return of a visit is the sum of rewards until the end of the game.
- **Usable ace:** a soft hand can hit without busting, so the learned decisions differ between the ace and no-ace tables.
- **Exploration and limited visits:** with ε = 0.2 rare states get visited more often during training, but the training reward is lower because random actions are played. Rarely visited state/action pairs have noisy estimates and many ties or default zeros.
- **Cut-offs:** the 100-player-action safety limit was never reached (cut-offs = 0 in all evaluations; see the `cutoff` column of the logs).
