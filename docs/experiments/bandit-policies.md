# Bandit policies in a made-up world

Do the three exploration policies learn, and do LinUCB and Linear Thompson Sampling waste less
than ε-greedy? (issue #28)

- Code: `src/shelfsense/bandit/policies.py`, `src/shelfsense/bandit/synthetic.py`,
  `configs/bandit.yaml` (`regret:`), `make bandit-regret`
- Every number below: [`bandit_regret.json`](bandit_regret.json)
- Run: laptop CPU, about 5 seconds for all 9 runs (3 policies x 3 seeds). No ShelfSense data.

Words marked **(guess)** are explanations the numbers suggest but do not prove.

## 1. Short answer

**Yes.** In all three made-up worlds, LinUCB and Linear TS stop losing reward after a few
hundred rounds, while ε-greedy keeps losing at the same rate. After 3,000 rounds ε-greedy has
lost about 10 times as much as LinUCB and 7 times as much as Linear TS.

These are **made-up worlds where the reward really is linear**, so they only show that the code
does what the textbook says. Which policy ShelfSense serves is decided on real data in ADR-004
(#33).

## 2. The setup

- **World:** every round has a random context (4 numbers) and 20 random candidate items (4
  numbers each). The true expected reward of an item is `θ* · x`, where `x` holds every
  context x item product (25 numbers) and θ* is drawn once per world and hidden from the
  policies. The reward a policy receives adds random noise (standard deviation 0.5; true
  rewards are about ±1).
- **One slot per round**, the textbook setting that regret theory covers.
- **Regret** of a round = true reward of the best item - true reward of the item shown.
  Cumulative regret adds it up.
- **Growth exponent:** the slope of log(regret) against log(round), from round 300 on.
  1 = a straight line (the same share of mistakes forever); 0.5 = grows like √rounds.
- **Seeds 0, 1, 2:** one world per seed; every policy plays exactly the same requests.
- **Settings** (common starting points, not tuned): ε = 0.1, LinUCB alpha = 1.0, Linear TS
  v = 0.5, ridge l2 = 1.0.

## 3. Results

Mean ± standard deviation over the 3 seeds:

| Policy | Regret after 3,000 rounds | Growth exponent | Time per 1,000 rounds |
|---|---|---|---|
| ε-greedy | 507.3 ± 77.7 | 0.89 ± 0.01 | 0.11 s |
| LinUCB | **48.7 ± 3.2** | **0.10 ± 0.02** | 0.13 s |
| Linear TS | 67.8 ± 3.5 | 0.11 ± 0.02 | 0.18 s |

![Cumulative regret of the three policies](figures/bandit/regret.png)

The ordering is the same in every seed (per-seed numbers are in the JSON).

## 4. What it means

1. **ε-greedy never stops exploring.** One slot in ten is picked at random, even after it has
   learnt the answer, so its regret grows in an almost straight line. Its exponent is a little
   below 1 because the first rounds, while it is still learning, lose more.
2. **LinUCB and Linear TS explore less as they learn.** Their regret flattens after a few hundred
   rounds. The exponent of about 0.1 is far below the 0.5 that theory promises; theory gives an
   upper limit for the hardest worlds, and this one is easy: 25 weights to learn and little
   noise **(guess)**.
3. **LinUCB beats Linear TS here** (48.7 vs 67.8). Linear TS keeps a little more randomness, which
   costs reward in a world that never changes. On real data, where tastes drift and the reward
   is not exactly linear, that randomness may help, and Linear TS gives propensities that are
   not 0 or 1, which off-policy evaluation needs **(guess)**. ADR-004 (#33) decides.

## 5. Propensities

Each slot's propensity (needed for off-policy evaluation in #31):

| Policy | Propensity of the chosen item |
|---|---|
| ε-greedy | exact: `(1 - ε) + ε / items left` for the best guess, `ε / items left` for others |
| LinUCB | 1 (or 1 / t when t items tie exactly): it never picks at random |
| Linear TS | estimated by counting wins over 200 extra random draws (about ±3.5 percentage points at worst) |

Tests check that every slot's probabilities add up to 1, and that when a policy is asked 2,000
times without learning, each item is picked about as often as its stated propensity.
