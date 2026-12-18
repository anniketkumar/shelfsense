# Two-tower sweep: vector size, temperature and negatives

Does changing one knob of the two-tower retriever find more of what customers buy, and what does
each change cost? (issue #23)

- Code: branch `exp/two-tower-dims` (an experiment branch, never merged):
  `src/shelfsense/retrieval/sweep.py`, `configs/sweep_two_tower.yaml`, `make sweep-retriever`
- Every number below: [`two_tower_sweep.json`](two_tower_sweep.json)
- MLflow: experiment `retrieval-sweep`, one run per (setting, seed). Nothing was registered, so
  `retriever@staging` is unchanged.
- Run: Colab T4 GPU, 45 minutes for 21 models, peak memory 7.6 GB.

Words marked **(guess)** are explanations the numbers suggest but do not prove.

## 1. Short answer

**None of the three knobs matters much within the ranges tried.** Every setting lands at val
Recall@200 between 0.198 and 0.200, and most of those gaps are smaller than the spread between
seeds. We keep today's settings (vector length 64, temperature 0.05, batch 2048). Two findings are
worth remembering:

1. **32-number vectors give the same quality with half the index memory and faster search**
   (13.5 MB instead of 27.0 MB, Flat p95 1.08 ms instead of 1.78 ms). Today both fit the latency
   budget easily, so there is no need to switch yet. It is the first knob to turn if memory or
   speed ever matter.
2. **Almost every run was still improving at the 15-epoch limit.** So a longer training run is a
   more likely source of gains than any of these three knobs **(guess)**.

## 2. What was compared

The model is the `no-customer-ids` variant, which won the main training run (see
`docs/eval_report.md`). Everything except the knob being tested is exactly as in
`make train-retriever`: 961,231 training pairs from 4 weeks, Adam with learning rate 0.001, up to
15 epochs, early stopping after 3 epochs without a new best val Recall@200 (a tie goes to the
later epoch), and seeds 0, 1 and 2.

| Knob | Values (**base** in bold) | What it means |
| --- | --- | --- |
| `output_dim` | 32 / **64** / 128 | Length of each customer and article vector. Longer vectors can hold more detail, but they make a bigger FAISS index and slower search. |
| `temperature` | 0.02 / **0.05** / 0.1 | Scores are divided by it before the softmax. Smaller = the model is pushed harder to put the bought article far above the others. |
| `batch_size` | 1024 / **2048** / 4096 | In-batch negatives: every other article in the batch is a wrong answer, so batch 2048 = 2,047 negatives per customer. |

Knobs were changed **one at a time** from the base, which gives 7 settings × 3 seeds = 21 models.
The full grid would have been 27 settings (about 4× the time).

**How a winner is picked:** the best **mean** val Recall@200, with ties going to the base. Only
the val winner and the base were scored on the test week, so test played no part in any choice.
"±" is the sample standard deviation over the 3 seeds.

## 3. Results on the val week (2020-09-09 to 09-15)

| Setting | Changed | Recall@200 | MAP@12 | Coverage@200 | Weights | s / epoch | Flat p95 ms | Index MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dim64-t0.05-b2048 | (base) | 0.1995 ± 0.0014 | 0.00967 ± 0.00023 | 0.0360 ± 0.0008 | 977,136 | 7.8 | 1.78 | 27.0 |
| dim32-t0.05-b2048 | `output_dim` 32 | 0.1995 ± 0.0010 | 0.00981 ± 0.00028 | 0.0349 ± 0.0016 | 968,880 | 7.7 | **1.08** | **13.5** |
| dim128-t0.05-b2048 | `output_dim` 128 | 0.1992 ± 0.0015 | 0.00966 ± 0.00011 | 0.0368 ± 0.0014 | 993,648 | 8.1 | 4.25 | 54.0 |
| dim64-t0.02-b2048 | `temperature` 0.02 | 0.1993 ± 0.0016 | 0.00931 ± 0.00013 | 0.0339 ± 0.0021 | 977,136 | 7.8 | 2.02 | 27.0 |
| dim64-t0.1-b2048 | `temperature` 0.1 | 0.1988 ± 0.0007 | 0.00986 ± 0.00018 | 0.0382 ± 0.0012 | 977,136 | 7.8 | 2.00 | 27.0 |
| dim64-t0.05-b1024 (val winner) | `batch_size` 1024 | **0.2002 ± 0.0017** | 0.00978 ± 0.00025 | **0.0391 ± 0.0008** | 977,136 | 10.5 | 1.91 | 27.0 |
| dim64-t0.05-b4096 | `batch_size` 4096 | 0.1983 ± 0.0011 | 0.00945 ± 0.00006 | 0.0332 ± 0.0007 | 977,136 | 7.5 | 2.08 | 27.0 |

- **s / epoch** includes scoring every val customer after each epoch, which costs the same for
  every setting.
- **Flat p95 ms** is the time to search one customer at a time on one CPU thread, over all 105,542
  articles (the same method as ADR-002). The four 64-number rows should all take the same time, yet
  they range from 1.78 to 2.08 ms. So about ±0.15 ms of this column is measuring noise. The
  32 / 64 / 128 gap is far bigger than that.
- The base row matches the main training run (val 0.1995 ± 0.0014 there too), so the sweep
  reproduces it.

## 4. Test week (2020-09-16 to 09-22): val winner vs base

| Setting | Recall@200 | MAP@12 |
| --- | --- | --- |
| dim64-t0.05-b2048 (base, = `retriever@staging`'s setting) | 0.1895 ± 0.0005 | 0.00802 ± 0.00019 |
| dim64-t0.05-b1024 (val winner) | 0.1905 ± 0.0012 | 0.00820 ± 0.00015 |
| Popularity baseline (for reference) | 0.1748 | |

## 5. What each knob does

**Vector length.** Going from 32 to 128 numbers changes Recall@200 by less than one seed's spread.
The cost, though, grows in step with the length: the index is 13.5 / 27.0 / 54.0 MB and Flat
search takes 1.08 / 1.78 / 4.25 ms. The number of weights barely moves (969k to 994k), because
almost all of them sit in the article-id embeddings, which have the same size in every setting.
With features this simple, 32 numbers already seem to hold everything the towers can learn
**(guess)**.

**Temperature.** 0.02, 0.05 and 0.1 are all within 0.0007 of each other on Recall@200. The
sharpest one (0.02) has the lowest MAP@12 and coverage. It is also the only setting where a seed
stopped early (seed 1, best epoch 11). The softest one (0.1) recommends the widest range of
articles (coverage 0.0382) **(guess: a softer softmax spreads scores more evenly over articles)**.

**Batch size (negatives).** This is the only knob with a consistent direction: 1024 > 2048 > 4096
on Recall@200, MAP@12 and coverage. With the same seed, batch 1024 beat the base on val in all 3
seeds (by +0.0008, +0.0005 and +0.0010) and on test in all 3 (+0.0003, +0.0002, +0.0027). But the
mean gain, +0.0007 on val (+0.4 %) and +0.0010 on test (+0.5 %), is smaller than one seed's
spread, and each epoch takes 35 % longer. Changing batch size also changes two things at once:
fewer negatives per step, **and** twice as many optimiser steps per epoch at the same learning
rate. So the small gain may come from the extra steps rather than from having fewer negatives
**(guess)**. That fits finding 2 in section 1: the models are still learning when they hit the
epoch limit.

## 6. Still improving at the limit

20 of 21 runs used all 15 epochs, and in 13 of them the best epoch **was** epoch 15. Most curves
in the log are still rising slowly. So the main training run's settings stop the model before it
has finished learning. This did not change the comparison, because every setting had the same
limit, but it means all of these numbers are a little lower than they could be.

## 7. Decision and follow-ups

- **Keep `configs/retrieval.yaml` as it is** (64 / 0.05 / 2048) and keep `retriever@staging`.
  The val winner (batch 1024) wins by less than the seed spread, and it trains 35 % slower.
- Possible follow-ups, none planned yet:
  - Train for longer (for example `max_epochs: 30`) and check whether Recall@200 keeps climbing.
  - Switch to `output_dim: 32` if index memory or search time ever becomes a problem. Quality
    was the same in this sweep.
  - A cleaner negatives test: hold the number of optimiser steps fixed while changing the
    negatives (for example, extra random negatives on top of the batch). This needs new model
    code.
- None of these settings gets close to the PRD target of Recall@200 = 0.350. The bigger gains
  will have to come from somewhere else (more training, better features, and the ranker on top)
  **(guess)**.
