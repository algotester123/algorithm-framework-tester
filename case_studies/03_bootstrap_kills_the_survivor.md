# Case study 3 — the one idea that passed... until the bootstrap

**Hypothesis** (textbook absolute momentum, Antonacci-style): keep a selected asset only if its
*own* recent return is positive — don't hold something that merely ranks well while actually
falling. Like case study 2, this was originally tested against a private strategy; the rules of
that strategy aren't published and don't matter here — the lesson is the method.

**This one looked real.** On point estimates it did what no other candidate managed: it beat
its matched-exposure twin on Calmar in *both* independent decade-long halves, trimmed the max
drawdown by about a percentage point, and roughly doubled the strategy's return through the
2008 crisis window. It is a single pre-registered rule with no parameter sweep and genuine
peer-reviewed support. Reasonable reviewers argued for adopting it.

**Then the two significance tests ran:**

1. **Leave-one-crisis-out.** With the 2008 window masked, the first-half edge over the twin
   flipped from **+0.049 to −0.055**. The entire in-sample win *was* one crisis — one episode.
2. **Paired block bootstrap of the Calmar delta** (2,000 resamples, seeded):
   - first half: 80% CI [−0.06, +0.23] — spans zero.
   - second half: bootstrap mean **−0.044**, P(edge > 0) = **20%** — the point estimate
     *reverses* under resampling.

A "passed both halves" result was two lucky draws, not a mechanism. Adopting it would have been
p-hacking dressed in rigorous-looking methodology — the improvement existed in exactly one
version of history, and history only ran once.

**Verdict: REJECTED.** Lesson: a point estimate is one draw from a noisy process. No confidence
interval on the *difference*, no decision. That test is built into this framework as
[`significance.block_bootstrap_delta`](../backtest_lab/significance.py), with
[`leave_out_check`](../backtest_lab/significance.py) as its partner.
