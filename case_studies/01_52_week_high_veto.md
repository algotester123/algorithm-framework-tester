# Case study 1 — the 52-week-high veto (my own idea, rejected)

**Hypothesis (mine):** buying an asset near its 52-week high feels like buying a top. Adding a
veto — *never buy anything within 2% of its 52-week high* — should reduce losses.

**Why it felt right:** it's the classic anchoring intuition (Tversky & Kahneman, 1974): the old
high feels like a ceiling. The academic literature says the opposite — nearness to the 52-week
high *predicts continuation*, not reversal (George & Hwang, 2004, *Journal of Finance*).

**What the pipeline said** — run on the repo's demo strategy, fully reproducible with
`python examples/vet_a_filter.py` ([saved artifact](../results/vet_52wk_veto.txt)):

| net of costs, 2007–2026 | base | veto candidate | matched twin (same avg exposure, zero timing) |
|---|---|---|---|
| Sharpe | 0.65 | 0.45 | **0.75** |
| CAGR | 8.7% | 4.3% | 5.8% |
| Max drawdown | −23.2% | **−25.5%** | −13.6% |

Three separate failures:

1. **It cuts returns roughly in half** — in a momentum strategy, "near the 52-week high" is
   close to the definition of what gets selected, so the veto amputates the signal itself.
2. **It doesn't even reduce the drawdown** (−25.5% vs −23.2%). The "safety" never arrives.
3. **Its timing is actively destructive:** a brainless twin holding the candidate's same
   average exposure *constantly* beats it on every metric, and the out-of-sample bootstrap
   confirms the damage is real, not noise (Calmar delta 10–90% CI [−0.70, −0.20],
   P(candidate beats twin) ≈ 0%).

I first tested this idea privately before the framework existed, with the same verdict — the
version here is the clean, reproducible retelling on a public textbook strategy.

**Verdict: REJECTED — and the rejection taught me more than an acceptance would have.** My
safety intuition was real psychology but inverted economics.
