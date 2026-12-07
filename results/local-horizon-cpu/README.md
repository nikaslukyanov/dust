# Local-horizon rewards: a negative CPU result

Branch `srabon-local-horizon`, 2026-12-07. CPU only (toy model, fp32). No GPU run was made:
the CPU evidence below rules the method out at population 256.

## Idea

Most of a DUST step is direct draws (59–74% of busy time on the L40S). A writer or hidden draw at
block *l* reruns blocks *l*..8 and the head, then rewards each token with its own loss change.
`--local-horizon K` reruns only blocks *l*..*l+K−1* and rewards each token with its linearized loss
change, `⟨ĝ_t, Δs_t⟩`. Here Δs is the change in the stream entering block *l+K*, and ĝ is DUST's
estimate of that stream's error: block *l+K−1*'s `mlp.c_proj` error, because that projection adds
straight into the stream. This is the paper's attention-output trick (Section 2.3), which scores
q/k/v/gate/value-embedding draws against the estimated attention-output error, extended from one
attention layer to K whole blocks. Blocks are estimated deepest first; the last K blocks keep the
full suffix. At K = 2 the analytic model puts the direct phase at about 3.5× fewer FLOPs.

Code: `DUST.local_direct_errors` and the `estimate()` loop in `dust.py`, `GPT.blocks_from` in
`model.py`, and the accounting in `new_implementation/accounting.py`.

## The estimator is correct

`new_implementation/test_local_horizon.py` (8 tests) uses autograd as the independent truth. With one
token per sequence, tokens cannot interact, so the error at the perturbed layer is exactly `Jᵀg`.
Given the exact stream gradient as the target, the estimate converges to backprop:

| Draws | 1,000 | 4,000 | 16,000 |
|---|---|---|---|
| Cosine, `mlp.c_fc` | 0.82 | 0.94 | 0.985 |
| Cosine, `attn.c_proj` | 0.94 | 0.98 | 0.996 |
| Scale (expected 0.50) | 0.50 | 0.50 | 0.50 |

The rise with draws is Monte Carlo noise, not bias. The scale matches the stock estimate's
(1 − 1/n) shrink, with independent and antithetic draws. The tests failed on four deliberate
breaks: no rescale, flipped sign, wrong target block, and the head charged in the cost.

## It fails with DUST's own target

`python new_implementation/local_horizon_diagnostic.py --scale 1 16 --seeds 4 --output results/local-horizon-cpu`
([table](diagnostic.txt), [JSON](diagnostic.json)). Toy model (4 layers, width 64) at its initial
weights, one batch of 8 × 64, mean of 4 perturbation seeds, K = 2. Blocks 0 and 1 are local;
block 1 is one hop from a full-suffix target, block 0 is two hops.

| Block, draw scale | Stock: cosine, norm/true | Local: cosine, norm/true | Local, exact target |
|---|---|---|---|
| 1, ×1 | 0.16–0.29, 1.3–2.6× | −0.01–0.09, 15–32× | 0.17–0.33, 1.3–2.7× |
| 0, ×1 | 0.15–0.16, 1.6–2.6× | −0.01–0.00, 185–323× | 0.17–0.27, 1.7–2.7× |
| 1, ×16 | 0.56–0.66, 0.5–0.8× | 0.16–0.19, 1.2–2.4× | 0.57–0.74, 0.5–0.8× |
| 0, ×16 | 0.53–0.60, 0.5–0.8× | 0.06–0.08, 3.8–6.2× | 0.56–0.69, 0.6–0.8× |

Training confirms it (`--toy`, 40 steps, [runs](toy-training/)): stock DUST reached best
validation 2.07 (test 2.09); `--local-horizon 2` reached only 6.03 (test 6.02) and climbed back
above the initial loss (8.32) to 9.2–9.4 between steps 15 and 18.

## Why

The local reruns are sound: with an exact target they match or beat the full suffix, at a fraction
of its cost. The target is the problem. DUST's per-token error estimate is almost all noise; it only
becomes a usable gradient after summing over thousands of tokens into a weight gradient. The stock
reward is a scalar loss change. The local reward multiplies the draw's noise by that noisy
512-wide vector, so the noise is squared, and each hop of chaining multiplies it again.
Sixteen times more draws only moved block 0 from 0.00 to 0.06–0.08, while stock DUST reached 0.53–0.60. This
matches the literature note in `tasks/lessons/literature-findings.md`: signal-to-noise grows with
√(draws ÷ width), so a per-token target needs about as many draws as the stream is wide, which is
more than a whole update at population 256.

The paper's own trick has the same weakness. Under stock DUST in the same table, its attention
internals reach cosine −0.02 to 0.08 with norms 7–29× too large at toy counts, and only 0.04–0.22
at 16× the draws. On the real model at population 256, the L40S fast-path equivalence check
(Slurm job 14281493, `fast_check.json`, archived on branch `srabon-fast-chubs-results`) found the k, q, v and
value-embedding estimates from two noise seeds essentially orthogonal (between-seed cosine 0.002,
−0.005, 0.001, −0.0002). The paper uses the trick only for those small, secondary parameters, while
the writers and MLPs, which carry the learning, keep the direct loss reward; its main results also
use populations up to 64× larger. Moving the main parameters onto the noisy target is what breaks.

## Limits

The toy model is 8× narrower than the real one (which should make the real case worse, not better),
the diagnostic uses the initial weights and one batch, and no GPU run was made.
