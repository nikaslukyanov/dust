# P2 training comparison: protocol (written before any result)

Question: does the lower estimator variance of `--reward-baseline running` at population 256 turn into
lower held-out loss at equal forward passes and equal GPU time?

- Source: frozen `git archive` of commit eaa7954 (source/). No code changes.
- Arms: `mean` (stock control), `running` (treatment), `clean` (ablation).
- Seeds 42, 43, 44, paired. One job per seed runs all three arms on the same L40S; arm order rotates by seed.
- 1M tokens, population 256, 61 updates, stock recipe (lr 0.25, momentum 0.95), cached suffix, no --fast.
  Same data order, perturbation seed, eval cadence, probe and checkpoint intervals in every arm.
  The learning rate was tuned for `mean` and is not retuned.
- Primary metric: best validation loss, treatment minus `mean`, paired by seed. Report each delta, mean, sample SD.
- GPU-time cap: the `mean` arm's train_seconds for the same seed. The treatment's best validation loss is
  also read at the last evaluation inside that cap.
- `running` advances if best validation loss is lower on 3/3 seeds under the cap and the mean delta
  exceeds its standard error by 2x. It is rejected if the mean delta is above +0.01. Otherwise inconclusive.
- Test loss at the validation-selected checkpoint is secondary and does not affect the decision.
