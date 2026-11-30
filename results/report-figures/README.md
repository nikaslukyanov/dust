# Final DUST figures

| What the figure shows | PNG | PDF |
|---|---|---|
| Validation trajectories by training time and modeled work, with paired selected-test differences | [PNG](training-comparisons.png) | [PDF](training-comparisons.pdf) |
| Best saved validation within each control's final work cap and first observed target crossings | [PNG](observed-budgets.png) | [PDF](observed-budgets.pdf) |
| Applied B and D allocations, coded suffix rows, and modeled work | [PNG](allocation-history.png) | [PDF](allocation-history.pdf) |
| Local gradient cosine and published Figure 5 fits for the 10M checkpoint | [PNG](gradient-quality-10m.png) | [PDF](gradient-quality-10m.pdf) |

The inputs are the [final training archive](../final-training-verification/README.md) and
[10M quality archive](../quality-10m-verification/README.md). The [report](../../tasks/REPORT.md)
explains the comparisons. The [plotted data](plot-data.json) include each seed and its
observed checkpoints. The [manifest](manifest.json) records the input, code, and output
hashes and the rendering versions.

To rebuild, use Python 3.11 or newer and run these commands from the repository root.
Choose an unused output directory.

```bash
python -m pip install -r requirements-plots.txt
python -B scripts/plot_final_experiments.py --output runs/final-experiment-plots
```

The command verifies the archives before writing figures. It writes the manifest after
all exports and the plotted data are ready.
