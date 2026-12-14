"""E2: where is bf16 rounding the reward's noise floor? (BC_GPU_PLAN.md, C2)

Multiplexing several perturbations into one forward pass only beats separate passes when the reward's
noise does not come from the perturbations themselves (Fellgett's multiplex advantage). In DUST the one
such source is the number format: a draw's reward is a small difference of two bf16 forward passes, and
bf16 keeps about 3 significant digits (Lecture 9: relative step 2^-8 ~ 0.004-0.008). Deep layers, where a
sigma-0.2 jitter moves the loss least, and trained weights, where the loss is flatter, are where that
rounding should matter.

For each block and draw group (writers, hidden, hub) this runs the same jitter twice from the cached
suffix: once under bf16 autocast, the way DUST runs, and once in fp32 with the embeddings widened and
TF32 off. It reports, per group,

    floor = std(r_bf16 - r_fp32) / std(r_fp32)

over draws and tokens, where r is the per-token reward (clean loss minus perturbed loss) and each
precision uses its own clean pass. floor << 1: the reward is resolved and coding cannot help; floor
near or above 1: rounding is the noise, so code those layers (C at the highest rate that passes E1) or
rerun their short suffixes in fp32.

    python new_implementation/noise_floor.py --toy --output runs/noise-floor-toy.json
    python new_implementation/noise_floor.py --data-dir data --checkpoint best.pt --output noise.json
"""
import argparse
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'new_implementation')]

from dust import DUST, load_sequences, make_model, recipe  # noqa: E402
from model import GPTConfig  # noqa: E402

GROUPS = {
    'writers': ('attn.c_proj', 'mlp.c_proj'),
    'hidden': ('mlp.c_fc',),
    'hub': ('o@',),
}


def sites(group, layer):
    return [f'o@{layer}' if s == 'o@' else f'transformer.h.{layer}.{s}' for s in GROUPS[group]]


class Precision:
    """One copy of the model with DUST's hooks, run either in bf16 autocast or in strict fp32."""

    def __init__(self, model, settings, bf16):
        device = next(model.parameters()).device
        self.bf16, self.model = bf16, model
        self.estimator = DUST(model, settings)
        self.estimator.dtype = torch.bfloat16 if bf16 else torch.float32
        context = (lambda: torch.autocast(device.type, dtype=torch.bfloat16)) if bf16 else nullcontext
        self.estimator.autocast = context

    def capture(self, x, y):
        with self.matmul():
            self.estimator.capture(x, y)

    def matmul(self):
        if self.bf16:
            return nullcontext()
        return strict_fp32()

    def rewards(self, group, layer, fields, sigma):
        """Per-token rewards [draws, b, t] for the given noise fields (one per site, fp32)."""
        estimator = self.estimator
        names = sites(group, layer)
        out = []
        with self.matmul():
            for field in fields:
                estimator.jitter = {s: sigma * field[s].to(estimator.dtype) for s in names}
                try:
                    perturbed = estimator.losses(estimator.x, estimator.y, estimator._resume(layer, names, 1))
                finally:
                    estimator.jitter = {}
                out.append((estimator.clean_loss - perturbed).float())
        return torch.stack(out)

    def close(self):
        self.estimator.close()


class strict_fp32:
    def __enter__(self):
        self.saved = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False

    def __exit__(self, *exc):
        torch.set_float32_matmul_precision(self.saved[0])
        torch.backends.cudnn.allow_tf32 = self.saved[1]


@torch.no_grad()
def noise_floor(model, settings, x, y, draws=8, seed=0, layers=None, bf16=True):
    """{group: {layer: dict(floor, reward_std, rounding_std)}} for one model state and batch.

    bf16=False runs both sides in fp32: the negative control, whose floor is zero."""
    n_layer = model.config.n_layer
    layers = range(n_layer) if layers is None else layers
    wide = copy.deepcopy(model).float()  # before any hooks are registered: deepcopy would copy them
    runs = [Precision(model, settings, bf16=bf16), Precision(wide, settings, bf16=False)]
    try:
        for run in runs:
            run.capture(x, y)
        generator = torch.Generator(x.device).manual_seed(seed)
        width = lambda s: model.config.n_embd if s.startswith('o@') else runs[1].estimator.outputs[s].shape[-1]
        result = {}
        for group in GROUPS:
            for layer in layers:
                sigma = 0.2 if group != 'hub' or layer < n_layer // 2 else 0.4
                fields = [{s: torch.randn(*x.shape, width(s), generator=generator, device=x.device)
                           for s in sites(group, layer)} for _ in range(draws)]
                low, high = (run.rewards(group, layer, fields, sigma) for run in runs)
                valid = (y != -1).unsqueeze(0).expand_as(high)
                rounding, reference = (low - high)[valid], high[valid]
                result.setdefault(group, {})[layer] = dict(
                    floor=(rounding.std() / reference.std()).item(),
                    reward_std=reference.std().item(),
                    rounding_std=rounding.std().item(),
                    clean_loss_gap=(runs[0].estimator.clean_loss - runs[1].estimator.clean_loss).abs().mean().item(),
                    sigma=sigma,
                )
        return result
    finally:
        for run in runs:
            run.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--toy', action='store_true', help='Tiny model and synthetic batch, on the CPU.')
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--checkpoint', type=Path, action='append', default=[],
                        help='Model state dict (best.pt). Repeat for several; the initialization is always included.')
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42, help='Model initialization seed.')
    args = parser.parse_args(argv)

    if args.toy:
        from toy import TOY_CONFIG, toy_recipe, toy_sequences
        config, settings, device = TOY_CONFIG, toy_recipe(), torch.device('cpu')
        rows = toy_sequences(4, seed=1)
    else:
        if not torch.cuda.is_available():
            parser.error('The FineWeb diagnostic needs CUDA (use --toy on a CPU)')
        config, settings, device = GPTConfig(), recipe('1M', 256), torch.device('cuda')
        rows = load_sequences(args.data_dir / 'train_1M.pt', 8)
    x, y = rows[:, :-1].contiguous().to(device), rows[:, 1:].contiguous().to(device)
    states = {'initialized': None, **{str(path): path for path in args.checkpoint}}
    report = dict(draws=args.draws, batch=list(x.shape), device=str(device), torch=torch.__version__, states={})
    for name, path in states.items():
        model = make_model(config, device, args.seed)
        if path is not None:
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        report['states'][name] = noise_floor(model, settings, x, y, draws=args.draws)
        for group, by_layer in report['states'][name].items():
            floors = ' '.join(f'{layer}:{row["floor"]:.3f}' for layer, row in by_layer.items())
            print(f'{name} {group}: floor by layer {floors}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
