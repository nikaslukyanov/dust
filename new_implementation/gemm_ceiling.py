"""Measured GEMM throughput on this GPU for the matmul shapes one DUST update runs.

The roofline (roofline.py) places each matmul under two roofs: the card's nominal bf16 peak and its
memory bandwidth. Neither is measured. This times the same F.linear calls the model makes, alone, with
nothing else on the GPU, so the trace's matmul throughput can be compared with what the kernel can
actually reach for that shape instead of with a datasheet number.

For each shape [rows, in] x [in, out]: bf16 inputs and weights (what autocast feeds the kernel), the
weight cast excluded, ``repeats`` calls between two device syncs after a warm-up, best of ``rounds``.
Reported: TFLOP/s (2 rows in out per call), GB/s of operand traffic (inputs, weights and outputs once),
and the arithmetic intensity in FLOPs per byte. Two large square products give the card's practical
bf16 ceiling. Rows default to one perturbed pass at population 256: 2 draws x 8 sequences x 2,048.

Use: python new_implementation/gemm_ceiling.py --output OUT [--rows 32768]
"""
import argparse
import json
import time
from pathlib import Path

import torch

# (name, in, out): the Linear shapes of the 8-layer, 512-wide model, vocabulary 4,096.
MODEL_SHAPES = (('q / k / v / attn.c_proj', 512, 512), ('mlp.c_fc', 512, 2048), ('mlp.c_proj', 2048, 512),
                ('lm_head', 512, 4096), ('q, k and v as one matmul', 512, 1536))
SQUARE = (4096, 8192)


def measure(rows, n_in, n_out, device, dtype=torch.bfloat16, repeats=20, rounds=5):
    x = torch.randn(rows, n_in, device=device, dtype=dtype)
    w = torch.randn(n_out, n_in, device=device, dtype=dtype)
    for _ in range(3):
        torch.nn.functional.linear(x, w)
    best = float('inf')
    for _ in range(rounds):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            torch.nn.functional.linear(x, w)
        torch.cuda.synchronize(device)
        best = min(best, (time.perf_counter() - start) / repeats)
    flops = 2 * rows * n_in * n_out
    traffic = (rows * n_in + n_in * n_out + rows * n_out) * x.element_size()
    return dict(rows=rows, n_in=n_in, n_out=n_out, seconds=best, tflops=flops / best / 1e12,
                gb_per_s=traffic / best / 1e9, flops_per_byte=flops / traffic)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=int, nargs='+', default=[16384, 32768, 131072])
    parser.add_argument('--wandb', metavar='PROJECT')
    parser.add_argument('--wandb-entity')
    parser.add_argument('--wandb-group')
    parser.add_argument('--wandb-name')
    args = parser.parse_args(argv)
    device = torch.device('cuda')
    results = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, shapes=[])
    lines = [f"{results['gpu']}, torch {results['torch']}, bf16",
             f"{'matmul':28s} {'rows':>7s} {'in':>5s} {'out':>5s} {'TFLOP/s':>8s} {'GB/s':>7s} {'FLOP/byte':>9s}"]
    for name, n_in, n_out in MODEL_SHAPES:
        for rows in args.rows:
            found = dict(name=name, **measure(rows, n_in, n_out, device))
            results['shapes'].append(found)
            lines.append(f"{name:28s} {rows:7d} {n_in:5d} {n_out:5d} {found['tflops']:8.1f} {found['gb_per_s']:7.1f} "
                         f"{found['flops_per_byte']:9.0f}")
    for size in SQUARE:
        found = dict(name=f'square {size}', **measure(size, size, size, device, repeats=10))
        results['shapes'].append(found)
        lines.append(f"{found['name']:28s} {size:7d} {size:5d} {size:5d} {found['tflops']:8.1f} {found['gb_per_s']:7.1f} "
                     f"{found['flops_per_byte']:9.0f}")
    results['ceiling_tflops'] = max(s['tflops'] for s in results['shapes'])
    lines.append(f"practical bf16 ceiling: {results['ceiling_tflops']:.1f} TFLOP/s")
    print('\n'.join(lines), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'gemm_ceiling.json').write_text(json.dumps(results, indent=1))
    (args.output / 'gemm_ceiling.txt').write_text('\n'.join(lines) + '\n')
    if args.wandb:
        import wandb  # optional dependency
        run = wandb.init(project=args.wandb, entity=args.wandb_entity, group=args.wandb_group, name=args.wandb_name,
                         job_type='benchmark', dir=str(args.output), config=dict(gpu=results['gpu'], rows=args.rows))
        run.summary['ceiling_tflops'] = results['ceiling_tflops']
        for found in results['shapes']:
            run.summary[f"{found['name']} @ {found['rows']} rows/tflops"] = found['tflops']
        run.save(str(args.output / 'gemm_ceiling.txt'), base_path=str(args.output))
        run.finish()
    return results


if __name__ == '__main__':
    main()
