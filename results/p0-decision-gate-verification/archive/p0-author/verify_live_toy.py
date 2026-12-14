"""Run the P0 comparison entry points on two toy model states and two prepared batches."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import torch

ROOT = Path.cwd()
EVIDENCE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))

from gpu_diagnostics import TOY_CONFIG, diagnostic_plan, frozen_rows, make_model, model_state_hash, parse_args, sha256
from quality_protocol import quality_identity


def run(argv, *, expected=0):
    result = subprocess.run([sys.executable, *map(str, argv)], cwd=ROOT, text=True, capture_output=True,
                            check=False)
    if result.returncode != expected:
        raise RuntimeError(f'{shlex.join(result.args)}\n{result.stdout}\n{result.stderr}')
    return dict(argv=result.args, status=result.returncode, stdout=result.stdout, stderr=result.stderr)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


suffix = sys.argv[1] if len(sys.argv) > 1 else ''
stock_dir = EVIDENCE / f'p0-toy{suffix}'
work = EVIDENCE / f'live-toy-roster{suffix}'
work.mkdir()
stock = json.loads((stock_dir / 'manifest.json').read_text())
training = run(['baselines/backprop.py', '--toy', '--steps', 2, '--device', 'cpu', '--output', work / 'backprop'])
save(work / 'backprop-command.json', training)
checkpoint = work / 'backprop/best.pt'
torch.set_float32_matmul_precision('high')
checkpoints = {}
commands = []
roster = []
case_names = ('stock', 'stock_replay_a', 'stock_replay_b')
for point in ('init', 'trained'):
    model = make_model(TOY_CONFIG, torch.device('cpu'), 42).eval()
    model_checkpoint = None
    if point == 'trained':
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model_checkpoint = dict(path=str(checkpoint), sha256=sha256(checkpoint))
    state = dict(sha256=model_state_hash(model), model_seed=42, checkpoint=model_checkpoint)
    batches = {}
    for batch, offset in (('a', 16), ('b', 24)):
        for case in case_names:
            directory = f'{point}-{batch}-{case}'
            arguments = ['quality', '--toy', '--scales', '1', '--seeds', '0', '1', '2',
                         '--batch-offset', str(offset), '--output', str(work / directory)]
            if point == 'trained':
                arguments.extend(['--checkpoint', str(checkpoint)])
            args = parse_args(arguments)
            plan = diagnostic_plan(args)
            _, data = frozen_rows(args, plan)
            manifest = dict(**plan, source=stock['source'], runtime=stock['runtime'], data=data, model_state=state)
            identity = quality_identity(manifest)
            batches[batch] = identity['batch']
            roster.append(dict(case=case, checkpoint=point, batch=batch, directory=directory))
            commands.append(['scripts/gpu_diagnostics.py', *arguments])
    checkpoints[point] = dict(identity=identity['checkpoint'], batches=batches, histories={})
protocol = dict(
    schema_version=1, common=identity['common'], cases={name: dict(kind='stock') for name in case_names},
    controls=list(case_names[:2]), treatment=case_names[-1], seeds=[0, 1, 2],
    primary=dict(scope='per_matrix', metric='relative_squared_error', minimum_improvement=0.0,
                 groups=[f'transformer.h.{layer}.mlp.c_fc.weight' for layer in range(4)]),
    ci='student-t-95', max_cuda_cost_ratio=1.05,
    training=dict(gpu_time_cap_seconds=60, validation_margin=0.01), checkpoints=checkpoints,
    reserved_batches=dict(calibration=[dict(first_row=0, row_count=8)], controller_history=[]),
)
protocol_path, roster_path = work / 'protocol.json', work / 'roster.json'
save(protocol_path, protocol)
save(roster_path, roster)
lock_sha = sha256(protocol_path)
(work / 'protocol.sha256').write_text(lock_sha + '  protocol.json\n')
with ThreadPoolExecutor(max_workers=3) as executor:
    logs = list(executor.map(run, commands))
save(work / 'diagnostic-commands.json', logs)
comparison = ['scripts/compare_quality.py', '--protocol', protocol_path, '--protocol-sha256', lock_sha,
              '--roster', roster_path, '--output', work / 'comparison.json']
save(work / 'comparison-command.json', run(comparison))
report = json.loads((work / 'comparison.json').read_text())
assert report['decision'] == 'inconclusive'
assert len(report['artifacts']) == 12
assert all(row['improvement']['ci95'] == [0, 0] and row['cuda_cost_ratio'] is None
           for row in report['comparisons'])
print(f"Verified {len(logs)} live artifacts and {len(report['comparisons'])} paired comparisons.")
print('Exact-zero quality deltas for stock replays. CPU CUDA cost remains null.')

baseline = EVIDENCE.parent / 'evidence/stock-toy'
old_manifest = json.loads((baseline / 'manifest.json').read_text())
old_samples = json.loads((baseline / 'result.json').read_text())['quality']['populations'][0]['samples']
new_samples = json.loads((stock_dir / 'result.json').read_text())['quality']['populations'][0]['samples']
assert stock['data']['tensor_sha256'] == old_manifest['data']['tensor_sha256']
assert stock['model_state']['sha256'] == old_manifest['model_state']['sha256']
for old, new in zip(old_samples, new_samples, strict=True):
    assert old['seed'] == new['seed'] and old['clean_loss'] == new['clean_loss']
    for name, matrix in old['per_matrix'].items():
        for field in ('cosine', 'rel_norm', 'ref_norm', 'est_norm'):
            before, after = matrix[field], new['per_matrix'][name][field]
            assert before == after or math.isclose(before, after, rel_tol=1e-12, abs_tol=1e-12)
print('Stock offset-zero batch, model, seed losses, and matrix metrics match the base.')

dry_path = work / 'dry-launch'
dry = run(['scripts/launch_diagnostics.py', 'quality', '--batch-offset', 80, '--populations', 256,
           '--seeds', 0, 1, 2, '--dry-run', '--output', dry_path])
assert not dry_path.exists() and dry['stdout'].count('--batch-offset 80') == 2
save(work / 'launcher-dry-run.json', dry)
print('Launcher dry-run propagated the offset and left no output directory.')
