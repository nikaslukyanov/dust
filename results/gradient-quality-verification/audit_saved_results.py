"""Independent arithmetic and provenance checks for the two archived quality ladders."""
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

root = Path(sys.argv[1])
archive = Path(__file__).resolve().parent
inventory = json.loads((archive / 'artifact-sha256.json').read_bytes())
manifest_bytes = (root / 'manifest.json').read_bytes()
manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
matches = [
    state for state in ('initialized', 'trained')
    if inventory[f'{state}/manifest.json'] == manifest_sha256
]
if len(matches) != 1:
    raise SystemExit('manifest.json must match exactly one archived ladder')
state = matches[0]
result_gzip = (root / 'result.json.gz').read_bytes()
launch_bytes = (root / 'launch.json').read_bytes()
for filename, content in [('result.json.gz', result_gzip), ('launch.json', launch_bytes)]:
    if hashlib.sha256(content).hexdigest() != inventory[f'{state}/{filename}']:
        raise SystemExit(f'{filename} does not match the archived {state} ladder')

result_bytes = gzip.decompress(result_gzip)
manifest = json.loads(manifest_bytes)
result = json.loads(result_bytes)
launch = json.loads(launch_bytes)
checked = 0

def close(actual, expected):
    global checked
    assert math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), (actual, expected)
    checked += 1


def quantile(values, fraction):
    values = sorted(values)
    position = fraction * (len(values) - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, list):
        for child in value:
            finite(child)

finite(result)
assert result['status'] == 'complete' and result['reason'] is None
assert result['model_state_sha256_after'] == manifest['model_state']['sha256']
assert manifest['source']['commit'] == launch['commit'] == '423db76f6d3d7ec4af9cd012ae340e819fb528e3'
assert manifest['source']['launch_sha256'] == hashlib.sha256(launch_bytes).hexdigest()
checkpoint = manifest['model_state']['checkpoint']
if state == 'trained':
    provenance = json.loads((archive / 'checkpoint-provenance.json').read_bytes())
    assert checkpoint['path'] == launch['plan']['checkpoint'] == provenance['checkpoint_path']
    assert checkpoint['sha256'] == provenance['checkpoint_sha256']
else:
    assert checkpoint is None and launch['plan']['checkpoint'] is None
assert len(manifest['source']['files']) == 20
for path, expected in manifest['source']['files'].items():
    content = subprocess.check_output(['git', 'show', f"{launch['commit']}:{path}"])
    assert hashlib.sha256(content).hexdigest() == expected, path
assert manifest['data']['files'] == {'train_1M.pt': 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d'}
assert manifest['data']['tensor_sha256'] == '1e204526b83e3fa1e27e5f0aa50f35129fff84b34bbfb7d2e4993acb6a3e8951'
assert manifest['data']['shape'] == [8, 2049] and manifest['data']['row_count'] == 8
assert manifest['runtime']['gpu'] == 'NVIDIA L40S' and manifest['runtime']['torch'] == '2.10.0+cu128'
quality = result['quality']
reference = quality['reference']
assert reference['precision'] == 'fp32' and reference['float32_matmul_precision'] == 'highest'
assert reference['valid_targets'] == 8 * 2048 and reference['autocast_enabled'] is False
assert reference['cuda_matmul_allow_tf32'] is False and reference['cudnn_allow_tf32'] is False
assert quality['timing']['warmup'] == 1
assert [row['population'] for row in quality['populations']] == [256, 1024, 4096, 16384]
compact = []
for row, planned in zip(quality['populations'], manifest['recipes']):
    assert row['status'] == 'complete' and row['recipe'] == planned['recipe']
    assert row['analytic_cost'] == planned['analytic_cost']
    samples = row['samples']
    assert [sample['seed'] for sample in samples] == [0, 1, 2]
    for sample in samples:
        assert len(sample['per_matrix']) == 58
        for metrics in sample['per_matrix'].values():
            if metrics['ref_norm']:
                close(metrics['rel_norm'], metrics['est_norm'] / metrics['ref_norm'])
            assert metrics['cosine'] is None or -1 <= metrics['cosine'] <= 1
        for name, metrics in sample['per_layer_type'].items():
            types = {'mlp_in', 'mlp_out'} if name == 'mlp' else {name}
            values = [v['cosine'] for v in sample['per_matrix'].values() if v['layer_type'] in types]
            defined = [v for v in values if v is not None]
            assert metrics['total_matrices'] == len(values) and metrics['defined_matrices'] == len(defined)
            if defined:
                close(metrics['cosine'], mean(defined))
            else:
                assert metrics['cosine'] is None
        memory = sample['cuda_memory']
        assert 0 < memory['resident_bytes'] <= memory['peak_allocated_bytes'] <= manifest['runtime']['gpu_memory_bytes']
    for field in ('per_matrix', 'per_layer_type', 'per_group'):
        for name, metrics in row['summary'][field].items():
            for metric, summary in metrics.items():
                values = [s[field][name][metric] for s in samples if s[field][name][metric] is not None]
                if values:
                    close(summary['mean'], mean(values))
                    close(summary['sample_sd'], stdev(values))
                else:
                    assert summary['mean'] is None and summary['sample_sd'] is None
                if 'n' in summary:
                    assert summary['n'] == len(values)
    for name, stats in row['matrix_statistics'].items():
        assert stats['seed_count'] == 3 and stats['coordinates'] > 0 and stats['empirical_bias_norm'] >= 0
        close(stats['standard_error_norm'] ** 2, stats['sample_variance_per_coordinate'] * stats['coordinates'] / 3)
    for channel, sample_key in [('host', 'host_ms'), ('gpu', 'cuda_event_ms')]:
        values = [s[sample_key] for s in samples]
        for label, fraction in [('median', .5), ('p10', .1), ('p90', .9)]:
            close(row['timing'][f'{channel}_{label}_ms'], quantile(values, fraction))
    compact.append(dict(population=row['population'], timing=row['timing'], per_layer_type=row['summary']['per_layer_type']))
for name, fit in quality['fit_by_layer_type'].items():
    points = [(row['population'], row['summary']['per_layer_type'][name]['cosine']['mean']) for row in quality['populations']]
    points = [(k, y) for k, y in points if y is not None]
    assert fit['populations'] == [k for k, y in points] and fit['cosines'] == [y for k, y in points]
    if fit['status'] == 'complete':
        assert 0 < fit['c_max'] <= 1 and fit['c'] >= 0
        close(fit['rmse'], math.sqrt(mean((fit['c_max'] / math.sqrt(1 + fit['c'] / k) - y) ** 2 for k, y in points)))
    elif fit['status'] == 'unidentifiable':
        close(fit['rmse'], math.sqrt(mean(y*y for k, y in points)))
    else:
        assert len(points) < 2
report = dict(status='pass', arithmetic_checks=checked, source_files=len(manifest['source']['files']),
              manifest_sha256=manifest_sha256,
              result_sha256=hashlib.sha256(result_bytes).hexdigest(),
              model_state=manifest['model_state'], populations=compact,
              limits=(
                  'Checks archived input and source identities and saved scalar arithmetic. '
                  'The archive lacks the raw gradient vectors and input tensors required to recompute '
                  'empirical bias vectors or reference gradients for either ladder. The separate CUDA audit '
                  'checks strict reference precision and restoration and no-grad/inference estimate '
                  'equivalence for initialized K=256 with five masked targets.'
              ))
(root / 'independent-audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
print(json.dumps({k:report[k] for k in ('status','arithmetic_checks','source_files','manifest_sha256','result_sha256')}))
