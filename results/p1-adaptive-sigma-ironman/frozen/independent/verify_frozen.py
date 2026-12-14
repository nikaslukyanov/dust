"""Independently recompute the sealed P1 frozen gate and audit its provenance."""
import argparse
import ast
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import sys

NATIVE_COMMIT = '0fbdb2694367eb5e3341922e46157183173435f0'
NATIVE_DRAFT = '09f6f93b182aa02cd2e469201e9101daac26cdddf9f92a0df5a655b086df740c'
CPU_COMMIT = '87f9a8be04e7c41f82bd9b9dc1230da34937ffe3'
CPU_DRAFT = '0f912e4da0f33afab5809eb98e5ddeeb1389faf9764fa5890af5efc3542ba7c9'
ARMS = ('stock', 'fixed', 'adaptive')
FIXED_ORDER = ('0.2', '0.1', '0.4')
# NIST EDA Handbook student-t table, column 0.975, precision declared by the protocol.
T_975 = {3: 4.303, 4: 3.182, 5: 2.776}
WARMUP_SCOPE = 'once per case, checkpoint, and batch before retained estimates'


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f'{path}: duplicate JSON key {key}')
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError(f'{path}: nonfinite JSON value {value}')

    def real(value):
        result = float(value)
        return result if math.isfinite(result) else nonfinite(value)

    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=nonfinite, parse_float=real)


def digest(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def git_file(source, commit, path):
    return subprocess.check_output(['git', '-C', str(source), 'show', f'{commit}:{path}'])


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare_report(expected, actual, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), f'{label}: fields differ')
        for key in expected:
            compare_report(expected[key], actual[key], f'{label}.{key}')
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), f'{label}: length differs')
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            compare_report(left, right, f'{label}[{index}]')
    elif isinstance(expected, float):
        require(type(actual) in (int, float) and math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12),
                f'{label}: expected {expected}, got {actual}')
    else:
        require(expected == actual and type(expected) is type(actual), f'{label}: expected {expected}, got {actual}')


def finite(value, label, *, positive=False):
    require(type(value) in (int, float) and math.isfinite(value), f'{label}: expected a finite number')
    require(value > 0 if positive else value >= 0, f'{label}: expected a {"positive" if positive else "nonnegative"} number')
    return value


def matrix_error(sample, group):
    row = sample['per_matrix'][group]
    sse = finite(row['squared_error'], f'{group}.squared_error')
    norm = finite(row['ref_norm'], f'{group}.ref_norm', positive=True)
    derived = sse / norm**2
    compare_report(float(derived), row['relative_squared_error'], f'{group}.relative_squared_error')
    if 'coordinates' in row:
        compare_report(float(sse / row['coordinates']), row['mse'], f'{group}.mse')
    return derived


def interval(values):
    n = len(values)
    require(n in T_975, 'Expected three to five independent seeds')
    center, spread = mean(values), stdev(values)
    radius = T_975[n] * spread / math.sqrt(n)
    return dict(n=n, mean=center, sample_sd=spread, ci95=[center - radius, center + radius])


def select_controls(scores, groups, rules):
    fixed = [float(min(FIXED_ORDER, key=lambda arm: scores[arm][group])) for group in groups]
    rule = min(rules, key=lambda arm: mean(scores[arm][group] for group in groups))
    return fixed, rule


def build_comparisons(cells, points, seeds, groups, *, native, quality_minimum, cost_maximum):
    require(len(seeds) in T_975 and len(seeds) == len(set(seeds)), 'Expected three to five distinct seeds')
    expected = {(point, batch, arm) for point, batches in points.items() for batch, arm in product(batches, ARMS)}
    samples = {}
    for point, batch, arm, rows in cells:
        key = point, batch, arm
        require(key in expected, f'Unexpected point/batch/arm {key}')
        require(key not in samples, f'Duplicate point/batch/arm {key}')
        require([row['seed'] for row in rows] == seeds, f'Perturbation seed roster differs for {key}')
        samples[key] = {}
        for row in rows:
            host = finite(row['host_ms'], f'{key}.host_ms', positive=True)
            cuda = row['cuda_event_ms']
            if native:
                finite(cuda, f'{key}.cuda_event_ms', positive=True)
            else:
                require(cuda is None, f'{key}: CPU CUDA time must be null')
            samples[key][row['seed']] = dict(quality=mean(matrix_error(row, group) for group in groups),
                                             host_ms=host, cuda_event_ms=cuda)
    require(samples.keys() == expected, f'Missing point/batch/arm {sorted(expected - samples.keys())}')

    comparisons = []
    for point, batches in points.items():
        for control in ARMS[:2]:
            paired = []
            for seed in seeds:
                measurements = {}
                host_left, host_right, cuda_left, cuda_right = [], [], [], []
                for batch in batches:
                    left = samples[point, batch, control][seed]
                    right = samples[point, batch, 'adaptive'][seed]
                    host_left.append(left['host_ms'])
                    host_right.append(right['host_ms'])
                    if native:
                        cuda_left.append(left['cuda_event_ms'])
                        cuda_right.append(right['cuda_event_ms'])
                    measurements[batch] = dict(
                        improvement=left['quality'] - right['quality'],
                        host_cost_ratio=right['host_ms'] / left['host_ms'],
                        cuda_cost_ratio=right['cuda_event_ms'] / left['cuda_event_ms'] if native else None,
                        control=left, treatment=right,
                    )
                paired.append(dict(
                    seed=seed, batches=measurements, improvement=mean(x['improvement'] for x in measurements.values()),
                    host_cost_ratio=sum(host_right) / sum(host_left),
                    cuda_cost_ratio=sum(cuda_right) / sum(cuda_left) if native else None,
                ))
            quality = interval([row['improvement'] for row in paired])
            cost = interval([row['cuda_cost_ratio'] for row in paired]) if native else None
            decision = 'inconclusive'
            if cost is not None:
                low, high = quality['ci95']
                cost_low, cost_high = cost['ci95']
                if low > quality_minimum and cost_high <= cost_maximum:
                    decision = 'pass'
                elif high <= quality_minimum or cost_low > cost_maximum:
                    decision = 'fail'
            comparisons.append(dict(checkpoint=point, control=control, treatment='adaptive', decision=decision,
                                    improvement=quality, cuda_cost_ratio=cost, paired_by_seed=paired))
    decisions = {row['decision'] for row in comparisons}
    verdict = 'fail' if 'fail' in decisions else 'pass' if decisions == {'pass'} else 'inconclusive'
    return comparisons, verdict


def expected_budget(spec, model, analytic, work):
    layers, width, length, batch, vocab = (model[key] for key in
        ('n_layer', 'n_embd', 'sequence_len', 'batch_size', 'vocab_size'))
    kv = model['n_kv_head'] * (width // model['n_head'])
    pattern = model['window_pattern']
    tokens = length * batch
    head = 2 * tokens * width * (64 * ((vocab + 63) // 64))
    direct = ('writers', 'hidden', 'hubs')
    all_layers = list(range(layers))
    local_layers = {key: all_layers[(layers - 1) % 2::2] if key in ('gate', 've') else all_layers
                    for key in spec['local']}
    draws = {key: sum(spec[key]) for key in direct}
    draws.update({key: len(active) * spec['local'][key] for key, active in local_layers.items()})
    draws.update(embedding=spec['embedding'], head=spec['head'], scalars=8)
    population = sum(draws[key] for key in (*direct, 'embedding'))
    expected_work = dict(total_draws=sum(draws.values()), loss_forward_calls=17 + population // spec['nrep'],
                         full_loss_forward_calls=17 + draws['embedding'] // spec['nrep'],
                         extra_treatment_forward_calls=0)
    compare_report(expected_work, work, 'estimator_work')
    compare_report(draws, analytic['draws'], 'draw allocation')
    for key, value in dict(total_draws=sum(draws.values()), population_K=population,
                           direct_forwards=population, batch=batch, world=1, suffix=True, count='needed').items():
        compare_report(value, analytic[key], f'analytic_cost.{key}')
    totals = {}
    for count in ('needed', 'executed'):
        keys = []
        for layer in all_layers:
            window = length if layer == layers - 1 or pattern[layer % len(pattern)] == 'L' else length // 2
            keys.append(length**2 if count == 'executed'
                        else sum(min(query, window) + 1 for query in range(length)))
        attention = [4 * pairs * batch * width for pairs in keys]
        dense = 2 * tokens * width * (10 * width + 2 * kv)
        blocks = [dense + cost for cost in attention]
        clean = head + sum(blocks)
        flops = {key: sum(n * (head + sum(blocks[i:])) for i, n in enumerate(spec[key])) for key in direct}
        flops.update({key: (spec['local'][key] + 1) * sum(attention[i] for i in active)
                      for key, active in local_layers.items()})
        # Slab count 256 / padded vocab cancels the padded width in the head FLOPs.
        flops.update(embedding=draws['embedding'] * clean, head=draws['head'] * 2 * tokens * width * 256,
                     scalars=16 * clean)
        total = clean + sum(flops.values())
        suffix = '' if count == 'needed' else '_executed'
        compare_report(float(total), analytic[f'flops_total{suffix}'], f'analytic_cost.flops_total{suffix}')
        compare_report(float(clean), analytic[f'flops_clean_forward{suffix}'], f'analytic_cost.flops_clean_forward{suffix}')
        compare_report(total / clean, analytic[f'forward_equivalents{suffix}'], f'analytic_cost.forward_equivalents{suffix}')
        if count == 'needed':
            compare_report({key: float(value) for key, value in flops.items()}, analytic['flops_per_group'], 'group FLOPs')
        totals[count] = total
    return dict(**expected_work, flops_needed=totals['needed'], flops_executed=totals['executed'])


def source_reader(source, root):
    # Run only the public scalar reader for integrity. The recomputation below receives raw JSON.
    before = digest(root / 'summary.json')
    proc = subprocess.run([sys.executable, '-B', str(source / 'scripts/sigma_experiment.py'),
                           'summarize', '--output', str(root)], cwd=source, capture_output=True, text=True)
    require(proc.returncode == 0, f'Public integrity reader failed: {proc.stdout}{proc.stderr}')
    require(before == digest(root / 'summary.json'), 'Public integrity reader changed the stored summary')
    return proc.stdout.strip()


def check_native_inputs(args, source, draft, common):
    import torch

    launch, release = (read(path) for path in (args.launch, args.release_launch))
    gpu = draft['expected_gpu']
    uuid = launch['gpu_uuid']
    assert launch['host'] == 'ironman' and launch['source_commit'] == release['commit'] == NATIVE_COMMIT
    assert release['expected_gpu'] == gpu and release['gpu_uuid'] == uuid
    assert f'{uuid}, {gpu},' in launch['preflight']
    assert launch['script_sha256'] == digest(args.runner)
    runner = args.runner.read_text()
    assert 'env -u CUBLAS_WORKSPACE_CONFIG' in runner and f'CUDA_VISIBLE_DEVICES={uuid}' in runner
    assert f'--draft-sha256 {NATIVE_DRAFT}' in runner
    runtime = common['runtime']
    assert (common['mode'], common['expected_gpu'], runtime['gpu'], runtime['device']) == ('cuda', gpu, gpu, 'cuda:0')
    assert (runtime['gpus'], runtime['compute_capability'], runtime['system']) == (1, [8, 6], 'Linux')
    assert runtime['bf16_supported'] is True and runtime['deterministic_algorithms'] is False
    assert (runtime['torch'], runtime['cuda'], runtime['float32_matmul_precision']) == ('2.10.0+cu128', '12.8', 'high')
    assert runtime['gpu_memory_bytes'] > 23 * 1024**3

    token_identity = read(source / 'results/p1-adaptive-sigma-native/verification/independent/token-identities.json')
    expected_train = draft['data_file_sha256']
    assert digest(args.train_data) == token_identity['data_file_sha256'] == expected_train
    data = read(args.data_manifest)
    assert data['files'][draft['data_file']]['sha256'] == expected_train
    assert common['data'] == dict(manifest_sha256=digest(args.data_manifest),
                                  tokenizer_sha256=digest(source / 'tokenizer/tokenizer.json'),
                                  files={draft['data_file']: expected_train}, source=draft['data_file'])
    assert data['tokenizer_sha256'] == common['data']['tokenizer_sha256']
    rows = torch.load(args.train_data, map_location='cpu', weights_only=True)
    if isinstance(rows, dict):
        rows = torch.cat([chunk.reshape(rows['batch_size'], rows['sequence_size'])[:count]
                          for chunk, count in zip(rows['chunks'], rows['valid_counts'], strict=True)])
    offsets = [offset for role in ('stock_reproduction', 'calibration', 'development_history', 'history', 'evaluation')
               for offset in draft[f'{role}_offsets']]
    batches = {}
    for offset in offsets:
        row = rows[offset:offset + draft['batch_size']].long()
        x, y = row[:, :-1].contiguous(), row[:, 1:].contiguous()
        observed = dict(first_row=offset, row_count=len(row), shape=list(row.shape), dtype=str(row.dtype),
                        valid_targets=int((y >= 0).sum()), tensor_sha256=sha256(row.numpy()).hexdigest(),
                        input_target_sha256=sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest())
        compare_report(token_identity['batches'][str(offset)], observed, f'train rows {offset}')
        batches[offset] = observed

    prior_1m = read(source / 'results/gradient-quality-verification/checkpoint-provenance.json')
    prior_10m = read(source / 'results/quality-10m-verification/evidence/checkpoint-audit/receipt.json')
    assert (prior_1m['seed'], prior_1m['method'], prior_1m['best_step']) == (42, 'backprop', 61)
    audited = prior_10m['verified_case']
    assert prior_10m['status'] == 'pass' and prior_10m['scope'] == 'single-backprop-checkpoint-provenance'
    assert (audited['seed'], audited['case'], audited['updates'], audited['best_step']) == (43, 'backprop', 610, 610)
    assert prior_1m['checkpoint_sha256'] == draft['checkpoint_1m_sha256']
    assert audited['checksums']['best.pt'] == draft['checkpoint_10m_sha256']
    models = {}
    for label, path, key in (
        ('seed42-1M-backprop', args.calibration_checkpoint, 'checkpoint_1m_sha256'),
        ('seed43-10M-backprop', args.evaluation_checkpoint, 'checkpoint_10m_sha256'),
    ):
        assert digest(path) == draft[key], f'{path}: checkpoint bytes changed'
        state = torch.load(path, map_location='cpu', weights_only=True)
        checksum = sha256()
        for name, tensor in sorted(state.items()):
            checksum.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            checksum.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())
        models[label] = checksum.hexdigest()
    assert models['seed43-10M-backprop'] == read(
        source / 'results/quality-10m-verification/evidence/manifest.json')['model_state']['sha256']
    return launch, uuid, batches, models


def check_sigma(blocks, treatment, draws, valid, prior, step, candidates):
    result = []
    for index, (block, count, (scale, ema)) in enumerate(zip(blocks, draws, prior, strict=True)):
        assert (block['block'], block['draws'], block['used_sigma'], block['prior_ema']) == (index, count, scale, ema)
        if treatment['kind'] == 'fixed':
            assert (block['zero_count'], block['valid_count'], block['ema'], block['next_sigma']) == (None, None, None, scale)
        else:
            zero = block['zero_count']
            assert type(zero) is int and block['valid_count'] == valid * count and 0 <= zero <= valid * count
            if valid * count >= treatment['minimum_valid_observations']:
                fraction = zero / (valid * count)
                decay = treatment['decay']
                ema = fraction if ema is None else decay * ema + (1 - decay) * fraction
                if step % treatment['update_interval'] == 0:
                    shift = int(ema > treatment['high']) - int(ema < treatment['low'])
                    scale = candidates[min(len(candidates) - 1, max(0, candidates.index(scale) + shift))]
            compare_report(ema, block['ema'], 'EMA')
            assert block['next_sigma'] == scale
        result.append((scale, ema))
    return result


def check_attempt(path, receipt_digest=None):
    receipt = path / 'complete.json'
    if receipt_digest is not None:
        assert digest(receipt) == receipt_digest, receipt
    members = read(receipt)
    require('start.json' in members and len(members) >= 3, f'{receipt}: incomplete receipt')
    for name, expected in members.items():
        member = path / name
        assert member.resolve().is_relative_to(path.resolve()) and digest(member) == expected, member


def timing_total(rows, native):
    result = {'estimates': len(rows)}
    for field in ('host_ms', 'cuda_event_ms'):
        values = [row[field] for row in rows]
        if field == 'cuda_event_ms' and not native:
            assert all(value is None for value in values)
            result[field] = None
        else:
            result[field] = sum(finite(value, field, positive=True) for value in values)
    return result


def warmup_observations(path, cases, seeds, native, *, complete=True):
    observed = read(path / 'warmups.json') if (path / 'warmups.json').exists() else []
    order = [row['case'] for row in observed]
    assert order == list(cases)[:len(order)] and (not complete or len(order) == len(cases))
    output = []
    for row in observed:
        assert row['seed'] == seeds[0] and len(row['host_ms']) == 1
        assert len(row['cuda_event_ms']) == int(native)
        output.append(dict(host_ms=row['host_ms'][0], cuda_event_ms=row['cuda_event_ms'][0] if native else None))
    return output


def audit(args):
    source, root = args.source.resolve(), args.run.resolve()
    public = source_reader(source, root)
    native = not args.cpu_archive
    commit, draft_name, draft_sha = ((NATIVE_COMMIT, 'p1-protocol-ironman.json', NATIVE_DRAFT) if native
                                     else (CPU_COMMIT, 'p1-protocol-draft.json', CPU_DRAFT))
    draft_bytes = git_file(source, commit, f'tasks/{draft_name}')
    assert sha256(draft_bytes).hexdigest() == draft_sha
    draft = json.loads(draft_bytes)
    experiment, selection, protocol, summary, roster = (
        read(root / f'{name}.json') for name in ('experiment', 'selection', 'protocol', 'summary', 'roster')
    )
    common, gate = protocol['common'], draft['frozen_gate']
    config, execution = common['config'], common['execution']
    assert experiment['toy'] is not native and experiment['draft_sha256'] == draft_sha
    assert common['source'] == experiment['source'] and common['source']['commit'] == commit
    inventory = common['source']['files']
    assert len(inventory) == (34 if native else 33)
    assert {'scripts/sigma_experiment.py', 'scripts/gpu_diagnostics.py',
            'new_implementation/sigma_control.py', 'new_implementation/quality_protocol.py'} <= inventory.keys()
    for name, expected in inventory.items():
        assert sha256(git_file(source, commit, name)).hexdigest() == expected, name
        if native:
            assert digest(source / name) == expected, f'Local native source differs: {name}'
    assert experiment['runtime'] == common['runtime']
    assert execution['precision'] == ('bf16' if native else 'fp32')
    assert execution['inference_mode'] is True and execution['fast'] is False
    assert execution['estimator'] == dict(world=1, suffix=True, multiplex=None, antithetic=False, local_horizon=0)
    assert execution['reference'] == dict(precision='fp32', float32_matmul_precision='highest', chunk=1)
    assert protocol['experiment_sha256'] == selection['experiment_sha256'] == digest(root / 'experiment.json')
    assert protocol['selection_sha256'] == digest(root / 'selection.json')
    assert protocol['cases'] == selection['cases'] and list(protocol['cases']) == list(ARMS)
    assert summary['protocol_sha256'] == digest(root / 'protocol.json') == read(root / 'protocol-lock.json')['protocol_sha256']
    assert summary['roster_sha256'] == digest(root / 'roster.json')

    seeds = draft['evaluation_perturbation_seeds']
    blocks = 8 if native else 4
    groups = [f'transformer.h.{i}.mlp.c_fc.weight' for i in range(blocks)]
    assert config['n_layer'] == blocks and config['batch_size'] == draft['batch_size'] == 8
    assert protocol['primary'] == dict(scope='per_matrix', metric='relative_squared_error', groups=groups,
                                      minimum_improvement=gate['minimum_improvement'])
    assert protocol['ci'] == 'student-t-95' and len(seeds) == 5 and protocol['seeds'] == seeds
    assert protocol['controls'] == list(ARMS[:2]) and protocol['treatment'] == ARMS[-1]
    assert protocol['max_cuda_cost_ratio'] == gate['maximum_cuda_cost_ratio'] == 1.05
    assert protocol['warmup'] == dict(scope=WARMUP_SCOPE, estimates_per_case=1) and experiment['warmup'] == 1
    assert protocol['training'] == dict(gpu_time_cap_seconds=draft['training_cuda_seconds_cap'],
                                        validation_margin=draft['training_validation_noninferiority_margin'],
                                        seeds=draft['training_seeds'])
    reserved = ('stock_reproduction', 'calibration', 'development_history')
    row_roles = [draft[f'{key}_offsets'] for key in (*reserved, 'history', 'evaluation')]
    rows = [row for offsets in row_roles for offset in offsets for row in range(offset, offset + config['batch_size'])]
    assert len(set(rows)) == len(rows)
    seed_roster = [0, 1, 2] + [seed for key in ('calibration_perturbation', 'development_history', 'history',
                                               'evaluation_perturbation') for seed in draft[f'{key}_seeds']]
    assert len(set(seed_roster)) == len(seed_roster)
    assert protocol['reserved_batches']['calibration'] == [
        dict(first_row=offset, row_count=config['batch_size']) for key in reserved for offset in draft[f'{key}_offsets']]
    assert [batch['first_row'] for batch in protocol['reserved_batches']['controller_history']] == draft['history_offsets']
    point_batches = {point: [f'rows-{offset}' for offset in draft['evaluation_offsets']]
                     for point in draft['evaluation_checkpoints']}
    assert set(protocol['checkpoints']) == point_batches.keys()
    for label, batches in point_batches.items():
        assert list(protocol['checkpoints'][label]['batches']) == batches

    expected_weights, known_batches, seen_batches = {}, {}, {}
    if native:
        launch, uuid, known_batches, expected_weights = check_native_inputs(args, source, draft, common)
        assert experiment['checkpoints'] == dict(zip(
            ['seed42-initialization', 'seed42-1M-backprop', 'seed43-10M-backprop'],
            [None, draft['checkpoint_1m_sha256'], draft['checkpoint_10m_sha256']], strict=True))
    else:
        assert common['mode'] == 'cpu-toy' and common['runtime']['device'] == 'cpu'
    bound_checkpoints = {}
    budget_by_point = {}
    case_samples, checked_histories = {}, {}

    def check_batch(batch, offset):
        shape = [config['batch_size'], config['sequence_len'] + 1]
        assert (batch['first_row'], batch['row_count'], batch['shape'], batch['dtype']) == (offset, shape[0], shape, 'torch.int64')
        identity = {key: batch[key] for key in ('tensor_sha256', 'input_target_sha256')}
        assert identity == seen_batches.setdefault(offset, identity), f'Inconsistent batch hashes at row {offset}'
        if native:
            assert all(known_batches[offset][key] == value for key, value in identity.items())
            return known_batches[offset]['valid_targets']
        return config['batch_size'] * config['sequence_len']

    def check_checkpoint(identity, point):
        checkpoint_sha = experiment['checkpoints'][point]
        assert identity['checkpoint_sha256'] == checkpoint_sha
        assert identity['model_seed'] == (43 if point.startswith('seed43') else 42)
        if point in expected_weights:
            assert identity['model_sha256'] == expected_weights[point], f'{point}: loaded weights hash differs'
        assert bound_checkpoints.setdefault(point, identity) == identity, f'{point}: inconsistent model or recipe'
        options = identity['options']
        assert options == (dict(populations=[256], reference_chunk=1, warmup=1,
                                **({'recipe_tokens': '10M'} if point.startswith('seed43') else {}))
                           if native else dict(scales=[1], reference_chunk=1, warmup=1))
        workload = identity['recipe']
        if native:
            writer = [38, 32, 16, 10, 6, 4, 2, 2]
            expected = dict(writers=writer, hidden=writer, hubs=[6, 6, 4, 2, 2, 2, 2, 2],
                            embedding=10, head=1024, local=dict(q=2, v=20, gate=6, k=12, ve=8),
                            nrep=2, lr=0.175 if point.startswith('seed43') else 0.25, momentum=0.95, gamma=0.98)
            assert workload['population'] == 256 and workload['recipe'] == expected
        return workload

    def check_case(path, point, offset, case_seeds, treatment, history=None):
        manifest, result = (read(path / f'{name}.json') for name in ('manifest', 'result'))
        assert read(path / 'receipt.json') == dict(schema_version=1, manifest_sha256=digest(path / 'manifest.json'),
                                                  result_sha256=digest(path / 'result.json'))
        assert result['manifest_sha256'] == digest(path / 'manifest.json')
        state = manifest['model_state']
        assert manifest['mode'] == common['mode']
        assert {k: manifest['source'][k] for k in ('commit', 'files')} == common['source']
        assert result['source_after'] == manifest['source'] and result['model_state_sha256_after'] == state['sha256']
        assert result['status'] == 'complete' and manifest['config'] == config
        assert {k: manifest['runtime'][k] for k in common['runtime']} == common['runtime']
        assert {k: manifest['data'][k] for k in common['data']} == common['data']
        assert manifest['execution'] == execution | dict(treatment=treatment, perturbation_rng=(
            execution['perturbation_rng'] | dict(warmup_seed=case_seeds[0])))
        if native:
            assert manifest['expected_gpu'] == draft['expected_gpu']
            assert manifest['source']['launch_sha256'] == digest(args.release_launch)
            assert manifest['runtime']['cuda_visible_devices'] == uuid
            argv = manifest['reproduction_argv']
            assert argv[1].endswith('/scripts/sigma_experiment.py') and argv[2] == 'all'
            assert argv[argv.index('--output') + 1] == launch['output']
            assert argv[argv.index('--draft-sha256') + 1] == draft_sha and '--toy' not in argv
        options = manifest['options']
        assert options['seeds'] == case_seeds and options['batch_offset'] == offset
        checkpoint = state['checkpoint']
        assert manifest['seed'] == state['model_seed']
        if checkpoint is not None:
            assert state['initialization'] == ('checkpoint' if native else 'synthetic-one-step-dust')
            assert checkpoint['path'] == manifest['checkpoint']
        else:
            assert state['initialization'] == 'seeded' and manifest['checkpoint'] is None
        recipe, = manifest['recipes']
        check_checkpoint(dict(model_seed=state['model_seed'], model_sha256=state['sha256'],
                              checkpoint_sha256=checkpoint['sha256'] if checkpoint else None,
                              options={k: options[k] for k in options.keys() - {'seeds', 'batch_offset'}}, recipe=recipe), point)
        valid = check_batch(manifest['data'], offset)
        check_batch(result['batch_after'], offset)
        assert all(manifest['data'][key] == value for key, value in result['batch_after'].items())
        quality = result['quality']
        ref = quality['reference']
        assert ref['valid_targets'] == valid and ref['autocast_enabled'] is False
        assert {k: ref[k] for k in execution['reference']} == execution['reference']
        if native:
            assert ref['cuda_matmul_allow_tf32'] is False and ref['cudnn_allow_tf32'] is False
            assert ref['cuda_memory']['peak_allocated_bytes'] > 0
        assert quality['timing']['warmup'] == 1 and quality['timing']['warmup_scope'] == WARMUP_SCOPE
        population, = quality['populations']
        assert population['status'] == 'complete' and all(population[key] == value for key, value in recipe.items())
        budget = expected_budget(recipe['recipe'], config, recipe['analytic_cost'], population['estimator_work'])
        assert budget_by_point.setdefault(point, budget) == budget
        samples = population['samples']
        assert [sample['seed'] for sample in samples] == case_seeds
        timing_total(samples, native)
        receipt, checked = history if history is not None else (None, None)
        assert quality.get('history') == receipt
        for sample in samples:
            assert sample.get('history_state_sha256') == (receipt['state_sha256'] if receipt else None)
            if native:
                assert sample['cuda_memory']['peak_allocated_bytes'] >= sample['cuda_memory']['resident_bytes'] > 0
            if treatment['kind'] == 'stock':
                assert sample.get('sigma') is None
                continue
            state = checked['end_state']['controller'] if checked else None
            if state is not None:
                prior = [(block['next_sigma'], block['ema']) for block in state['blocks']]
            else:
                prior = [(scale, None) for scale in treatment['scales']]
            check_sigma(sample['sigma'], treatment, recipe['recipe']['hidden'], valid, prior,
                        state['position'] + 1 if state else 0, grid['candidates'])
        assert path not in case_samples
        case_samples[path] = point, samples
        return samples

    def check_history(receipt, role, point, treatment, selected_sha):
        path = root / receipt['history_path']
        if path in checked_histories:
            prior_receipt, prior_role, prior_point, history = checked_histories[path]
            assert (receipt, role, point) == (prior_receipt, prior_role, prior_point)
            assert history['identity']['treatment'] == treatment
            assert history['identity']['selection_sha256'] == selected_sha
            return history
        check_attempt(path.parent, receipt['attempt_sha256'])
        assert digest(path) == receipt['history_sha256']
        history = read(path)
        identity = history['identity']
        assert identity == receipt['identity'] == read(path.parent / 'start.json')
        assert identity['treatment'] == treatment and identity['selection_sha256'] == selected_sha
        history_seeds = draft[f'{role}_seeds']
        assert identity['seeds'] == history_seeds
        assert identity['common'] == common | dict(execution=execution | dict(perturbation_rng=(
            execution['perturbation_rng'] | dict(warmup_seed=history_seeds[0]))))
        recipe = check_checkpoint(identity['checkpoint'], point)
        assert history['analytic_cost_per_update'] == recipe['analytic_cost']
        budget = expected_budget(recipe['recipe'], config, recipe['analytic_cost'], history['work_per_update'])
        assert budget_by_point.setdefault(point, budget) == budget
        start = dict(schema_version=1, position=0, blocks=None)
        assert history['start_state'] == dict(config=treatment, controller=start)
        assert fingerprint(history['start_state']) == history['start_sha256']
        transitions = history['transitions']
        assert transitions == read(path.parent / 'progress.json')
        assert [row['seed'] for row in transitions] == history_seeds
        prior = [(grid['initial_sigma'], grid['initial_ema'])] * blocks
        for step, (row, batch, offset) in enumerate(
            zip(transitions, identity['batches'], draft[f'{role}_offsets'], strict=True), 1,
        ):
            prior = check_sigma(row['sigma'], treatment, recipe['recipe']['hidden'], check_batch(batch, offset),
                                prior, step, grid['candidates'])
        end = dict(schema_version=1, position=len(history_seeds), blocks=transitions[-1]['sigma'])
        assert history['end_state'] == dict(config=treatment, controller=end)
        assert fingerprint(history['end_state']) == history['end_sha256'] == receipt['state_sha256']
        total = timing_total(transitions, native)
        for key in ('host_ms', 'cuda_event_ms'):
            compare_report(total[key], history[key], f'{point} {role} {key}')
        checked_histories[path] = receipt, role, point, history
        return history

    grid = draft['development_rule_grid']
    rules = {str(i): dict(kind='ema', low=grid['threshold_pairs'][i][0], high=grid['threshold_pairs'][i][1],
                          decay=grid['ema_decay'], update_interval=grid['update_interval'],
                          minimum_valid_observations=grid['minimum_valid_observations']) for i in grid['tie_priority']}
    development_histories = {}
    for receipt in selection['development_histories']:
        phase, point, folder, rule, attempt, filename = Path(receipt['history_path']).parts
        assert (phase, folder, filename) == ('development', 'history', 'history.json')
        assert point in draft['calibration_checkpoints'] and rule in rules and (point, rule) not in development_histories
        development_histories[point, rule] = receipt, check_history(
            receipt, 'development_history', point, rules[rule], None)
    assert set(development_histories) == set(product(draft['calibration_checkpoints'], rules))
    development = defaultdict(list)
    role_cases = dict(fixed={value: dict(kind='fixed', scales=[float(value)] * blocks) for value in FIXED_ORDER},
                      ema=rules, **{'fixed-vector': {'fixed': selection['cases']['fixed']}})
    seen = set()
    for artifact in selection['artifacts']:
        phase, point, role, batch, attempt = Path(artifact['path']).parts
        path = root / artifact['path']
        offset = int(batch.removeprefix('rows-'))
        assert phase == 'development' and (point, role, offset) not in seen
        seen.add((point, role, offset))
        check_attempt(path, artifact['sha256'])
        for case, treatment in role_cases[role].items():
            development[case].extend(check_case(path / case, point, offset, draft['calibration_perturbation_seeds'],
                                                treatment, development_histories.get((point, case))))
    assert seen == set(product(draft['calibration_checkpoints'], role_cases, draft['calibration_offsets']))
    scores = {}
    for case, samples in development.items():
        assert len(samples) == len(draft['calibration_checkpoints']) * len(draft['calibration_offsets']) * len(
            draft['calibration_perturbation_seeds'])
        derived = {group: mean(matrix_error(sample, group) for sample in samples) for group in groups}
        compare_report(derived, selection['confirmed_fixed'] if case == 'fixed' else selection['scores'][case], case)
        # The recorded per-matrix metric fixes representation for exact ties after raw SSE validation.
        scores[case] = {group: mean(row['per_matrix'][group]['relative_squared_error'] for row in samples)
                        for group in groups}
    fixed, rule = select_controls(scores, groups, rules)
    assert selection['selected_rule'] == rule
    assert protocol['cases'] == dict(stock=dict(kind='stock'), fixed=dict(kind='fixed', scales=fixed), adaptive=rules[rule])

    stock_points = []
    for artifact in protocol['stock_reproduction']:
        role, point, _ = Path(artifact['path']).parts
        assert role == 'stock-reproduction'
        stock_points.append(point)
        directory = root / artifact['path']
        check_attempt(directory, artifact['sha256'])
        check_case(directory / 'stock', point, 0, [0, 1, 2], protocol['cases']['stock'])
    assert sorted(stock_points) == sorted(point_batches)

    final_histories = {}
    for point, batches in point_batches.items():
        bound = protocol['checkpoints'][point]
        check_checkpoint(bound['identity'], point)
        assert set(bound['histories']) == {'adaptive'} and list(bound['histories']['adaptive']) == batches
        receipts = list(bound['histories']['adaptive'].values())
        assert all(receipt == receipts[0] for receipt in receipts)
        history = check_history(receipts[0], 'history', point, protocol['cases']['adaptive'],
                                digest(root / 'selection.json'))
        assert Path(receipts[0]['history_path']).parts[:2] == ('history', point)
        final_histories[point] = receipts[0], history
        for batch in batches:
            check_batch(bound['batches'][batch], int(batch.removeprefix('rows-')))

    cells, artifacts, seen = [], [], set()
    for entry in roster:
        point, batch, case = (entry[key] for key in ('checkpoint', 'batch', 'case'))
        key = point, batch, case
        assert key not in seen, f'Duplicate held-out cell {key}'
        seen.add(key)
        path = root / entry['directory']
        assert path.resolve().is_relative_to(root)
        assert path.name == case and path.parent.parent == root / 'evaluation' / point / batch
        check_attempt(path.parent)
        samples = check_case(path, point, int(batch.removeprefix('rows-')), seeds, protocol['cases'][case],
                             final_histories[point] if case == 'adaptive' else None)
        cells.append((point, batch, case, samples))
        artifacts.append(dict(**entry, manifest_sha256=digest(path / 'manifest.json'),
                              result_sha256=digest(path / 'result.json'), receipt_sha256=digest(path / 'receipt.json'),
                              pair_sha256=digest(path.parent / 'complete.json')))
    comparisons, decision = build_comparisons(cells, point_batches, seeds, groups, native=native,
                                              quality_minimum=gate['minimum_improvement'],
                                              cost_maximum=gate['maximum_cuda_cost_ratio'])
    compare_report(comparisons, summary['comparisons'], 'summary.comparisons')
    assert summary['schema_version'] == 1 and summary['decision'] == decision
    compare_report(artifacts, summary['artifacts'], 'summary.artifacts')

    ledger_rows = defaultdict(list)
    completed = {path.parent for path in case_samples} | {path.parent for path in checked_histories}
    assert completed == {path.parent for path in root.rglob('complete.json')}, 'Unaccounted completed attempts'
    heldout_warmups = []
    for path in sorted({path.parent for path in case_samples}):
        start = read(path / 'start.json')
        labels = list(start['cases'])
        point, first = case_samples[path / labels[0]]
        phase = path.relative_to(root).parts[0]
        offset = start['quality']['batch']['first_row']
        case_seeds = [row['seed'] for row in first]
        if phase == 'development':
            variant = path.relative_to(root).parts[2]
            category = {'fixed': 'calibration_fixed', 'ema': 'calibration_rules',
                        'fixed-vector': 'calibration_fixed_confirmation'}[variant]
            expected_cases = role_cases[variant]
            rotation = draft['calibration_offsets'].index(offset) if variant != 'fixed-vector' else 0
        else:
            category = 'heldout' if phase == 'evaluation' else 'stock_reproduction'
            expected_cases = protocol['cases'] if phase == 'evaluation' else {'stock': protocol['cases']['stock']}
            rotation = draft['evaluation_offsets'].index(offset) if phase == 'evaluation' else 0
        assert start['cases'] == expected_cases and labels == list(expected_cases)
        expected_order = [dict(seed=seed, case=labels[(rotation + index + slot) % len(labels)])
                          for index, seed in enumerate(case_seeds) for slot in range(len(labels))]
        assert start['order'] == expected_order
        progress = read(path / 'progress.json')
        assert [dict(seed=row['seed'], case=row['case']) for row in progress] == expected_order
        assert set(read(path / 'complete.json')) == {
            'start.json', 'progress.json', 'warmups.json',
            *(f'{case}/{name}.json' for case in labels for name in ('manifest', 'result', 'receipt')),
        }
        quality = start['quality']
        assert quality['common'] == common | dict(execution=execution | dict(perturbation_rng=(
            execution['perturbation_rng'] | dict(warmup_seed=case_seeds[0]))))
        assert quality['checkpoint'] == bound_checkpoints[point]
        assert quality['treatment'] == {'kind': 'stock'}
        expected_histories = {}
        for case in labels:
            manifest = read(path / case / 'manifest.json')
            result = read(path / case / 'result.json')
            assert result['batch_after'] == quality['batch']
            assert manifest['execution']['treatment'] == expected_cases[case]
            if result['quality'].get('history') is not None:
                expected_histories[case] = result['quality']['history']
            ledger_rows[category].extend((point, row) for row in case_samples[path / case][1])
        assert start['history'] == expected_histories
        for row in progress:
            retained = next(item for item in case_samples[path / row['case']][1] if item['seed'] == row['seed'])
            assert all(row[key] == retained[key] for key in ('host_ms', 'cuda_event_ms'))
        warmups = warmup_observations(path, labels, case_seeds, native)
        ledger_rows[f'{category}_warmups'].extend((point, row) for row in warmups)
        if phase == 'evaluation':
            heldout_warmups.extend(warmups)

    histories_report, trajectories = {}, {}
    for path, (receipt, role, point, history) in checked_histories.items():
        assert set(read(path.parent / 'complete.json')) == {'start.json', 'history.json', 'progress.json'}
        ledger_rows[role].extend((point, row) for row in history['transitions'])
        if role == 'history':
            histories_report[str(path.relative_to(root))] = dict(
                **timing_total(history['transitions'], native), work_per_update=history['work_per_update'],
                analytic_cost_per_update=history['analytic_cost_per_update'])
            heldout = [dict(row, batch=batch) for p, batch, arm, rows in cells
                       if p == point and arm == 'adaptive' for row in rows]
            by_block = []
            for block in range(blocks):
                history_steps = [dict(seed=row['seed'], **row['sigma'][block], raw_zero_fraction=(
                    row['sigma'][block]['zero_count'] / row['sigma'][block]['valid_count']))
                                 for row in history['transitions']]
                used = sorted({row['sigma'][block]['used_sigma'] for row in heldout})
                by_block.append(dict(block=block, history=history_steps, heldout_used_scales=used,
                                     heldout_constant=len(used) == 1,
                                     heldout_counts=[dict(seed=row['seed'], batch=row['batch'], **row['sigma'][block],
                                         raw_zero_fraction=row['sigma'][block]['zero_count'] / row['sigma'][block]['valid_count'])
                                                     for row in heldout]))
            trajectories[point] = dict(blocks=by_block, all_blocks_constant=all(row['heldout_constant'] for row in by_block))
    compare_report(histories_report, summary['controller_history'], 'summary.controller_history')
    compare_report(timing_total(heldout_warmups, native), summary['warmup'], 'summary.warmup')
    assert len(ledger_rows['heldout']) == 90 and len(heldout_warmups) == 18

    failures = []
    failed_paths = set()
    for path in sorted(root.rglob('failed.json')):
        failed_paths.add(path.parent)
        assert path.parent not in completed
        receipt = read(path)
        partial = {}
        for name in ('progress', 'warmups'):
            member = path.parent / f'{name}.json'
            partial[name] = read(member) if member.exists() else []
            assert receipt[f'{name}_sha256'] == (digest(member) if member.exists() else None)
        start = read(path.parent / 'start.json')
        successors = [candidate for candidate in completed if candidate.parent == path.parent.parent]
        assert len(successors) == 1 and start == read(successors[0] / 'start.json')
        progress = partial['progress']
        if 'order' in start:
            assert [dict(seed=row['seed'], case=row['case']) for row in progress] == start['order'][:len(progress)]
            point = case_samples[successors[0] / next(iter(start['cases']))][0]
            warmups = warmup_observations(path.parent, start['cases'], [start['order'][0]['seed']], native,
                                          complete=False)
        else:
            point = checked_histories[successors[0] / 'history.json'][2]
            assert [row['seed'] for row in progress] == start['seeds'][:len(progress)]
            assert partial['warmups'] == []
            warmups = []
        ledger_rows['discarded_completed_work'].extend((point, row) for row in progress)
        ledger_rows['discarded_warmups'].extend((point, row) for row in warmups)
        failures.append(dict(path=str(path.relative_to(root)), receipt=receipt, completed_work=progress,
                             warmups=partial['warmups']))
    compare_report(failures, summary['discarded_attempts'], 'summary.discarded_attempts')
    all_attempts = {path for path in root.rglob('attempt-*') if path.is_dir()}
    assert all_attempts == completed | failed_paths, 'Partial or unaccounted attempt directory'
    for folder in {path.parent for path in all_attempts}:
        attempts = sorted(path for path in all_attempts if path.parent == folder)
        assert [path.name for path in attempts] == [f'attempt-{i:04d}' for i in range(len(attempts))]
        assert attempts[-1] in completed and all(path in failed_paths for path in attempts[:-1])

    ledger = {}
    for role, rows in ledger_rows.items():
        entry = timing_total([row for _, row in rows], native)
        entry.update({key: sum(budget_by_point[point][key] for point, _ in rows)
                      for key in next(iter(budget_by_point.values()))})
        for field in ('host_ms', 'cuda_event_ms'):
            values = [row[field] for _, row in rows]
            entry[f'{field}_distribution'] = (dict(n=len(values), median=median(values), range=[min(values), max(values)])
                                             if values and (native or field == 'host_ms') else None)
        ledger[role] = entry
    assert {key: ledger[key]['estimates'] for key in (
        'calibration_fixed', 'calibration_rules', 'calibration_fixed_confirmation', 'development_history',
        'history', 'stock_reproduction', 'heldout', 'heldout_warmups',
    )} == dict(calibration_fixed=36, calibration_rules=36, calibration_fixed_confirmation=12,
               development_history=24, history=8, stock_reproduction=6, heldout=90, heldout_warmups=18)
    provenance = check_causality(source, commit, root, args.polls if native else None, native)
    return dict(
        verified=True, decision=decision, mode=common['mode'], public_reader=public,
        verifier_sha256=digest(Path(__file__).resolve()),
        source_commit=commit, source_files_verified=len(inventory),
        hashes={name: digest(root / f'{name}.json') for name in ('experiment', 'selection', 'protocol', 'protocol-lock',
                                                              'roster', 'summary')},
        selected_fixed=fixed, selected_rule=rule, selected_controller=rules[rule], scores=scores,
        comparisons=comparisons, budget_per_estimate=budget_by_point, actual_cost_by_role=ledger,
        completed_attempts=len(completed), discarded_attempts=len(failures), trajectories=trajectories,
        provenance=provenance,
        limitations=[
            'FLOPs are a recomputed analytic model ledger, not hardware performance counters.',
            'Five perturbation seeds describe Monte Carlo uncertainty at frozen weights, not training-seed uncertainty.',
            'Held-out diagnostic rows are disjoint from selection and controller-history rows, not checkpoint training data.',
            'The initialization checkpoint is intentionally shared across calibration and evaluation; the 10M checkpoint is excluded from selection.',
            'Raw squared errors and reference norms are retained; discarded gradient tensors cannot be reconstructed from scalar metrics.',
            'Interrupted estimates before a progress record are not recoverable; discarded recorded costs are lower bounds.',
            'Constant held-out sigma choices support a fixed-scale conclusion, not evidence of useful online adaptation.',
            'A frozen gate pass alone does not establish end-to-end training benefit or authorize a claim of faster training.',
        ] + ([] if native else ['CPU archival replay has no CUDA measurements and cannot pass the native scientific gate.']),
    )


def check_causality(source, commit, root, polls, native):
    code = git_file(source, commit, 'scripts/sigma_experiment.py').decode()
    tree = ast.parse(code)
    functions = {node.name: node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    main = ast.get_source_segment(code, functions['main'])
    main = main[main.index('cases, groups = experiment.calibrate()'):]
    seal = ast.get_source_segment(code, functions['seal_protocol'])
    calibrate = ast.get_source_segment(code, functions['calibrate'])
    assert main.index('experiment.calibrate()') < main.index('experiment.seal_protocol(cases, groups)') < main.index(
        'experiment.evaluate(protocol, histories)') < main.index('summarize(args.output)')
    assert seal.index("sha256(output / 'selection.json')") < seal.index('self.history(') < seal.index(
        "bind_json(output / 'protocol.json'") < seal.index("bind_json(output / 'protocol-lock.json'") < seal.index('return protocol, histories')
    assert 'self.points[:2]' in calibrate and "bind_json(output / 'selection.json'" in calibrate
    diagnostics = git_file(source, commit, 'scripts/gpu_diagnostics.py').decode()
    diagnostic_tree = ast.parse(diagnostics)
    sample = next(node for node in ast.walk(diagnostic_tree) if isinstance(node, ast.FunctionDef) and node.name == 'quality_sample')
    sample_code = ast.get_source_segment(diagnostics, sample)
    assert sample_code.index('load_sigma_state_dict') < sample_code.index('measure_estimate(')
    assert sample_code.index('measure_estimate(') < sample_code.index('discard_sigma(')
    history_code = ast.get_source_segment(code, functions['history'])
    assert history_code.index('measure_estimate(') < history_code.index('commit_sigma(')
    evidence = dict(
        source_order_verified=True, source_path='scripts/sigma_experiment.py',
        source_sha256=sha256(code.encode()).hexdigest(),
        function_lines={name: functions[name].lineno for name in ('main', 'calibrate', 'seal_protocol', 'evaluate', 'run_group')},
        history_reset_line=sample.lineno, mtime_used_as_order_proof=False,
        dependency_chain=['experiment hash in selection', 'selection hash in final history and protocol',
                          'final history and stock receipts in protocol', 'protocol hash in lock',
                          'locked identities in held-out start receipts', 'protocol and roster hashes in summary'],
    )
    if polls is None:
        evidence['external_polls'] = 'not provided'
        evidence['temporal_limit'] = 'Hash dependencies and runner order support causality; no independent wall-clock attestation is available.'
        return evidence
    rows = [json.loads(line) for line in polls.read_text().splitlines() if line.strip()]
    times = [datetime.fromisoformat(row['utc']) for row in rows]
    assert times == sorted(times) and len(times) == len(set(times))
    hashes = {f'{name}.json': digest(root / f'{name}.json') for name in ('selection', 'protocol', 'protocol-lock')}
    bound = [row for row in rows if row.get('protocol_files')]
    assert bound, 'Polls do not contain a protocol hash observation'
    assert all({name: row['protocol_files'][name] for name in hashes} == hashes
               and row.get('locked', True) and row.get('selected', True) for row in bound)
    before = [row for row in rows if row['utc'] < bound[0]['utc'] and not row['selected'] and not row['locked']]
    assert before, 'No preselection observation in external polls'
    first = bound[0]
    evidence['external_polls'] = dict(sha256=digest(polls), observations=len(rows),
        first_unselected=before[0], first_bound_hash=first, final_observation=rows[-1])
    evidence['temporal_limit'] = (
        'External polls attest stable sealed hashes during execution. The first hash poll may follow initial held-out samples; '
        'source order and receipt dependencies, not poll timestamps alone, establish the lock-before-evaluation path.'
    )
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    for name in ('launch', 'release-launch', 'runner', 'data-manifest', 'train-data',
                 'calibration-checkpoint', 'evaluation-checkpoint', 'polls', 'output'):
        parser.add_argument(f'--{name}', type=Path)
    parser.add_argument('--cpu-archive', action='store_true', help='Replay the archived CPU proof; cannot pass a native gate')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions must be enabled; do not run Python with -O')
    if not args.cpu_archive:
        for name in ('launch', 'release_launch', 'runner', 'data_manifest', 'train_data',
                     'calibration_checkpoint', 'evaluation_checkpoint'):
            if getattr(args, name) is None:
                parser.error(f'Native verification requires --{name.replace("_", "-")}')
    try:
        report = audit(args)
    except Exception as error:
        if args.output:
            args.output.write_text(json.dumps(dict(verified=False, error=f'{type(error).__name__}: {error}'), indent=2) + '\n')
        raise
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Verified {report['mode']} evidence. Frozen gate: {report['decision']}. "
          f"Held-out estimates: {report['actual_cost_by_role']['heldout']['estimates']}; warm-ups: 18.", file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
