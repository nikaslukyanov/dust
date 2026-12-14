"""Recompute the native frozen gate from the sealed JSON and pinned input identities."""

from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import sys


COMMIT = 'c39aa6f2aac8cd5b53a99eb36301d59a6706f73e'
DRAFT_SHA = '0f912e4da0f33afab5809eb98e5ddeeb1389faf9764fa5890af5efc3542ba7c9'
FIXED_SCALES = (0.2, 0.1, 0.4)
CASES = ('stock', 'fixed', 'adaptive')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def close(expected, actual):
    assert math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12), (expected, actual)


def verify_attempt(path, expected=None):
    manifest = path / 'complete.json'
    if expected is not None:
        assert digest(manifest) == expected, manifest
    inventory = read(manifest)
    assert all(digest(path / name) == checksum for name, checksum in inventory.items()), path


def matrix_error(sample, group):
    row = sample['per_matrix'][group]
    assert row['ref_norm'] > 0 and row['squared_error'] >= 0
    close(row['squared_error'] / row['coordinates'], row['mse'])
    close(row['squared_error'] / row['ref_norm'] ** 2, row['relative_squared_error'])
    return row['relative_squared_error']


def interval(values):
    assert len(values) == 5
    center, spread = mean(values), stdev(values)
    radius = 2.776 * spread / math.sqrt(len(values))
    return dict(n=len(values), mean=center, sample_sd=spread, ci95=[center - radius, center + radius])


def verify_interval(actual, expected):
    assert actual['n'] == expected['n']
    close(actual['mean'], expected['mean'])
    close(actual['sample_sd'], expected['sample_sd'])
    for first, second in zip(actual['ci95'], expected['ci95'], strict=True):
        close(first, second)


def main(repo, root, token_identity, data_manifest):
    draft = read(repo / 'tasks/p1-protocol-draft.json')
    assert digest(repo / 'tasks/p1-protocol-draft.json') == DRAFT_SHA
    assert token_identity['data_file_sha256'] == draft['data_file_sha256']
    offsets = token_identity['batches']

    def check_batch(batch):
        known = offsets[str(batch['first_row'])]
        assert all(batch[key] == value for key, value in known.items() if key != 'valid_targets'), batch

    experiment, selection, protocol, summary, roster = (
        read(root / f'{name}.json') for name in ('experiment', 'selection', 'protocol', 'summary', 'roster')
    )
    common = protocol['common']
    assert common['mode'] == 'l40s' and not experiment['toy']
    runtime = common['runtime']
    assert runtime['device'] == 'cuda:0' and runtime['gpu'] == 'NVIDIA L40S'
    assert runtime['torch'] == '2.10.0+cu128' and runtime['cuda'] == '12.8'
    assert runtime['compute_capability'] == [8, 9]
    assert experiment['runtime'] == runtime
    assert common['data']['files'] == {'train_1M.pt': draft['data_file_sha256']}
    assert common['data']['manifest_sha256'] == digest(data_manifest)
    assert common['data']['tokenizer_sha256'] == digest(repo / 'tokenizer/tokenizer.json')
    assert common['source'] == experiment['source']
    assert common['source']['commit'] == COMMIT and len(common['source']['files']) == 33
    for name, expected in common['source']['files'].items():
        original = subprocess.check_output(['git', '-C', repo, 'show', f'{COMMIT}:{name}'])
        assert sha256(original).hexdigest() == expected, name
    execution = common['execution']
    assert execution['precision'] == 'bf16' and not execution['fast']
    assert execution['estimator'] == dict(world=1, suffix=True, multiplex=None, antithetic=False, local_horizon=0)
    assert execution['reference'] == dict(precision='fp32', float32_matmul_precision='highest', chunk=1)
    assert experiment['draft_sha256'] == DRAFT_SHA
    assert experiment['checkpoints'] == {
        'seed42-initialization': None,
        'seed42-1M-backprop': draft['checkpoint_1m_sha256'],
        'seed43-10M-backprop': draft['checkpoint_10m_sha256'],
    }
    assert protocol['experiment_sha256'] == selection['experiment_sha256'] == digest(root / 'experiment.json')
    assert protocol['selection_sha256'] == digest(root / 'selection.json')
    assert protocol['cases'] == selection['cases']
    assert summary['protocol_sha256'] == digest(root / 'protocol.json') == read(root / 'protocol-lock.json')['protocol_sha256']
    assert summary['roster_sha256'] == digest(root / 'roster.json')
    assert protocol['seeds'] == draft['evaluation_perturbation_seeds']
    assert protocol['max_cuda_cost_ratio'] == draft['frozen_gate']['maximum_cuda_cost_ratio']
    assert protocol['primary']['minimum_improvement'] == draft['frozen_gate']['minimum_improvement']
    assert protocol['primary']['scope'] == 'per_matrix' and protocol['primary']['metric'] == 'relative_squared_error'
    assert tuple(protocol['cases']) == CASES and protocol['controls'] == ['stock', 'fixed']
    assert protocol['treatment'] == 'adaptive'
    groups = [f'transformer.h.{layer}.mlp.c_fc.weight' for layer in range(8)]
    assert protocol['primary']['groups'] == groups
    row_roles = tuple(draft[field] for field in (
        'stock_reproduction_offsets', 'calibration_offsets', 'development_history_offsets',
        'history_offsets', 'evaluation_offsets',
    ))
    reserved_rows = [row for role in row_roles for offset in role for row in range(offset, offset + draft['batch_size'])]
    assert len(reserved_rows) == len(set(reserved_rows))
    reserved_seeds = [0, 1, 2] + [seed for field in (
        'calibration_perturbation_seeds', 'development_history_seeds', 'history_seeds',
        'evaluation_perturbation_seeds',
    ) for seed in draft[field]]
    assert len(reserved_seeds) == len(set(reserved_seeds))

    def read_case(path, checkpoint, offset, seeds):
        manifest, result, receipt = (read(path / f'{name}.json') for name in ('manifest', 'result', 'receipt'))
        assert receipt['manifest_sha256'] == result['manifest_sha256'] == digest(path / 'manifest.json')
        assert receipt['result_sha256'] == digest(path / 'result.json')
        assert result['status'] == 'complete' and manifest['mode'] == 'l40s'
        assert {key: manifest['source'][key] for key in ('commit', 'files')} == common['source']
        assert result['source_after'] == manifest['source']
        assert {key: value for key, value in manifest['runtime'].items() if key != 'cuda_visible_devices'} == runtime
        assert manifest['config'] == common['config']
        assert {key: manifest['data'][key] for key in common['data']} == common['data']
        assert {key: value for key, value in manifest['execution'].items() if key != 'treatment'} == execution | {
            'perturbation_rng': execution['perturbation_rng'] | {'warmup_seed': seeds[0]},
        }
        model = manifest['model_state']
        checkpoint_file = model['checkpoint']
        assert (checkpoint_file['sha256'] if checkpoint_file else None) == experiment['checkpoints'][checkpoint]
        assert model['model_seed'] == (43 if checkpoint.startswith('seed43') else 42)
        assert result['model_state_sha256_after'] == model['sha256']
        assert manifest['data']['first_row'] == offset and manifest['options']['seeds'] == seeds
        check_batch(manifest['data'])
        check_batch(result['batch_after'])
        assert result['batch_after']['first_row'] == offset
        reference = result['quality']['reference']
        assert reference['precision'] == 'fp32' and reference['autocast_enabled'] is False
        assert reference['cuda_matmul_allow_tf32'] is False and reference['cudnn_allow_tf32'] is False
        assert reference['valid_targets'] == offsets[str(offset)]['valid_targets']
        population, = result['quality']['populations']
        assert population['status'] == 'complete' and population['population'] == 256
        assert population['recipe']['nrep'] == 2
        assert population['recipe']['lr'] == (0.175 if checkpoint.startswith('seed43') else 0.25)
        assert all(population[field] == value for field, value in manifest['recipes'][0].items())
        samples = population['samples']
        assert [sample['seed'] for sample in samples] == seeds
        assert all(math.isfinite(sample[key]) and sample[key] > 0
                   for sample in samples for key in ('host_ms', 'cuda_event_ms'))
        return manifest, result, population

    def check_history(receipt, role, checkpoint, selected_sha):
        path = root / receipt['history_path']
        verify_attempt(path.parent, receipt['attempt_sha256'])
        assert digest(path) == receipt['history_sha256']
        history = read(path)
        assert history['identity'] == receipt['identity']
        identity = history['identity']
        config = identity['treatment']
        assert identity['checkpoint']['checkpoint_sha256'] == experiment['checkpoints'][checkpoint]
        assert identity['selection_sha256'] == selected_sha
        expected_offsets = draft[f'{role}_offsets']
        expected_seeds = draft[f'{role}_seeds']
        assert identity['seeds'] == expected_seeds == [row['seed'] for row in history['transitions']]
        assert [batch['first_row'] for batch in identity['batches']] == expected_offsets
        assert history['start_state']['controller'] == dict(schema_version=1, position=0, blocks=None)
        assert fingerprint(history['start_state']) == history['start_sha256']
        assert fingerprint(history['end_state']) == history['end_sha256'] == receipt['state_sha256']
        assert read(path.parent / 'progress.json') == history['transitions']
        prior = [(0.2, None)] * len(groups)
        for step, (row, batch) in enumerate(zip(history['transitions'], identity['batches'], strict=True), 1):
            check_batch(batch)
            valid_targets = offsets[str(batch['first_row'])]['valid_targets']
            for index, (block, (sigma, ema)) in enumerate(zip(row['sigma'], prior, strict=True)):
                assert (block['block'], block['used_sigma'], block['prior_ema']) == (index, sigma, ema)
                assert block['valid_count'] == valid_targets * block['draws']
                assert 0 <= block['zero_count'] <= block['valid_count']
                signal = block['zero_count'] / block['valid_count']
                updated = signal if ema is None else config['decay'] * ema + (1 - config['decay']) * signal
                close(block['ema'], updated)
                candidates = sorted(FIXED_SCALES)
                shift = (int(updated > config['high']) - int(updated < config['low'])
                         if step % config['update_interval'] == 0 else 0)
                next_sigma = candidates[min(2, max(0, candidates.index(sigma) + shift))]
                assert block['next_sigma'] == next_sigma
                prior[index] = next_sigma, updated
        assert history['end_state']['controller']['position'] == len(expected_seeds)
        assert history['end_state']['controller']['blocks'] == history['transitions'][-1]['sigma']
        for field in ('host_ms', 'cuda_event_ms'):
            assert all(row[field] > 0 for row in history['transitions'])
            close(history[field], sum(row[field] for row in history['transitions']))
        return history

    development = defaultdict(list)
    role_cases = {'fixed': ('0.2', '0.1', '0.4'), 'ema': ('1', '0', '2'), 'fixed-vector': ('fixed',)}
    assert len(selection['artifacts']) == 12 and len(selection['development_histories']) == 6
    history_files = {}
    for descriptor in selection['artifacts']:
        path = root / descriptor['path']
        _, checkpoint, role, batch, _ = Path(descriptor['path']).parts
        offset = int(batch.split('-')[-1])
        assert checkpoint in draft['calibration_checkpoints'] and offset in draft['calibration_offsets']
        verify_attempt(path, descriptor['sha256'])
        for case in role_cases[role]:
            _, result, population = read_case(path / case, checkpoint, offset, draft['calibration_perturbation_seeds'])
            development[case].extend(population['samples'])
            if role == 'ema':
                receipt = result['quality']['history']
                assert receipt in selection['development_histories']
                if receipt['history_path'] not in history_files:
                    history_files[receipt['history_path']] = check_history(receipt, 'development_history', checkpoint, None)
                assert all(sample['history_state_sha256'] == receipt['state_sha256'] for sample in population['samples'])
    assert len(history_files) == 6
    scores = {}
    for case, samples in development.items():
        assert len(samples) == 12
        scores[case] = {group: mean(matrix_error(sample, group) for sample in samples) for group in groups}
        reported = selection['confirmed_fixed'] if case == 'fixed' else selection['scores'][case]
        for group in groups:
            close(scores[case][group], reported[group])
    fixed = [float(min(role_cases['fixed'], key=lambda case: scores[case][group])) for group in groups]
    rule = min(role_cases['ema'], key=lambda case: mean(scores[case].values()))
    assert fixed == protocol['cases']['fixed']['scales'] and rule == selection['selected_rule']
    rule_config = protocol['cases']['adaptive']
    assert [rule_config[key] for key in ('low', 'high')] == draft['development_rule_grid']['threshold_pairs'][int(rule)]

    reproduction_points = set()
    for descriptor in protocol['stock_reproduction']:
        path = root / descriptor['path']
        checkpoint = path.parent.name
        verify_attempt(path, descriptor['sha256'])
        manifest, _, _ = read_case(path / 'stock', checkpoint, 0, [0, 1, 2])
        assert manifest['execution']['treatment'] == {'kind': 'stock'}
        reproduction_points.add(checkpoint)
    assert reproduction_points == set(draft['evaluation_checkpoints'])

    raw, work, pairs = {}, {}, {}
    histories = {}
    warmup_host, warmup_cuda = [], []
    artifacts = {row['directory']: row for row in summary['artifacts']}
    for entry in roster:
        case, checkpoint, batch = (entry[key] for key in ('case', 'checkpoint', 'batch'))
        offset = int(batch.split('-')[-1])
        path = root / entry['directory']
        assert checkpoint in draft['evaluation_checkpoints'] and offset in draft['evaluation_offsets']
        assert path.parent.parent == root / 'evaluation' / checkpoint / batch and path.name == case
        for name in ('manifest', 'result', 'receipt'):
            assert digest(path / f'{name}.json') == artifacts[entry['directory']][f'{name}_sha256']
        assert digest(path.parent / 'complete.json') == artifacts[entry['directory']]['pair_sha256']
        pairs[path.parent] = checkpoint, batch
        manifest, result, population = read_case(path, checkpoint, offset, protocol['seeds'])
        point = protocol['checkpoints'][checkpoint]
        assert manifest['model_state']['sha256'] == point['identity']['model_sha256']
        assert manifest['recipes'][0] == point['identity']['recipe']
        assert result['batch_after'] == point['batches'][batch]
        assert manifest['execution']['treatment'] == protocol['cases'][case]
        budget = population['estimator_work']
        cost, recipe = population['analytic_cost'], population['recipe']
        assert cost['population_K'] == cost['direct_forwards'] == 256
        assert budget == dict(total_draws=1616, loss_forward_calls=145,
                              full_loss_forward_calls=22, extra_treatment_forward_calls=0)
        assert budget['total_draws'] == sum(cost['draws'].values())
        assert budget['loss_forward_calls'] == 1 + 2 * cost['draws']['scalars'] + cost['direct_forwards'] // recipe['nrep']
        assert budget['full_loss_forward_calls'] == 1 + 2 * cost['draws']['scalars'] + recipe['embedding'] // recipe['nrep']
        assert work.setdefault(checkpoint, (budget, cost)) == (budget, cost)
        history = result['quality'].get('history')
        if case == 'adaptive':
            assert history == point['histories']['adaptive'][batch]
            if checkpoint not in histories:
                histories[checkpoint] = history, check_history(history, 'history', checkpoint, protocol['selection_sha256'])
            sealed_receipt, sealed = histories[checkpoint]
            assert history == sealed_receipt
            starting = sealed['end_state']['controller']['blocks']
        else:
            assert history is None
        key = checkpoint, batch, case
        assert key not in raw
        raw[key] = {row['seed']: row for row in population['samples']}
        for sample in raw[key].values():
            if case == 'adaptive':
                assert sample['history_state_sha256'] == history['state_sha256']
                for actual, previous, draws in zip(sample['sigma'], starting, recipe['hidden'], strict=True):
                    assert actual['used_sigma'] == previous['next_sigma'] and actual['prior_ema'] == previous['ema']
                    assert actual['draws'] == previous['draws'] == draws
                    assert actual['valid_count'] == offsets[str(offset)]['valid_targets'] * draws
            elif case == 'fixed':
                assert [row['used_sigma'] for row in sample['sigma']] == fixed
            else:
                assert sample['sigma'] is None
    assert len(raw) == len(artifacts) == 18 and len(pairs) == 6

    for path, (checkpoint, batch) in pairs.items():
        verify_attempt(path)
        start = read(path / 'start.json')
        point = protocol['checkpoints'][checkpoint]
        assert start['quality']['batch'] == point['batches'][batch]
        assert start['cases'] == protocol['cases']
        assert start['history']['adaptive'] == point['histories']['adaptive'][batch]
        rotation = draft['evaluation_offsets'].index(int(batch.split('-')[-1]))
        expected = [(seed, CASES[(rotation + index + slot) % len(CASES)])
                    for index, seed in enumerate(protocol['seeds']) for slot in range(len(CASES))]
        progress = read(path / 'progress.json')
        assert [(row['seed'], row['case']) for row in progress] == expected
        for row in progress:
            sample = raw[checkpoint, batch, row['case']][row['seed']]
            assert all(row[key] == sample[key] for key in ('host_ms', 'cuda_event_ms'))
        warmups = read(path / 'warmups.json')
        assert [row['case'] for row in warmups] == list(CASES)
        for row in warmups:
            assert row['seed'] == protocol['seeds'][0]
            host, = row['host_ms']
            cuda, = row['cuda_event_ms']
            assert host > 0 and cuda > 0
            warmup_host.append(host)
            warmup_cuda.append(cuda)
    assert len(warmup_cuda) == summary['warmup']['estimates'] == 18
    close(sum(warmup_host), summary['warmup']['host_ms'])
    close(sum(warmup_cuda), summary['warmup']['cuda_event_ms'])
    for receipt, history in histories.values():
        reported = summary['controller_history'][receipt['history_path']]
        assert reported['estimates'] == len(history['transitions']) == 4
        for field in ('host_ms', 'cuda_event_ms', 'work_per_update', 'analytic_cost_per_update'):
            assert reported[field] == history[field]

    comparisons = []
    for comparison in summary['comparisons']:
        checkpoint, control = comparison['checkpoint'], comparison['control']
        deltas, ratios = [], []
        for row in comparison['paired_by_seed']:
            seed = row['seed']
            errors, times, hosts = [], [], []
            for batch in protocol['checkpoints'][checkpoint]['batches']:
                stock = raw[checkpoint, batch, control][seed]
                adaptive = raw[checkpoint, batch, 'adaptive'][seed]
                delta = mean(matrix_error(stock, group) - matrix_error(adaptive, group) for group in groups)
                close(row['batches'][batch]['improvement'], delta)
                times.append((adaptive['cuda_event_ms'], stock['cuda_event_ms']))
                hosts.append((adaptive['host_ms'], stock['host_ms']))
                errors.append(delta)
            ratio = sum(x for x, _ in times) / sum(y for _, y in times)
            host = sum(x for x, _ in hosts) / sum(y for _, y in hosts)
            close(row['improvement'], mean(errors))
            close(row['cuda_cost_ratio'], ratio)
            close(row['host_cost_ratio'], host)
            deltas.append(mean(errors))
            ratios.append(ratio)
        improvement, cost = interval(deltas), interval(ratios)
        verify_interval(comparison['improvement'], improvement)
        verify_interval(comparison['cuda_cost_ratio'], cost)
        low, high = improvement['ci95']
        cost_low, cost_high = cost['ci95']
        minimum, cap = protocol['primary']['minimum_improvement'], protocol['max_cuda_cost_ratio']
        decision = 'inconclusive'
        if high <= minimum or cost_low > cap:
            decision = 'fail'
        elif low > minimum and cost_high <= cap:
            decision = 'pass'
        assert decision == comparison['decision']
        comparisons.append(dict(checkpoint=checkpoint, control=control, decision=decision,
                                improvement=improvement, cuda_cost_ratio=cost, seed_improvements=deltas,
                                seed_cost_ratios=ratios))
    observed = {(row['checkpoint'], row['control']) for row in comparisons}
    assert len(comparisons) == 4 and observed == {
        (point, control) for point in draft['evaluation_checkpoints'] for control in ('stock', 'fixed')
    }
    decisions = {row['decision'] for row in comparisons}
    verdict = 'fail' if 'fail' in decisions else 'pass' if decisions == {'pass'} else 'inconclusive'
    assert verdict == summary['decision']
    timing, scales = {}, {}
    for checkpoint in draft['evaluation_checkpoints']:
        timing[checkpoint], scales[checkpoint] = {}, {}
        for case in CASES:
            samples = [row for (point, _, arm), rows in raw.items() if (point, arm) == (checkpoint, case)
                       for row in rows.values()]
            timing[checkpoint][case] = {
                field: dict(median=median(values), range=[min(values), max(values)], n=len(values))
                for field in ('host_ms', 'cuda_event_ms') if (values := [sample[field] for sample in samples])
            }
            if case != 'stock':
                scales[checkpoint][case] = sorted({tuple(block['used_sigma'] for block in row['sigma']) for row in samples})
    for item in summary['discarded_attempts']:
        path = root / item['path']
        assert item['receipt'] == read(path)
        for field, name in (('completed_work', 'progress'), ('warmups', 'warmups')):
            artifact = path.parent / f'{name}.json'
            assert item[field] == (read(artifact) if artifact.exists() else [])
            assert item['receipt'][f'{name}_sha256'] == (digest(artifact) if artifact.exists() else None)
    print(json.dumps(dict(
        decision=verdict, protocol_sha256=summary['protocol_sha256'], selection_sha256=protocol['selection_sha256'],
        retained_samples=sum(map(len, raw.values())), warmup=summary['warmup'], calibration_fixed=fixed,
        adaptive_rule=rule, adaptive_rule_scores={arm: mean(scores[arm].values()) for arm in role_cases['ema']},
        evaluation_scales=scales, comparisons=comparisons, timings_ms=timing,
        work={label: dict(budget=budget, flops=cost['flops_total'], flops_executed=cost['flops_total_executed'])
              for label, (budget, cost) in work.items()},
        controller_history=summary['controller_history'], discarded_attempts=summary['discarded_attempts'],
    ), indent=2))


if __name__ == '__main__':
    repo, root, tokens, manifest = map(Path, sys.argv[1:])
    main(repo, root, read(tokens), manifest)
