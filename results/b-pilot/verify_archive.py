"""Verify the published validation-only B pilot using the Python standard library."""

import argparse
from collections import Counter
from datetime import datetime
import gzip
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import mean, stdev
import sys
import tarfile


COMMIT = 'b2b9e7c05bb39078437b24baa47f80c36fcfc6d6'
PUBLISHER_INPUTS = {
    'evidence.tar.gz': '21308e99da6911858f122bc9d6d2626154619c4017bc6f57d52d072f4013891e',
    'source.tar.gz': '64108ffc178751ce09ef4b16e5d2428d09f0209da406fb70ae460e0456fdc5a4',
}
ORIGINAL_INVENTORY = 'd13e5366a1cecae076f5bd55dea94f916437a43db4c3d96c32a24e320fe9c44e'
SOURCE_TAR = '6ef8ebb8f6232154cc26c8d96770bb14aefc68338f9d265f818b3311928bb348'
OFFICIAL_SUMMARY = 'b69107fd84860df970d308b3929245fb7d6259e54fc8063492e51a492cd34625'
TOKENIZER = 'a15168ae52f4a1b1c80b270a5e18a2ce3e038b5e3772a1ad3982044602da0ae7'
DATA = {
    81: 'c0f90533ab42529c9a5a715a7d1c32a2046788008821453a4433c3d4c339b8f6',
    82: '1b793b661705a845f1d182d5029ce31098864cfcf08b7e836d43edae4af7febb',
}
JOBS = {81: '14168032', 82: '14168033'}
STEPS, WARMUP = 16, 3
MODEL = dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8,
             n_embd=512, window_pattern='SSSL')
SETTINGS = dict(model=MODEL, steps=STEPS, batch_size=8, train_sequences=488, training_tokens=262144,
                evaluation_interval=2, validation_sequences=544, test_sequences=0, checkpoint_interval=10,
                warmup_steps=WARMUP, execution='cached-suffix', world=1, probe_interval=0, mode='l40s',
                matmul_precision='high')
GROUPS = ('writers', 'hidden', 'hubs')
LOCAL = dict(q=2, v=20, gate=6, k=12, ve=8)
PHASES = ('clean', 'direct', 'embedding', 'hubs', 'head', 'local', 'scalars')
ALLOCATION = (*GROUPS, 'embedding', 'head', 'local', 'nrep')
COMPACT_FILES = ('config.json', 'metrics.jsonl', 'result.json')
RECEIPT_FILES = {*COMPACT_FILES, 'state.pt', 'best.pt'}
DATA_FILES = {'train_1M.pt', 'val.pt', 'test.pt'}
EXTRA_COMPARISONS = ('final_val', 'eval_seconds', 'checkpoint_seconds', 'peak_memory_gib', 'forward_equivalents')
PROFILES = {
    'b128-tilted': ([12, 8, 4, 4, 4, 4, 4, 4], [4] * 8, 8),
    'b128-uniform': ([4] * 8, [6] * 8, 16),
    'b256-tilted': ([32, 28, 12, 8, 4, 4, 4, 4], [8] * 4 + [6] * 4, 8),
    'b256-uniform': ([12] * 8, [8] * 4 + [6] * 4, 8),
}
POLICIES = {
    'measure-variance': ('variance', 'update', 0),
    'measure-agreement': ('agreement', 'update', 0),
    **{f'{policy}-{objective}-i{interval}': (policy, objective, interval)
       for policy, objective in (('variance', 'update'), ('variance', 'gradient'), ('agreement', 'update'))
       for interval in (1, 4, 8)},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(content):
    return sha256(content).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def encode(value, *, sort_keys=False):
    return (json.dumps(value, indent=2, sort_keys=sort_keys, allow_nan=False) + '\n').encode()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def checksum_index(content):
    entries = {}
    for row in content.decode().splitlines():
        checksum, name = row.split('  ', 1)
        require(is_digest(checksum) and name not in entries, f'invalid checksum entry for {name}')
        entries[name] = checksum
    return entries


def read_tar(content, *, directories=False):
    with tarfile.open(fileobj=BytesIO(content)) as archive:
        commit = archive.pax_headers.get('comment')
        members = {}
        seen = set()
        for item in archive:
            path = PurePosixPath(item.name)
            require(not path.is_absolute() and '..' not in path.parts and str(path) == item.name
                    and item.name not in seen, f'invalid or duplicate tar member {item.name}')
            seen.add(item.name)
            if directories and item.isdir():
                continue
            require(item.isfile(), f'expected regular tar member {item.name}')
            members[item.name] = archive.extractfile(item).read()
    return members, commit


def pinned_file(path, checksum):
    require(path.is_file() and not path.is_symlink(), f'missing regular file {path.name}')
    raw = path.read_bytes()
    require(digest(raw) == checksum, f'{path.name} checksum differs')
    return raw


def read_evidence(directory):
    expected = ''.join(f'{checksum}  {name}\n' for name, checksum in PUBLISHER_INPUTS.items()).encode()
    inventory = directory / 'SHA256SUMS'
    require(inventory.is_file() and not inventory.is_symlink() and inventory.read_bytes() == expected,
            'publisher inventory differs')
    members, _ = read_tar(pinned_file(directory / 'evidence.tar.gz', PUBLISHER_INPUTS['evidence.tar.gz']))
    raw_index = members.pop('evidence.sha256')
    require(digest(raw_index) == ORIGINAL_INVENTORY, 'original evidence inventory differs')
    originals = checksum_index(raw_index)
    require(len(originals) == 152 and members.keys() == originals.keys(), 'original evidence file roster differs')
    for name, checksum in originals.items():
        require(digest(members[name]) == checksum, f'original evidence checksum differs: {name}')
    return members


def verify_source(compressed, members, manifest):
    raw = gzip.decompress(compressed)
    require(digest(raw) == SOURCE_TAR, 'original source tar checksum differs')
    files, commit = read_tar(raw, directories=True)
    index = checksum_index(members['source.sha256'])
    require(commit == COMMIT and len(index) == 284 and files.keys() == index.keys(), 'source tar roster differs')
    for name, checksum in index.items():
        require(digest(files[name]) == checksum, f'source archive file differs: {name}')
    source = manifest['source']
    require(source['commit'] == COMMIT and len(source['files']) == 19
            and all(index[name] == checksum for name, checksum in source['files'].items()),
            'tracked source hashes differ')
    require(index['tokenizer/tokenizer.json'] == manifest['data']['tokenizer_sha256'] == TOKENIZER,
            'source tokenizer differs from prepared data')
    require(checksum_index(members['inputs.sha256']) == {
        name: digest(members[name]) for name in ('audit.py', 'audit.sbatch', 'source.sha256')
    }, 'native audit input hashes differ')


def no_test_results(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == 'test_enabled':
                require(item is False, 'test evaluation was enabled')
            elif key == 'test_sequences':
                require(type(item) is int and item == 0, 'test sequences were requested')
            elif key == 'test.pt' and value.keys() == DATA_FILES:
                require(is_digest(item), 'invalid test file identity')
            else:
                require('test' not in key.lower(), f'unexpected test field {key}')
            no_test_results(item)
    elif isinstance(value, list):
        for item in value:
            no_test_results(item)


def expected_cases():
    for name in (*PROFILES, *POLICIES):
        budget = 'B256' if name.startswith('b256') else 'B128'
        writers, hubs, embedding = PROFILES.get(name, PROFILES['b128-tilted'])
        recipe = dict(writers=writers, hidden=writers, hubs=hubs, embedding=embedding,
                      head=1024, local=LOCAL, nrep=2, lr=0.25, momentum=0.95, gamma=0.98)
        control = match = options = None
        if name in POLICIES:
            policy, objective, interval = POLICIES[name]
            control, match = 'b128-tilted', 'identical-start'
            options = dict(policy=policy, interval=interval, ema=0.7, rate=0.5,
                           minimum=4, budget='draws', objective=objective)
        elif name.endswith('uniform'):
            control = name.replace('uniform', 'tilted')
            match = 'direct-group-totals' if budget == 'B256' else 'direct-draws'
        direct_k = 256 if budget == 'B256' else 128
        yield dict(name=name, method='dust', requested_recipe=recipe, initial_recipe=recipe, allocation=options,
                   multiplex=None, control=control, match=match, budget_label=budget,
                   direct_k=direct_k, total_draws=direct_k + 1360)


def group_totals(recipe):
    return {**{group: sum(recipe[group]) for group in GROUPS}, 'embedding': recipe['embedding']}


def manifest_identity(members):
    manifest = json.loads(members['compact/manifest.json'])
    launch = json.loads(members['compact/launch.json'])
    no_test_results(manifest)
    require(launch == dict(commit=COMMIT, seeds=list(JOBS), matrix='b-pilot')
            and (manifest['version'], manifest['matrix'], manifest['tokens'], manifest['test_enabled'],
                 manifest['summary_path']) == (2, 'b-pilot', '1M', False, 'summary.json'), 'pilot identity differs')
    require(fingerprint(manifest['settings']) == fingerprint(SETTINGS), 'pilot settings differ')
    expected = list(expected_cases())
    names = [case['name'] for case in expected]
    require([case['name'] for case in manifest['cases']] == names, 'case roster differs')
    for actual, case in zip(manifest['cases'], expected):
        require(fingerprint(actual) == fingerprint(case), f"{case['name']}: recipe or matched control differs")
    roster = {case['name']: case for case in expected}
    for case in expected:
        if case['control']:
            left = group_totals(case['initial_recipe'])
            right = group_totals(roster[case['control']]['initial_recipe'])
            require((left == right) == (case['match'] != 'direct-draws'), 'matched control group totals differ')

    require(manifest['seeds'] == list(JOBS) == [row['seed'] for row in manifest['runs']], 'seed roster differs')
    for offset, run in enumerate(manifest['runs']):
        seed = run['seed']
        prefix = f'seed-{seed}'
        require(run == dict(seed=seed, path=prefix, order=names[offset:] + names[:offset],
                            paths={name: f'{prefix}/{name}' for name in names}), 'seed run order or paths differ')
    data, loaded = manifest['data'], manifest['loaded_data']
    require(data['tokenizer_sha256'] == TOKENIZER and is_digest(data['manifest_sha256'])
            and data['files'].keys() == DATA_FILES
            and all(map(is_digest, data['files'].values())), 'prepared data identity differs')
    for items, shapes in ((loaded['tensors'], {'train': [488, 2049], 'validation': [544, 2049]}),
                          (loaded['orders'], {str(seed): [488] for seed in JOBS})):
        require(items.keys() == shapes.keys()
                and all(items[key]['shape'] == shape and is_digest(items[key]['sha256'])
                        for key, shape in shapes.items()), 'loaded tensor or permutation identity differs')
    return manifest


def percentile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def number(value, name, *, minimum=0, maximum=math.inf):
    require(type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum,
            f'invalid {name}')
    return value


def selected_validation(rows):
    best = min((row for row in rows if 'val_loss' in row), key=lambda row: number(row['val_loss'], 'val_loss'))
    return best['step'], best['val_loss']


def local_layers(group, layers):
    return [layer for layer in range(layers) if group not in ('ve', 'gate') or (layers - 1 - layer) % 2 == 0]


def local_draws(recipe, layers):
    return sum(count * len(local_layers(group, layers)) for group, count in recipe['local'].items())


def update_work(recipe, settings):
    model = settings['model']
    batch, world = settings['batch_size'], settings['world']
    length, layers, width = (model[key] for key in ('sequence_len', 'n_layer', 'n_embd'))
    kv_width = width // model['n_head'] * model['n_kv_head']
    vocab = 64 * ((model['vocab_size'] + 63) // 64)
    tokens = length * batch
    head = 2 * tokens * width * vocab
    block_linear = 2 * tokens * (10 * width * width + 2 * width * kv_width)
    pattern = model['window_pattern']
    windows = [length if pattern[layer % len(pattern)] == 'L' else length // 2 for layer in range(layers)]
    windows[-1] = length
    direct = [sum(counts) for counts in zip(*(recipe[key] for key in GROUPS))]
    population = sum(direct) + recipe['embedding']
    local = {group: local_layers(group, layers) for group in recipe['local']}
    draws = population + recipe['head'] + 8 + local_draws(recipe, layers)

    def cost(dense):
        pairs = [length ** 2 if dense else sum(min(query, window) + 1 for query in range(length))
                 for window in windows]
        attention = [4 * batch * width * count for count in pairs]
        blocks = [block_linear + flops for flops in attention]
        clean = sum(blocks) + head
        suffixes = sum(count * (sum(blocks[start:]) + head) for start, count in enumerate(direct))
        local_work = sum((recipe['local'][group] + world) * sum(attention[layer] for layer in indices)
                         for group, indices in local.items())
        # Eight residual scalars use two full forwards each; there is one clean forward.
        return (17 + recipe['embedding']) * clean + suffixes + recipe['head'] * head * 256 // vocab + local_work, clean

    needed, clean = cost(False)
    dense, _ = cost(True)
    return dict(draws=draws, population=population, direct_forwards=population, flops=needed,
                flops_executed=dense, forward_equivalents=needed / clean)


def mutable_groups(options):
    return (*GROUPS, 'embedding') if options['policy'] == 'agreement' else (*GROUPS[:2], 'embedding')


def units(recipe, options):
    return {f'{group}.{layer}': count for group in mutable_groups(options) if group != 'embedding'
            for layer, count in enumerate(recipe[group])} | {'embedding': recipe['embedding']}


def check_recipe(previous, recipe, options):
    groups = mutable_groups(options)
    unchanged = previous.keys() - set(groups)
    require(recipe.keys() == previous.keys()
            and fingerprint({key: recipe[key] for key in unchanged}) ==
            fingerprint({key: previous[key] for key in unchanged}),
            'recipe changes a group outside the allocation policy')
    require(all(len(recipe[group]) == len(previous[group]) for group in groups if group != 'embedding'),
            'allocation changes the layer roster')
    counts = units(recipe, options)
    require(all(type(count) is int and count >= options['minimum'] and count % recipe['nrep'] == 0
                for count in counts.values()), 'allocation violates its minimum or quantum')
    require(sum(counts.values()) == sum(units(previous, options).values()), 'allocation changes the policy draw budget')
    return counts


def check_decision(row, active, options):
    decision = 'allocation_noise' in row
    require(decision == ('allocation_agreement' in row), 'incomplete allocation decision')
    if decision:
        require(options and options['interval'] and row['step'] % options['interval'] == 0,
                'decision outside allocation interval')
        keys = units(active, options).keys()
        for name, ceiling in (('allocation_noise', math.inf), ('allocation_agreement', 1)):
            require(row[name].keys() == keys, f'{name} unit roster differs')
            for value in row[name].values():
                number(value, name, maximum=ceiling)
    return decision


def close(actual, expected, name):
    require(math.isclose(number(actual, name), expected, rel_tol=1e-12, abs_tol=1e-12),
            f'{name} differs: {actual} != {expected}')


def verify_history(config, rows, result):
    no_test_results([config, rows, result])
    require([row['step'] for row in rows] == list(range(STEPS + 1))
            and all(type(row['step']) is int for row in rows), 'missing or duplicate update steps')
    valid_steps = [row['step'] for row in rows if 'val_loss' in row]
    require(valid_steps == [0, 1, *range(2, STEPS + 1, 2)], 'validation schedule differs')
    best_step, best_val = selected_validation(rows)
    require(type(result['best_step']) is int and (result['best_step'], result['best_val']) == (best_step, best_val),
            'result does not select the first validation minimum')
    require(result['history'] == [dict(step=0, val_loss=rows[0]['val_loss']), *rows[1:]], 'result history differs')

    case, settings = config['case'], config['settings']
    active, options = case['initial_recipe'], case['allocation']
    totals = dict.fromkeys(('draws', 'flops', 'flops_executed', 'forward_equivalents', 'train_seconds'), 0)
    require(rows[0].keys() == {*totals, 'step', 'val_loss', 'gpu_hours'}
            and all(number(rows[0][key], key) == 0 for key in (*totals, 'gpu_hours')),
            'step zero contains training work')
    elapsed, decision = 0, False
    changes, group_history, decision_steps = [], [], []
    phase_totals = dict.fromkeys(PHASES, 0)
    for row in rows[1:]:
        step = row['step']
        require(('allocation' in row) == (step == 1 or decision),
                f'step {step}: allocation disagrees with previous decision')
        if 'allocation' in row:
            allocation = row['allocation']
            require(isinstance(allocation, dict) and allocation.keys() == set(ALLOCATION),
                    'incomplete recorded allocation')
            recipe = {**active, **allocation}
            if step == 1:
                require(fingerprint(recipe) == fingerprint(active), 'first update uses a different initial recipe')
            else:
                require(recipe != active, 'allocation decision left the recipe unchanged')
                check_recipe(active, recipe, options)
            active = recipe
            work = update_work(active, settings)
            require((work['population'], work['draws']) == (case['direct_k'], case['total_draws']),
                    'effective recipe changes total draws')
            changes.append(dict(step=step, **allocation))

        for key in ('draws', 'flops', 'flops_executed'):
            totals[key] += work[key]
            require(number(row[key], key) == totals[key], f'step {step}: cumulative {key} differs')
        for key in ('population', 'direct_forwards'):
            require(number(row[key], key) == work[key], f'step {step}: {key} differs')
        totals['forward_equivalents'] += work['forward_equivalents']
        close(row['forward_equivalents'], totals['forward_equivalents'], 'forward_equivalents')
        for key in ('train_loss', 'step_host_ms', 'step_gpu_ms', 'peak_memory_gib'):
            number(row[key], key)
        require(row['step_host_ms'] > 0 and row['step_gpu_ms'] > 0, 'nonpositive step timer')
        totals['train_seconds'] += row['step_host_ms'] / 1000
        close(row['train_seconds'], totals['train_seconds'], 'train_seconds')
        close(row['gpu_hours'], totals['train_seconds'] / 3600, 'gpu_hours')
        elapsed = number(row['elapsed_seconds'], 'elapsed_seconds', minimum=max(elapsed, totals['train_seconds']))
        phases = row['phase_seconds']
        require(phases.keys() == phase_totals.keys(), 'phase roster differs')
        for phase, value in phases.items():
            require(number(value, f'{phase} phase_seconds') > 0, f'nonpositive {phase} phase_seconds')
            phase_totals[phase] += value
        require(math.fsum(phases.values()) <= row['step_host_ms'] / 1000, 'phase work exceeds the host step timer')
        if (decision := check_decision(row, active, options)):
            decision_steps.append(step)
        group_history.append(group_totals(active))

    timing = result['timing']
    for key, value in totals.items():
        if type(value) is int:
            require(number(timing['totals'][key], key) == value, f'final {key} differs')
        else:
            close(timing['totals'][key], value, f'final {key}')
    train = totals['train_seconds']
    parts = {name: number(timing['totals'][name], name) for name in ('eval_seconds', 'checkpoint_seconds',
                                                                     'probe_seconds', 'allocation_seconds')}
    require(parts['eval_seconds'] > 0 and parts['checkpoint_seconds'] > 0 and parts['probe_seconds'] == 0
            and (0 < parts['allocation_seconds'] <= train if options else parts['allocation_seconds'] == 0),
            'timing totals disagree with evaluated, saved or allocated work')
    full_elapsed = number(timing['elapsed_seconds'], 'full elapsed_seconds',
                          minimum=max(elapsed, train + parts['eval_seconds'] + parts['checkpoint_seconds']))
    require(timing['steps_kept'] == STEPS - WARMUP and timing['warmup_discarded'] == WARMUP,
            'wrong timing warmup scope')
    percentiles = {f'{clock}_{name}_ms': percentile([row[f'step_{clock}_ms'] for row in rows[WARMUP + 1:]], fraction)
                   for clock in ('host', 'gpu') for name, fraction in (('median', 0.5), ('p10', 0.1), ('p90', 0.9))}
    for name, value in percentiles.items():
        require(number(timing[name], name) == value, f'{name} differs from retained samples')
    close(timing['wall_seconds'], train, 'wall_seconds')
    close(timing['gpu_hours'], train / 3600, 'final gpu_hours')
    peak = max(row['peak_memory_gib'] for row in rows[1:])
    scope = 'step only; excludes data load and host->device copy unless inside the measured block'
    launch_bound = percentiles['host_median_ms'] > 1.3 * percentiles['gpu_median_ms']
    require(timing['peak_memory_gib'] == peak and timing['likely_launch_bound'] is launch_bound
            and timing['scope'] == scope, 'timing metadata differs from the step samples')

    metrics = dict(best_val=best_val, best_step=best_step, training_seconds=train, draws=totals['draws'],
                   population=work['population'], analytic_needed_flops=float(totals['flops']),
                   analytic_executed_flops=float(totals['flops_executed']),
                   allocation_seconds=parts['allocation_seconds'], **percentiles, elapsed_seconds=full_elapsed)
    details = dict(final_val=rows[-1]['val_loss'], validation_steps=valid_steps, eval_seconds=parts['eval_seconds'],
                   checkpoint_seconds=parts['checkpoint_seconds'], peak_memory_gib=peak,
                   forward_equivalents=totals['forward_equivalents'], phase_seconds=phase_totals,
                   allocation_decisions=decision_steps, direct_group_totals_by_step=group_history)
    return dict(metrics=metrics, allocation_history=changes), details, active


def tensor_layout():
    layout = {}

    def tensor(name, *shape, dtype='float32'):
        layout[name] = dict(shape=list(shape), dtype=f'torch.{dtype}')

    tensor('resid_lambdas', 8)
    tensor('x0_lambdas', 8)
    tensor('transformer.wte.weight', 4096, 512, dtype='bfloat16')
    tensor('lm_head.weight', 4096, 512)
    for layer in range(8):
        block = f'transformer.h.{layer}'
        for matrix in ('c_q', 'c_k', 'c_v', 'c_proj'):
            tensor(f'{block}.attn.{matrix}.weight', 512, 512)
        tensor(f'{block}.mlp.c_fc.weight', 2048, 512)
        tensor(f'{block}.mlp.c_proj.weight', 512, 2048)
        if layer in local_layers('ve', 8):
            tensor(f'{block}.attn.ve_gate.weight', 8, 32)
            tensor(f'value_embeds.{layer}.weight', 4096, 512, dtype='bfloat16')
    return layout


def check_rng(states, seed):
    require(states.keys() == {'torch_cpu', 'torch_cuda', 'perturbation_cuda'}, 'RNG receipt roster differs')
    cpu = states['torch_cpu']
    require(cpu['shape'] == [5056] and cpu['dtype'] == 'torch.uint8' and cpu['seed'] == seed
            and is_digest(cpu['sha256']), 'CPU RNG receipt differs')
    for key, expected in (('torch_cuda', seed), ('perturbation_cuda', seed + 3)):
        state = states[key]
        raw = bytes.fromhex(state['bytes_hex'])
        offset = int.from_bytes(raw[8:], 'little', signed=True)
        require(state['dtype'] == 'torch.uint8' and state['shape'] == [16] and len(raw) == 16
                and state['sha256'] == digest(raw) and offset >= 0 and offset % 4 == 0
                and state['offset'] == offset and int.from_bytes(raw[:8], 'little') == state['seed'] == expected,
                f'{key} receipt has inconsistent Philox bytes')


def check_next_recipe(checkpoint, last, active, options):
    recipe, allocator = checkpoint['next_recipe'], checkpoint['allocator']
    changed = fingerprint(recipe) != fingerprint(active)
    require(changed == ('allocation_noise' in last), 'next recipe disagrees with final decision')
    if options is None:
        require(allocator is None, 'fixed checkpoint has allocator state')
        return
    counts = check_recipe(active, recipe, options)
    require(allocator.keys() == {'counts', 'variance', 'signal'}
            and fingerprint(allocator['counts']) == fingerprint(counts),
            'checkpoint allocator counts disagree with next recipe')
    variance, signal = allocator['variance'], allocator['signal']
    require(variance.keys() == signal.keys() == counts.keys(), 'checkpoint allocator moment roster differs')
    for name, values in (('variance', variance), ('signal', signal)):
        for value in values.values():
            number(value, name, minimum=-math.inf)
    if 'allocation_noise' in last:
        ceiling = 1000 * sum(counts.values())
        for unit, count in counts.items():
            value = variance[unit]
            ratio = value / max(signal[unit], value / ceiling) if value > 0 else 0.0
            require(last['allocation_noise'][unit] == math.sqrt(max(value, 0.0))
                    and last['allocation_agreement'][unit] == 1 / (1 + 2 * ratio / count),
                    'final allocation decision differs from saved moments')


def completion(files):
    receipt = json.loads(files['complete.json'])
    require(receipt.keys() == RECEIPT_FILES and all(map(is_digest, receipt.values())), 'bad completion receipt')
    for name in COMPACT_FILES:
        require(digest(files[name]) == receipt[name], f'completion receipt differs for {name}')
    return receipt


def verify_checkpoint(checkpoint, metadata, files, receipt, rows, active, metrics):
    seed, case = metadata['seed'], metadata['case']
    require(checkpoint['checksums'] == receipt and checkpoint['receipt_sha256'] == digest(files['complete.json']),
            'checkpoint completion receipt differs')
    require(checkpoint['updates'] == STEPS
            and (checkpoint['best_step'], checkpoint['best_val']) == (metrics['best_step'], metrics['best_val']),
            'checkpoint training step or selected validation differs')
    expected = dict(model=MODEL, recipe=case['requested_recipe'], seed=seed, world=1, suffix=True,
                    batch_size=SETTINGS['batch_size'], data_sha256=DATA[seed], allocation=case['allocation'],
                    multiplex=None, test_enabled=False, metadata_sha256=fingerprint(metadata))
    require(fingerprint(checkpoint['fingerprint']) == fingerprint(expected), 'checkpoint fingerprint differs')
    require(checkpoint['optimizer_momentum_indices'] == list(range(60)),
            'checkpoint optimizer momentum indices differ')
    stats = checkpoint['stats']
    require(stats.keys() == receipt.keys() | {'complete.json'}, 'checkpoint file stats roster differs')
    for name, stamp in stats.items():
        require(stamp.keys() == {'bytes', 'inode', 'mtime_ns'} and all(type(x) is int and x > 0 for x in stamp.values())
                and (name not in files or len(files[name]) == stamp['bytes']), f'checkpoint stats differ for {name}')
    check_rng(checkpoint['rng'], seed)
    check_next_recipe(checkpoint, rows[-1], active, case['allocation'])


def read_stdout(content):
    cases = {}
    for line in content.decode().splitlines():
        if line.startswith('Running '):
            name = PurePosixPath(line.removeprefix('Running ')).name
            require(name not in cases, f'duplicate launch in stdout: {name}')
            cases[name] = dict(rows=[], completion=[])
        elif line.startswith('{'):
            cases[name]['rows'].append(json.loads(line))
        elif line.startswith('Best validation: '):
            cases[name]['completion'].append(line)
        else:
            raise ValueError(f'unexpected trainer stdout: {line!r}')
    return cases


def job_accounting(members):
    names = (
        ('scheduler.txt', {'14168031': ('COMPLETED', '0:0'), **{job: ('COMPLETED', '0:0') for job in JOBS.values()}}),
        ('scheduler-14175218.txt', {'14175218': ('FAILED', '1:0')}),
        ('scheduler-14175311.txt', {'14175311': ('COMPLETED', '0:0')}),
    )
    jobs = {}
    for path, expected in names:
        header, *rows = (line for line in members[path].decode().splitlines() if '|' in line)
        records = [dict(zip(header.split('|'), row.split('|'), strict=True)) for row in rows]
        for job, (state, exit_code) in expected.items():
            root, batch, external = [row for row in records if row['JobID'].split('.')[0] == job]
            require([row['JobID'] for row in (root, batch, external)] == [job, f'{job}.batch', f'{job}.extern']
                    and all((row['State'], row['ExitCode']) == (state, exit_code) for row in (root, batch))
                    and (external['State'], external['ExitCode']) == ('COMPLETED', '0:0'),
                    f'wrong scheduler completion for job {job}')
            hours, minutes, seconds = map(int, root['Elapsed'].split(':'))
            elapsed = 3600 * hours + 60 * minutes + seconds
            start, end = (datetime.fromisoformat(root[key]) for key in ('Start', 'End'))
            require((end - start).total_seconds() == elapsed and elapsed > 0, f'wrong scheduler elapsed time for {job}')
            gpu = 'gres/gpu:l40s=1' in root['AllocTRES'].split(',')
            require(gpu == (job in JOBS.values()), f'wrong accelerator allocation for {job}')
            jobs[job] = dict(state=state, exit_code=exit_code, elapsed_seconds=elapsed, node=root['NodeList'])
    require(members['submission.txt'].strip() == b'14175218' and members['submission-r2.txt'].strip() == b'14175311'
            and b"module 'ab_experiment' has no attribute 'read_records'" in members['audit-14175218.log']
            and b'from ab_results import read_records' in members['audit.py'],
            'native audit retry receipts differ')
    return jobs


def distribution(values):
    return dict(n=len(values), mean=mean(values), sample_std=stdev(values),
                minimum=min(values), maximum=max(values))


def metric_columns(rows):
    return {key: distribution([row[key] for row in rows]) for key in rows[0]}


def paired_comparison(treatments, controls, *, elapsed=False):
    require(treatments.keys() == controls.keys() == JOBS.keys(), 'paired seed roster differs')
    percentages = {'training_seconds', 'analytic_needed_flops', 'analytic_executed_flops'}
    if elapsed:
        percentages.add('elapsed_seconds')
    paired = []
    for seed in JOBS:
        measured, base = treatments[seed], controls[seed]
        require(measured.keys() == base.keys(), 'paired metric roster differs')
        delta = {key: measured[key] - base[key] for key in base if key != 'best_step'}
        reduction = {key: 100 * (1 - measured[key] / base[key]) for key in delta
                     if key.endswith('_ms') or key in percentages}
        paired.append(dict(seed=seed, delta=delta, reduction_percent=reduction))
    return dict(seeds=paired, delta=metric_columns([row['delta'] for row in paired]),
                reduction_percent=metric_columns([row['reduction_percent'] for row in paired]))


def compare_cases(cases, runs, *, detailed=False):
    def columns(name):
        by_seed = {}
        for seed, run in runs.items():
            row = run['cases'][name]
            extra = {key: row[key] for key in EXTRA_COMPARISONS} if detailed else {}
            by_seed[seed] = {**row['metrics'], **extra}
        return by_seed

    return [
        dict(case=name, control=case['control'], match=case['match'],
             **paired_comparison(columns(name), columns(case['control']), elapsed=detailed))
        for name, case in cases.items() if case['control']
    ]


def verify_evidence(members):
    manifest = manifest_identity(members)
    jobs = job_accounting(members)
    audit = json.loads(members['checkpoints.json'])
    no_test_results(audit)
    manifest_hash = digest(members['compact/manifest.json'])
    campaign_hash = fingerprint(manifest)
    summary_bytes = members['summary.json']
    runtime = json.loads(members['compact/seed-81/runtime.json'])
    require((runtime['device'], runtime['gpu'], runtime['torch'], runtime['cuda'], runtime['autocast'],
             runtime['matmul_precision'], runtime['torch_threads']) ==
            ('cuda:0', 'NVIDIA L40S', '2.10.0+cu128', '12.8', 'bfloat16', 'high', 8), 'GPU runtime differs')
    require(digest(summary_bytes) == OFFICIAL_SUMMARY and audit['status'] == 'pass'
            and audit['manifest_sha256'] == manifest_hash and audit['summary_sha256'] == OFFICIAL_SUMMARY,
            'official summary or native audit identity differs')
    require(all(audit[key] == manifest[key] for key in ('source', 'data', 'loaded_data'))
            and audit['runtime'] == runtime and audit['expected_layout'] == tensor_layout(),
            'native audit metadata or tensor layout differs')

    cases = {case['name']: case for case in manifest['cases']}
    expected = [(run['seed'], name) for run in manifest['runs'] for name in run['order']]
    receipt_order = [(entry['seed'], entry['case']) for entry in audit['cases']]
    require(receipt_order == expected, 'native checkpoint roster differs')
    checkpoints = dict(zip(expected, audit['cases']))
    audit_log = members['audit-14175311.log'].decode().splitlines()
    require([line for line in audit_log if line.startswith('Verified checkpoint')] ==
            [f'Verified checkpoint and receipt for seed {seed} {name}' for seed, name in expected]
            and audit_log[-1].startswith('All 30 cases verified; evidence saved to '), 'native checkpoint log differs')

    official_rows, detail_rows = {}, {}
    for run in manifest['runs']:
        seed, path, order = (run[key] for key in ('seed', 'path', 'order'))
        prefix, job = f'compact/{path}/', JOBS[seed]
        require(json.loads(members[prefix + 'runtime.json']) == runtime, 'training runtimes differ between seeds')
        snapshot = members[f'{prefix}nvidia-smi-{job}.txt']
        require(b'NVIDIA L40S' in snapshot and b'Driver Version: 550.54.14' in snapshot, 'startup GPU snapshot differs')
        stdout = read_stdout(members[f'{prefix}job-{job}.log'])
        require(list(stdout) == order, f'seed {seed}: stdout case roster or order differs')
        reports, details, losses = {}, {}, {}
        for name in order:
            case = cases[name]
            metadata = dict(campaign_sha256=campaign_hash, case=case, settings=SETTINGS, seed=seed,
                            runtime=runtime, test_enabled=False, data=dict(**manifest['loaded_data']['tensors'],
                            order=manifest['loaded_data']['orders'][str(seed)]))
            folder = f"compact/{run['paths'][name]}/"
            files = {file: members[folder + file] for file in (*COMPACT_FILES, 'complete.json')}
            require(fingerprint(json.loads(files['config.json'])) == fingerprint(metadata),
                    f'seed {seed} {name}: case configuration differs')
            receipt = completion(files)
            rows = [json.loads(line) for line in files['metrics.jsonl'].splitlines()]
            result = json.loads(files['result.json'])
            checkpoint = checkpoints[seed, name]
            try:
                reports[name], detail, active = verify_history(metadata, rows, result)
                metrics = reports[name]['metrics']
                verify_checkpoint(checkpoint, metadata, files, receipt, rows, active, metrics)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f'seed {seed} {name}: {error}') from error
            require(rows == stdout[name]['rows'] and stdout[name]['completion'] ==
                    [f"Best validation: {metrics['best_val']:.4f} (step {metrics['best_step']})"],
                    f'seed {seed} {name}: history or completion differs from job stdout')
            details[name] = dict(**reports[name], **detail, initial_recipe=case['initial_recipe'],
                                 next_recipe=checkpoint['next_recipe'], checkpoint_hashes=dict(
                                     state=receipt['state.pt'], best=receipt['best.pt'],
                                     completion=checkpoint['receipt_sha256']))
            losses[name] = [(row.get('train_loss'), row.get('val_loss')) for row in rows]

        base = losses['b128-tilted']
        require(all(rows[0] == base[0] for rows in losses.values()), 'cases differ at initial validation')
        require(all(losses[name] == base for name in ('measure-variance', 'measure-agreement')),
                'measurement-only loss trajectory differs from fixed B128 tilted')
        require(sum(row['metrics']['elapsed_seconds'] for row in reports.values()) <= jobs[job]['elapsed_seconds'],
                'summed case elapsed time exceeds scheduler elapsed')
        official_rows[seed] = dict(seed=seed, runtime=runtime, order=order,
                                   cases={name: reports[name] for name in cases})
        detail_rows[seed] = dict(seed=seed, job=job, order=order, cases=details)

    official = dict(matrix='b-pilot', mode='l40s', warmup_steps=WARMUP, source=manifest['source'],
                    data=manifest['data'], runtime=runtime, seeds=list(official_rows.values()),
                    cases={name: metric_columns([row['cases'][name]['metrics'] for row in official_rows.values()])
                           for name in cases},
                    comparisons=compare_cases(cases, official_rows))
    rebuilt = encode(official)
    require(rebuilt == summary_bytes, 'recomputed official summary differs')
    details = [case for seed in detail_rows.values() for case in seed['cases'].values()]
    recipe = cases['b128-tilted']['initial_recipe']
    fixed_draws = dict(head=recipe['head'], local=local_draws(recipe, MODEL['n_layer']), scalars=8)
    draws = {**fixed_draws, **{budget: direct + sum(fixed_draws.values())
                              for budget, direct in (('B128', 128), ('B256', 256))}}
    checkpoint_audit = dict(
        job='14175311', cases=len(checkpoints), sha256=digest(members['checkpoints.json']), limits=audit['limits'],
        tensor_dtypes=dict(Counter(entry['dtype'] for entry in audit['expected_layout'].values())),
    )
    paired = dict(
        status='pass', cases=len(details), warmup_steps=WARMUP, draws_per_update=draws,
        updates=sum(len(case['direct_group_totals_by_step']) for case in details),
        validation_records=sum(len(case['validation_steps']) for case in details),
        source=manifest['source'], data=manifest['data'], loaded_data=manifest['loaded_data'],
        manifest_sha256=manifest_hash, official_summary_sha256=OFFICIAL_SUMMARY, runtime=runtime,
        jobs=jobs, checkpoint_audit=checkpoint_audit, seeds=list(detail_rows.values()),
        comparisons=compare_cases(cases, detail_rows, detailed=True),
    )
    return paired, rebuilt


def verify_archive(directory):
    members = read_evidence(directory)
    compressed_source = pinned_file(directory / 'source.tar.gz', PUBLISHER_INPUTS['source.tar.gz'])
    verify_source(compressed_source, members, json.loads(members['compact/manifest.json']))
    return verify_evidence(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    parser.add_argument('--official-summary', action='store_true', help='emit the original campaign summary format')
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.exit(1, 'Python 3.11 or newer is required for exact sample standard deviations.\n')
    try:
        paired, official = verify_archive(args.directory)
        output = official if args.official_summary else encode(paired, sort_keys=True)
    except (OSError, KeyError, TypeError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f'Verification failed: {error}\n')
    sys.stdout.buffer.write(output)


if __name__ == '__main__':
    main()
