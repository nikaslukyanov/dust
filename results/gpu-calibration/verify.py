import argparse
from contextlib import contextmanager
from dataclasses import asdict
from decimal import Decimal
import gzip
from hashlib import sha256
from io import BytesIO
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys
import tarfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from trace_audit import PHASES, audit_trace, require


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'
SOURCE = '77e0ca3140b7f3b4a3b0c3a5a2a975881d237ba6'
INVENTORY_SHA256 = '4aa7f52c1dfc2b4a2d078f325e5054ffc0a85482c1e220598c809e1adfb3a503'
ARCHIVE_SHA256 = '9ab3bbc44462998d5df3c335bcaa560746da0531513fb9d5e47ae7531b68e649'
MODEL_SHA256 = '65daa6215b6ef81e805a1a7f4acf5240963639f6fcdd6f6c9396ebde6e6ef026'
CASES = ('stock', 'matched', 'split', 'hadamard', 'rademacher')
PACKAGING = {
    'slurm-accounting.txt': 'fd962415539b80c85558d7f333b8eda1b1b096c596f02432d57ce58616072d2a',
    'launch.json': 'c13e1d3410aaf43ee603aacc8ff64555138ec2417d73217d566166f6c5e597a8',
    'pack.py': 'cce8c2fb6a6ed3d327a1659bb61b5476f344e69ec0469de81fc9f44950166fa2',
    'pack.sbatch': 'ebeab12e5ff1cac24f669a817b653cc2820f5add2fea7a065f8941495f13dc21',
    'inputs.sha256': 'ece8fef60884c2ab29289b2850108d53dd526d67611c9b5343c14e36d7a38fff',
    'submission.txt': '81424b484dd653e00c982199811aed48e86b32963c7c02fc3643dc4e4481773e',
    'job-14167981.log': '815b3dedfdaf06bbff8e118ee0af9ef64b1398b1d746187d7e2cc90957ece18f',
}
CASE_MEMBERS = ('manifest.json', 'result.json', 'profile.txt', 'trace.json', 'trace-summary.json', 'comparison.json')
CAPTURE_MEMBERS = ('source.tar', 'launch.json', 'calibrate.sbatch', 'inputs.sha256', 'job-14167477.log',
                   'environment.txt', 'nvidia-smi.txt')
COMPRESSED = ('trace.json', 'source.tar')


def read_json(path):
    return json.loads(path.read_text())


def compare(actual, expected, label):
    if isinstance(actual, dict) and isinstance(expected, dict):
        require(actual.keys() == expected.keys(), f'{label}: field names differ')
        for name in actual:
            compare(actual[name], expected[name], f'{label}.{name}')
    elif isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        require(len(actual) == len(expected), f'{label}: row counts differ')
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f'{label}[{index}]')
    else:
        equal = isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-8) if (
            isinstance(actual, float) and type(expected) in (float, int)) else actual == expected
        require(equal, f'{label}: got {actual!r}, expected {expected!r}')


def read_inventory(root):
    raw = (root / 'identity.json').read_bytes()
    require(sha256(raw).hexdigest() == INVENTORY_SHA256, 'pinned inventory digest mismatch')
    inventory = json.loads(raw)
    compare(inventory['source_commit'], SOURCE, 'inventory source')
    compare(inventory['archive'], dict(name='records.tar.gz', bytes=65580030, sha256=ARCHIVE_SHA256), 'archive')
    require(inventory['files'].keys() == set(CAPTURE_MEMBERS) |
            {f'{case}/{member}' for case in CASES for member in CASE_MEMBERS}, 'wrong capture roster')
    return inventory


def verify_member(path, expected):
    opener = gzip.open if path.suffix == '.gz' else open
    digest, length = sha256(), 0
    try:
        with opener(path, 'rb') as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
                length += len(block)
    except (EOFError, OSError) as error:
        raise ValueError(f'{path.name}: {error}') from error
    compare(dict(bytes=length, sha256=digest.hexdigest()), expected, path.name)


def check_accounting(root):
    for name, digest in PACKAGING.items():
        raw = (root / name).read_bytes()
        require(sha256(raw).hexdigest() == digest, f'pinned {name} digest mismatch')
    lines = (root / 'slurm-accounting.txt').read_text().splitlines()
    records = {row[0]: row for row in (line.split('|') for line in lines)}
    jobs = {
        '14167477': ('637', '12', '64G', 'ins039', 'gres/gpu:l40s=1'),
        '14167981': ('38', '2', '4G', 'ins075', None),
    }
    require(records.keys() == {job + suffix for job in jobs for suffix in ('', '.batch', '.extern')},
            'unexpected Slurm records')
    for job, (seconds, cpus, memory, node, gpu) in jobs.items():
        for suffix in ('', '.batch', '.extern'):
            row = records[job + suffix]
            compare(row[2:6], ['COMPLETED', '0:0', seconds, cpus], f'Slurm {row[0]} status')
            compare(row[8], node, f'Slurm {row[0]} node')
        row = records[job]
        compare(row[6], memory, f'Slurm {job} memory')
        resources = row[7].split(',')
        require(f'cpu={cpus}' in resources and (gpu in resources if gpu else 'gres/gpu=1' not in resources),
                f'Slurm {job} resources mismatch')
    require('--dependency=afterok:14167477' in read_json(root / 'launch.json')['sbatch_argv']
            and (root / 'submission.txt').read_text().strip() == '14167981', 'wrong packaging job dependency')
    packed = json.loads((root / 'job-14167981.log').read_text().splitlines()[-1])
    compare(packed, dict(files=37, archive_bytes=65580030, archive_sha256=ARCHIVE_SHA256), 'packaging log')
    return records


def source_members(stream):
    with tarfile.open(fileobj=stream) as tar:
        return {member.name: tar.extractfile(member).read() for member in tar if member.isfile()}


def check_source(path):
    with gzip.open(path, 'rb') as stream:
        staged = source_members(stream)
    committed = subprocess.check_output(['git', 'archive', '--format=tar', SOURCE], cwd=HERE.parents[1])
    compare({name: sha256(raw).hexdigest() for name, raw in staged.items()},
            {name: sha256(raw).hexdigest() for name, raw in source_members(BytesIO(committed)).items()},
            'staged source versus Git')
    return staged


def timing_quantiles(samples):
    require(len(samples) == 5 and all(isfinite(value) and value > 0 for value in samples),
            'expected five positive ordinary samples')
    deciles = quantiles(samples, n=10, method='inclusive')
    return {'median': median(samples), 'p10': deciles[0], 'p90': deciles[-1], 'range': [min(samples), max(samples)]}


def check_timing(timing):
    compare([timing['warmup_discarded'], timing['steps_kept']], [3, 5], 'ordinary timing protocol')
    for series, prefix in [('host', 'host'), ('cuda_event', 'gpu')]:
        actual = timing_quantiles(timing[f'{series}_ms'])
        expected = {key: timing[f'{prefix}_{key}_ms'] for key in ('median', 'p10', 'p90')}
        compare(actual, dict(expected, range=timing[f'{series}_range_ms']), series)
    require(isfinite(timing['peak_memory_gib_including_warmup']) and timing['peak_memory_gib_including_warmup'] > 0,
            'invalid peak allocation')


def check_manifest(case, manifest, result, inventory, launch, staged):
    compare([manifest['command'], manifest['mode'], manifest['seed'], manifest['checkpoint']],
            ['calibrate', 'l40s', 42, None], 'manifest protocol')
    compare(manifest['options'], dict(case=case, warmup=3, repeats=5), 'manifest options')
    compare(manifest['execution'], dict(suffix=True, world=1, multiplex=case if case in CASES[3:] else None,
                                        precision='bf16', float32_matmul_precision='high',
                                        perturbation_rng=dict(initial_seed=45, reseed_before_estimate=False),
                                        split=case == 'split', collector='kineto', active=1, scope='estimate'),
            'manifest execution')
    compare(manifest['config'], dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8,
                                     n_embd=512, window_pattern='SSSL', batch_size=8), 'model config')
    compare(manifest['source']['commit'], SOURCE, 'manifest source commit')
    compare(manifest['source']['launch_sha256'], inventory['files']['launch.json']['sha256'], 'manifest launch digest')
    source_files = manifest['source']['files']
    compare(source_files, {name: sha256(staged[name]).hexdigest() for name in source_files}, 'manifest source files')
    compare(manifest['cwd'], launch['output'] + '/source', 'source directory')
    command = launch['commands'][CASES.index(case)]
    compare(manifest['reproduction_argv'][:-1], command[:-1], 'manifest command')
    require(command[-1] == '$scratch' and manifest['reproduction_argv'][-1] == manifest['data_dir']
            and manifest['data_dir'].startswith('/tmp/dust-calibration-14167477-'), 'capture data staging mismatch')
    compare(manifest['model_state']['sha256'], MODEL_SHA256, 'before state-dict hash')
    compare(result['model_state_sha256_after'], MODEL_SHA256, 'after state-dict hash')
    compare({key: manifest['model_state'][key] for key in ('model_seed', 'checkpoint', 'initialization')},
            dict(model_seed=42, checkpoint=None, initialization='seeded'), 'model initialization')
    compare(manifest['data'], dict(
        manifest_sha256='72ef758235245db94b56c3958dca85d1f3b81cdc623b3ed17c82199bdda2d215',
        tokenizer_sha256=sha256(staged['tokenizer/tokenizer.json']).hexdigest(),
        files={'train_1M.pt': 'f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d'},
        source='train_1M.pt', first_row=0, row_count=8, dtype='torch.int64', shape=[8, 2049],
        tensor_sha256='1e204526b83e3fa1e27e5f0aa50f35129fff84b34bbfb7d2e4993acb6a3e8951'), 'data identity')
    compare(manifest['runtime'], dict(device='cuda:0', python='3.11.5', torch='2.10.0+cu128', system='Linux',
                                     architecture='x86_64', torch_threads=11, gpu='NVIDIA L40S',
                                     gpu_memory_bytes=47803596800, compute_capability=[8, 9], cuda='12.8',
                                     cuda_visible_devices='0', float32_matmul_precision='high',
                                     deterministic_algorithms=False, cuda_matmul_allow_tf32=True,
                                     cudnn=dict(enabled=True, deterministic=False, benchmark=False, allow_tf32=True)),
            'runtime')


def check_capture(root, inventory):
    files = inventory['files']
    paths = {name: name + '.gz' if Path(name).name in COMPRESSED else name for name in files}
    require({p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()} == set(paths.values()),
            'missing or unexpected capture files')
    for name, path in paths.items():
        verify_member(root / path, files[name])
    launch = read_json(root / 'launch.json')
    compare(launch['cases'], CASES, 'launch case order')
    compare(launch['commit'], SOURCE, 'launch commit')
    compare(launch['source_archive_sha256'], files['source.tar']['sha256'], 'launch source archive')
    hashes = {name: digest for digest, name in (line.split() for line in (root / 'inputs.sha256').read_text().splitlines())}
    compare(hashes, {name: files[name]['sha256'] for name in ('calibrate.sbatch', 'source.tar', 'launch.json')},
            'GPU staging hashes')
    env = (root / 'environment.txt').read_text().splitlines()
    compare(env[:3], ['Slurm job 14167477', 'Allocated CPU threads 11', 'ins039'], 'GPU job environment')
    require('#SBATCH --cpus-per-task=8' in (root / 'calibrate.sbatch').read_text().splitlines(), 'CPU request differs')
    return launch, check_source(root / 'source.tar.gz')


def check_case(path, inventory, launch, staged, roofline):
    case = path.name
    manifest, result, saved, comparison = (read_json(path / name) for name in
        ('manifest.json', 'result.json', 'trace-summary.json', 'comparison.json'))
    reports = (result, saved, comparison)
    require(all(report['status'] == 'complete' for report in reports) and result['reason'] is None
            and comparison['reason'] is None and saved['reasons'] == [], 'capture is incomplete')
    compare(result['artifacts'], dict(manifest='manifest.json', result='result.json', table='profile.txt',
             trace='trace.json', trace_summary='trace-summary.json', comparison='comparison.json'), 'result artifact paths')
    check_manifest(case, manifest, result, inventory, launch, staged)
    cal = result['calibration']
    compare([cal['collector'], cal['active'], cal['record_shapes'], cal['profile_memory'],
             cal['trace_reducer']['returncode'], cal['comparison_status'], cal['comparison_reason']],
            ['kineto', 1, False, False, 0, 'complete', None], 'result protocol')
    timing = cal['ordinary_timing']
    check_timing(timing)
    compare(timing, comparison['ordinary_timing'], 'comparison timing binding')
    bindings = {name: inventory['files'][f'{case}/{name}']['sha256']
                for name in ('manifest.json', 'trace.json', 'profile.txt', 'trace-summary.json')}
    compare(comparison['input_sha256'], bindings, 'comparison inputs')
    compare(saved['input'], dict(format='kineto', path=f"{launch['output']}/{case}/trace.json",
                                 sha256=bindings['trace.json'], schema_version=1), 'trace input')
    compare(cal['trace_reducer']['argv'][2:], saved['argv'], 'trace reducer invocation')
    compare([saved['schema_version'], result['schema_version'], manifest['schema_version'], comparison['schema_version']],
            [1, 2, 2, 1], 'report schemas')
    with gzip.open(path / 'trace.json.gz', 'rb') as stream:
        raw, sdpa, cpu_us, phase_calls = audit_trace(json.load(stream, parse_float=Decimal))
    compare(raw, {name: value for name, value in saved.items() if name not in ('input', 'argv', 'schema_version')},
            'independent raw trace reduction')
    compare(sdpa, cal['sdpa'], 'SDPA evidence')
    compare(sdpa, comparison['sdpa'], 'comparison SDPA evidence')
    compare(cpu_us, cal['annotation_cpu_total_us'], 'CPU annotations')
    compare(cpu_us, comparison['annotation_cpu_total_us'], 'comparison CPU annotations')
    analytic, modeled, modeled_mfu = audit_model(case, manifest, timing, raw, phase_calls, comparison, roofline)
    return dict(raw_trace=raw, sdpa=sdpa, sdpa_calls_by_issuing_phase=phase_calls,
                annotation_cpu_total_us=cpu_us, ordinary_timing=timing,
                arithmetic_cost=analytic, modeled_comparison=modeled, analytic_mfu=modeled_mfu)

@contextmanager
def frozen_roofline(staged):
    names = ('groups', 'accounting', 'multiplexing', 'roofline')
    modules = {name: ModuleType(name) for name in (*names, 'torch')}
    with patch.dict(sys.modules, modules):
        for name in names:
            path = f'new_implementation/{name}.py'
            exec(compile(staged[path], path, 'exec'), vars(modules[name]))
        yield modules['roofline']


def estimate_costs(config, recipe, coded):
    layers, length = config.n_layer, config.sequence_len
    tokens = config.batch_size * length
    width = config.n_embd
    kv = config.n_kv_head * (width // config.n_head)
    vocab = (config.vocab_size + 63) // 64 * 64
    value_layers = range((layers - 1) % 2, layers, 2)
    eligible = {group: value_layers if group in ('gate', 've') else range(layers) for group in recipe.local}
    by_layer = list(zip(recipe.writers, recipe.hidden, recipe.hubs))
    passes = [writer + (0 if coded else hidden) for writer, hidden, _ in by_layer]
    head = 2 * tokens * width * vocab
    block_linear = 2 * tokens * width * (10 * width + 2 * kv)
    windows = [length if i == layers - 1 or config.window_pattern[i % len(config.window_pattern)] == 'L'
               else length // 2 for i in range(layers)]
    draws = dict(writers=sum(recipe.writers), hidden=sum(recipe.hidden), hubs=sum(recipe.hubs),
                 embedding=recipe.embedding, head=recipe.head, scalars=8,
                 **{group: recipe.local[group] * len(indices) for group, indices in eligible.items()})
    population = sum(draws[key] for key in ('writers', 'hidden', 'hubs', 'embedding'))
    direct_forwards = sum(passes) + draws['hubs'] + recipe.embedding
    cost = {}
    for label in ('needed', 'dense_executed'):
        pairs = [sum(min(i, window) + 1 for i in range(length)) if label == 'needed' else length ** 2
                 for window in windows]
        attention = [4 * config.batch_size * width * count for count in pairs]
        blocks = [block_linear + operation for operation in attention]
        suffix = [sum(blocks[i:]) + head for i in range(layers)]
        clean = suffix[0]
        group_flops = dict(
            writers=sum(block * count for block, count in zip(suffix, recipe.writers)),
            hidden=0 if coded else sum(block * count for block, count in zip(suffix, recipe.hidden)),
            hubs=sum(block * count for block, count in zip(suffix, recipe.hubs)),
            embedding=recipe.embedding * clean, head=recipe.head * head * 256 // vocab, scalars=16 * clean,
            **{group: (recipe.local[group] + 1) * sum(attention[i] for i in indices)
               for group, indices in eligible.items()},
        )
        total = clean + sum(group_flops.values())
        cost[label] = dict(suffix=True, world=1, batch=config.batch_size, draws=draws, total_draws=sum(draws.values()),
                           population_K=population, flops_total=total, flops_per_group=group_flops,
                           flops_clean_forward=clean, forward_equivalents=total / clean,
                           forward_equivalents_per_gpu=total / clean, direct_forwards=direct_forwards,
                           count='needed' if label == 'needed' else 'executed',
                           accounting_version='local-attention-baselines-v1')
    for record in cost.values():
        record['flops_total_executed'] = cost['dense_executed']['flops_total']
    phase_sdpa_calls = dict(
        clean=layers, direct=sum((layers - i) * count // recipe.nrep for i, count in enumerate(passes)),
        embedding=layers * recipe.embedding // recipe.nrep,
        hubs=sum((layers - i) * count // recipe.nrep for i, count in enumerate(recipe.hubs)),
        local=sum((recipe.local[group] // recipe.nrep + 1) * len(indices) for group, indices in eligible.items()),
        scalars=16 * layers,
    )
    coded_cost = None
    if coded:
        rows = sum(recipe.writers)
        sequences = rows // 4
        coded_cost = dict(passes=rows, chunks=rows // recipe.nrep, code_sequences=sequences, group_draws=2 * rows,
                          independent_group_directions=2 * sequences, noise_fields=3 * sequences)
    return cost, phase_sdpa_calls, coded_cost


def compare_phase(model, activity, launch_seconds):
    kernel_ns = activity['work']['kernel']['union_ns']
    floor = model['roofline_s']
    calibrated = model['kernels'] * launch_seconds
    return dict(measured_kernel_union_ns=kernel_ns, measured_activity_union_ns=activity['union_ns'],
                compute_s=model['compute_s'], dram_s=model['memory_s'], roofline_s=floor,
                kernel_union_over_roofline=kernel_ns / 1e9 / floor, estimated_launch_count=model['kernels'],
                original_launch_s=model['launch_s'], original_predicted_s=model['predicted_s'],
                calibrated_launch_s=calibrated, calibrated_predicted_s=max(floor, calibrated))


def audit_model(case, manifest, timing, raw, phase_calls, comparison, roofline):
    recipe, = manifest['recipes']
    compare(recipe['recipe'], recipe['requested_recipe'], 'recipe')
    config = SimpleNamespace(**manifest['config'])
    settings = SimpleNamespace(**recipe['recipe'])
    multiplex, split = manifest['execution']['multiplex'], manifest['execution']['split']
    writers = [38, 32, 16, 10, 6, 4, 2, 2] if case == 'stock' else [36, 32, 16, 8, 8, 4, 4, 4]
    hubs = [6, 6, 4, 2, 2, 2, 2, 2] if case == 'stock' else [4, 4, 4, 2, 2, 2, 2, 2]
    compare(recipe['recipe'], dict(writers=writers, hidden=writers, hubs=hubs, embedding=10, head=1024,
                                    local=dict(q=2, v=20, gate=6, k=12, ve=8), nrep=2,
                                    lr=0.25, momentum=0.95, gamma=0.98), 'recipe settings')
    costs, expected_calls, coded_cost = estimate_costs(config, settings, multiplex is not None)
    compare(recipe['population'], 256, 'recipe population')
    compare(costs['needed']['total_draws'], 1616, 'recipe total draw count')
    compare(costs, {label: {key: value for key, value in record.items() if key != 'note'}
                    for label, record in recipe['analytic_cost'].items()}, 'independent analytic costs')
    compare(coded_cost, recipe['coded_direct'], 'independent coded counters')
    compare(phase_calls, expected_calls, 'SDPA count by issuing phase from workload')

    hypotheses = {}
    for attention in ('efficient', 'math'):
        reproduced = roofline.roofline(settings, config, batch=config.batch_size, attention=attention,
                                        scope='estimate', split=split, multiplex=multiplex)
        reproduced['hardware']['dram_bytes_per_s'] = reproduced['hardware'].pop('hbm_bytes_per_s')
        reproduced['phases'] = {name: asdict(phase) for name, phase in reproduced['phases'].items()}
        reproduced['total'] = asdict(reproduced['total'])
        compare(reproduced, recipe['detailed_roofline_hypotheses'][attention], f'frozen {attention} ledger')
        hw = reproduced['hardware']
        compare([hw['dram_bytes_per_s'], hw['bf16_flops'], hw['launch_s']], [864e9, 362.05e12, 5e-6], 'model peaks')
        for row in (*reproduced['phases'].values(), reproduced['total']):
            compare(row['memory_s'], row['nbytes'] / hw['dram_bytes_per_s'], 'logical bytes / modeled bandwidth')
            compare(row['launch_s'], row['kernels'] * hw['launch_s'], 'modeled kernel issue term')
        hypotheses[attention] = reproduced
    return costs, audit_comparison(timing, raw, comparison, hypotheses['efficient']), audit_mfu(timing, costs, comparison)


def audit_comparison(timing, raw, comparison, model):
    compare([comparison['trace_status'], comparison['trace_reasons']], [raw['status'], raw['reasons']], 'trace status')
    window, = raw['windows']
    device, = window['devices']
    elapsed = window['duration_ns'] / 1e9
    idle = device['idle']['total_ns']
    work = device['work']
    hosts = window['host_apis']
    launches = hosts['linked_launches']
    require(launches['count'] > 0 and launches['sum'] > 0, 'no positive linked launch duration')
    observed = dict(
        device=device['device'], estimate_window_ns=window['duration_ns'], busy_ns=device['busy_ns'], idle_ns=idle,
        kernel_union_ns=work['kernel']['union_ns'], kernel_activity_count=work['kernel']['count'],
        copy_union_ns=work['copy']['union_ns'], copy_bytes_by_direction=device['copy_bytes_by_direction'],
        copies_missing_byte_count=device['copies_missing_byte_count'],
        work_partition_ns=dict(device['work_partition_ns'], idle=idle),
        phase_partition_ns=dict(device['phase_partition_ns'], idle=idle), phase_activity=device['phases'],
        host_apis=hosts, attribution=device['attribution'], final_device_drain=window['final_device_drain'],
        estimate_window_over_ordinary_host_median=elapsed * 1000 / timing['host_median_ms'],
        estimate_window_over_ordinary_cuda_event_median=elapsed * 1000 / timing['gpu_median_ms'],
    )
    compare(observed, {key: value for key, value in comparison['measured'].items() if key != 'timing_scope'},
            'observed comparison arithmetic')
    issue_seconds = launches['sum'] / launches['count'] / 1e9
    total = compare_phase(model['total'], dict(work=work, union_ns=device['busy_ns']), issue_seconds)
    observed_count_prediction = max(total['roofline_s'], launches['sum'] / 1e9)
    total.update(estimate_window_minus_original_s=elapsed - total['original_predicted_s'],
                 estimate_window_minus_calibrated_s=elapsed - total['calibrated_predicted_s'],
                 measured_launch_count_predicted_s=observed_count_prediction,
                 estimate_window_minus_measured_launch_count_prediction_s=elapsed - observed_count_prediction)
    modeled = dict(attention='efficient', host_issue_seconds_per_linked_launch=issue_seconds,
                   original_seconds_per_launch=5e-6, total=total,
                   phases={name: compare_phase(model['phases'][name], device['phases'][name], issue_seconds)
                           for name in PHASES})
    compare(modeled, {key: value for key, value in comparison['modeled_comparison'].items()
                      if key not in ('launch_scope', 'floor_scope')}, 'modeled comparison arithmetic')
    return modeled


def audit_mfu(timing, costs, comparison):
    peak = 362.05e12
    mfu = {label: record['flops_total'] / (timing['gpu_median_ms'] / 1000) / peak
           for label, record in costs.items()}
    mfu['dense_bf16_peak_flops_per_second'] = peak
    compare(mfu, {key: value for key, value in comparison['model_mfu'].items() if key != 'scope'}, 'analytic MFU')
    return mfu


def audit(root):
    inventory = read_inventory(root)
    accounting = check_accounting(root / 'packaging')
    capture = root / 'capture'
    launch, staged = check_capture(capture, inventory)
    cases = {}
    with frozen_roofline(staged) as roofline:
        for case in CASES:
            try:
                cases[case] = check_case(capture / case, inventory, launch, staged, roofline)
            except (KeyError, ValueError) as error:
                raise ValueError(f'{case}: {error}') from error
    return dict(status='complete', source_commit=SOURCE, source_files_checked=len(staged),
                original_archive_sha256=ARCHIVE_SHA256, inventory_sha256=INVENTORY_SHA256,
                capture_members_checked=len(inventory['files']), packaging_members_checked=len(PACKAGING),
                job_accounting=accounting, case_order=CASES, model_state_dict_sha256=MODEL_SHA256,
                detailed_roofline_check='Reproduced with authenticated frozen source', cases=cases)


def main():
    parser = argparse.ArgumentParser(description='Verify the archived L40S calibration capture')
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    args = parser.parse_args()
    try:
        report = audit(args.evidence)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.exit(1, f'Calibration audit failed: {error}\n')
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
