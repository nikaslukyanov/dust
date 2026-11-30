import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import audit
import verify


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'archive'


@pytest.fixture
def native():
    manifest = (ARCHIVE / 'diagnostics/manifest.json').read_bytes()
    result = gzip.decompress((ARCHIVE / 'diagnostics/result.json.gz').read_bytes())
    return json.loads(manifest), json.loads(result)


def test_seed_statistics_are_paired_and_use_sample_sd():
    assert audit.seed_stats([4, None, 8]) == dict(n=2, mean=6, sample_sd=2 ** 0.5 * 2)
    assert audit.seed_stats([4, None, 8], [3, 2, 7]) == dict(n=2, mean=1, sample_sd=0)
    assert audit.seed_stats([None]) == dict(n=0, mean=None, sample_sd=None)


def test_timing_quantiles_use_linear_interpolation():
    assert audit.distribution([11, 3, 5, 7, 9]) == pytest.approx(
        dict(min_ms=3, p10_ms=3.8, median_ms=7, p90_ms=10.2, max_ms=11)
    )


def test_work_counts_shared_writer_hidden_once(native):
    plan, _ = native
    initial = plan['cells'][0]['initial_recipe']
    separate = audit.recipe_work(initial, plan['config'], code=None)
    coded = audit.recipe_work(initial, plan['config'], code='hadamard')
    assert separate == dict(
        flops=239_685_767_004_160, flops_executed=317_621_421_473_792, forward_equivalents=214.6037313544937,
        population=256, draws=1616, direct_forwards=256, direct_forward_calls=128,
        shared_suffix_rows=0, shared_forward_calls=0,
    )
    assert (coded['draws'], coded['population'], coded['direct_forwards']) == (1616, 256, 152)
    assert (coded['direct_forward_calls'], coded['shared_forward_calls']) == (76, 52)
    assert separate['flops'] - coded['flops'] == 83_919_701_540_864


@pytest.mark.parametrize('flags', [(), ('-O',)])
def test_cli_reproduces_saved_summary(flags):
    run = subprocess.run([sys.executable, *flags, str(ROOT / 'verify.py')], capture_output=True, check=True)
    assert run.stderr == b''
    assert run.stdout == (ROOT / 'summary.json').read_bytes()
    report = json.loads(run.stdout)
    assert report['estimate_counts'] == dict(calibration=96, evaluation=144, warmup=90)
    assert report['allocator_steps_replayed'] == 96
    for state in report['states'].values():
        assert len(state['cells']) == 9 and len(state['comparisons']) == 10
        assert state['calibration_cost']['total']['estimates'] == 66
    trained = report['states']['1m-backprop']
    contrast = next(pair for pair in trained['comparisons'] if (pair['method'], pair['baseline'])
                    == ('D-hadamard-agreement', 'B-agreement'))
    assert contrast['quality_delta']['overall']['mean_group_cosine'] == pytest.approx(
        dict(n=8, mean=.0037968467013570102, sample_sd=.02090657764984284)
    )


def test_cli_restages_published_archive(tmp_path):
    originals = verify.read_originals(ARCHIVE)
    launch = tmp_path / 'launch'
    evidence = tmp_path / 'evidence'
    for source, names in ((launch, verify.LAUNCH_MEMBERS), (evidence, verify.EVIDENCE_MEMBERS)):
        for name in names:
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(originals[name])

    restaged = tmp_path / 'restaged'
    subprocess.run([sys.executable, str(ROOT / 'stage.py'), launch, evidence, restaged], check=True)
    run = subprocess.run([sys.executable, str(ROOT / 'verify.py'), restaged], capture_output=True)
    assert run.returncode == 0, run.stderr.decode()
    assert run.stdout == (ROOT / 'summary.json').read_bytes()


def reseal(root, name, record):
    inventory_path = root / 'inventory.json'
    inventory = json.loads(inventory_path.read_bytes())
    payload = json.dumps(record, allow_nan=False).encode()
    entry = dict(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    if name in verify.COMPRESSED:
        payload = gzip.compress(payload, mtime=0)
        entry['compressed_sha256'] = hashlib.sha256(payload).hexdigest()
        filename = name + '.gz'
    else:
        filename = name
    (root / filename).write_bytes(payload)
    inventory[name] = entry
    payload = json.dumps(inventory, sort_keys=True).encode()
    inventory_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize(('file', 'location', 'value', 'error'), [
    ('result', ('status',), 'partial', 'complete result'),
    ('result', ('cells',), [], 'cell roster'),
    ('result', ('cells', 1, 'samples', 0, 'seed'), 301, 'evaluation seed roster'),
    ('result', ('cells', 1, 'samples', 0, 'method_position'), 0, 'method position'),
    ('result', ('cells', 1, 'calibration', 'samples', 3, 'step'), 5, 'calibration step'),
    ('result', ('cells', 1, 'calibration', 'samples', 4, 'recipe', 'embedding'), 10, 'recipe continuity'),
    ('result', ('cells', 1, 'calibration', 'cost', 'total', 'draws'), 1, 'calibration cost'),
    ('result', ('cells', 1, 'summary', 'overall', 'mean_group_cosine', 'mean'), 1, 'summary'),
    ('result', ('cells', 1, 'timing', 'cuda_event', 'p10_ms'), 1, 'timing'),
    ('result', ('cells', 1, 'samples', 0, 'per_layer_type', 'mlp', 'total_matrices'), 0, 'per_layer_type'),
    ('result', ('cells', 1, 'gradient_statistics', 'transformer.wte.weight', 'empirical_bias_norm'), 0, 'bias identity'),
    ('result', ('cells', 1, 'gradient_statistics', 'resid_lambdas', 'empirical_bias_norm'), 0, 'scalar bias identity'),
    ('result', ('frozen_states', 0, 'calibration_receipt', 'sha256'), 'bad', 'calibration receipt'),
    ('result', ('frozen_states', 0, 'reference', 'float32_matmul_precision'), 'high', 'reference precision'),
    ('result', ('source_after', 'commit'), 'bad', 'source identity'),
    ('manifest', ('source', 'files', 'dust.py'), 'bad', 'source file roster'),
    ('manifest', ('calibration_seeds', 0), 400, 'native seed streams'),
    ('manifest', ('runtime', 'device'), 'cpu', 'native runtime'),
])
def test_resealed_corruption_is_rejected(native, tmp_path, file, location, value, error):
    plan, result = native
    root = tmp_path / 'archive'
    shutil.copytree(ARCHIVE, root)
    record = plan if file == 'manifest' else result
    item = record
    for key in location[:-1]:
        item = item[key]
    item[location[-1]] = value
    digest = reseal(root, f'diagnostics/{file}.json', record)
    with pytest.raises(audit.VerificationError, match=error):
        verify.verify_archive(root, inventory_sha=digest)


def test_receipt_checks_contents_even_if_redigested(native):
    plan, result = native
    receipt = result['frozen_states'][0]['calibration_receipt']
    receipt['calibration_seeds'][0] = 400
    del receipt['sha256']
    receipt['sha256'] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    with pytest.raises(audit.VerificationError, match='calibration receipt'):
        audit.audit_records(plan, result)


def test_allocator_replay_rejects_a_legal_budget_trajectory(native):
    plan, result = native
    modules = verify.verify_source(verify.read_originals(ARCHIVE), plan)
    cell = result['cells'][1]
    verify.replay_allocator(modules, [cell])
    last_decision = cell['calibration']['samples'][-1]
    next_recipe = last_decision['next_recipe']
    original = audit.recipe_work(next_recipe, plan['config'], code=None)
    next_recipe['writers'][0] += 2
    next_recipe['embedding'] -= 2
    last_decision['allocator_state']['counts']['writers.0'] += 2
    last_decision['allocator_state']['counts']['embedding'] -= 2
    changed = audit.recipe_work(next_recipe, plan['config'], code=None)
    assert changed['draws'] == original['draws']
    assert changed['population'] == original['population']
    with pytest.raises(audit.VerificationError, match=r'allocator replay.*step 8'):
        verify.replay_allocator(modules, [cell])
