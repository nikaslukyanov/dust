"""Check the completed native smoke against scheduler receipts and training outputs."""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys


COMMIT = 'c39aa6f2aac8cd5b53a99eb36301d59a6706f73e'
SMOKE_SHA = 'b1650b0fc0eee5d4ad96980e130af3f969fceeaa8c39edb8322f3a7b471578e8'
SBATCH_SHA = '1d2c2be1933c76638031d885cca0e06ef1abe39a9967ecb6e0f3a793901d67a9'
DETERMINISTIC_FIELDS = ('step', 'train_loss', 'val_loss', 'sigma', 'draws',
                        'flops', 'flops_executed', 'forward_equivalents', 'population', 'direct_forwards')


def read(path):
    return json.loads(path.read_bytes())


def main(root, repo, token_path, data_manifest):
    token = read(token_path)
    smoke = read(root / 'output/smoke.json')
    assert smoke['status'] == 'native-pass' and not smoke['toy'], smoke
    assert smoke['device'] == 'cuda' and smoke['gpu'] == 'NVIDIA L40S'
    assert smoke['torch'] == '2.10.0+cu128' and smoke['cuda'] == '12.8'
    assert smoke['script_sha256'] == SMOKE_SHA
    launch, submission = read(root / 'launch.json'), read(root / 'submission.json')
    job = submission['job_id']
    assert job == '14308757' and launch['sbatch_argv'] == submission['argv']
    assert launch['inputs'] == {'native_sigma_smoke.py': SMOKE_SHA, 'smoke.sbatch': SBATCH_SHA}
    assert launch['commit'] == smoke['source']['commit'] == COMMIT
    assert smoke['source'] == smoke['source_after']
    assert smoke['source']['launch_sha256'] == sha256((root / 'launch.json').read_bytes()).hexdigest()
    assert len(smoke['source']['files']) == 32
    for name, expected in smoke['source']['files'].items():
        actual = subprocess.check_output(['git', '-C', repo, 'show', f'{COMMIT}:{name}'])
        assert sha256(actual).hexdigest() == expected, name
    assert smoke['recipe'] == dict(
        writers=[38, 32, 16, 10, 6, 4, 2, 2], hidden=[38, 32, 16, 10, 6, 4, 2, 2],
        hubs=[6, 6, 4, 2, 2, 2, 2, 2], embedding=10, head=1024,
        local=dict(q=2, v=20, gate=6, k=12, ve=8), nrep=2, lr=0.25, momentum=0.95, gamma=0.98,
    )
    data = smoke['data']
    assert data['files'] == {'train_1M.pt': token['data_file_sha256']}
    assert data['tokenizer_sha256'] == sha256((repo / 'tokenizer/tokenizer.json').read_bytes()).hexdigest()
    assert data['manifest_sha256'] == sha256(data_manifest.read_bytes()).hexdigest()
    assert data['validation_role'] == 'development training rows 16-23; smoke only'
    log = (root / f'job-{job}.log').read_text()
    assert all(f'{name}: OK' in log for name in launch['inputs'])
    assert 'Traceback' not in log
    assert 'L40S' in (root / 'nvidia-smi.txt').read_text()
    assert int((root / 'nproc.txt').read_text()) > 0
    assert 'load average:' in (root / 'uptime.txt').read_text()
    allocation = (root / 'job-start.txt').read_text()
    assert f'JobId={job}' in allocation and 'Features=l40s' in allocation and 'gres/gpu=1' in allocation
    scheduler = {row[0]: row[1:] for line in (root / 'sacct.txt').read_text().splitlines()
                 if (row := line.strip().split('|')) and row[0]}
    for handle in (job, f'{job}.batch', f'{job}.extern'):
        assert scheduler[handle][:2] == ['COMPLETED', '0:0'], scheduler
    assert 'gres/gpu=1' in scheduler[job][5] and scheduler[job][3] == (root / 'hostname.txt').read_text().strip()

    equivalent = smoke['stock_equivalence']
    assert equivalent['stock'] == equivalent['fixed'] == equivalent['adaptive'], equivalent
    assert equivalent['stock']['valid'] == token['batches']['0']['valid_targets']
    assert math.isfinite(equivalent['stock']['loss'])
    assert smoke['resume']['equal_state_fields'] == ['model', 'optimizer', 'generator', 'torch_rng', 'cuda_rng', 'sigma']
    assert smoke['resume']['selected_weights_equal'] and smoke['resume']['deterministic_history_equal']
    assert len(smoke['resume']['final_weights_sha256']) == 64
    weights = [line.split()[0] for line in (root / 'best.sha256').read_text().splitlines()]
    # The promotion driver compares the saved tensors and retains both file hashes.
    assert len(weights) == 2 and all(len(digest) == 64 for digest in weights), weights

    outputs = {}
    for case in ('straight', 'resumed'):
        result = read(root / 'output' / case / 'result.json')
        metrics = [json.loads(line) for line in (root / 'output' / case / 'metrics.jsonl').read_text().splitlines()]
        assert [row['step'] for row in result['history']] == [0, 1, 2]
        assert [row['step'] for row in metrics] == [0, 1, 2]
        assert set(result) == {'best_step', 'best_val', 'history', 'timing'}
        history = [{field: row.get(field) for field in DETERMINISTIC_FIELDS} for row in result['history']]
        assert history[0]['val_loss'] == metrics[0]['val_loss']
        assert history[1:] == [{field: row.get(field) for field in DETERMINISTIC_FIELDS} for row in metrics[1:]]
        selected = min(history, key=lambda row: row['val_loss'])
        assert (result['best_step'], result['best_val']) == (selected['step'], selected['val_loss'])
        step_times = [row['step_gpu_ms'] for row in result['history'][1:]]
        assert all(math.isfinite(value) and value > 0 for value in step_times)
        assert result['timing']['gpu_median_ms'] == median(step_times)
        prior = [(0.2, None)] * 8
        for row in history[1:]:
            assert row['population'] == 256 and row['direct_forwards'] == 256 and row['draws'] > 256
            for index, (block, (sigma, ema)) in enumerate(zip(row['sigma'], prior, strict=True)):
                assert block['block'] == index and block['draws'] == smoke['recipe']['hidden'][index]
                assert block['used_sigma'] == sigma and block['prior_ema'] == ema
                assert 0 <= block['zero_count'] <= block['valid_count']
                offset = (row['step'] - 1) * 8
                assert block['valid_count'] == block['draws'] * token['batches'][str(offset)]['valid_targets']
                signal = block['zero_count'] / block['valid_count']
                expected = signal if ema is None else (ema + signal) / 2
                assert block['ema'] == expected
                candidates = (0.1, 0.2, 0.4)
                shift = int(expected > 0.65) - int(expected < 0.35)
                assert block['next_sigma'] == candidates[min(2, max(0, candidates.index(sigma) + shift))]
                prior[index] = block['next_sigma'], expected
        if case == 'straight':
            assert smoke['timing'] == result['timing']
        outputs[case] = dict(history=history, step_gpu_ms=step_times, best_step=selected['step'])
    assert outputs['straight']['history'] == outputs['resumed']['history']
    print(json.dumps(dict(
        job=job, node=scheduler[job][3], elapsed=scheduler[job][2], status=smoke['status'],
        stock_equivalence=equivalent['stock'], selected_weights_file_sha256=dict(zip(("straight", "resumed"), weights, strict=True)),
        final_weights_sha256=smoke['resume']['final_weights_sha256'],
        draws_per_update=outputs['straight']['history'][1]['draws'],
        needed_flops_per_update=outputs['straight']['history'][1]['flops'],
        executed_flops_per_update=outputs['straight']['history'][1]['flops_executed'],
        cuda_step_ms={case: result['step_gpu_ms'] for case, result in outputs.items()},
        best_step=outputs['straight']['best_step'],
    ), indent=2))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
