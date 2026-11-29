"""Read-only checkpoint audit following the sealed A/B summary."""
import gc
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
import sys

import torch

batch, data, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(batch / 'source/scripts'))
import ab_experiment as ab
from allocation import Allocator
from dust import make_model, make_optimizer

manifest = ab.validated_manifest(batch)
assert manifest['source']['commit'] == 'f145cd2c1ff6a127932bb56a5b3b230b73902581'
assert manifest['seeds'] == [42, 43, 44] and manifest['settings']['steps'] == 61
rows, data_identity = ab.load_data(manifest, data)
assert data_identity == manifest['data']
summary = ab.read_json(batch / 'summary.json')
cases = {case['name']: case for case in manifest['cases']}
settings = manifest['settings']
reports = []

def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

for entry in manifest['runs']:
    runtime = ab.read_json(batch / entry['path'] / 'runtime.json')
    assert runtime == summary['runtime']
    order = torch.randperm(len(rows[0]), generator=torch.Generator().manual_seed(entry['seed'] + 1))
    ordered_data_hash = ab.data_hash(rows[0][order], rows[1])
    for name in entry['order']:
        folder = batch / entry['paths'][name]
        case = cases[name]
        report = ab.completed_case(folder, ab.case_metadata(manifest, case, entry['seed'], runtime))
        saved = torch.load(folder / 'state.pt', map_location='cpu', weights_only=True, mmap=True)
        extra = saved['extra']
        ab.validate_checkpoint_accounting(extra)
        assert saved['step'] == 61 and saved['rank'] == 0 and saved['world'] == 1
        assert extra['fingerprint'] == dict(model=settings['model'], recipe=case['requested_recipe'],
            seed=entry['seed'], world=1, suffix=True, batch_size=8, data_sha256=ordered_data_hash,
            allocation=case['allocation'], multiplex=None)
        records = ab.read_records(folder)
        ab.check_history(extra['history'], records)
        result = ab.read_json(folder / 'result.json')
        assert extra['best'] == result['best_val'] and extra['best_step'] == result['best_step']
        best = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
        assert best.keys() == extra['best_state'].keys() == saved['model'].keys()
        model = make_model(ab.GPTConfig(**settings['model']), torch.device('cpu'), entry['seed'])
        assert model.state_dict().keys() == saved['model'].keys()
        for key, expected in model.state_dict().items():
            actual = saved['model'][key]
            assert actual.shape == expected.shape and torch.isfinite(actual).all(), key
            assert best[key].shape == expected.shape and torch.isfinite(best[key]).all(), key
            assert torch.equal(best[key], extra['best_state'][key]), key
        requested = ab.Recipe(**case['requested_recipe'])
        optimizer = make_optimizer(model, requested)
        optimizer.load_state_dict(saved['optimizer'])
        assert len(optimizer.state) == len(list(model.parameters()))
        for parameter, state in optimizer.state.items():
            assert state.keys() == {'momentum_buffer'}
            assert state['momentum_buffer'].shape == parameter.shape
            assert torch.isfinite(state['momentum_buffer']).all()
        allocation = case['allocation']
        if allocation is None:
            assert saved['allocator_state'] is None and saved['settings'] == case['initial_recipe']
        else:
            allocator = Allocator(requested, policy=allocation['policy'], interval=allocation['interval'],
                                  ema=allocation['ema'], rate=allocation['rate'], minimum=allocation['minimum'])
            state = saved['allocator_state']
            assert state.keys() == {'counts','variance','signal'}
            assert state['counts'].keys() == allocator.counts.keys()
            assert sum(state['counts'].values()) == allocator.budget
            assert all(type(value) is int and value >= allocator.minimum and value % allocator.quantum == 0
                       for value in state['counts'].values())
            assert state['variance'].keys() == state['signal'].keys() == state['counts'].keys()
            assert all(type(value) in (int,float) and math.isfinite(value)
                       for mapping in ('variance','signal') for value in state[mapping].values())
            allocator.load_state_dict(state)
            assert asdict(allocator.recipe(requested)) == saved['settings']
        for key in ('flops','flops_executed','forward_equivalents','draws','train_seconds'):
            assert extra['log']['totals'][key] == records[-1][key]
        assert extra['log']['meters']['step_host_ms'] == [row['step_host_ms'] for row in records[1:]]
        assert extra['log']['meters']['step_gpu_ms'] == [row['step_gpu_ms'] for row in records[1:]]
        actual_summary = next(seed for seed in summary['seeds'] if seed['seed'] == entry['seed'])['cases'][name]
        assert actual_summary == report
        reports.append(dict(seed=entry['seed'],case=name,step=61,best_step=extra['best_step'],
            best_val=extra['best'],test_at_best_val=result['test_at_best_val'],
            state_sha256=ab.sha256(folder/'state.pt'),best_sha256=ab.sha256(folder/'best.pt'),
            next_recipe=saved['settings'],ordered_data_sha256=ordered_data_hash,
            generator_sha256=tensor_hash(saved['generator']),torch_rng_sha256=tensor_hash(saved['torch_rng']),
            cuda_rng_sha256=[tensor_hash(value) for value in saved['cuda_rng']]))
        print('Verified full checkpoint',entry['seed'],name,flush=True)
        del model,optimizer,saved,extra,best
        gc.collect()
assert len(reports) == 21
output.write_text(json.dumps(dict(status='pass',source=manifest['source'],data=manifest['data'],
    summary_sha256=ab.sha256(batch/'summary.json'),cases=reports,
    limits='Test losses were produced by the verified trainer at validation-selected weights; this CPU audit checks saved weights and selection, not a second full test evaluation.'),indent=2,allow_nan=False)+'\n')
print('All 21 full checkpoints verified',flush=True)
