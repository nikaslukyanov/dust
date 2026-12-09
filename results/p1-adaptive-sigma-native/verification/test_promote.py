import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

import promote


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT.parents[1] / 'native-independent'
JOB = '14308757'
NODE = 'ins039'
TRES = 'billing=8,cpu=8,gres/gpu=1,mem=64G,node=1'
RECIPE = dict(writers=[38, 32, 16, 10, 6, 4, 2, 2],
              hidden=[38, 32, 16, 10, 6, 4, 2, 2],
              hubs=[6, 6, 4, 2, 2, 2, 2, 2], embedding=10, head=1024,
              local=dict(q=2, v=20, gate=6, k=12, ve=8), nrep=2, lr=0.25, momentum=0.95, gamma=0.98)
EMA = dict(kind='ema', decay=0.5, low=0.35, high=0.65,
           update_interval=1, minimum_valid_observations=1)
FIELDS = ('model', 'optimizer', 'generator', 'torch_rng', 'cuda_rng', 'sigma')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + '\n')
    return path


def scheduler(state='COMPLETED', status='0:0'):
    return ''.join(
        f'{handle}|{state}|{status}|00:00:04|{NODE}|{TRES if handle == JOB else ""}|{TRES}\n'
        for handle in (JOB, f'{JOB}.batch', f'{JOB}.extern')
    )


class Followup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = base = Path(temp.name)
        self.bundle = bundle = base / 'followup'
        bundle.mkdir()
        self.smoke = smoke = base / 'smoke'
        smoke.mkdir()
        self.checkout = checkout = base / 'checkout'
        self.data = data = base / 'data'
        data.mkdir()
        self.frozen = base / 'frozen'
        self.view = base / f'smoke-verification-{JOB}'
        self.attempts = []
        self.launch_status = 0
        self.accounting = [scheduler()]
        root = ORIGINAL / 'preflight/smoke'
        launch = json.loads((root / 'launch.json').read_text())
        self.commit = launch['commit']
        argv = ['sbatch', '--parsable', f'--output={smoke}/job-%j.log',
                str(smoke/'smoke.sbatch'), sys.executable, str(smoke), str(data)]
        launch.update(sbatch_argv=argv, data=str(data))
        write(smoke/'launch.json', launch)
        write(smoke/'submission.json', dict(job_id=JOB, argv=argv, stdout=JOB+'\n', stderr=''))
        for name, original in [('smoke.sbatch', ORIGINAL.parent/'native/smoke.sbatch'),
                               ('native_sigma_smoke.py', ORIGINAL.parent/'evidence/native_sigma_smoke.py')]:
            shutil.copyfile(original, smoke/name)
        (smoke/'inputs.sha256').write_text(''.join(f'{sha}  {name}\n' for name, sha in launch['inputs'].items()))
        (smoke/f'job-{JOB}.log').write_text('native_sigma_smoke.py: OK\nsmoke.sbatch: OK\n')
        for label, contents in {
            'nvidia-smi.txt': 'NVIDIA L40S\n', 'hostname.txt': NODE+'\n', 'nproc.txt': '11\n',
            'uptime.txt': '00:00 up 12 days, load average: 0.01\n',
            'job-start.txt': (f'JobId={JOB} Features=l40s NodeList={NODE} JobState=RUNNING '
                              f'NumNodes=1 Requeue=0 Restarts=0 ReqTRES={TRES} AllocTRES={TRES}\n'),
        }.items():
            (smoke/label).write_text(contents)
        source_files = {}
        for line in (ORIGINAL/'smoke-source.sha256').read_text().splitlines():
            sha, name = line.split()
            source_files[name] = sha
            for directory in (checkout, smoke/'source'):
                (directory/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/name, directory/name)
        for name in ('scripts/sigma_experiment.py',):
            shutil.copyfile(ROOT/name, checkout/name)
        shutil.copyfile(ORIGINAL/'smoke-source.sha256', bundle/'smoke-source.sha256')
        shutil.copyfile(HERE/'verify_smoke.py', bundle/'verify_smoke.py')
        shutil.copyfile(HERE/'promote.py', bundle/'promote.py')
        (base/'launch_frozen.py').write_text('raise AssertionError("launcher should be intercepted")\n')
        for name in ('train_1M.pt', 'train_10M.pt', 'val.pt', 'test.pt'):
            (data/name).write_text('small fixture '+name)
        manifest = dict(files={path.name: dict(sha256=digest(path)) for path in data.iterdir()})
        write(data/'manifest.json', manifest)
        token = dict(data_file_sha256=digest(data/'train_1M.pt'),
                     batches={str(offset): dict(valid_targets=16384) for offset in [0, 8]})
        write(bundle/'token-identities.json', token)
        training_identity = dict(training_rows=[0, 16], validation_rows=[16, 24],
                                 checkpoint_data_sha256='d'*64)
        write(bundle/'smoke-training-identity.json', training_identity)
        checkpoints = {
            'checkpoint_1m_sha256': base/'calibration.pt',
            'checkpoint_10m_sha256': base/'evaluation.pt',
        }
        for name, path in checkpoints.items():
            path.write_text('small fixture '+name)
        draft_path = checkout/'tasks/p1-protocol-draft.json'
        draft = json.loads(draft_path.read_text())
        draft.update({name: digest(path) for name, path in checkpoints.items()})
        draft['data_file_sha256'] = token['data_file_sha256']
        write(draft_path, draft)
        # The source table and both copies stand in for the pinned Git tree.
        shutil.copyfile(draft_path, smoke/'source/tasks/p1-protocol-draft.json')
        source_files['tasks/p1-protocol-draft.json'] = digest(draft_path)
        (bundle/'smoke-source.sha256').write_text(''.join(f'{sha}  {name}\n' for name, sha in source_files.items()))
        context = dict(commit=self.commit, checkout=str(checkout), runtime=sys.executable,
                       data=str(data), smoke=str(smoke), frozen=str(self.frozen), jobs=[])
        write(base/'context.json', context)
        self.inputs = dict(smoke_job_id=JOB, checkpoints={name: str(path) for name, path in checkpoints.items()},
                           files={str(path.relative_to(base)): digest(path) for path in [
                               base/'context.json', base/'launch_frozen.py', *bundle.iterdir(),
                               smoke/'launch.json', smoke/'submission.json', smoke/'inputs.sha256',
                               smoke/'smoke.sbatch', smoke/'native_sigma_smoke.py', checkout/'scripts/sigma_experiment.py',
                               *data.iterdir(), *checkpoints.values(),
                           ]})
        self.pin = digest(write(bundle/'inputs.json', self.inputs))
        source = dict(commit=self.commit, launch_sha256=digest(smoke/'launch.json'),
                      files={name: sha for name, sha in source_files.items()
                             if name not in {'tasks/p1-protocol-draft.json', 'tokenizer/tokenizer.json'}})
        model = {'weight': torch.tensor([[0.25, 0.75]], dtype=torch.float32)}
        selected_weights = {'weight': torch.tensor([[0.5, 1.0]], dtype=torch.float32)}
        tensor_digest = hashlib.sha256(b'["weight", "torch.float32", [1, 2]]')
        tensor_digest.update(model['weight'].numpy().tobytes())
        equivalent = dict(valid=16384, loss=8.0, gradient_sha256='a'*64, generator_sha256='b'*64)
        self.output = output = smoke/'output'
        for label, times in [('straight', [7.0, 6.0]), ('resumed', [8.0, 7.0])]:
            history = [dict(step=0, val_loss=8.0)]
            for step, value in enumerate(times, 1):
                blocks = [
                    dict(block=i, draws=draws, used_sigma=0.2 if step==1 else 0.1, prior_ema=None if step==1 else 0.0,
                         zero_count=0, valid_count=draws*16384, ema=0.0, next_sigma=0.1)
                    for i, draws in enumerate(RECIPE['hidden'])
                ]
                history.append(dict(step=step, train_loss=7.9-step/10, val_loss=7.9-step/10, sigma=blocks,
                                    draws=288, flops=200.0, flops_executed=400.0, forward_equivalents=288.0,
                                    population=256, direct_forwards=256, step_gpu_ms=value))
            timing = dict(gpu_median_ms=sum(times)/2)
            case = output/label
            write(case/'result.json', dict(best_step=2, best_val=7.7, history=history, timing=timing))
            (case/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in history))
            state = dict(model=model, optimizer={'momentum': torch.tensor([1.0])},
                         generator=torch.tensor([1, 2], dtype=torch.uint8),
                         torch_rng=torch.tensor([3, 4], dtype=torch.uint8),
                         cuda_rng=[torch.tensor([5, 6], dtype=torch.uint8)], step=2,
                         settings=RECIPE, allocator_state=None, rank=0, world=1,
                         sigma=dict(config=EMA, controller=dict(schema_version=1, position=2, blocks=history[2]['sigma'])),
                         extra=dict(accounting_version=1, fingerprint=dict(
                                        model=dict(sequence_len=2048, vocab_size=4096, n_layer=8, n_head=8, n_kv_head=8,
                                                   n_embd=512, window_pattern='SSSL'), recipe=RECIPE, seed=42, world=1,
                                        suffix=True, batch_size=8, data_sha256='d'*64, allocation=None, multiplex=None,
                                        test_enabled=False, metadata_sha256=hashlib.sha256(b'null').hexdigest(),
                                        sigma=EMA, fast=False),
                                    best=7.7, best_step=2, best_state=selected_weights, history=history, log={}))
            torch.save(state, case/'state.pt')
            torch.save(selected_weights, case/'best.pt', _use_new_zipfile_serialization=(label=='straight'))
        write(output/'smoke.json', dict(status='native-pass', toy=False, device='cuda', gpu='NVIDIA L40S',
              torch='2.10.0+cu128', cuda='12.8', script_sha256=launch['inputs']['native_sigma_smoke.py'],
              source=source, source_after=source, recipe=RECIPE,
              data=dict(files={'train_1M.pt': token['data_file_sha256']},
                        tokenizer_sha256=digest(checkout/'tokenizer/tokenizer.json'),
                        manifest_sha256=digest(data/'manifest.json'),
                        validation_role='development training rows 16-23; smoke only'),
              stock_equivalence={name: equivalent for name in ('stock', 'fixed', 'adaptive')},
              resume=dict(equal_state_fields=list(FIELDS), selected_weights_equal=True,
                          deterministic_history_equal=True, final_weights_sha256=tensor_digest.hexdigest()),
              timing=dict(gpu_median_ms=6.5)))

    def commands(self, command, **kwargs):
        if command[0] == 'sacct':
            return subprocess.CompletedProcess(command, 0, self.accounting.pop(0), '')
        if command[0] == 'git':
            if command[3] == 'rev-parse':
                return subprocess.CompletedProcess(command, 0, self.commit+'\n', '')
            if command[3] == 'status':
                return subprocess.CompletedProcess(command, 0, '', '')
            if command[3] == 'show':
                return subprocess.CompletedProcess(command, 0, (self.checkout / command[4].split(':', 1)[1]).read_bytes(), b'')
        if str(self.base/'launch_frozen.py') in command:
            self.attempts.append(command)
            self.assertEqual(json.loads((self.view/'receipt.json').read_text())['status'], 'pass')
            if self.launch_status:
                return subprocess.CompletedProcess(command, self.launch_status, '', 'Slurm submission failed')
            write(self.frozen/'submission.json', dict(job_id='999'))
            return subprocess.CompletedProcess(command, 0, 'Submitted Slurm job 999\n', '')
        return self.real_run(command, **kwargs)

    def run_followup(self, *, timeout=0.1, precheck=False):
        self.real_run = subprocess.run
        with patch.object(promote.subprocess, 'run', side_effect=self.commands):
            return promote.run(self.base, self.pin, accounting_timeout=timeout, precheck=precheck)

    def assert_denied(self, reason):
        self.assertNotEqual(self.run_followup(), 0)
        receipt = json.loads((self.view/'receipt.json').read_text())
        self.assertEqual(receipt['status'], 'fail')
        self.assertIn(reason, receipt['error'])
        self.assertEqual(self.attempts, [])

    def test_pass_with_distinct_archive_bytes_then_refuse_duplicate(self):
        self.assertEqual(self.run_followup(), 0)
        self.assertEqual(len(self.attempts), 1)
        self.assertEqual(self.attempts[0][1:3], ['-I', '-B'])
        receipt = json.loads((self.view/'receipt.json').read_text())
        self.assertEqual(receipt['input_bundle_sha256'], self.pin)
        self.assertEqual(receipt['input_sha256']['followup/verify_smoke.py'], digest(self.bundle/'verify_smoke.py'))
        self.assertNotEqual(receipt['artifact_sha256']['output/straight/best.pt'],
                            receipt['artifact_sha256']['output/resumed/best.pt'])
        self.assertEqual(receipt['frozen_job_id'], '999')
        self.assertNotEqual(self.run_followup(), 0)
        self.assertEqual(len(self.attempts), 1)
        self.assertFalse((self.smoke/'best.sha256').exists())

    def test_pending_refuses_at_accounting_deadline(self):
        self.accounting = [scheduler('PENDING')]
        self.assert_denied('accounting')

    def test_failed_batch_is_rejected_immediately(self):
        self.accounting = [scheduler().replace(f'{JOB}.batch|COMPLETED|0:0', f'{JOB}.batch|FAILED|1:0')]
        self.assert_denied(f'{JOB}.batch FAILED 1:0')
        self.assertEqual(self.accounting, [])

    def test_missing_checkpoint_is_denied(self):
        (self.output/'resumed/state.pt').unlink()
        self.assert_denied('state.pt')

    def test_mutated_optimizer_is_denied(self):
        path = self.output/'resumed/state.pt'
        state = torch.load(path, weights_only=True, map_location='cpu')
        state['optimizer']['momentum'][0] = 2
        torch.save(state, path)
        self.assert_denied('optimizer')

    def test_matching_checkpoints_with_the_wrong_data_fingerprint_are_denied(self):
        for case in ('straight', 'resumed'):
            path = self.output/case/'state.pt'
            state = torch.load(path, weights_only=True, map_location='cpu')
            state['extra']['fingerprint']['data_sha256'] = 'a'*64
            torch.save(state, path)
        self.assert_denied('fingerprint.data_sha256')

    def test_launcher_failure_is_receipted_and_never_retried(self):
        self.launch_status = 1
        self.assertNotEqual(self.run_followup(), 0)
        receipt = json.loads((self.view/'receipt.json').read_text())
        self.assertEqual(receipt['status'], 'pass')
        self.assertEqual(receipt['frozen_launch_status'], 'failed')
        self.assertNotEqual(self.run_followup(), 0)
        self.assertEqual(len(self.attempts), 1)

    def test_mutated_data_fails_precheck_and_promotion(self):
        (self.data/'train_1M.pt').write_text('changed')
        self.assertNotEqual(self.run_followup(precheck=True), 0)
        self.assertFalse(self.view.exists())
        self.assert_denied('train_1M.pt')

    def test_validator_digest_failure_is_denied(self):
        (self.bundle/'verify_smoke.py').write_text('print("bypassed validator")')
        self.assert_denied('verify_smoke.py')

    def test_validator_failure_is_denied(self):
        path = self.output/'smoke.json'
        document = json.loads(path.read_text())
        document['stock_equivalence']['fixed']['generator_sha256'] = 'c'*64
        write(path, document)
        self.assert_denied('verify_smoke.py')


if __name__ == '__main__':
    unittest.main()
