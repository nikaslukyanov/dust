"""Calibrate, seal, and compare the three frozen hidden-sigma treatments."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import time
from types import SimpleNamespace

if __name__ == '__main__':
    if '--dry-run' in sys.argv[1:]:
        sys.dont_write_bytecode = True
    if '--toy' in sys.argv[1:]:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch

from ab_experiment import bind_json, write_json
from ab_results import fingerprint
from compare_quality import read_json, read_quality_run
import gpu_diagnostics as diagnostics
from accounting import RunMeters
from checkpoint import write_atomic
from dust import DUST, make_model, make_optimizer
import model as model_module
from new_implementation.native_gpu import diagnostic_hardware, gpu_mode, is_native
from quality_metrics import MatrixStatistics, fit_quality_curves
from quality_protocol import compare_quality, quality_identity, validate_protocol
from sigma_control import INITIAL_SIGMA, SCALES, SigmaConfig
from toy import TOY_CONFIG, toy_recipe, toy_sequences
from verify_data import sha256


SOURCE_FILES = (*diagnostics.QUALITY_COMPARISON_FILES, 'scripts/sigma_experiment.py')
STOCK = dict(kind='stock')
CASE_FILES = ('manifest.json', 'result.json', 'receipt.json')
WARMUP_SCOPE = 'once per case, checkpoint, and batch before retained estimates'


@dataclass(frozen=True)
class Point:
    label: str
    seed: int
    path: Path | None
    recipe_tokens: str
    checkpoint_sha256: str | None = None


def validated_design(draft):
    if 'expected_gpu' in draft:
        gpu_mode(draft['expected_gpu'])
    grid = draft['development_rule_grid']
    pairs = grid['threshold_pairs']
    gate = draft['frozen_gate']
    if (gate['confidence'] != 0.95 or draft['training_token_budget'] != '1M'
            or gate['distribution'] != 'paired two-sided Student t over perturbation-seed means'
            or draft['data_file'] != diagnostics.TRAIN_FILE
            or draft.get('warmup_convention', {}).get('discarded_estimates_per_case_checkpoint_batch', 1) != 1
            or draft['training_seeds'] != [42, 43, 44] or grid.get('initial_ema') is not None
            or grid.get('tie_priority', [1, 0, 2]) != [1, 0, 2]
            or grid.get('fixed_tie_priority', [0.2, 0.1, 0.4]) != [0.2, 0.1, 0.4]):
        raise ValueError('Unsupported P1 confidence, training roster, or controller initialization and tie rule')
    for value, minimum in (
        (gate['minimum_improvement'], 0), (gate['maximum_cuda_cost_ratio'], 1),
        (draft['training_cuda_seconds_cap'], 1e-12), (draft['training_validation_noninferiority_margin'], 0),
    ):
        if type(value) not in (int, float) or not minimum <= value < math.inf:
            raise ValueError('Invalid frozen gate or training cutoff')
    if (draft['batch_size'] != 8 or grid['candidates'] != list(SCALES) or grid['initial_sigma'] != INITIAL_SIGMA
            or len(pairs) != 3 or len({tuple(pair) for pair in pairs}) != 3):
        raise ValueError('Expected the predeclared three-rule development grid and batch size 8')
    settings = {key: grid[key] for key in ('ema_decay', 'update_interval', 'minimum_valid_observations')}
    settings['decay'] = settings.pop('ema_decay')
    rules = [dict(kind='ema', low=low, high=high, **settings) for low, high in pairs]
    for rule in rules:
        SigmaConfig.parse(rule, TOY_CONFIG.n_layer)
    roles = (
        ('stock_reproduction_offsets', None, 1),
        ('calibration_offsets', 'calibration_perturbation_seeds', 2),
        ('development_history_offsets', 'development_history_seeds', 1),
        ('history_offsets', 'history_seeds', 1),
        ('evaluation_offsets', 'evaluation_perturbation_seeds', 2),
    )
    ranges, used_seeds = [], {0, 1, 2}
    for offsets, seeds, minimum in roles:
        rows = draft[offsets]
        if len(rows) < minimum or any(type(row) is not int or row < 0 for row in rows):
            raise ValueError(f'Invalid row roster for {offsets}')
        ranges.extend((row, row + draft['batch_size']) for row in rows)
        if seeds:
            values = draft[seeds]
            if any(type(value) is not int for value in values):
                raise ValueError(f'Invalid perturbation seeds for {seeds}')
            diagnostics.validate_seeds(values)
            if max(values) >= 2**32 or used_seeds.intersection(values):
                raise ValueError(f'Invalid or overlapping perturbation seeds for {seeds}')
            used_seeds.update(values)
    ordered = sorted(ranges)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError('Diagnostic row roles overlap')
    if (draft['stock_reproduction_offsets'] != [0] or len(draft['evaluation_perturbation_seeds']) != 5
            or len(draft['calibration_perturbation_seeds']) < 2
            or len(draft['history_offsets']) != len(draft['history_seeds'])
            or len(draft['development_history_offsets']) != len(draft['development_history_seeds'])
            or draft['execution'] != dict(fast=False, antithetic=False, multiplex=None, local_horizon=0,
                                           adaptive_allocation=None, population=256)
            or draft['calibration_checkpoints'] != ['seed42-initialization', 'seed42-1M-backprop']
            or draft['evaluation_checkpoints'] != ['seed42-initialization', 'seed43-10M-backprop']):
        raise ValueError('Invalid fixed P1 evaluation roster or execution settings')
    return rules


def rotated_cases(cases, seeds, rotation):
    labels = list(cases)
    return [dict(seed=seed, case=labels[(rotation + index + slot) % len(labels)])
            for index, seed in enumerate(seeds) for slot in range(len(labels))]


@contextmanager
def attempt(folder, identity, members):
    members = ('start.json', *members)
    paths = sorted(folder.glob('attempt-*'))

    def failure_files(path):
        return {f'{name}_sha256': sha256(path / f'{name}.json') if (path / f'{name}.json').exists() else None
                for name in ('progress', 'warmups')}

    for index, previous in enumerate(paths):
        if previous.name != f'attempt-{index:04d}' or not previous.is_dir():
            raise ValueError(f'{folder}: invalid attempt sequence')
        start = previous / 'start.json'
        if not start.exists() and all(path.name.startswith('.start-') for path in previous.iterdir()):
            bind_json(start, identity)
        if read_json(start)[0] != identity:
            raise ValueError(f'{previous}: attempt identity differs')
        receipt = previous / 'complete.json'
        if receipt.exists():
            expected = {name: sha256(previous / name) for name in members}
            if (index != len(paths) - 1 or (previous / 'failed.json').exists()
                    or read_json(receipt)[0] != expected):
                raise ValueError(f'{previous}: completed attempt files differ from the receipt')
            yield previous, False
            return
        if not (previous / 'failed.json').exists():
            bind_json(previous / 'failed.json', dict(reason='interrupted', **failure_files(previous)))
    path = folder / f'attempt-{len(paths):04d}'
    path.mkdir(parents=True, exist_ok=False)
    bind_json(path / 'start.json', identity)
    started = time.monotonic()
    try:
        yield path, True
        bind_json(path / 'complete.json', {name: sha256(path / name) for name in members})
    except BaseException as error:
        bind_json(path / 'failed.json', dict(reason=diagnostics.error_details(error),
                                             wall_seconds=time.monotonic() - started, **failure_files(path)))
        raise


class Experiment:
    def __init__(self, args, draft, draft_sha):
        self.args, self.draft, self.output = args, draft, args.output
        self.rules = validated_design(draft)
        self.hardware = diagnostic_hardware(args.toy, draft.get('expected_gpu'))
        self.source = diagnostics.source_identity(extra_files=SOURCE_FILES)
        self.points = self.prepare_points()
        self.runtime = diagnostics.diagnostic_runtime(
            args.toy, dict(**self.hardware, execution={'float32_matmul_precision': 'high'}),
        )
        identity = dict(schema_version=1, draft_sha256=draft_sha, toy=args.toy, warmup=args.warmup,
                        source={key: self.source[key] for key in ('commit', 'files')},
                        runtime={key: value for key, value in self.runtime.items() if key != 'cuda_visible_devices'},
                        checkpoints={point.label: point.checkpoint_sha256 for point in self.points})
        if 'expected_gpu' in self.hardware:
            identity.update(self.hardware)
        bind_json(self.output / 'experiment.json', identity)

    def prepare_points(self):
        draft = self.draft
        if self.args.toy:
            paths = [self.output / f'toy-{role}.pt' for role in ('development', 'evaluation')]
            for seed, path in zip((42, 43), paths, strict=True):
                if not path.exists():
                    if (self.output / 'experiment.json').exists():
                        raise ValueError(f'{path}: missing bound toy checkpoint')
                    model = make_model(TOY_CONFIG, torch.device('cpu'), seed)
                    estimator = DUST(model, toy_recipe(), seed=seed)
                    rows = toy_sequences(1, seed=9000 + seed)
                    try:
                        estimator.step(rows[:, :-1].contiguous(), rows[:, 1:].contiguous(),
                                       make_optimizer(model, toy_recipe()))
                    finally:
                        estimator.close()
                    write_atomic(path, lambda temp: torch.save(model.state_dict(), temp))
            hashes = list(map(sha256, paths))
        else:
            paths = [self.args.calibration_checkpoint.resolve(), self.args.evaluation_checkpoint.resolve()]
            hashes = [draft['checkpoint_1m_sha256'], draft['checkpoint_10m_sha256']]
            if any(sha256(path) != digest for path, digest in zip(paths, hashes, strict=True)):
                raise ValueError('Checkpoint checksum differs from the development protocol')
        return (Point('seed42-initialization', 42, None, '1M'),
                Point('seed42-1M-backprop', 42, paths[0], '1M', hashes[0]),
                Point('seed43-10M-backprop', 43, paths[1], '10M', hashes[1]))

    def options(self, point, offset, seeds, treatment=STOCK):
        return SimpleNamespace(toy=self.args.toy, data_dir=self.args.data_dir, checkpoint=point.path, output=self.output,
                               seed=point.seed, recipe_tokens='1M' if self.args.toy else point.recipe_tokens,
                               scales=[1], populations=[256], command='quality', batch_offset=offset, seeds=seeds,
                               sigma_json=treatment, warmup=self.args.warmup, reference_chunk=1)

    def model(self, point):
        options = self.options(point, 0, [0, 1, 2])
        plan = diagnostics.diagnostic_plan(options, expected_gpu=self.hardware.get('expected_gpu'))
        model, identity = diagnostics.frozen_model(options, plan, torch.device(self.runtime['device']))
        if point.path is not None and identity['checkpoint']['sha256'] != point.checkpoint_sha256:
            raise ValueError('Frozen checkpoint changed')
        if point.path is not None and self.args.toy:
            identity['initialization'] = 'synthetic-one-step-dust'
            identity['toy_training_seed'] = 9000 + point.seed
        return model, identity

    def batch(self, point, offset, seeds, model_identity):
        options = self.options(point, offset, seeds)
        plan = diagnostics.diagnostic_plan(options, expected_gpu=self.hardware.get('expected_gpu'))
        plan['execution']['warmup_scope'] = WARMUP_SCOPE
        rows, data = diagnostics.frozen_rows(options, plan, toy_seed=42)
        if not options.toy and data['files'][diagnostics.TRAIN_FILE] != self.draft['data_file_sha256']:
            raise ValueError('Frozen token file differs from the development protocol')
        device = self.runtime['device']
        x = rows[:, :-1].contiguous().to(device)
        y = rows[:, 1:].contiguous().to(device)
        manifest = dict(**plan, model_state=model_identity, runtime=self.runtime, data=data, source=self.source,
                        reproduction_argv=[sys.executable, str(Path(__file__).resolve()), *self.args.argv],
                        cwd=str(Path.cwd()))
        return options, manifest, rows, x, y

    def check_frozen(self, model, manifest):
        digest = diagnostics.model_state_hash(model)
        if digest != manifest['model_state']['sha256']:
            raise RuntimeError('Frozen model state changed')
        if diagnostics.source_identity(extra_files=SOURCE_FILES) != self.source:
            raise RuntimeError('Diagnostic source changed')
        return digest

    def group(self, folder, point, model, batch, options, cases, rotation=0, histories=None):
        args, manifest, rows, x, y = options
        roster = rotated_cases(cases, args.seeds, rotation)
        histories = histories or {}
        history_receipts = {case: record['receipt'] for case, record in histories.items()}
        identity = dict(quality=quality_identity(manifest), cases=cases, history=history_receipts, order=roster)
        members = ['progress.json', 'warmups.json', *(f'{case}/{file}' for case in cases for file in CASE_FILES)]
        with attempt(folder, identity, members) as (path, fresh):
            if fresh:
                self.run_group(path, model, manifest, args, rows, x, y, cases, roster, histories)
            runs = []
            progress = read_json(path / 'progress.json')[0]
            if [{'seed': sample['seed'], 'case': sample['case']} for sample in progress] != roster:
                raise ValueError(f'{path}: actual sample order differs')
            for case, treatment in cases.items():
                run, _ = read_quality_run(path / case, case, point.label, batch)
                if (quality_identity(run.manifest) != dict(quality_identity(manifest), treatment=treatment)
                        or run.result['quality'].get('history') != history_receipts.get(case)
                        or run.result['status'] != 'complete'
                        or run.result['model_state_sha256_after'] != manifest['model_state']['sha256']
                        or run.result['source_after'] != run.manifest['source']
                        or run.result['batch_after'] != identity['quality']['batch']):
                    raise ValueError(f'{path}: completed quality identity differs')
                population, = run.result['quality']['populations']
                if [sample['seed'] for sample in population['samples']] != args.seeds:
                    raise ValueError(f'{path}: completed quality seeds differ')
                runs.append(run)
            return path, runs

    def run_group(self, path, model, manifest, args, rows, x, y, cases, roster, histories):
        header = diagnostics.quality_header(args, manifest)
        reference = diagnostics.quality_reference(model, x, y, header, args.reference_chunk)
        header['timing']['warmup_scope'] = WARMUP_SCOPE
        qualities = {case: dict(header, populations=[dict(**manifest['recipes'][0], samples=[])]) for case in cases}
        stats = {case: MatrixStatistics(reference, matrices_only=False) for case in cases}
        meters = {case: RunMeters(warmup=0) for case in cases}
        state_args = {case: dict(history_state=history['end_state'],
                                 history_sha256=history['receipt']['state_sha256'])
                      for case, history in histories.items()}

        @contextmanager
        def estimator_for(case):
            execution = dict(manifest['execution'], treatment=cases[case])
            estimator = diagnostics.quality_estimator(args, model, qualities[case]['populations'][0], execution)
            try:
                yield estimator
            finally:
                estimator.close()

        warmups = []
        for case in cases:
            warmup = RunMeters(warmup=0)
            if args.warmup:
                with estimator_for(case) as estimator:
                    for _ in range(args.warmup):
                        diagnostics.quality_sample(estimator, x, y, args.seeds[0], warmup, **state_args.get(case, {}))
            warmups.append(dict(case=case, seed=args.seeds[0], host_ms=warmup.step_host_ms,
                                cuda_event_ms=warmup.step_gpu_ms))
            write_json(path / 'warmups.json', warmups)
        progress = []
        for entry in roster:
            seed, case = entry['seed'], entry['case']
            population, = qualities[case]['populations']
            with estimator_for(case) as estimator:
                sample = diagnostics.quality_sample(estimator, x, y, seed, meters[case], stats=stats[case],
                                                     **state_args.get(case, {}))
            sample.setdefault('sigma', None)
            population['samples'].append(sample)
            progress.append(dict(**entry, host_ms=sample['host_ms'], cuda_event_ms=sample['cuda_event_ms']))
            write_json(path / 'progress.json', progress)
        model_sha = self.check_frozen(model, manifest)
        after = diagnostics.batch_after(manifest['data'], rows, x, y)
        for case, quality in qualities.items():
            population, = quality['populations']
            diagnostics.finish_population(population, stats[case], meters[case])
            quality['fit_by_layer_type'] = fit_quality_curves(reference, quality['populations'])
            if case in histories:
                quality['history'] = histories[case]['receipt']
            case_manifest = dict(manifest, execution=dict(manifest['execution'], treatment=cases[case]))
            destination = path / case
            destination.mkdir()
            write_json(destination / 'manifest.json', case_manifest)
            result = dict(
                schema_version=2, command='quality', status='complete', reason=None, quality=quality,
                artifacts=dict(manifest='manifest.json', result='result.json', receipt='receipt.json'),
                manifest_sha256=sha256(destination / 'manifest.json'), model_state_sha256_after=model_sha,
                source_after=self.source, batch_after=after,
            )
            write_json(destination / 'result.json', result)
            diagnostics.write_quality_receipt(destination, result)

    def history(self, folder, point, model, model_identity, treatment, offsets, seeds, selection_sha=None):
        batches = [self.batch(point, offset, [seed], model_identity) for offset, seed in zip(offsets, seeds, strict=True)]
        options, manifest, *_ = batches[0]
        identity = dict(
            checkpoint=quality_identity(manifest)['checkpoint'], common=quality_identity(manifest)['common'],
            treatment=treatment, selection_sha256=selection_sha, seeds=seeds,
            batches=[quality_identity(batch[1])['batch'] for batch in batches],
        )
        with attempt(folder, identity, ('history.json', 'progress.json')) as (path, fresh):
            if fresh:
                execution = dict(manifest['execution'], treatment=treatment)
                workload, = manifest['recipes']
                estimator = diagnostics.quality_estimator(options, model, workload, execution)
                start_state, updates = estimator.sigma_state_dict(), []
                try:
                    for (_, batch, rows, x, y), seed in zip(batches, seeds, strict=True):
                        meters = RunMeters(warmup=0)
                        estimate, loss = diagnostics.measure_estimate(estimator, x, y, seed, meters)
                        diagnostics.validate_estimate(estimate, loss)
                        del estimate
                        updated = estimator.commit_sigma()
                        diagnostics.batch_after(batch['data'], rows, x, y)
                        updates.append(dict(seed=seed, sigma=updated, host_ms=meters.step_host_ms[-1],
                                            cuda_event_ms=meters.step_gpu_ms[-1] if x.is_cuda else None))
                        write_json(path / 'progress.json', updates)
                    end_state = estimator.sigma_state_dict()
                finally:
                    estimator.close()
                self.check_frozen(model, manifest)
                write_json(path / 'history.json', dict(
                    identity=identity, start_state=start_state, start_sha256=fingerprint(start_state),
                    end_state=end_state, end_sha256=fingerprint(end_state), transitions=updates,
                    work_per_update=diagnostics.estimator_work(workload),
                    analytic_cost_per_update=workload['analytic_cost'],
                    host_ms=sum(row['host_ms'] for row in updates),
                    cuda_event_ms=sum(row['cuda_event_ms'] for row in updates) if x.is_cuda else None,
                ))
            saved, digest = read_json(path / 'history.json')
            if (saved['identity'] != identity or saved['start_sha256'] != fingerprint(saved['start_state'])
                    or saved['end_sha256'] != fingerprint(saved['end_state'])
                    or saved['end_state']['controller']['position'] != len(seeds)
                    or [row['seed'] for row in saved['transitions']] != seeds):
                raise ValueError(f'{path}: sealed history differs')
        return dict(**saved, receipt=dict(
            identity=identity, state_sha256=saved['end_sha256'], history_sha256=digest,
            attempt_sha256=sha256(path / 'complete.json'),
            history_path=str((path / 'history.json').relative_to(self.output)),
        ))

    def calibrate(self):
        draft, output = self.draft, self.output
        blocks = (TOY_CONFIG if self.args.toy else diagnostics.GPTConfig()).n_layer
        fixed = {str(scale): dict(kind='fixed', scales=[scale] * blocks) for scale in (0.2, 0.1, 0.4)}
        rules = {str(index): self.rules[index] for index in (1, 0, 2)}
        groups = [f'transformer.h.{layer}.mlp.c_fc.weight' for layer in range(blocks)]
        samples = {key: [] for key in (*fixed, *rules)}
        selection_artifacts, development_histories = [], []
        for point in self.points[:2]:
            model, identity = self.model(point)
            root = output / 'development' / point.label
            histories = {case: self.history(root / 'history' / case, point, model, identity, rule,
                                            draft['development_history_offsets'], draft['development_history_seeds'])
                         for case, rule in rules.items()}
            development_histories.extend(history['receipt'] for history in histories.values())
            for index, offset in enumerate(draft['calibration_offsets']):
                batch = f'rows-{offset}'
                options = self.batch(point, offset, draft['calibration_perturbation_seeds'], identity)
                for variant, cases, history in (('fixed', fixed, None), ('ema', rules, histories)):
                    path, runs = self.group(root / variant / batch, point, model, batch, options, cases, index, history)
                    selection_artifacts.append(dict(path=str(path.relative_to(output)), sha256=sha256(path / 'complete.json')))
                    for run in runs:
                        population, = run.result['quality']['populations']
                        samples[run.case].extend(population['samples'])
        scores = {case: {group: hidden_error(rows, group) for group in groups} for case, rows in samples.items()}
        selected_scales = [float(min(fixed, key=lambda case: scores[case][group])) for group in groups]
        selected_rule = min(rules, key=lambda case: mean(scores[case].values()))
        cases = dict(stock=STOCK, fixed=dict(kind='fixed', scales=selected_scales), adaptive=rules[selected_rule])
        confirmation = []
        for point in self.points[:2]:
            model, identity = self.model(point)
            for offset in draft['calibration_offsets']:
                batch = f'rows-{offset}'
                options = self.batch(point, offset, draft['calibration_perturbation_seeds'], identity)
                path, runs = self.group(output / 'development' / point.label / 'fixed-vector' / batch,
                                        point, model, batch, options, dict(fixed=cases['fixed']))
                population, = runs[0].result['quality']['populations']
                confirmation.extend(population['samples'])
                selection_artifacts.append(dict(path=str(path.relative_to(output)), sha256=sha256(path / 'complete.json')))
        selection = dict(
            schema_version=1, experiment_sha256=sha256(output / 'experiment.json'), cases=cases, scores=scores,
            selected_rule=selected_rule, confirmed_fixed={group: hidden_error(confirmation, group) for group in groups},
            artifacts=selection_artifacts, development_histories=development_histories,
        )
        bind_json(output / 'selection.json', selection)
        return cases, groups

    def seal_protocol(self, cases, groups):
        draft, output = self.draft, self.output
        chosen = sha256(output / 'selection.json')
        checkpoints, histories, reproduction, common = {}, {}, [], None
        for point in (self.points[0], self.points[2]):
            model, identity = self.model(point)
            stock = self.batch(point, 0, [0, 1, 2], identity)
            path, _ = self.group(output / 'stock-reproduction' / point.label,
                                 point, model, 'rows-0', stock, dict(stock=STOCK))
            reproduction.append(dict(path=str(path.relative_to(output)), sha256=sha256(path / 'complete.json')))
            history = self.history(output / 'history' / point.label, point, model, identity, cases['adaptive'],
                                   draft['history_offsets'], draft['history_seeds'], chosen)
            histories[point.label] = history
            batches = {}
            for offset in draft['evaluation_offsets']:
                _, manifest, *_ = self.batch(point, offset, draft['evaluation_perturbation_seeds'], identity)
                identity_parts = quality_identity(manifest)
                batches[f'rows-{offset}'] = identity_parts['batch']
                if common is None:
                    common = identity_parts['common']
                elif common != identity_parts['common']:
                    raise ValueError('Frozen checkpoints do not share a common execution and data identity')
            checkpoints[point.label] = dict(identity=identity_parts['checkpoint'], batches=batches,
                                            histories={'adaptive': {batch: history['receipt'] for batch in batches}})
        reserved = dict(calibration=[dict(first_row=offset, row_count=draft['batch_size']) for offset in
                                     [*draft['stock_reproduction_offsets'], *draft['calibration_offsets'],
                                      *draft['development_history_offsets']]],
                        controller_history=histories[self.points[0].label]['receipt']['identity']['batches'])
        protocol = dict(
            schema_version=1, ci='student-t-95', seeds=draft['evaluation_perturbation_seeds'],
            selection_sha256=chosen, experiment_sha256=sha256(output / 'experiment.json'),
            controls=['stock', 'fixed'], treatment='adaptive', cases=cases, common=common, checkpoints=checkpoints,
            primary=dict(scope='per_matrix', metric='relative_squared_error', groups=groups,
                         minimum_improvement=draft['frozen_gate']['minimum_improvement']),
            max_cuda_cost_ratio=draft['frozen_gate']['maximum_cuda_cost_ratio'], reserved_batches=reserved,
            warmup=dict(scope=WARMUP_SCOPE, estimates_per_case=self.args.warmup),
            stock_reproduction=reproduction,
            training=dict(gpu_time_cap_seconds=draft['training_cuda_seconds_cap'],
                          validation_margin=draft['training_validation_noninferiority_margin'],
                          seeds=draft['training_seeds']),
        )
        validate_protocol(protocol)
        bind_json(output / 'protocol.json', protocol)
        bind_json(output / 'protocol-lock.json', dict(protocol_sha256=sha256(output / 'protocol.json')))
        return protocol, histories

    def evaluate(self, protocol, histories):
        output = self.output
        if (output / 'roster.json').exists():
            return
        roster = []
        for point in (self.points[0], self.points[2]):
            model, identity = self.model(point)
            history = histories[point.label]
            batches = protocol['checkpoints'][point.label]['batches']
            for rotation, (batch, specification) in enumerate(batches.items()):
                options = self.batch(point, specification['first_row'], protocol['seeds'], identity)
                directory = output / 'evaluation' / point.label / batch
                path, runs = self.group(directory, point, model, batch, options, protocol['cases'], rotation,
                                        {'adaptive': history})
                for run in runs:
                    roster.append(dict(case=run.case, checkpoint=run.checkpoint, batch=run.batch,
                                       directory=str((path / run.case).relative_to(output))))
        bind_json(output / 'roster.json', roster)


def hidden_error(samples, group):
    values = [row['per_matrix'][group]['relative_squared_error'] for row in samples]
    if any(value is None or not math.isfinite(value) for value in values):
        raise ValueError(f'{group}: undefined development error')
    return mean(values)


def verify_attempt(output, descriptor):
    path = output / descriptor['path']
    if not path.resolve().is_relative_to(output.resolve()):
        raise ValueError(f'{path}: attempt path is outside the experiment')
    members, digest = read_json(path / 'complete.json')
    if digest != descriptor['sha256'] or 'start.json' not in members:
        raise ValueError(f'{path}: sealed attempt receipt changed')
    for name, checksum in members.items():
        member = path / name
        if not member.resolve().is_relative_to(path.resolve()) or sha256(member) != checksum:
            raise ValueError(f'{member}: sealed attempt file changed')


def read_sealed_history(output, receipt):
    path = output / receipt['history_path']
    if not path.resolve().is_relative_to(output.resolve()):
        raise ValueError(f'{path}: history path is outside the experiment')
    verify_attempt(output, dict(path=str(path.parent.relative_to(output)), sha256=receipt['attempt_sha256']))
    history, digest = read_json(path)
    if (digest != receipt['history_sha256'] or history['identity'] != receipt['identity']
            or history['end_sha256'] != receipt['state_sha256'] or fingerprint(history['end_state']) != receipt['state_sha256']):
        raise ValueError(f'{path}: sealed history differs')
    return history


def verified_frozen_summary(output):
    protocol, protocol_sha = read_json(output / 'protocol.json')
    if read_json(output / 'protocol-lock.json')[0] != {'protocol_sha256': protocol_sha}:
        raise ValueError('Locked quality protocol checksum differs')
    selection, selection_sha = read_json(output / 'selection.json')
    if (selection_sha != protocol['selection_sha256'] or selection['cases'] != protocol['cases']
            or sha256(output / 'experiment.json') != protocol['experiment_sha256']):
        raise ValueError('Protocol selection or experiment identity changed')
    common = protocol['common']
    if 'expected_gpu' in common:
        experiment, _ = read_json(output / 'experiment.json')
        locked = {key: common[key] for key in ('mode', 'expected_gpu', 'runtime')}
        if fingerprint({key: experiment.get(key) for key in locked}) != fingerprint(locked):
            raise ValueError('Locked GPU identity or runtime differs from calibration')
    for artifact in (*selection['artifacts'], *protocol['stock_reproduction']):
        verify_attempt(output, artifact)
    for receipt in selection['development_histories']:
        read_sealed_history(output, receipt)
    history_cost, seen_histories = {}, {}
    for checkpoint in protocol['checkpoints'].values():
        for batch_histories in checkpoint['histories'].values():
            for receipt in batch_histories.values():
                path = receipt['history_path']
                bound = seen_histories.setdefault(path, receipt)
                if receipt != bound:
                    raise ValueError(f'{path}: conflicting sealed history receipts')
                if path not in history_cost:
                    history = read_sealed_history(output, receipt)
                    history_cost[path] = {key: history[key] for key in (
                        'host_ms', 'cuda_event_ms', 'work_per_update', 'analytic_cost_per_update',
                    )}
                    history_cost[path]['estimates'] = len(history['transitions'])
    roster, roster_sha = read_json(output / 'roster.json')
    runs, artifacts, pairs = [], [], {}
    rotations = {(checkpoint, batch): index for checkpoint, point in protocol['checkpoints'].items()
                 for index, batch in enumerate(point['batches'])}
    for entry in roster:
        directory = output / entry['directory']
        case, checkpoint, batch = (entry[key] for key in ('case', 'checkpoint', 'batch'))
        pair = directory.parent
        if (directory.name != case or pair.parent != output / 'evaluation' / checkpoint / batch
                or not pair.name.startswith('attempt-')):
            raise ValueError(f'{directory}: invalid matched batch path')
        run, hashes = read_quality_run(directory, case, checkpoint, batch)
        if pair not in pairs:
            pairs[pair] = (read_json(pair / 'complete.json')[0], checkpoint, batch, {})
        members, _, _, by_case = pairs[pair]
        for filename, field in zip(CASE_FILES, ('manifest_sha256', 'result_sha256', 'receipt_sha256'), strict=True):
            if members[f'{entry["case"]}/{filename}'] != hashes[field]:
                raise ValueError(f'{pair}: paired attempt differs from its receipt')
        runs.append(run)
        artifacts.append(dict(**entry, **hashes, pair_sha256=sha256(pair / 'complete.json')))
        population, = run.result['quality']['populations']
        by_case[case] = {sample['seed']: sample for sample in population['samples']}
    warmup_rows = []
    native = is_native(common['mode'])
    for pair, (members, checkpoint, batch, by_case) in pairs.items():
        start, start_sha = read_json(pair / 'start.json')
        point = protocol['checkpoints'][checkpoint]
        order = rotated_cases(protocol['cases'], protocol['seeds'], rotations[checkpoint, batch])
        identity = dict(
            quality=dict(common=protocol['common'], checkpoint=point['identity'], batch=point['batches'][batch],
                         treatment=protocol['cases']['stock']),
            cases=protocol['cases'], history={case: batches[batch] for case, batches in point['histories'].items()},
            order=order,
        )
        if start_sha != members['start.json'] or start != identity:
            raise ValueError(f'{pair}: paired attempt identity differs from the locked protocol')
        warmups, warmups_sha = read_json(pair / 'warmups.json')
        count = protocol['warmup']['estimates_per_case']
        if (warmups_sha != members['warmups.json'] or [row['case'] for row in warmups] != list(protocol['cases'])
                or any(row['seed'] != protocol['seeds'][0] or len(row['host_ms']) != count
                       or len(row['cuda_event_ms']) != (count if native else 0) for row in warmups)):
            raise ValueError(f'{pair}: warm-up estimates differ from the locked roster')
        warmup_rows.extend(warmups)
        progress, progress_sha = read_json(pair / 'progress.json')
        observed = [dict(case=row['case'], seed=row['seed']) for row in progress]
        if progress_sha != members['progress.json'] or observed != order:
            raise ValueError(f'{pair}: measured execution order differs from its receipt')
        for row in progress:
            sample = by_case[row['case']][row['seed']]
            if any(row[key] != sample[key] for key in ('host_ms', 'cuda_event_ms')):
                raise ValueError(f'{pair}: measured execution timing differs from its case samples')
    report = compare_quality(protocol, runs)
    failures = []
    for path in sorted(output.rglob('failed.json')):
        receipt, _ = read_json(path)
        discarded = {}
        for name in ('progress', 'warmups'):
            metric = path.parent / f'{name}.json'
            rows, progress_sha = read_json(metric) if metric.exists() else ([], None)
            if receipt[f'{name}_sha256'] != progress_sha:
                raise ValueError(f'{metric}: discarded work differs from its receipt')
            discarded[name] = rows
        failures.append(dict(path=str(path.relative_to(output)), receipt=receipt, completed_work=discarded['progress'],
                             warmups=discarded['warmups']))
    return dict(
        **report, protocol_sha256=protocol_sha, roster_sha256=roster_sha, artifacts=artifacts,
        discarded_attempts=failures, controller_history=history_cost,
        warmup=dict(estimates=sum(len(row['host_ms']) for row in warmup_rows),
                    host_ms=sum(sum(row['host_ms']) for row in warmup_rows),
                    cuda_event_ms=sum(sum(row['cuda_event_ms']) for row in warmup_rows) if native else None),
    )


def summarize(output):
    report = verified_frozen_summary(output)
    bind_json(output / 'summary.json', report)
    print(f'{report["decision"]} ({output / "summary.json"})')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('stage', choices=('calibrate', 'history', 'evaluate', 'summarize', 'all'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--draft', type=Path)
    parser.add_argument('--draft-sha256', help='Required draft checksum forwarded by the Slurm launcher.')
    parser.add_argument('--toy', action='store_true')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--calibration-checkpoint', type=Path)
    parser.add_argument('--evaluation-checkpoint', type=Path)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--slurm', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    args.argv, args.output = argv, args.output.resolve()
    try:
        if args.stage == 'summarize':
            if args.dry_run:
                print(json.dumps(dict(stage=args.stage, output=str(args.output)), indent=2))
            else:
                summarize(args.output)
            return 0
        if args.draft is None or args.warmup < 0:
            raise ValueError('Expected --draft and a non-negative warm-up count')
        if args.toy and (args.slurm or args.data_dir or args.calibration_checkpoint or args.evaluation_checkpoint):
            raise ValueError('Toy generates its own data and checkpoints and runs locally')
        if not args.toy and any(path is None for path in
                                (args.data_dir, args.calibration_checkpoint, args.evaluation_checkpoint)):
            raise ValueError('Native runs require --data-dir, --calibration-checkpoint, and --evaluation-checkpoint')
        draft, digest = read_json(args.draft)
        validated_design(draft)
        hardware = diagnostic_hardware(args.toy, draft.get('expected_gpu'))
        if args.draft_sha256 is not None and args.draft_sha256 != digest:
            raise ValueError('Development protocol checksum differs')
        plan = dict(stage=args.stage, draft_sha256=digest, output=str(args.output), toy=args.toy,
                    warmup=args.warmup, data_dir=str(args.data_dir.resolve()) if args.data_dir else None,
                    checkpoint=None, design=draft, **hardware)
        if args.slurm:
            if hardware['mode'] != 'l40s':
                raise ValueError('The Slurm launcher requests L40S GPUs. Run directly for other GPU models.')
            from launch_diagnostics import launch

            paths = [path.resolve() for path in (args.draft, args.calibration_checkpoint, args.evaluation_checkpoint)]
            inner = [args.stage, '--output', str(args.output / 'sigma'), '--draft-sha256', digest,
                     '--draft', str(paths[0]), '--calibration-checkpoint', str(paths[1]),
                     '--evaluation-checkpoint', str(paths[2]), '--warmup', str(args.warmup)]
            return launch(args, plan, 'sigma_experiment', inner, route=('sigma',), required_paths=paths)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0
        if model_module.FAST:
            raise ValueError('P1 frozen runs require fast mode to be off')
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            experiment = Experiment(args, draft, digest)
            cases, groups = experiment.calibrate()
            if args.stage != 'calibrate':
                protocol, histories = experiment.seal_protocol(cases, groups)
                if args.stage != 'history':
                    experiment.evaluate(protocol, histories)
                    summarize(args.output)
        return 0
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, KeyboardInterrupt) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
