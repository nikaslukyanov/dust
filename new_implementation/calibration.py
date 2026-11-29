"""Recipes and comparison arithmetic for frozen-estimate Kineto captures."""
from dataclasses import asdict, replace

from accounting import analytic_cost
from multiplexing import KINDS
from roofline import ATTENTION_KERNELS, roofline


CASES = ('stock', 'matched', 'split', *KINDS)


def calibration_workload(settings, config, batch, *, align, split, multiplex):
    if align:
        writers = [36, 32, 16, 8, 8, 4, 4, 4]
        settings = replace(settings, writers=writers, hidden=writers.copy(), hubs=[4, 4, 4, 2, 2, 2, 2, 2])
    costs = {
        label: analytic_cost(settings, config, batch=batch, multiplex=multiplex is not None, count=count).as_dict()
        for label, count in (('needed', 'needed'), ('dense_executed', 'executed'))
    }
    reports = {}
    for attention in ATTENTION_KERNELS:
        report = roofline(settings, config, batch=batch, attention=attention, scope='estimate',
                          split=split, multiplex=multiplex)
        report['hardware']['dram_bytes_per_s'] = report['hardware'].pop('hbm_bytes_per_s')
        report['phases'] = {name: asdict(phase) for name, phase in report['phases'].items()}
        report['total'] = asdict(report['total'])
        reports[attention] = report
    return dict(
        requested_recipe=asdict(settings), recipe=asdict(settings), analytic_cost=costs,
        coded_direct=reports[ATTENTION_KERNELS[0]]['settings'].get('coded_direct'),
        detailed_roofline_hypotheses=reports,
    )
