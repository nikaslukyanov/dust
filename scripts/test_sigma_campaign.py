"""Three arms share one recipe and use paired comparisons."""
import pytest

from ab_experiment import selected_plan


TOY_EVIDENCE = dict(
    protocol_sha256='f' * 64, selection_sha256='a' * 64, summary_sha256='b' * 64, decision='inconclusive',
    training=dict(gpu_time_cap_seconds=600.0, validation_margin=0.01, seeds=[42, 43, 44]),
    cases=dict(stock={'kind': 'stock'}, fixed={'kind': 'fixed', 'scales': [0.2] * 4},
               adaptive=dict(kind='ema', decay=0.5, low=0.35, high=0.65, update_interval=1,
                             minimum_valid_observations=1)),
)


def test_sigma_campaign_preserves_stock_recipe_and_disables_test():
    plan = selected_plan(True, matrix='p1-sigma', sigma_evidence=TOY_EVIDENCE)
    assert plan['seeds'] == [42, 43, 44]
    assert not plan['test_enabled']
    assert plan['settings']['test_sequences'] == 0
    assert [case['name'] for case in plan['cases']] == ['stock', 'fixed', 'adaptive']
    assert [case['sigma'] for case in plan['cases']] == list(TOY_EVIDENCE['cases'].values())
    assert all(case['allocation'] is None and case['initial_recipe'] == plan['cases'][0]['requested_recipe']
               for case in plan['cases'])
    with pytest.raises(ValueError, match='seeds'):
        selected_plan(True, seeds=[42], matrix='p1-sigma', sigma_evidence=TOY_EVIDENCE)
