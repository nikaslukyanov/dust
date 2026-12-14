"""kernel_breakdown.py on a hand-built Kineto trace. Run: python -m pytest new_implementation/test_kernel_breakdown.py"""
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import kernel_breakdown  # noqa: E402  (import after the sys.path shim above)


def event(cat, name, ts, dur, correlation=None):
    return dict(ph='X', cat=cat, name=name, ts=ts, dur=dur, args={} if correlation is None else dict(correlation=correlation))


def trace():
    """Two phases. direct: two long kernels back to back (GPU-bound). head: three short ones (launch-bound)."""
    return dict(traceEvents=[
        event('user_annotation', 'dust/estimate', 0, 2000),
        event('user_annotation', 'dust/direct', 0, 1000),
        event('user_annotation', 'dust/head', 1000, 1000),
        event('cuda_runtime', 'cudaLaunchKernel', 10, 5, 1),
        event('cuda_runtime', 'cudaLaunchKernel', 20, 5, 2),
        event('cuda_driver', 'cuLaunchKernel', 1100, 5, 3),
        event('cuda_runtime', 'cudaLaunchKernel', 1400, 5, 4),
        event('cuda_runtime', 'cudaMemcpyAsync', 1700, 5, 5),
        event('kernel', 'ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn', 100, 500, 1),
        # Launched in direct, still running when head starts: it belongs to direct.
        event('kernel', 'fmha_cutlassF_bf16_aligned_64x64_rf_sm80(PyTorchMemEffAttention::AttentionKernel<...>)', 600, 500, 2),
        event('kernel', 'triton_poi_fused_add_mul_0', 1110, 10, 3),
        event('kernel', 'void at::native::vectorized_elementwise_kernel<4, at::native::tanh_kernel_cuda(...)>', 1410, 10, 4),
        event('gpu_memcpy', 'Memcpy DtoD (Device -> Device)', 1710, 10, 5),
        dict(ph='i', cat='kernel', name='instant events are ignored', ts=5, args={}),
    ])


def test_kernels_are_charged_to_the_phase_that_launched_them():
    report = kernel_breakdown.breakdown(trace())
    direct, head = report['phases']['direct'], report['phases']['head']
    assert list(report['phases']) == ['direct', 'head'], 'sorted by GPU busy time'
    assert (direct['kernels'], head['kernels']) == (2, 3)
    assert direct['busy_s'] == pytest.approx(1000e-6) and direct['host_s'] == pytest.approx(1000e-6)
    assert direct['busy_over_host'] == pytest.approx(1.0), 'GPU-bound'
    assert head['busy_over_host'] == pytest.approx(0.03), 'launch-bound: the GPU idles between short kernels'
    assert head['median_kernel_us'] == 10
    assert (direct['launches'], head['launches']) == (2, 2), 'the memcpy call is not a kernel launch'
    assert head['launch_s'] == pytest.approx(10e-6)


def test_categories_and_totals():
    report = kernel_breakdown.breakdown(trace())
    assert {name: row['kernels'] for name, row in report['categories'].items()} == dict(
        matmul=1, attention=1, fused=1, elementwise=1, copy=1)
    assert report['categories']['attention']['share'] == pytest.approx(500 / 1030)
    assert sum(row['share'] for row in report['categories'].values()) == pytest.approx(1.0)
    total = report['total']
    assert total['kernels'] == 5 and total['host_s'] == pytest.approx(2000e-6)
    assert total['busy_s'] == pytest.approx(1030e-6)


def test_union_counts_overlap_once():
    assert kernel_breakdown.union([(0, 10), (5, 20), (30, 40)]) == 30
    assert kernel_breakdown.union([]) == 0


@pytest.mark.parametrize('name, expected', [
    ('fmha_cutlassF_bf16_aligned_64x64_rf_sm80', 'attention'),
    ('void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>', 'matmul'),
    ('void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(...)>', 'copy'),
    ('void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat16, float, true>', 'norm'),
    ('void at::native::(anonymous namespace)::cunn_SoftMaxForwardReg<float, float, float>', 'reduction'),
    ('void at::native::(anonymous namespace)::distribution_elementwise_grid_stride_kernel<float>', 'random'),
    ('void at::native::vectorized_gather_kernel<16, long>', 'index'),
    ('triton_red_fused_sum_1', 'fused'),
    ('something_new', 'other'),
])
def test_category_by_kernel_name(name, expected):
    assert kernel_breakdown.category(name) == expected


def test_reads_gzip_and_prints_a_table(tmp_path, capsys, monkeypatch):
    path = tmp_path / 'trace.json.gz'
    with gzip.open(path, 'wt') as file:
        json.dump(trace(), file)
    monkeypatch.setattr(sys, 'argv', ['kernel_breakdown.py', str(path), '--json', str(tmp_path / 'out.json')])
    kernel_breakdown.main()
    printed = capsys.readouterr().out
    assert 'direct' in printed and 'attention' in printed
    assert json.loads((tmp_path / 'out.json').read_text())[str(path)]['total']['kernels'] == 5
