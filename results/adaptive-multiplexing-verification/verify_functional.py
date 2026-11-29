"""Verify Track D's split measurement and process recovery on CPU or one L40S."""

import hashlib
import math
import shlex
import signal
import subprocess
import time

import torch


def tensor_record(tensor):
    value = tensor.detach().cpu().contiguous()
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise FloatingPointError('non-finite tensor')
    return dict(dtype=str(value.dtype), shape=list(value.shape), sha256=hashlib.sha256(
        value.reshape(-1).view(torch.uint8).numpy()).hexdigest())


def compare_exact(left, right, path, tensors=None):
    assert type(left) is type(right), f'{path}: {type(left).__name__} != {type(right).__name__}'
    if isinstance(left, torch.Tensor):
        try:
            expected, actual = tensor_record(left), tensor_record(right)
        except FloatingPointError as error:
            raise AssertionError(f'{path}: {error}') from error
        if expected != actual:
            delta = None
            if left.shape == right.shape:
                delta = (left.detach().cpu().double() - right.detach().cpu().double()).abs().max().item()
            raise AssertionError(f'{path}: expected {expected}, got {actual}, max_abs_diff={delta}')
        if tensors is not None:
            tensors[path] = dict(**actual, max_abs_diff=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), f'{path}: missing {left.keys() - right.keys()}, extra {right.keys() - left.keys()}'
        for key, value in left.items():
            compare_exact(value, right[key], f'{path}.{key}', tensors)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), f'{path}: {len(left)} items != {len(right)} items'
        for index, (a, b) in enumerate(zip(left, right)):
            compare_exact(a, b, f'{path}[{index}]', tensors)
    elif isinstance(left, float):
        assert math.isfinite(left) and left.hex() == right.hex(), f'{path}: {left!r} != {right!r} or non-finite'
    else:
        assert left == right, f'{path}: {left!r} != {right!r}'


def expect_exit(command, log_path, *, marker=None, error=None, timeout=300):
    assert marker is None or not marker.exists(), f'Stale checkpoint marker: {marker}'
    invocation = shlex.join(command)
    print(invocation, flush=True)
    with log_path.open('x') as log:
        print(invocation, file=log, flush=True)
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                if marker is not None:
                    deadline = time.monotonic() + timeout
                    while not marker.is_file():
                        assert process.poll() is None, f'Child exited before the checkpoint marker. See {log_path}'
                        if time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(command, timeout)
                        time.sleep(0.02)
                    process.terminate()
                    assert process.wait(timeout=10) == -signal.SIGTERM, f'Child did not terminate. See {log_path}'
                else:
                    status = process.wait(timeout=timeout)
                    if error is None:
                        assert status == 0, f'Child exited {status}. See {log_path}'
                    else:
                        assert status > 0 and f'ValueError: {error}' in log_path.read_text(), (
                            f'Child did not raise the expected checkpoint error. See {log_path}')
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    return dict(argv=command, pid=process.pid, exit_code=process.returncode, log=log_path.name)
