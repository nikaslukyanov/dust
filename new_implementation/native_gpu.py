"""GPU identities and runtime requirements for matched experiments."""

DEFAULT_GPU = 'NVIDIA L40S'
TORCH_VERSION = '2.10.0'
CUDA_VERSION = '12.8'
GPU_MODES = {DEFAULT_GPU: 'l40s', 'NVIDIA GeForce RTX 3090': 'cuda'}


def gpu_mode(gpu):
    if not isinstance(gpu, str) or gpu not in GPU_MODES:
        raise ValueError(f'Unsupported or missing expected GPU identity: {gpu!r}')
    return GPU_MODES[gpu]


def is_native(mode):
    return mode in GPU_MODES.values()


def diagnostic_hardware(toy, gpu=None):
    if toy:
        return dict(mode='cpu-toy')
    if gpu is None:
        return dict(mode=gpu_mode(DEFAULT_GPU))
    return dict(mode=gpu_mode(gpu), expected_gpu=gpu)


def expected_gpu_for(identity):
    mode = identity['mode']
    if mode == 'cpu-toy' and 'expected_gpu' not in identity:
        return None
    gpu = identity.get('expected_gpu', DEFAULT_GPU if mode == 'l40s' else None)
    if gpu_mode(gpu) != mode:
        raise ValueError(f'Expected GPU {gpu!r} does not match mode {mode!r}')
    return gpu


def validate_cuda_runtime(runtime, gpu):
    if runtime.get('device') != 'cuda:0' or runtime.get('gpu') != gpu:
        raise ValueError(f'Expected GPU {gpu}, found {runtime.get("gpu")} on {runtime.get("device")}')
    if type(runtime.get('gpus')) is not int or runtime['gpus'] != 1:
        raise ValueError('The GPU experiment requires exactly one visible CUDA GPU')
    if runtime.get('bf16_supported') is not True:
        raise ValueError(f'The GPU experiment requires a bfloat16-capable {gpu}')
    if str(runtime.get('torch')).split('+', 1)[0] != TORCH_VERSION or runtime.get('cuda') != CUDA_VERSION:
        raise ValueError(f'The GPU experiment requires PyTorch {TORCH_VERSION} with CUDA {CUDA_VERSION}')
