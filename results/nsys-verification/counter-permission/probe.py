import json, os, platform
from pathlib import Path
import torch

torch.set_num_threads(2)
torch.manual_seed(42)
a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
b = torch.randn_like(a)
for _ in range(3):
    c = a @ b
torch.cuda.synchronize()
runtime = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"))
Path("runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
torch.cuda.cudart().cudaProfilerStart()
with torch.cuda.nvtx.range("dust/capability_estimate"):
    with torch.cuda.nvtx.range("dust/capability_matmul"):
        for _ in range(3):
            c = a @ b
    with torch.cuda.nvtx.range("dust/capability_readout"):
        finite = bool(torch.isfinite(c).all().item())
    with torch.cuda.nvtx.range("dust/capability_drain"):
        torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print(json.dumps(dict(runtime=runtime, finite=finite)))
assert finite
