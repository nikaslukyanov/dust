"""File layout and streaming integrity checks for Slurm job 14176898."""
from contextlib import nullcontext
import gzip
import hashlib
import json


CASES = ("stock", "matched", "split", "hadamard", "rademacher")
COMMANDS = ("version", "ordinary", "profile", "export", "reduce")
CASE_FILES = (
    "completion.json", "plan.json", "capture.nsys-rep", "capture.sqlite", "trace-summary.json",
    "capture/manifest.json", "capture/result.json", "ordinary/manifest.json", "ordinary/result.json",
    "ordinary/comparison.json", "ordinary/profile.txt", "ordinary/trace-summary.json", "ordinary/trace.json",
    *(f"commands/{command}.{suffix}" for command in COMMANDS for suffix in ("json", "stdout", "stderr")),
)
EVIDENCE_FILES = (
    "environment.txt", "job-14176898.log", "nvidia-smi.txt", "sacct.txt",
    "ncu-availability-login.txt", "ncu-availability-14177019.log", "ncu-availability-sacct.txt",
)
LAUNCH_FILES = (
    "capture.sbatch", "inputs.sha256", "launch-plan.json", "launch.json", "slurm-test-only.txt",
    "source.tar", "submission.txt", "ncu-availability.sbatch", "ncu-availability-submission.txt",
    *(f"{case}-dry-run.json" for case in CASES),
)
COMPRESS = {"source.tar", "capture.sqlite", "ordinary/trace.json"}
JOB = 14176898
COMMIT = "280c98c73295c045c5dbc5eec9948738984f470c"
SOURCE_SHA = "ff4c8fe078d8ae3cba3843832db31e1632d9d9c56538e5fdc9a276b908063384"
NSYS = "/usr/local/cuda-12.3/bin/nsys"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_json(record):
    return (json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(path):
    return json.loads(path.read_bytes())


def measurement(source, target=None):
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
        if target is not None:
            target.write(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def stored_path(prefix, name):
    return f"{prefix}/{name}" + (".gz" if name in COMPRESS else "")


def native_members():
    for name in LAUNCH_FILES:
        yield "launch", name, stored_path("native/launch", name)
    for name in EVIDENCE_FILES:
        yield "evidence", name, stored_path("native/job", name)
    for case in CASES:
        for name in CASE_FILES:
            yield "evidence", f"{case}/{name}", stored_path(f"native/cases/{case}", name)


class Archive:
    def __init__(self, root):
        self.root = root
        inventory = read_json(root / "inventory.json")
        self.members = inventory["members"]
        expected = {stored for _, _, stored in native_members()}
        actual = {path.relative_to(root).as_posix() for path in (root / "native").rglob("*")
                  if not path.is_dir() or path.is_symlink()}
        require(inventory["schema_version"] == 1 and set(self.members) == actual == expected,
                "native inventory is incomplete or contains unexpected members")

    def raw(self, prefix, name, target=None):
        relative = stored_path(prefix, name)
        path = self.root / relative
        require(path.is_file() and not path.is_symlink(), f"{relative}: expected a regular file")
        recorded = self.members[relative]
        if path.suffix == ".gz":
            with path.open("rb") as stored:
                measured = measurement(stored)
                require(
                    measured == {"sha256": recorded["stored_sha256"], "bytes": recorded["stored_bytes"]},
                    f"{relative}: stored SHA-256 or size differs",
                )
                stored.seek(0)
                with gzip.GzipFile(fileobj=stored) as raw:
                    actual = self.measure_raw(relative, raw, target)
        else:
            with path.open("rb") as raw:
                actual = self.measure_raw(relative, raw, target)
            require(recorded["stored_sha256"] == actual["sha256"] and recorded["stored_bytes"] == actual["bytes"],
                    f"{relative}: stored SHA-256 or size differs")
        return actual["sha256"]

    def measure_raw(self, relative, raw, target):
        with target.open("xb") if target is not None else nullcontext() as output:
            actual = measurement(raw, output)
        recorded = self.members[relative]
        require(actual == {"sha256": recorded["sha256"], "bytes": recorded["bytes"]},
                f"{relative}: original SHA-256 or size differs")
        return actual
