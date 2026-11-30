"""Verify five frozen L40S Nsight captures and write their reproducible summary to stdout."""
import argparse
from collections import Counter
from decimal import Decimal
import gzip
import hashlib
import json
from math import isfinite, isclose
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys
import tarfile
from tempfile import TemporaryDirectory
import zlib

from archive import (
    Archive, CASES, CASE_FILES, COMMANDS, COMMIT, EVIDENCE_FILES, JOB, LAUNCH_FILES, NSYS, SOURCE_SHA,
    canonical_json, measurement, read_json, require,
)


HERE = Path(__file__).resolve().parent
LAUNCH = "native/launch"
JOB_FILES = "native/job"
SEED, WARMUP, REPEATS = 42, 3, 5
NSYS_VERSION = "NVIDIA Nsight Systems version 2023.3.3.42-233333266658v0"
PHASES = ("clean", "direct", "embedding", "hubs", "head", "local", "scalars", "readout")
PAIR_FIELDS = ("source", "runtime", "data", "model_state", "config", "seed", "recipes", "options",
               "data_dir", "checkpoint", "cwd")
FROZEN_MODULES = ("new_implementation/trace_summary.py", "new_implementation/nsys_trace.py")


def slurm_rows(path):
    fields, *rows = (line.split("|") for line in path.read_text().splitlines())
    return [dict(zip(fields, row, strict=True)) for row in rows]


def check_job(archive):
    root = archive.root / JOB_FILES
    case_job, *neighbors = slurm_rows(root / "sacct.txt")
    require(
        (case_job["JobID"], case_job["State"], case_job["ExitCode"], case_job["Elapsed"], case_job["NodeList"])
        == (str(JOB), "COMPLETED", "0:0", "00:16:44", "ins057")
        and "gres/gpu:l40s=1" in case_job["AllocTRES"].split(","),
        f"Slurm accounting does not confirm completed L40S job {JOB}",
    )
    lines = (root / "environment.txt").read_text().splitlines()
    require(lines[:3] == [f"Slurm job {JOB}", "Allocated CPU threads 11", "ins057"],
            "GPU job environment does not match Slurm accounting")
    require("NVIDIA L40S" in (root / "nvidia-smi.txt").read_text(), "GPU device receipt is missing L40S")
    ncu_path = root / "ncu-availability-14177019.log"
    ncu_job, = slurm_rows(root / "ncu-availability-sacct.txt")
    ncu_probe = ncu_path.read_text().splitlines()
    require(
        (ncu_job["JobID"], ncu_job["State"], ncu_job["ExitCode"], ncu_job["NodeList"])
        == ("14177019", "COMPLETED", "0:0", "ins057")
        and ncu_probe[0] == ncu_job["NodeList"] and "RmProfilingAdminOnly: 1" in ncu_probe
        and "/usr/local/cuda-12.3/bin/ncu" in ncu_probe
        and "/opt/nvidia/nsight-compute/2023.3.1/ncu" in ncu_probe,
        "Nsight Compute availability receipt mismatch",
    )
    return dict(id=JOB, accounting=case_job, coincident_same_node_jobs=neighbors,
                ncu_availability_job=ncu_job, ncu_availability=ncu_probe)


def check_launch(archive, temp):
    launch_root = archive.root / LAUNCH
    tar = temp / "source.tar"
    hashes = {name: archive.raw(LAUNCH, name, tar if name == "source.tar" else None) for name in LAUNCH_FILES}
    for name in EVIDENCE_FILES:
        archive.raw(JOB_FILES, name)
    require(hashes["source.tar"] == SOURCE_SHA, "frozen source tar SHA-256 mismatch")
    inputs = {name: sha for sha, name in (line.split() for line in (launch_root / "inputs.sha256").read_text().splitlines())}
    require(inputs == {name: hashes[name] for name in ("source.tar", "launch.json", "capture.sbatch")},
            "native launch input hashes do not match")
    require((launch_root / "submission.txt").read_text().strip() == str(JOB),
            "native launch submission differs from Slurm job")
    require((launch_root / "ncu-availability-submission.txt").read_text().strip() == "14177019",
            "Nsight Compute availability submission differs from Slurm job")
    launch = read_json(launch_root / "launch.json")
    plan = read_json(launch_root / "launch-plan.json")
    expected = dict(cases=list(CASES), source_commit=COMMIT, source_archive_sha256=SOURCE_SHA,
                    status="submitted", job=JOB, warmup=WARMUP, repeats=REPEATS, captures_per_case=1,
                    nsys=NSYS, batch=launch["output"])
    require(all(plan[field] == value for field, value in expected.items()), "native launch plan differs")
    require(launch["commit"] == COMMIT and launch["source_archive_sha256"] == SOURCE_SHA
            and launch["cases"] == list(CASES) and len(launch["commands"]) == len(CASES),
            "native launch identity or case order differs")
    return launch, hashes["launch.json"], tar


def check_frozen_source(tar, temp, identity, launch_sha):
    require(identity["commit"] == COMMIT and identity["launch_sha256"] == launch_sha,
            "frozen source provenance differs")
    files = identity["files"]
    require(set(FROZEN_MODULES) | {"dust.py", "model.py", "scripts/summarize_trace.py",
                                 "scripts/gpu_diagnostics.py", "scripts/nsys_calibration.py"} <= files.keys(),
            "frozen source file inventory is incomplete")
    with tarfile.open(tar, mode="r:") as source:
        require(source.pax_headers.get("comment") == COMMIT, "frozen Git tar commit differs")
        for name, digest in files.items():
            member = source.getmember(name)
            require(member.isfile(), f"frozen source member is not regular: {name}")
            if name in FROZEN_MODULES:
                target = temp / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as original, target.open("xb") as output:
                    actual = measurement(original, output)
            else:
                with source.extractfile(member) as original:
                    actual = measurement(original)
            require(actual["sha256"] == digest, f"frozen source digest differs: {name}")
    (temp / "new_implementation" / "__init__.py").touch()
    sys.path.insert(0, str(temp))


def planned_commands(launch, index, case, scratch):
    python = launch["commands"][index][0]
    output = f"{launch['output']}/{case}"
    source = f"{launch['output']}/source"
    outer = [python, f"{source}/scripts/nsys_calibration.py", "--case", case, "--seed", str(SEED),
             "--warmup", str(WARMUP), "--repeats", str(REPEATS), "--nsys", NSYS, "--output", output,
             "--data-dir", "$scratch"]
    require(launch["commands"][index] == outer, "native launch command differs")
    flags = ["--seed", str(SEED), "--case", case, "--warmup", str(WARMUP), "--repeats", str(REPEATS),
             "--data-dir", scratch]
    diagnostic = [python, f"{source}/scripts/gpu_diagnostics.py"]
    capture = [*diagnostic, "capture-nsys", "--output", f"{output}/capture", *flags]
    commands = {
        "version": [NSYS, "--version"],
        "ordinary": [*diagnostic, "calibrate", "--output", f"{output}/ordinary", *flags],
        "profile": [NSYS, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                    "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                    "--output", f"{output}/capture", *capture],
        "export": [NSYS, "export", "--type=sqlite", "--output", f"{output}/capture.sqlite",
                   f"{output}/capture.nsys-rep"],
        "reduce": [python, "-S", f"{source}/scripts/summarize_trace.py", "--nsys-sqlite",
                   f"{output}/capture.sqlite", "--output", f"{output}/trace-summary.json"],
    }
    kineto = [*commands["reduce"][:3], "--kineto", f"{output}/ordinary/trace.json", "--output",
              f"{output}/ordinary/trace-summary.json"]
    return commands, capture, kineto


def check_commands(root, launch, index, case, plan):
    calibration = plan["calibration"]
    scratch = calibration["data_dir"]
    require(re.fullmatch(fr"/tmp/dust-nsys-{JOB}-[A-Za-z0-9]{{6}}", scratch) is not None,
            "unexpected staged data directory")
    expected, capture, kineto = planned_commands(launch, index, case, scratch)
    require(plan["commands"] == expected, "native paired command plan differs")
    cwd = f"{launch['output']}/source"
    for command in COMMANDS:
        receipt = read_json(root / "commands" / f"{command}.json")
        require(receipt == dict(argv=expected[command], cwd=cwd, returncode=0,
                                stdout=f"commands/{command}.stdout", stderr=f"commands/{command}.stderr")
                and type(receipt["returncode"]) is int,
                f"{command} command receipt is incomplete, failed, or has unexpected argv")
    version = (root / "commands/version.stdout").read_text().strip()
    require(version == NSYS_VERSION, "unexpected Nsight Systems version")
    return expected, capture, kineto, cwd


def check_pair(ordinary, capture, ordinary_result, capture_result, plan, case, cwd, ordinary_argv, capture_argv):
    for manifest, result, command, collector, argv in (
        (ordinary, ordinary_result, "calibrate", "kineto", ordinary_argv),
        (capture, capture_result, "capture-nsys", "nsight-systems", capture_argv),
    ):
        require(
            manifest["schema_version"] == result["schema_version"] == 2
            and manifest["command"] == result["command"] == command
            and result["status"] == "complete" and result["reason"] is None
            and manifest["mode"] == "l40s" and manifest["execution"]["collector"] == collector
            and manifest["reproduction_argv"] == argv and manifest["cwd"] == cwd,
            f"{command} result or manifest is incomplete or does not match its command",
        )
        model_hash = manifest["model_state"]["sha256"]
        require(re.fullmatch("[0-9a-f]{64}", model_hash) is not None
                and model_hash == result["model_state_sha256_after"], f"{command} changed the frozen model")
    for field in PAIR_FIELDS:
        require(ordinary[field] == capture[field], f"paired {field} differs")
    for field, expected in plan.items():
        require(ordinary[field] == expected, f"ordinary manifest {field} differs from executed plan")
    execution = {key: value for key, value in ordinary["execution"].items() if key != "collector"}
    require(execution == {key: value for key, value in capture["execution"].items() if key != "collector"},
            "paired execution differs")
    require(ordinary["options"] == dict(case=case, warmup=WARMUP, repeats=REPEATS)
            and ordinary["seed"] == ordinary["model_state"]["model_seed"] == SEED
            and execution == dict(suffix=True, world=1, multiplex=case if case in ("hadamard", "rademacher") else None,
                                  precision="bf16", float32_matmul_precision="high", active=1, scope="estimate",
                                  perturbation_rng=dict(initial_seed=SEED + 3, reseed_before_estimate=False),
                                  split=case == "split"),
            "unexpected calibration options, seed, or execution scope")
    require(ordinary["runtime"]["gpu"] == "NVIDIA L40S" and ordinary["runtime"]["device"] == "cuda:0"
            and ordinary["runtime"]["compute_capability"] == [8, 9] and ordinary["runtime"]["torch_threads"] == 11
            and ordinary["model_state"]["initialization"] == "seeded" and ordinary["checkpoint"] is None
            and ordinary["model_state"]["checkpoint"] is None and ordinary["data"]["source"] == "train_1M.pt"
            and ordinary["data"]["first_row"] == 0 and ordinary["data"]["shape"] == [8, 2049],
            "unexpected runtime, row selection, or model initialization")
    calibration = ordinary_result["calibration"]
    replay = capture_result["capture_nsys"]
    rng = calibration["pre_capture_rng_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", rng) is not None and rng == replay["pre_capture_rng_sha256"],
            "pre-capture perturbation RNG differs")
    require(replay["replayed_estimates"] == WARMUP + REPEATS and replay["estimate_validated"] is True
            and isfinite(replay["clean_loss"]) and replay["valid_tokens"] == 16384,
            "captured estimate or its prelude did not validate")


def ordinary_statistics(samples):
    require(len(samples) == REPEATS and all(type(ms) in (int, float) and isfinite(ms) and ms > 0 for ms in samples),
            "expected five positive retained ordinary samples")
    ordered = sorted(samples)
    return dict(median_ms=median(ordered), p10_ms=ordered[0] + 0.4 * (ordered[1] - ordered[0]),
                p90_ms=ordered[3] + (3.6 - 3) * (ordered[4] - ordered[3]),
                range_ms=[ordered[0], ordered[-1]])


def check_timing(timing):
    require(timing["steps_kept"] == REPEATS and timing["warmup_discarded"] == WARMUP,
            "ordinary timing did not retain five samples after three warmups")
    for sample, label in (("host", "host"), ("cuda_event", "gpu")):
        measured = ordinary_statistics(timing[f"{sample}_ms"])
        saved = {key: timing[f"{label}_{key}"] for key in ("median_ms", "p10_ms", "p90_ms")}
        saved["range_ms"] = timing[f"{sample}_range_ms"]
        require(measured == saved, f"ordinary {sample} timing quantiles or range differ from raw samples")
    peak = timing["peak_memory_gib_including_warmup"]
    require(isfinite(peak) and peak > 0, "ordinary peak memory is missing or invalid")
    return timing


def capture_window(summary, *, nsight):
    windows = summary["windows"]
    require(len(windows) == 1 and windows[0]["scope"] == "estimate_window", "expected one estimate window")
    window, = windows
    drain = window["final_device_drain"]
    require(drain["reason"] is None and (not nsight or drain.get("api_return_value") == 0),
            f"final device drain failed or is incomplete: {drain['reason']}")
    require(summary["status"] == window["status"] == "complete"
            and not summary["reasons"] and not window["reasons"]
            and len(window["devices"]) == 1 and window["duration_ns"] > 0,
            f"incomplete GPU activity evidence: {summary['reasons']}")
    device, = window["devices"]
    count = summary["activity_count"]
    require(device["device"] == 0 and device["activity_count"] == count > 0
            and summary["attribution"] == device["attribution"] == {"linked": count, "attributed": count}
            and summary["outside_estimate_activity_count"] == summary["indistinguishable_activity_rows"] == 0
            and not device["reasons"] and device["boundary_crossing_activity_count"] == 0
            and device["busy_ns"] > 0 and device["busy_ns"] + device["idle"]["total_ns"] == window["duration_ns"]
            and sum(device["idle"][part] for part in ("leading_ns", "interior_ns", "trailing_ns"))
            == device["idle"]["total_ns"]
            and sum(device["phase_partition_ns"].values()) == device["busy_ns"]
            and set(device["phases"]) == set(PHASES),
            "GPU attribution, activity coverage, or interval accounting is incomplete")
    return window


def replay_kineto(path, saved, calibration):
    audit_location = HERE.parent / "gpu-calibration"
    sys.path.insert(0, str(audit_location))
    from trace_audit import audit_trace

    with gzip.open(path, "rb") as stream:
        trace = json.load(stream, parse_float=Decimal)
    raw, sdpa, cpu_us, _ = audit_trace(trace)
    original = {key: value for key, value in saved.items() if key not in ("input", "argv", "schema_version")}
    require(canonical_json(raw) == canonical_json(original), "raw Kineto reduction differs from saved reduction")
    require(sdpa == calibration["sdpa"], "raw Kineto SDPA operator and kernel links differ")
    expected = calibration["annotation_cpu_total_us"]
    require(cpu_us.keys() == expected.keys() and all(isclose(value, expected[phase], rel_tol=1e-12, abs_tol=1e-8)
             for phase, value in cpu_us.items()), "raw Kineto CPU annotations differ")


def check_kineto(root, hashes, result, timing, reducer_argv, slow):
    calibration = result["calibration"]
    comparison = read_json(root / "ordinary/comparison.json")
    saved = read_json(root / "ordinary/trace-summary.json")
    require(
        result["artifacts"] == dict(manifest="manifest.json", result="result.json", trace="trace.json",
                                    table="profile.txt", trace_summary="trace-summary.json", comparison="comparison.json")
        and calibration["collector"] == "kineto" and calibration["active"] == 1
        and calibration["record_shapes"] is False and calibration["profile_memory"] is False
        and calibration["comparison_status"] == comparison["status"] == comparison["trace_status"] == "complete"
        and calibration["comparison_reason"] is None and comparison["reason"] is None
        and comparison["trace_reasons"] == []
        and calibration["trace_reducer"] == dict(argv=reducer_argv, returncode=0, stdout="", stderr=""),
        "ordinary Kineto capture, reducer receipt, or comparison is incomplete",
    )
    require(comparison["schema_version"] == saved["schema_version"] == 1
            and comparison["ordinary_timing"] == timing and comparison["sdpa"] == calibration["sdpa"]
            and comparison["annotation_cpu_total_us"] == calibration["annotation_cpu_total_us"]
            and comparison["input_sha256"] == {name: hashes[f"ordinary/{name}"] for name in
                                               ("manifest.json", "trace.json", "profile.txt", "trace-summary.json")},
            "ordinary Kineto comparison binding differs")
    require(saved["input"] == dict(format="kineto", path=reducer_argv[4], schema_version=1,
                                   sha256=hashes["ordinary/trace.json"])
            and saved["argv"] == reducer_argv[2:],
            "ordinary Kineto raw input or reducer argv differs")
    window = capture_window(saved, nsight=False)
    sdpa = calibration["sdpa"]
    coverage = sdpa["root_coverage"]
    require(sdpa["observed_backends"] == ["efficient"] and not coverage["failures"]
            and coverage["orphan_backend_calls"] == 0
            and coverage["public_calls"] == coverage["by_backend"]["efficient"] > 0,
            "ordinary Kineto SDPA links are incomplete")
    if slow:
        replay_kineto(root / "ordinary/trace.json.gz", saved, calibration)
    return dict(estimate_window_ns=window["duration_ns"], sdpa=sdpa, analytic_mfu=comparison["model_mfu"])


def check_observation(completion, case, timing, window):
    reported = completion["capture"]
    duration = window["duration_ns"]
    ratios = dict(estimate_window_over_ordinary_host_median=duration / 1e6 / timing["host_median_ms"],
                  estimate_window_over_ordinary_cuda_event_median=duration / 1e6 / timing["gpu_median_ms"])
    require(completion["ordinary_timing"] == timing and reported["estimate_window_ns"] == duration
            and reported["trace_summary"] == "trace-summary.json" and reported["sdpa_backend"] is None
            and reported["modeled_comparison"] is None
            and all(reported[name] == value for name, value in ratios.items()),
            f"{case} completion observation does not match native evidence")
    return ratios


def verify_case(archive, launch, index, case, launch_sha, tar, temp, common, slow):
    from trace_findings import inspect_trace

    prefix = f"native/cases/{case}"
    root = archive.root / prefix
    sqlite = temp / f"{case}.sqlite"
    hashes = {name: archive.raw(prefix, name, sqlite if name == "capture.sqlite" else None) for name in CASE_FILES}
    completion = read_json(root / "completion.json")
    require(
        (completion["schema_version"], completion["status"], completion["case"], completion["nsys_version"])
        == (1, "complete", case, NSYS_VERSION)
        and completion["artifacts_sha256"] == {name: digest for name, digest in hashes.items()
                                              if name != "completion.json"},
        "completion receipt is incomplete or does not bind every native case member",
    )
    plan = read_json(root / "plan.json")
    commands, capture_argv, kineto_argv, cwd = check_commands(root, launch, index, case, plan)
    ordinary = read_json(root / "ordinary/manifest.json")
    capture = read_json(root / "capture/manifest.json")
    ordinary_result = read_json(root / "ordinary/result.json")
    capture_result = read_json(root / "capture/result.json")
    check_pair(ordinary, capture, ordinary_result, capture_result, plan["calibration"],
               case, cwd, commands["ordinary"], capture_argv)
    require(capture_result["artifacts"] == dict(manifest="manifest.json", result="result.json"),
            "capture result artifact paths differ")
    recorded = read_json(archive.root / LAUNCH / f"{case}-dry-run.json")["calibration"]
    requested, = recorded["recipes"]
    workload, = ordinary["recipes"]
    require(all(recorded[name] == ordinary[name] for name in recorded if name not in ("data_dir", "recipes"))
            and all(requested[name] == workload[name] for name in requested if name != "detailed_roofline_hypotheses"),
            "executed recipe or configuration differs from native dry-run")
    identity = {name: ordinary[name] for name in ("source", "runtime", "data", "model_state", "config", "seed",
                                                  "checkpoint", "cwd", "data_dir")}
    if common is None:
        check_frozen_source(tar, temp, ordinary["source"], launch_sha)
    else:
        require(identity == common, "source, batch, model, runtime, or seed differs between cases")

    from new_implementation.nsys_trace import read_nsys
    from new_implementation.trace_summary import reduce_trace

    timing = check_timing(ordinary_result["calibration"]["ordinary_timing"])
    records, metadata = read_nsys(sqlite)
    reduction = reduce_trace(*records)
    window = capture_window(reduction, nsight=True)
    ratio = check_observation(completion, case, timing, window)
    # Restore only native input path and argv before comparing the frozen reducer's output.
    reported = dict(schema_version=1, input=dict(format="nsys-sqlite", path=commands["reduce"][4], **metadata),
                    argv=commands["reduce"][2:], **reduction)
    require(canonical_json(reported) == canonical_json(read_json(root / "trace-summary.json")),
            "native Nsight reduction differs from the replayed SQLite reduction")
    facts = inspect_trace(sqlite, records, window, ordinary["runtime"])
    sqlite.unlink()
    case_summary = dict(
        ordinary=timing, execution={key: value for key, value in ordinary["execution"].items() if key != "collector"},
        recipe=workload["recipe"], analytic_cost=workload["analytic_cost"],
        pre_capture_rng_sha256=capture_result["capture_nsys"]["pre_capture_rng_sha256"],
        kineto=check_kineto(root, hashes, ordinary_result, timing, kineto_argv, slow),
        nsight=dict(window=window, sdpa_backend=None, modeled_comparison=None, **ratio, **facts),
    )
    return case_summary, identity


def verify(archive_root, *, slow):
    archive = Archive(archive_root)
    cases = {}
    identity = None
    with TemporaryDirectory(prefix="dust-nsys-archive-") as temporary:
        temp = Path(temporary)
        launch, launch_sha, source_tar = check_launch(archive, temp)
        job = check_job(archive)
        for index, case in enumerate(CASES):
            try:
                cases[case], identity = verify_case(
                    archive, launch, index, case, launch_sha, source_tar, temp, identity, slow,
                )
            except (KeyError, TypeError, ValueError, OSError, EOFError, sqlite3.Error, zlib.error) as error:
                raise ValueError(f"{case}: {error}") from error
    require(len({case["nsight"]["gpu_uuid"] for case in cases.values()}) == 1,
            "SQLite GPU UUID differs between cases")
    # The original-byte inventory is stable if the same native files are gzip-compressed again.
    original_inventory = {name: {field: record[field] for field in ("sha256", "bytes")}
                          for name, record in archive.members.items()}
    return dict(schema_version=1, job=job, capture_order=list(CASES), nsys_version=NSYS_VERSION,
                original_inventory_sha256=hashlib.sha256(canonical_json(original_inventory)).hexdigest(),
                source_archive_sha256=SOURCE_SHA, identity=identity, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE)
    parser.add_argument("--rebuild", action="store_true", help="emit the summary without a prior summary.json")
    parser.add_argument("--replay-kineto", action="store_true", help="also parse and independently audit raw Kineto")
    args = parser.parse_args()
    try:
        payload = canonical_json(verify(args.archive, slow=args.replay_kineto))
        if not args.rebuild:
            require(payload == (args.archive / "summary.json").read_bytes(),
                    "summary.json does not match the replayed evidence")
    except (KeyError, IndexError, TypeError, ValueError, OSError, EOFError, tarfile.TarError, zlib.error) as error:
        parser.exit(1, f"Nsight archive verification failed: {error}\n")
    sys.stdout.buffer.write(payload)


if __name__ == "__main__":
    main()
