"""Recompute native attribution on CPU from saved probe artifacts."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess

import torch


COMMIT = "583ad6a1ae8392e17fa55c55e903759a42894098"
PROBE_SHA = "a83a48b2ced05ab8834e592ca2f4a0b1fd34f38b0ba5b26df665756dd6565fa2"
DATA_SHA = "f9996e06a0a617c5acf25e3454ccfbbe550db89f1ab0d587fe7d48b7d38efd7d"
NAMES = ("stock_a", "fixed_0_2", "ema_initial_0_2", "stock_b")
EMBEDDINGS = {"transformer.wte.weight", *(f"value_embeds.{i}.weight" for i in (1, 3, 5, 7))}


def require(value, message):
    if not value:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tensor_bytes(tensor):
    return tensor.contiguous().flatten().view(torch.uint8).numpy()


def tensor_sha(tensors):
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name]
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode("utf-8"))
        digest.update(memoryview(tensor_bytes(tensor)))
    return digest.hexdigest()


def load(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def verify_compare(left, right, recorded):
    require(left.keys() == right.keys() == recorded.keys(), "Comparison tensor names differ")
    different = {}
    for name, a in left.items():
        b, row = right[name], recorded[name]
        require(a.dtype == b.dtype and a.shape == b.shape, f"{name}: dtype or shape differs")
        byte_equal = bool((tensor_bytes(a) == tensor_bytes(b)).all())
        count = int(torch.count_nonzero(torch.ne(a, b)))
        mask = a != b if count else None
        deltas = a[mask].double() - b[mask].double() if count else torch.zeros(1)
        stats = {
            "shape": list(a.shape), "dtype": str(a.dtype), "exact": count == 0,
            "bitwise_equal": byte_equal, "different_values": count,
            "left_sha256": tensor_sha({name: a}), "right_sha256": tensor_sha({name: b}),
            "max_abs_diff": float(deltas.abs().max()),
        }
        require(stats == {key: row[key] for key in stats}, f"{name}: report values or hashes differ")
        norm = float(deltas.square().sum().sqrt())
        require(math.isclose(norm, row["l2_diff"], rel_tol=1e-12), f"{name}: L2 differs")
        if not byte_equal or count:
            different[name] = {"count": count, "max_abs": stats["max_abs_diff"]}
    return different


def verify_map(left, right, recorded):
    different = verify_compare(left, right, recorded["tensors"])
    require((recorded["exact"], recorded["bitwise_equal"]) ==
            (not any(row["count"] for row in different.values()), not different),
            "Comparison summary differs")
    return different


def verify_source(report, root, probe):
    identity = report["source_before"]
    remote_commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    require(identity == report["source_after"] and identity["commit"] == remote_commit == COMMIT,
            "Source commit or probe before-and-after identity differs")
    require(not identity["launch_sha256"] and identity["files"], "Source identity is missing")
    for name, digest in identity["files"].items():
        file = root / name
        pinned = subprocess.check_output(["git", "-C", str(root), "show", f"{COMMIT}:{name}"])
        require(file_sha(file) == hashlib.sha256(pinned).hexdigest() == digest, name)
    require(file_sha(probe) == report["script_sha256"] == PROBE_SHA, "Probe digest differs")
    return len(identity["files"])


def verify_batch(directory, root, report):
    path = root / "data/train_1M.pt"
    data = report["data"]
    require(file_sha(path) == data["sha256"] == DATA_SHA and data["first_row"] == 0,
            "Training file digest or offset differs")
    rows = load(path)
    if isinstance(rows, dict):
        rows = torch.cat([chunk.reshape(rows["batch_size"], rows["sequence_size"])[:n]
                          for chunk, n in zip(rows["chunks"], rows["valid_counts"], strict=True)])
    rows = rows[:8].long()
    expected = {"x": rows[:, :-1], "y": rows[:, 1:]}
    batch = load(directory / "batch.pt")
    require(batch.keys() == expected.keys(), "Batch tensor names differ")
    for name in expected:
        require(batch[name].dtype == expected[name].dtype and torch.equal(batch[name], expected[name]),
                f"{name} differs from the pinned development prefix")
    x = batch["x"]
    repeat = x.numel() - x.unique().numel()
    require(tensor_sha(batch) == data["batch_sha256"] and repeat == data["token_ids_repeated"]
            and list(rows.shape) == data["source_shape"] == [8, 2049]
            and list(x.shape) == data["input_shape"] == [8, 2048], "Batch metadata differs")
    return batch, repeat


def verify_case(name, raw, meta, report, batch):
    gradients = raw["gradients"]
    require(len(gradients) == 60 and EMBEDDINGS <= gradients.keys()
            and EMBEDDINGS == raw["embeddings"].keys(), f"{name}: parameter or embedding names differ")
    require(set(raw["embedding_replay"]) == (EMBEDDINGS if name == "stock_b" else set()), name)
    require(tensor_sha(gradients) == meta["gradient_sha256"], f"{name}: aggregate gradient hash differs")
    for position in ("before", "after"):
        state = raw[f"rng_{position}"]
        require(state.dtype == torch.uint8 and state.numel() > 0
                and tensor_sha({"state": state}) == meta[f"rng_sha256_{position}"], f"{name}: RNG hash differs")
    require(not torch.equal(raw["rng_before"], raw["rng_after"]), f"{name}: estimator RNG did not advance")
    clean = raw["clean_loss"]["per_token"]
    valid = batch["y"] != -1
    require(int(valid.sum()) == meta["valid_tokens"] == 16384 and clean.shape == valid.shape
            and clean.dtype == torch.float32 and math.isclose(float(clean[valid].double().mean()), meta["loss"],
                                                              rel_tol=2e-7), f"{name}: loss or count differs")
    require(meta["estimate_dtype"] == "torch.bfloat16" and
            meta["model_sha256_after"] == report["model_sha256_before"] == report["model_sha256_after"],
            f"{name}: estimator dtype or recorded model identity differs")
    for key, tensor in raw["embeddings"].items():
        error, indices = tensor["errors"], tensor["indices"]
        require(indices.dtype == batch["x"].dtype and torch.equal(indices, batch["x"])
                and error.shape == (8, 2048, 512) and error.dtype == torch.float32
                and gradients[key].shape == (4096, 512) and gradients[key].dtype == torch.float32,
                f"{name}: incompatible captured embedding tensors at {key}")
    records = meta["sigma_records"]
    require(meta["sigma_state_before"] == meta["sigma_state_after"], f"{name}: committed sigma state changed")
    if name.startswith("stock"):
        require(meta["sigma"] is records is meta["sigma_state_before"] is None, f"{name}: stock used sigma config")
        return
    require([r["block"] for r in records] == list(range(8))
            and [r["draws"] for r in records] == report["recipe"]["hidden"]
            and all(r["used_sigma"] == 0.2 and r["prior_ema"] is None for r in records), name)
    if name == "fixed_0_2":
        require(meta["sigma"] == {"kind": "fixed", "scales": [0.2] * 8}
                and meta["sigma_state_after"] == {"config": meta["sigma"], "controller": None}
                and all(r["next_sigma"] == 0.2 and r["ema"] is r["zero_count"] is r["valid_count"] is None
                        for r in records), name)
    else:
        expected = {"kind": "ema", "decay": 0.5, "low": 0.35, "high": 0.65,
                    "update_interval": 1, "minimum_valid_observations": 1}
        require(meta["sigma"] == expected and meta["sigma_state_after"] == {
            "config": expected, "controller": {"schema_version": 1, "position": 0, "blocks": None}
        }, name)
        for row in records:
            require(row["valid_count"] == 16384 * row["draws"], name)
            fraction = row["zero_count"] / row["valid_count"]
            expected_next = 0.1 if fraction < expected["low"] else 0.4 if fraction > expected["high"] else 0.2
            require(0 <= fraction <= 1 and row["ema"] == fraction and row["next_sigma"] == expected_next, name)


def verify_run(directory, root, probe):
    report = json.loads((directory / "attribution.json").read_text())
    mode = report["requested_mode"]
    runtime = report["runtime"]
    deterministic = mode == "deterministic"
    require(report["status"] == "complete" and not report["toy"] and report["model_unchanged"]
            and report["model_seed"] == 42 and report["perturbation_seed"] == 17, directory)
    require(mode in {"default", "deterministic"} and runtime["mode"] == mode
            and runtime["device"] == "cuda:0" and runtime["gpu"] == "NVIDIA GeForce RTX 3090"
            and runtime["torch"] == "2.10.0+cu128" and runtime["cuda_build"] == "12.8"
            and runtime["deterministic_algorithms"] is deterministic and not runtime["deterministic_warn_only"]
            and runtime["environment"]["CUBLAS_WORKSPACE_CONFIG"] == (":4096:8" if deterministic else None)
            and runtime["environment"]["CUDA_VISIBLE_DEVICES"] == "GPU-" + runtime["gpu_uuid"], "Runtime flags differ")
    files = verify_source(report, root, probe)
    batch, repeat = verify_batch(directory, root, report)
    require(set(report["cases"]) == set(NAMES), "Native cases differ")
    pairs = list(itertools.combinations(NAMES, 2))
    require({f"{l}_vs_{r}" for l, r in pairs} == report["comparisons"].keys(), "Pair names differ")
    raw = {}
    for name in NAMES:
        meta = report["cases"][name]
        path = directory / f"{name}.pt"
        require(path.name == meta["tensor_file"] and file_sha(path) == meta["file_sha256"],
                f"{name}: raw file digest differs")
        raw[name] = load(path)
        verify_case(name, raw[name], meta, report, batch)

    comparisons = {}
    for left, right in pairs:
        a, b = raw[left], raw[right]
        pair = f"{left}_vs_{right}"
        saved = report["comparisons"][pair]
        differences = verify_map(a["gradients"], b["gradients"], saved["gradients"])
        require(not verify_map(a["clean_loss"], b["clean_loss"], saved["clean_loss"]), f"{pair}: clean losses differ")
        for key in ("indices", "errors"):
            by_site = lambda case: {name: tensor[key] for name, tensor in case["embeddings"].items()}
            require(not verify_map(by_site(a), by_site(b), saved["embedding_inputs"][key]), f"{pair}: {key} differ")
        for key in ("rng_before", "rng_after"):
            require(torch.equal(a[key], b[key]) and saved[f"{key}_equal"], f"{pair}: {key} differs")
        for key, summary in (("loss", "loss_equal"), ("valid_tokens", "valid_equal")):
            require(report["cases"][left][key] == report["cases"][right][key] and saved[summary], f"{pair}: {key}")
        require(differences.keys() == (set() if deterministic else EMBEDDINGS)
                and saved["bitwise_equivalent"] is (not differences), f"{pair}: unexpected gradient differences")
        comparisons[pair] = differences

    replay = raw["stock_b"]["embedding_replay"]
    replay_differences = verify_compare({name: raw["stock_b"]["gradients"][name] for name in replay},
                                        replay, report["embedding_replay"])
    require(replay_differences.keys() == (set() if deterministic else EMBEDDINGS), "Replay mismatch differs")
    require(report["pairs_bitwise_equivalent"] is deterministic, "All-pairs summary differs")
    return dict(mode=mode, gpu=runtime["gpu"], gpu_uuid=runtime["gpu_uuid"], source_files=files,
                source_commit=COMMIT, input_repeat_count=repeat, batch_sha256=tensor_sha(batch),
                all_pairs_bitwise_equal=deterministic, differences=comparisons, replay=replay_differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    args = parser.parse_args()
    require(not torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(2)
    for directory in args.directory:
        print(json.dumps(verify_run(directory, args.source, args.probe)), flush=True)


if __name__ == "__main__":
    main()
