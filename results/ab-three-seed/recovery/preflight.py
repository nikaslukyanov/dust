import json, sys
from pathlib import Path
import torch

batch = Path(sys.argv[1])
sys.path.insert(0, str(batch / "source/scripts"))
import ab_experiment as ab
manifest = ab.validated_manifest(batch)
rows, _ = ab.load_data(manifest, Path(sys.argv[2]))
cases = {case["name"]: case for case in manifest["cases"]}
report = {"completed": [], "interrupted": []}
for entry in manifest["runs"]:
    runtime = ab.read_json(batch / entry["path"] / "runtime.json")
    order = torch.randperm(len(rows[0]), generator=torch.Generator().manual_seed(entry["seed"] + 1))
    data_hash = ab.data_hash(rows[0][order], rows[1])
    for name in entry["order"]:
        folder = batch / entry["paths"][name]
        case, settings = cases[name], manifest["settings"]
        if (folder / "complete.json").exists():
            ab.completed_case(folder, ab.case_metadata(manifest, case, entry["seed"], runtime))
            report["completed"].append([entry["seed"], name])
            print("Verified completed", entry["seed"], name, flush=True)
        elif (folder / "state.pt").exists():
            state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True, mmap=True)
            ab.validate_checkpoint_accounting(state["extra"])
            expected = dict(model=settings["model"], recipe=case["requested_recipe"], seed=entry["seed"], world=1, suffix=True, batch_size=settings["batch_size"], data_sha256=data_hash, allocation=case["allocation"], multiplex=None)
            assert state["extra"]["fingerprint"] == expected
            assert state["rank"] == 0 and state["world"] == 1
            records = ab.read_records(folder, state["step"])
            ab.check_records(records, case, settings, state["step"])
            ab.check_history(state["extra"]["history"], records)
            item = dict(seed=entry["seed"], case=name, saved_step=state["step"], metric_tail=ab.read_records(folder)[-1]["step"], state_bytes=(folder / "state.pt").stat().st_size)
            report["interrupted"].append(item)
            print("Verified interrupted", item, flush=True)
assert len(report["completed"]) == 9 and len(report["interrupted"]) == 3
Path(sys.argv[3]).write_text(json.dumps(report, indent=2) + "\n")
print("Recovery preflight passed", flush=True)
