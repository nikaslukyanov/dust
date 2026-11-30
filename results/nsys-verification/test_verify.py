"""CPU checks for the five completed L40S captures."""
from contextlib import closing
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("DUST_NSYS_TEST_ARCHIVE", HERE))
CASES = {"stock", "matched", "split", "hadamard", "rademacher"}


def run_cli(archive, *args, optimized=False):
    return subprocess.run(
        [sys.executable, "-B", "-S", *(["-O"] if optimized else []), str(HERE / "verify.py"),
         "--archive", str(archive), *map(str, args)],
        capture_output=True,
    )


def read(path):
    return json.loads(path.read_bytes())


def replace(path, data):
    new = path.with_name(path.name + ".new")
    new.write_bytes(data)
    new.replace(path)


def replace_json(path, data):
    replace(path, (json.dumps(data, indent=2) + "\n").encode())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


class CaptureArchiveTests(unittest.TestCase):
    def test_real_archive_is_byte_reproducible_in_both_modes(self):
        expected = (ARCHIVE / "summary.json").read_bytes()
        for optimized in (False, True):
            with self.subTest(optimized=optimized):
                result = run_cli(ARCHIVE, optimized=optimized)
                self.assertEqual(result.returncode, 0, result.stderr.decode())
                self.assertEqual(result.stdout, expected)
                summary = json.loads(result.stdout)
                self.assertEqual(set(summary["cases"]), CASES)
                self.assertEqual(summary["job"]["id"], 14176898)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "archive"

    def copy_archive(self):
        self.root.mkdir()
        shutil.copytree(ARCHIVE / "native", self.root / "native", copy_function=link_or_copy)
        for name in ("inventory.json", "summary.json"):
            link_or_copy(ARCHIVE / name, self.root / name)

    def replace_case_member(self, name, raw, *, compressed=False):
        # Update the binding receipts so the CLI must reach the semantic check.
        stock = self.root / "native/cases/stock"
        inventory_path = self.root / "inventory.json"
        inventory = read(inventory_path)
        completion_path = stock / "completion.json"
        completion = read(completion_path)

        def update(relative, data, *, gzip_storage=False):
            stored = gzip.compress(data, mtime=0) if gzip_storage else data
            path = stock / (relative + ".gz" if gzip_storage else relative)
            replace(path, stored)
            inventory["members"][str(path.relative_to(self.root))] = {
                "sha256": sha(data), "bytes": len(data),
                "stored_sha256": sha(stored), "stored_bytes": len(stored),
            }

        update(name, raw, gzip_storage=compressed)
        completion["artifacts_sha256"][name] = sha(raw)
        update("completion.json", (json.dumps(completion) + "\n").encode())
        replace_json(inventory_path, inventory)

    def edit_stock_json(self, name, edit):
        record = read(self.root / "native/cases/stock" / name)
        edit(record)
        self.replace_case_member(name, (json.dumps(record) + "\n").encode())

    def rejected(self, diagnostic):
        result = run_cli(self.root, optimized=True)
        self.assertEqual(result.returncode, 1, result.stderr.decode())
        self.assertEqual(result.stdout, b"")
        self.assertIn(diagnostic, result.stderr.decode())
        self.assertNotIn("Traceback", result.stderr.decode())

    def test_missing_member(self):
        self.copy_archive()
        (self.root / "native/cases/stock/capture.nsys-rep").unlink()
        self.rejected("native inventory")

    def test_altered_member(self):
        self.copy_archive()
        replace(self.root / "native/cases/stock/capture.nsys-rep", b"damaged")
        self.rejected("capture.nsys-rep")

    def test_mismatched_rng(self):
        self.copy_archive()
        self.edit_stock_json("capture/result.json",
                             lambda x: x["capture_nsys"].update(pre_capture_rng_sha256="0" * 64))
        self.rejected("perturbation RNG")

    def test_mismatched_recipe(self):
        self.copy_archive()
        def edit(record):
            record["recipes"][0]["recipe"]["writers"][0] += 1
        self.edit_stock_json("capture/manifest.json", edit)
        self.rejected("recipes")

    def test_failed_command(self):
        self.copy_archive()
        self.edit_stock_json("commands/export.json", lambda x: x.update(returncode=17))
        self.rejected("export command receipt")

    def test_incomplete_command(self):
        self.copy_archive()
        self.edit_stock_json("commands/reduce.json", lambda x: x.update(returncode=None))
        self.rejected("reduce command receipt")

    def test_wrong_command(self):
        self.copy_archive()
        self.edit_stock_json("commands/profile.json", lambda x: x["argv"].__setitem__(2, "--trace=cuda"))
        self.rejected("profile command receipt")

    def test_incomplete_completion(self):
        self.copy_archive()
        completion = self.root / "native/cases/stock/completion.json"
        record = read(completion)
        record["status"] = "partial"
        replace_json(completion, record)
        inventory_path = self.root / "inventory.json"
        inventory = read(inventory_path)
        raw = completion.read_bytes()
        inventory["members"]["native/cases/stock/completion.json"] = {
            "sha256": sha(raw), "bytes": len(raw), "stored_sha256": sha(raw), "stored_bytes": len(raw),
        }
        replace_json(inventory_path, inventory)
        self.rejected("completion receipt")

    def test_failed_final_drain_from_raw_sqlite(self):
        self.copy_archive()
        sqlite = self.root.parent / "bad.sqlite"
        native = self.root / "native/cases/stock/capture.sqlite.gz"
        with gzip.open(native, "rb") as source, sqlite.open("wb") as target:
            shutil.copyfileobj(source, target)
        with closing(sqlite3.connect(sqlite)) as db, db:
            count = db.execute("""
                UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET returnValue = 900
                WHERE correlationId = 1725704
            """).rowcount
        self.assertEqual(count, 1)
        self.replace_case_member("capture.sqlite", sqlite.read_bytes(), compressed=True)
        self.rejected("final device drain")

    def test_wrong_samples(self):
        self.copy_archive()
        self.edit_stock_json("ordinary/result.json",
                             lambda x: x["calibration"]["ordinary_timing"]["host_ms"].__setitem__(0, 1.0))
        self.rejected("ordinary host timing")

    def test_wrong_summary(self):
        self.copy_archive()
        summary = self.root / "summary.json"
        record = read(summary)
        record["cases"]["stock"]["nsight"]["window"]["duration_ns"] -= 1
        replace_json(summary, record)
        self.rejected("summary.json does not match")


class KnownAnswerTests(unittest.TestCase):
    def test_ordinary_interpolated_quantiles(self):
        from verify import ordinary_statistics

        timing = ordinary_statistics([50, 10, 40, 20, 30])
        self.assertEqual(timing, {"median_ms": 30, "p10_ms": 14.0, "p90_ms": 46.0, "range_ms": [10, 50]})

    def test_interval_union_and_issuer_timelines(self):
        sys.path.insert(0, str(HERE.parent.parent))
        from new_implementation.trace_summary import Activity, Annotation, Api, reduce_trace
        from trace_findings import interval_evidence

        activities = [
            Activity(1, 10, 30, 100, 0, 1, 7, "kernel", 1, "first", None, None),
            Activity(2, 25, 40, 100, 0, 1, 8, "kernel", 2, "overlap", None, None),
            Activity(3, 45, 50, 100, 0, 1, 7, "kernel", 3, "after_short_gap", None, None),
            Activity(4, 70, 80, 100, 0, 1, 7, "kernel", 4, "after_long_gap", None, None),
        ]
        apis = [
            Api(row, start, end, 100, 10, "cuda_runtime", "cudaLaunchKernel", row, return_value=0)
            for row, (start, end) in enumerate(((5, 8), (10, 15), (32, 36), (61, 65)), 1)
        ]
        apis.append(Api(5, 82, 93, 100, 10, "cuda_runtime", "cudaDeviceSynchronize", 5, return_value=0))
        annotations = [
            Annotation(1, 0, 100, 100, 10, "estimate"),
            Annotation(2, 2, 20, 100, 10, "clean"),
            Annotation(3, 30, 69, 100, 10, "direct"),
            Annotation(4, 81, 95, 100, 10, "capture_drain"),
        ]
        report = reduce_trace(activities, apis, annotations)
        self.assertEqual(report["status"], "complete")
        window, = report["windows"]
        device, = window["devices"]
        self.assertEqual(device["busy_ns"], 45)
        self.assertEqual(device["phase_partition_ns"], {"clean": 30, "direct": 15})
        self.assertEqual(device["idle"], {"leading_ns": 10, "interior_ns": 25, "trailing_ns": 20, "total_ns": 55})

        links = {activity.row: apis[activity.row - 1] for activity in activities}
        phases = {1: ("clean", None), 2: ("clean", None), 3: ("direct", None), 4: ("direct", None)}
        _, gaps, largest = interval_evidence(activities, links, phases)
        self.assertEqual(dict(gaps), {"next_api_returned": 5, "next_api_not_started": 20})
        self.assertEqual([(length, start, before.row, after.row) for length, start, before, after, _ in largest],
                         [(20, 50, 3, 4), (5, 40, 2, 3)])


if __name__ == "__main__":
    unittest.main()
