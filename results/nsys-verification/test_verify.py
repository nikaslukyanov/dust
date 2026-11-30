"""CPU checks for the five completed L40S captures."""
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
        shutil.copytree(ARCHIVE / "native", self.root / "native", copy_function=os.link)
        for name in ("inventory.json", "summary.json"):
            os.link(ARCHIVE / name, self.root / name)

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
        with sqlite3.connect(sqlite) as db:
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


if __name__ == "__main__":
    unittest.main()
