"""Copy the original native evidence and gzip only the large exports."""
import argparse
import gzip
from pathlib import Path

from archive import canonical_json, measurement, native_members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("launch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    roots = {"evidence": args.evidence, "launch": args.launch}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "native").mkdir()
    members = {}
    for root, original, stored in native_members():
        destination = args.output / stored
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (roots[root] / original).open("rb") as source, destination.open("xb") as target:
            if destination.suffix == ".gz":
                with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0, compresslevel=6) as compressed:
                    raw = measurement(source, compressed)
            else:
                raw = measurement(source, target)
        with destination.open("rb") as target:
            encoded = measurement(target)
        members[stored] = dict(raw, stored_sha256=encoded["sha256"], stored_bytes=encoded["bytes"])
    with (args.output / "inventory.json").open("xb") as output:
        output.write(canonical_json(dict(schema_version=1, members=members)))


if __name__ == "__main__":
    main()
