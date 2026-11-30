"""Stage a new frozen-pilot archive from the original launch and completed job records."""

import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path

from verify import COMPRESSED, EVIDENCE_MEMBERS, LAUNCH_MEMBERS, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launch', type=Path)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    args.output.mkdir()
    inventory = {}
    for source, names in ((args.launch, LAUNCH_MEMBERS), (args.evidence, EVIDENCE_MEMBERS)):
        for name in names:
            payload = (source / name).read_bytes()
            record = inventory[name] = dict(size=len(payload), sha256=sha(payload))
            destination = args.output / name
            if name in COMPRESSED:
                destination = destination.with_suffix(destination.suffix + '.gz')
                compressed = BytesIO()
                with gzip.GzipFile(filename='', mode='wb', fileobj=compressed, mtime=0) as stream:
                    stream.write(payload)
                payload = compressed.getvalue()
                record['compressed_sha256'] = sha(payload)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
    (args.output / 'inventory.json').write_text(json.dumps(inventory, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
