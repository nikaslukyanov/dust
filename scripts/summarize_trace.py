"""Summarize a Kineto JSON or JSON.GZ export offline."""
import argparse
from decimal import Decimal
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from new_implementation.trace_summary import read_kineto, reduce_trace  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kineto', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    try:
        source = args.kineto.read_bytes()
        stream = io.BytesIO(source)
        if source.startswith(b'\x1f\x8b'):
            stream = gzip.GzipFile(fileobj=stream)
        with stream:
            trace = json.load(stream, parse_float=Decimal)
        records = read_kineto(trace)
        input_metadata = dict(format='kineto', path=str(args.kineto), sha256=hashlib.sha256(source).hexdigest(),
                              schema_version=trace.get('schemaVersion'))
        del trace, source
        report = dict(schema_version=1, input=input_metadata, argv=sys.argv, **reduce_trace(*records))
        payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
        with args.output.open('x', encoding='utf-8') as output:
            output.write(payload)
    except (OSError, EOFError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
