"""Replay original FineWeb splits, then publish a disjoint confirmation partition."""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_data import HELD_OUT_SEQUENCES, TRAIN_SEQUENCES, encode_split


DEFAULT_PLAN = dict(skipped_documents=200_000, training_tokens=20_500_000,
                    held_out_tokens=1_150_000, held_out_sequences=HELD_OUT_SEQUENCES,
                    train_sequences=TRAIN_SEQUENCES)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(rows):
    return hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()


def prepare_confirmation(documents, tokenizer, original, output, source,
                         sequences=HELD_OUT_SEQUENCES, plan=None):
    """Consume an ordered stream; original files are read only, output is a new directory.

    ``source`` identifies the pinned corpus/subset/revision and tokenizer bytes.
    ``plan`` exposes original preparation sizes for finite-stream CPU tests.
    """
    original, output = Path(original), Path(output)
    plan = dict(DEFAULT_PLAN if plan is None else plan)
    if sequences < 1 or not re.fullmatch(r'[0-9a-f]{40}', source.get('revision', '')):
        raise ValueError('need positive sequences and a pinned 40-character corpus revision')
    if not re.fullmatch(r'[0-9a-f]{64}', source.get('tokenizer_sha256', '')):
        raise ValueError('need tokenizer_sha256 of the tokenizer file')
    manifest_path = original / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for key in ('corpus', 'subset', 'tokenizer_sha256'):
        if manifest.get(key) != source.get(key):
            raise ValueError(f'original source mismatch: {key}')
    if manifest.get('skipped_documents') != plan['skipped_documents']:
        raise ValueError('original skipped_documents mismatch')
    if manifest.get('revision', source['revision']) != source['revision']:
        raise ValueError('original source mismatch: revision')
    names = [f'train_{budget}.pt' for budget in plan['train_sequences']
             if f'train_{budget}.pt' in manifest['files']
             or (original / f'train_{budget}.pt').exists()]
    if not names:
        raise ValueError('need at least one original training prefix')
    names += ['val.pt', 'test.pt']
    originals = {}
    for name in names:
        path = original / name
        if name not in manifest['files'] or not path.is_file():
            raise ValueError(f'missing original split identity: {name}')
        digest = file_digest(path)
        if digest != manifest['files'][name]['sha256']:
            raise ValueError(f'original file digest mismatch: {name}')
        originals[name] = dict(manifest['files'][name])
    request = dict(source=source, plan=plan, sequences=sequences,
                   originals=originals, original_manifest_sha256=file_digest(manifest_path))
    historical_revision = manifest.get(
        'revision', 'not recorded in original manifest; replay verified tensors')
    if output.exists():
        if not (output / 'receipt.json').is_file() or not (output / 'confirmation.pt').is_file():
            raise ValueError('incomplete confirmation output; choose a new output directory')
        receipt = json.loads((output / 'receipt.json').read_text())
        if (not isinstance(receipt, dict) or receipt.get('schema_version') != 1
                or not all(key in receipt for key in ('documents', 'boundaries',
                                                     'verified_originals', 'confirmation',
                                                     'historical_revision', 'duplicate_documents_skipped'))
                or not isinstance(receipt['documents'], list)
                or not isinstance(receipt['boundaries'], dict)
                or not isinstance(receipt['verified_originals'], dict)
                or not isinstance(receipt['confirmation'], dict)
                or set(receipt['boundaries']) != {'skip', 'train', 'val', 'test', 'confirmation'}
                or not receipt['documents']):
            raise ValueError('incomplete confirmation receipt')
        if receipt.get('request') != request:
            raise ValueError('confirmation source, plan, or original identity mismatch')
        if (not {'file_sha256', 'tensor_sha256', 'sequences', 'prediction_tokens'}
                <= receipt['confirmation'].keys()
                or set(receipt['verified_originals']) != set(names)):
            raise ValueError('incomplete confirmation receipt')
        if (receipt['historical_revision'] != historical_revision
                or type(receipt['confirmation']['sequences']) is not int
                or receipt['confirmation']['sequences'] != sequences
                or type(receipt['confirmation']['prediction_tokens']) is not int
                or receipt['confirmation']['prediction_tokens'] != sequences * 2048):
            raise ValueError('confirmation receipt counts or historical revision mismatch')
        for name in names:
            count = (plan['train_sequences'][name.removeprefix('train_').removesuffix('.pt')]
                     if name.startswith('train_') else plan['held_out_sequences'])
            previous = torch.load(original / name, map_location='cpu', weights_only=True)
            if (originals[name]['sequences'] != count
                    or originals[name]['prediction_tokens'] != count * 2048
                    or not isinstance(previous, torch.Tensor) or previous.dtype != torch.int32
                    or tuple(previous.shape) != (count, 2049)
                    or receipt['verified_originals'][name]
                    != dict(originals[name], tensor_sha256=tensor_digest(previous))):
                raise ValueError(f'confirmation receipt original identity mismatch: {name}')
        cursor, duplicates, seen = 0, 0, set()
        for label in ('skip', 'train', 'val', 'test', 'confirmation'):
            boundary = receipt['boundaries'][label]
            if (not isinstance(boundary, list) or len(boundary) != 2
                    or any(type(value) is not int for value in boundary)):
                raise ValueError('incomplete confirmation document provenance boundary')
            start, end = boundary
            if (start != cursor or end < start or end > len(receipt['documents'])
                    or (label == 'skip' and end != plan['skipped_documents'])
                    or (label != 'skip' and end == start)):
                raise ValueError('incomplete confirmation document provenance boundary')
            for index in range(start, end):
                record = receipt['documents'][index]
                if (not isinstance(record, dict) or type(record.get('index')) is not int
                        or record['index'] != index or record.get('phase') != label
                        or not isinstance(record.get('sha256'), str)
                        or not re.fullmatch(r'[0-9a-f]{64}', record['sha256'])
                        or type(record.get('selected')) is not bool):
                    raise ValueError('incomplete confirmation document provenance')
                selected = label != 'confirmation' or record['sha256'] not in seen
                if record['selected'] != selected:
                    raise ValueError('confirmation document provenance selection mismatch')
                duplicates += not selected
                seen.add(record['sha256'])
            cursor = end
        if (cursor != len(receipt['documents'])
                or type(receipt['duplicate_documents_skipped']) is not int
                or receipt['duplicate_documents_skipped'] != duplicates):
            raise ValueError('confirmation document provenance count mismatch')
        if file_digest(output / 'confirmation.pt') != receipt['confirmation']['file_sha256']:
            raise ValueError('confirmation file digest mismatch')
        rows = torch.load(output / 'confirmation.pt', map_location='cpu', weights_only=True)
        if (not isinstance(rows, torch.Tensor) or rows.dtype != torch.int32
                or tuple(rows.shape) != (sequences, 2049)
                or tensor_digest(rows) != receipt['confirmation']['tensor_sha256']):
            raise ValueError('confirmation tensor identity mismatch')
        return receipt

    records, boundaries, seen = [], {}, set()
    documents = iter(documents)
    phase = 'skip'

    def tracked():
        for document in documents:
            digest = hashlib.sha256(document['text'].encode('utf-8')).hexdigest()
            duplicate = digest in seen
            records.append(dict(index=len(records), phase=phase, sha256=digest,
                                selected=phase != 'confirmation' or not duplicate))
            seen.add(digest)
            if phase != 'confirmation' or not duplicate:
                yield document

    stream = tracked()

    def consume(label, min_tokens):
        nonlocal phase
        phase = label
        start = len(records)
        try:
            rows = encode_split(stream, tokenizer, min_tokens)
        except StopIteration as error:
            raise ValueError(f'insufficient document stream during {label}') from error
        boundaries[label] = [start, len(records)]
        return rows

    try:
        for _ in range(plan['skipped_documents']):
            next(stream)
    except StopIteration as error:
        raise ValueError('insufficient document stream during skip') from error
    boundaries['skip'] = [0, len(records)]
    training = consume('train', plan['training_tokens'])
    verified_originals = {}
    for name in names:
        if name.startswith('train_'):
            budget = name.removeprefix('train_').removesuffix('.pt')
            rows = training[:plan['train_sequences'][budget]]
        else:
            rows = consume(name.removesuffix('.pt'), plan['held_out_tokens'])
        previous = torch.load(original / name, map_location='cpu', weights_only=True)
        count = (plan['train_sequences'][budget] if name.startswith('train_')
                 else plan['held_out_sequences'])
        rows = rows[:count]
        if (originals[name]['sequences'] != count
                or originals[name]['prediction_tokens'] != count * 2048
                or not isinstance(previous, torch.Tensor) or previous.dtype != torch.int32
                or tuple(previous.shape) != (count, 2049)
                or tuple(rows.shape) != tuple(previous.shape) or not torch.equal(previous, rows)):
            raise ValueError(f'{name} differs from original preparation replay')
        verified_originals[name] = dict(originals[name], tensor_sha256=tensor_digest(previous))
    del training
    confirmation = consume('confirmation', sequences * 2049)[:sequences].clone()
    receipt = dict(schema_version=1, request=request, boundaries=boundaries, documents=records,
                   verified_originals=verified_originals,
                   historical_revision=historical_revision,
                   duplicate_documents_skipped=sum(not record['selected'] for record in records))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    try:
        tensor_path = staging / 'confirmation.pt'
        torch.save(confirmation, tensor_path)
        receipt['confirmation'] = dict(sequences=sequences, prediction_tokens=sequences * 2048,
                                       tensor_sha256=tensor_digest(confirmation),
                                       file_sha256=file_digest(tensor_path))
        (staging / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', required=True, help='Full FineWeb commit SHA, never a branch name.')
    parser.add_argument('--sequences', type=int, default=HELD_OUT_SEQUENCES)
    args = parser.parse_args()
    tokenizer_path = Path(__file__).resolve().parents[1] / 'tokenizer' / 'tokenizer.json'
    source = dict(corpus='HuggingFaceFW/fineweb', subset='sample-10BT',
                  revision=args.revision, tokenizer_sha256=file_digest(tokenizer_path))
    from datasets import load_dataset

    corpus = load_dataset(source['corpus'], name=source['subset'], revision=source['revision'],
                          split='train', streaming=True)
    receipt = prepare_confirmation(iter(corpus), Tokenizer.from_file(str(tokenizer_path)),
                                   args.original, args.output, source, args.sequences)
    print(f"{args.output}: {receipt['confirmation']['sequences']} verified confirmation sequences")


if __name__ == '__main__':
    main()
