import hashlib
import json
from pathlib import Path
import sys
import tarfile

root = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
output.mkdir(exist_ok=False)
cases = ('stock', 'matched', 'split', 'hadamard', 'rademacher')
names = ['calibrate.sbatch', 'source.tar', 'launch.json', 'inputs.sha256',
         'nvidia-smi.txt', 'environment.txt', 'job-14167477.log']
for case in cases:
    for name in ('manifest.json', 'result.json', 'comparison.json', 'trace-summary.json', 'profile.txt', 'trace.json'):
        names.append(f'{case}/{name}')
    result = json.loads((root / case / 'result.json').read_text())
    comparison = json.loads((root / case / 'comparison.json').read_text())
    assert result['status'] == comparison['status'] == 'complete', (case, result, comparison)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


inventory = {name: dict(bytes=(root / name).stat().st_size, sha256=sha256(root / name)) for name in names}
assert inventory['source.tar']['sha256'] == 'f888eb752fbdfa29cbe08c25c44254805d8964597659dd2f1b9fee8f6ffc95ab'
archive = output / 'records.tar.gz'
with tarfile.open(archive, 'w:gz') as target:
    for name in names:
        target.add(root / name, arcname=name, recursive=False)
for name, entry in inventory.items():
    assert sha256(root / name) == entry['sha256'], f'Input changed while packing: {name}'
(output / 'identity.json').write_text(json.dumps(dict(
    files=inventory, archive=dict(name=archive.name, bytes=archive.stat().st_size, sha256=sha256(archive)),
    source_commit='77e0ca3140b7f3b4a3b0c3a5a2a975881d237ba6',
    scope='Complete capture record packaging and byte identity only; independent scientific audit follows',
), indent=2) + '\n')
print(json.dumps(dict(files=len(inventory), archive_bytes=archive.stat().st_size, archive_sha256=sha256(archive))))
