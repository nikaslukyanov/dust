"""Compare Stage SHA-256 receipts to every archived file in the pinned commit."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile


COMMIT = '0fbdb2694367eb5e3341922e46157183173435f0'


def main(root, inventory):
    staged = {}
    for row in inventory.read_text().splitlines():
        digest, path = row.split('  ./', maxsplit=1)
        if path in staged:
            raise ValueError(f'Duplicate staged path: {path}')
        staged[path] = digest
    with subprocess.Popen(['git', '-C', str(root), 'archive', COMMIT], stdout=subprocess.PIPE) as git:
        with tarfile.open(mode='r|', fileobj=git.stdout) as archive:
            files = 0
            differences = []
            for member in archive:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f'Unexpected Git archive entry: {member.name}')
                digest = hashlib.file_digest(archive.extractfile(member), 'sha256').hexdigest()
                if staged.pop(member.name, None) != digest:
                    differences.append(member.name)
                files += 1
        if git.wait():
            raise ValueError('Git archive failed')
    if differences:
        raise ValueError(f'Missing or mismatching staged files: {differences}')
    extras = sorted(staged)
    unexpected = [name for name in extras
                  if Path(name).parent.name != '__pycache__' or not name.endswith('.cpython-312.pyc')]
    if unexpected:
        raise ValueError(f'Unexpected staged paths: {unexpected}')
    print(json.dumps(dict(verdict='PASS', source_commit=COMMIT, matched_git_files=files,
                          staged_untracked_python_caches=extras), indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
