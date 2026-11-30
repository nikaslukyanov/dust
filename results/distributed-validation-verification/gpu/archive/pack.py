from pathlib import Path
import hashlib, json, tarfile
root = Path('/insomnia001/depts/edu/users/pts2125/dust-todo-20261129/distributed-nccl-560fa73-20261129')
paths = sorted(path for path in (root / 'checkpoints').rglob('*') if path.is_file() and path.suffix in ('.json', '.jsonl'))
index = {str(path.relative_to(root)): dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size) for path in paths}
(root / 'compact-checkpoints.sha256.json').write_text(json.dumps(index, indent=2) + '\n')
with tarfile.open(root / 'compact-checkpoints.tar.gz', 'w:gz') as archive:
    for path in paths:
        archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
    archive.add(root / 'compact-checkpoints.sha256.json', arcname='compact-checkpoints.sha256.json')
print(len(paths), 'compact checkpoint records')
