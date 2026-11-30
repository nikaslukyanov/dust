"""Decode Nsight Systems SQLite schema 3.4.0 into trace reducer records."""
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3

from .trace_summary import ANNOTATION_NAMES, Activity, Annotation, Api


THREAD_MASK = (1 << 24) - 1
ROW_ID_TABLE_BITS = 3
PUSH_POP_RANGE, START_END_RANGE = 59, 60
API_DOMAINS = {0: 'cuda_runtime', 1: 'cuda_driver'}
COPY_DIRECTIONS = {
    'CUDA_MEMCPY_KIND_' + direction.upper(): direction
    for direction in ('HtoD', 'DtoH', 'HtoA', 'AtoH', 'AtoA', 'AtoD', 'DtoA',
                      'DtoD', 'HtoH', 'PtoP', 'UVM_HtoD', 'UVM_DtoH', 'UVM_DtoD', 'unknown')
}
GPU_COLUMNS = 'start end deviceId contextId streamId correlationId globalPid'
API_COLUMNS = 'start end globalTid correlationId nameId returnValue'


def _select(db, table, columns, *, events=False, optional=False):
    entry = db.execute("SELECT type FROM sqlite_master WHERE name = ?", (table,)).fetchone()
    if entry is None and optional:
        return None
    if entry != ('table',):
        raise ValueError(f'expected table {table}')
    available = {row[1] for row in db.execute(f'PRAGMA table_xinfo({table})')}
    missing = set(columns.split()) - available
    if missing:
        raise ValueError(f'{table} is missing columns: {", ".join(sorted(missing))}')
    fields = ', '.join(columns.split())
    if events:
        if any(column.lower() == 'rowid' for column in available):
            raise ValueError(f'{table} shadows SQLite rowid')
        return db.execute(f'SELECT rowid, {fields} FROM {table} ORDER BY rowid')
    return db.execute(f'SELECT {fields} FROM {table}')


def _lookup_table(db, table, columns):
    values = {}
    for key, value in _select(db, table, columns):
        if key in values:
            raise ValueError(f'{table} contains duplicate key {key!r}')
        values[key] = value
    return values


def _integer(value, field, *, nonnegative=False):
    if type(value) is not int or (nonnegative and value < 0):
        raise ValueError(f'invalid {field}: {value!r}')
    return value


def _named_value(values, key, field):
    key = _integer(key, field, nonnegative=True)
    value = values.get(key)
    if not isinstance(value, str):
        raise ValueError(f'{field} has no string for ID {key}')
    return value


def _interval(start, end):
    start, end = _integer(start, 'start'), _integer(end, 'end')
    if end < start:
        raise ValueError('negative duration')
    return start, end


def _owner(value, *, is_thread):
    field = 'globalTid' if is_thread else 'globalPid'
    value = _integer(value, field)
    thread = value & THREAD_MASK
    if not ((value >> 24) & THREAD_MASK) or bool(thread) != is_thread:
        raise ValueError(f'invalid {field}: {value}')
    return value & ~THREAD_MASK, thread


def _correlation(value):
    return None if value is None else _integer(value, 'correlationId', nonnegative=True)


def _activities(db, strings):
    activities = []
    for table_tag, (suffix, kind, fields) in enumerate((
        ('KERNEL', 'kernel', 'demangledName'),
        ('MEMCPY', 'copy', 'bytes copyKind'),
        ('MEMSET', 'memset', 'bytes value'),
    )):
        table = 'CUPTI_ACTIVITY_KIND_' + suffix
        rows = _select(db, table, f'{GPU_COLUMNS} {fields}', events=True, optional=kind != 'kernel')
        if rows is None:
            continue
        if kind == 'copy':
            copy_kinds = _lookup_table(db, 'ENUM_CUDA_MEMCPY_OPER', 'id name')
        for row, start, end, device, context, stream, correlation, pid, *extra in rows:
            try:
                start, end = _interval(start, end)
                process, _ = _owner(pid, is_thread=False)
                direction = nbytes = None
                if kind == 'kernel':
                    name = _named_value(strings, extra[0], 'demangledName')
                else:
                    nbytes = _integer(extra[0], 'bytes', nonnegative=True)
                    if kind == 'copy':
                        symbol = _named_value(copy_kinds, extra[1], 'copyKind')
                        if symbol not in COPY_DIRECTIONS:
                            raise ValueError(f'unsupported copyKind: {symbol}')
                        direction = COPY_DIRECTIONS[symbol]
                        name = f'Memcpy {direction}'
                    else:
                        name = f'Memset (value={_integer(extra[1], "value")})'
                activities.append(Activity(
                    (row << ROW_ID_TABLE_BITS) | table_tag, start, end, process,
                    _integer(device, 'deviceId', nonnegative=True),
                    _integer(context, 'contextId', nonnegative=True),
                    _integer(stream, 'streamId', nonnegative=True),
                    kind, _correlation(correlation), name, direction, nbytes,
                ))
            except ValueError as error:
                raise ValueError(f'{table} row {row}: {error}') from error
    return activities


def _apis(db, strings):
    apis = []
    for table_tag, suffix in enumerate(('RUNTIME', 'DRIVER'), start=3):
        table = 'CUPTI_ACTIVITY_KIND_' + suffix
        runtime_table = suffix == 'RUNTIME'
        columns = f'{API_COLUMNS} eventClass' if runtime_table else API_COLUMNS
        rows = _select(db, table, columns, events=True, optional=not runtime_table)
        if rows is None:
            continue
        for row, start, end, tid, correlation, name_id, return_value, *event_class in rows:
            try:
                start, end = _interval(start, end)
                process, thread = _owner(tid, is_thread=True)
                domain = 'cuda_driver'
                if runtime_table:
                    value = _integer(event_class[0], 'eventClass')
                    if value not in API_DOMAINS:
                        raise ValueError(f'unsupported eventClass: {value}')
                    domain = API_DOMAINS[value]
                apis.append(Api(
                    (row << ROW_ID_TABLE_BITS) | table_tag, start, end, process, thread, domain,
                    _named_value(strings, name_id, 'nameId'), _correlation(correlation),
                    return_value=_integer(return_value, 'returnValue'),
                ))
            except ValueError as error:
                raise ValueError(f'{table} row {row}: {error}') from error
    return apis


def _annotations(db, strings):
    rows = _select(db, 'NVTX_EVENTS', 'start end eventType text globalTid endGlobalTid textId', events=True)
    annotations = []
    for row, start, end, kind, text, tid, end_tid, text_id in rows:
        if kind not in (PUSH_POP_RANGE, START_END_RANGE):
            continue
        try:
            name = _named_value(strings, text_id, 'textId') if text_id is not None else text
            if name not in ANNOTATION_NAMES:
                continue
            if end is None:
                raise ValueError(f'unclosed {name} range')
            start, end = _interval(start, end)
            process, thread = _owner(tid, is_thread=True)
            if kind == PUSH_POP_RANGE and end_tid is None:
                end_tid = tid
            if _integer(end_tid, 'endGlobalTid') != tid:
                raise ValueError(f'{name} range must start and end on the same thread')
            annotations.append(Annotation(
                (row << ROW_ID_TABLE_BITS) | 5, start, end, process, thread, name.removeprefix('dust/'),
            ))
        except ValueError as error:
            raise ValueError(f'NVTX_EVENTS row {row}: {error}') from error
    return annotations


def _metadata(db):
    source = _lookup_table(db, 'META_DATA_EXPORT', 'name value')
    metadata = {}
    for key in ('product_name', 'product_version', 'schema_version'):
        field = 'EXPORT_' + key.upper()
        value = source.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f'missing or invalid {field}')
        metadata[key] = value
    if metadata['product_name'] != 'NVIDIA Nsight Systems' or metadata['schema_version'] != '3.4.0':
        raise ValueError(f"unsupported {metadata['product_name']} SQLite schema {metadata['schema_version']}")
    return metadata


def _digest(path):
    with path.open('rb') as source:
        header = source.read(20)
        if not header.startswith(b'SQLite format 3\x00') or len(header) != 20:
            raise ValueError('input is not a SQLite database')
        if header[18:20] != b'\x01\x01':
            raise ValueError('expected a finalized SQLite export in rollback mode; WAL is unsupported')
        digest = hashlib.sha256(header)
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_nsys(path):
    """Read a finalized export without changing it and return reducer records and input metadata."""
    path = Path(path).absolute()
    sha256 = _digest(path)
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('BEGIN')
            metadata = _metadata(db)
            strings = _lookup_table(db, 'StringIds', 'id value')
            records = _activities(db, strings), _apis(db, strings), _annotations(db, strings)
    except sqlite3.Error as error:
        raise ValueError(f'cannot read Nsight Systems SQLite export: {error}') from error
    if _digest(path) != sha256:
        raise ValueError('Nsight Systems SQLite input changed during the read')
    return records, dict(metadata, sha256=sha256)
