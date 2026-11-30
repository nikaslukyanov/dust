import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from new_implementation.nsys_trace import read_nsys
from new_implementation.test_trace_summary import assert_tick_partitions
from new_implementation.trace_summary import reduce_trace


PROCESS = (1 << 56) | (2 << 48) | (100 << 24)
THREAD = PROCESS | 10
OTHER_PROCESSES = (PROCESS ^ (1 << 56), PROCESS ^ (1 << 48), PROCESS ^ (1 << 24))
GPU_FIELDS = ('start INTEGER, end INTEGER, deviceId INTEGER, contextId INTEGER, '
              'streamId INTEGER, correlationId INTEGER, globalPid INTEGER')
API_FIELDS = 'start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER, returnValue INTEGER'
KERNEL = 'CUPTI_ACTIVITY_KIND_KERNEL'
RUNTIME = 'CUPTI_ACTIVITY_KIND_RUNTIME'
COPY = 'CUPTI_ACTIVITY_KIND_MEMCPY'
MEMSET = 'CUPTI_ACTIVITY_KIND_MEMSET'
DRIVER = 'CUPTI_ACTIVITY_KIND_DRIVER'
ROOT = Path(__file__).resolve().parent.parent
SCRIPT = 'scripts/summarize_trace.py'


@pytest.fixture
def export(tmp_path):
    source = tmp_path / 'trace #?%.sqlite'
    with closing(sqlite3.connect(source)) as db, db:
        db.executescript(f'''
            CREATE TABLE META_DATA_EXPORT(name TEXT, value TEXT);
            INSERT INTO META_DATA_EXPORT VALUES
                ('EXPORT_PRODUCT_NAME', 'NVIDIA Nsight Systems'),
                ('EXPORT_PRODUCT_VERSION', '2023.3.3.42'),
                ('EXPORT_SCHEMA_VERSION', '3.4.0');
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES
                (1, 'test_kernel'), (2, 'cudaLaunchKernel_v7000'), (3, 'cuLaunchKernel'),
                (4, 'cudaMemcpyAsync_v3020'), (5, 'cudaMemsetAsync_v3020'),
                (6, 'cudaDeviceSynchronize_v3020'), (7, 'dust/direct');
            CREATE TABLE {KERNEL}({GPU_FIELDS}, demangledName INTEGER);
            CREATE TABLE {RUNTIME}({API_FIELDS}, eventClass INTEGER);
            CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, eventType INTEGER, text TEXT,
                                     globalTid INTEGER, endGlobalTid INTEGER, textId INTEGER);
        ''')
    return source


def run_cli(*args):
    return subprocess.run([sys.executable, '-B', '-S', SCRIPT, *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


@pytest.fixture
def drain_export(export):
    with closing(sqlite3.connect(export)) as db, db:
        db.executemany('INSERT INTO NVTX_EVENTS VALUES (?, ?, 59, ?, ?, NULL, NULL)', [
            (100, 130, 'dust/estimate', THREAD),
            (100, 110, 'dust/clean', THREAD),
            (115, 125, 'dust/capture_drain', THREAD),
        ])
        db.executemany(f'INSERT INTO {RUNTIME} VALUES (?, ?, ?, ?, ?, ?, 0)', [
            (101, 104, THREAD, 1, 2, 0), (116, 119, THREAD, 2, 6, 0),
        ])
        db.execute(f'INSERT INTO {KERNEL} VALUES (103, 110, 0, 1, 7, 1, ?, 1)', (PROCESS,))
    return export


def test_cli_final_device_drain_requires_successful_cuda_sync(drain_export, tmp_path):
    success_path = tmp_path / 'success.json'
    result = run_cli('--nsys-sqlite', drain_export, '--output', success_path)
    assert result.returncode == 0, result.stderr
    success = json.loads(success_path.read_bytes())
    window, = success['windows']
    assert window['final_device_drain']['reason'] is None
    assert window['final_device_drain']['api_boundary_ns'] == [116, 119]

    with closing(sqlite3.connect(drain_export)) as db, db:
        db.execute(f'UPDATE {RUNTIME} SET returnValue=900 WHERE nameId=6')
    failure_path = tmp_path / 'failure.json'
    result = run_cli('--nsys-sqlite', drain_export, '--output', failure_path)
    assert result.returncode == 0, result.stderr
    failure = json.loads(failure_path.read_bytes())
    failed_window, = failure['windows']
    drain = failed_window['final_device_drain']
    assert drain['reason'] == 'device_sync_failed'
    assert drain['api_return_value'] == 900
    assert drain['api_boundary_ns'] == [116, 119]
    assert success['activity_count'] == failure['activity_count'] == 1
    assert failure['host_apis'] == success['host_apis']
    assert failed_window['host_apis'] == window['host_apis']
    assert failed_window['devices'] == window['devices']


@pytest.mark.parametrize(('later_start', 'later_result'), [(121, 900), (126, 0)])
def test_final_device_drain_prefers_eligible_success(drain_export, later_start, later_result):
    with closing(sqlite3.connect(drain_export)) as db, db:
        db.execute('INSERT INTO NVTX_EVENTS VALUES (100, 130, 59, ?, ?, NULL, NULL)',
                   ('dust/capture_drain', THREAD))
        db.execute(f'INSERT INTO {RUNTIME} VALUES (?, ?, ?, 3, 6, ?, 0)',
                   (later_start, later_start + 3, THREAD, later_result))
    report = reduce_trace(*read_nsys(drain_export)[0])
    window, = report['windows']
    drain = window['final_device_drain']
    assert drain['reason'] is None
    assert drain['api_boundary_ns'] == [116, 119]


def test_sqlite_rows_keep_namespace_lane_and_issuing_range(export):
    with closing(sqlite3.connect(export)) as db, db:
        db.executescript(f'''
            CREATE TABLE {COPY}({GPU_FIELDS}, bytes INTEGER, copyKind INTEGER);
            CREATE TABLE {MEMSET}({GPU_FIELDS}, bytes INTEGER, value INTEGER);
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id INTEGER PRIMARY KEY, name TEXT, label TEXT);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (37, 'CUDA_MEMCPY_KIND_DTOH', 'Device-to-Host');
        ''')
        db.executemany('INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?, ?, ?)', [
            (0, 30, 59, 'dust/estimate', THREAD, None, None),
            (0, 4, 59, 'dust/clean', THREAD, None, None),
            (4, 14, 60, None, THREAD, THREAD, 7),
            (0, 30, 59, 'dust/head', PROCESS | 99, None, None),
            (25, 30, 59, 'dust/capture_drain', THREAD, None, None),
            (0, None, 34, 'dust/estimate', THREAD, None, None),
            (0, None, 59, 'unrelated', THREAD, None, None),
            *((0, 9, 59, 'dust/hubs', owner | 10, None, None) for owner in OTHER_PROCESSES),
        ])
        db.executemany(f'INSERT INTO {RUNTIME} VALUES (?, ?, ?, ?, ?, 0, ?)', [
            (0, 1, THREAD, 1, 2, 0),
            (5, 7, THREAD, 2, 2, 0), (6, 7, THREAD, 2, 3, 1),
            (8, 9, THREAD, 3, 4, 0), (9, 10, THREAD, 4, 5, 0),
            (25, 30, THREAD, 5, 6, 0),
            *((5, 6, owner | 10, 1, 3, 1) for owner in OTHER_PROCESSES),
        ])
        db.executemany(f'INSERT INTO {KERNEL} VALUES (?, ?, ?, ?, ?, ?, ?, ?)', [
            (2, 8, 0, 1, 7, 1, PROCESS, 1), (2, 8, 0, 2, 7, 1, PROCESS, 1),
            (2, 8, 0, 1, 8, 1, PROCESS, 1), (2, 8, 1, 1, 7, 1, PROCESS, 1),
            (6, 12, 0, 1, 7, 2, PROCESS, 1),
            *((2, 8, 0, 1, 7, 1, owner, 1) for owner in OTHER_PROCESSES),
        ])
        db.execute(f'INSERT INTO {COPY} VALUES (11, 14, 0, 1, 7, 3, ?, 16, 37)', (PROCESS,))
        db.execute(f'INSERT INTO {MEMSET} VALUES (13, 16, 0, 1, 7, 4, ?, 32, 0)', (PROCESS,))

    records, metadata = read_nsys(export)
    activities, apis, annotations = records
    assert records == read_nsys(export)[0]
    assert len({row.row for group in records for row in group}) == sum(map(len, records))
    assert {row.process for row in activities} == {PROCESS, *OTHER_PROCESSES}
    assert {api.name for api in apis if api.domain == 'cuda_driver'} == {'cuLaunchKernel'}
    assert {r.name for r in annotations} == {'estimate', 'clean', 'direct', 'head', 'hubs', 'capture_drain'}
    assert metadata == dict(product_name='NVIDIA Nsight Systems', product_version='2023.3.3.42',
                            schema_version='3.4.0', sha256=hashlib.sha256(export.read_bytes()).hexdigest())

    result = reduce_trace(*records)
    assert result['attribution'] == dict(linked=10, attributed=10)
    assert result['activity_count'] == 10
    assert result['outside_estimate_activity_count'] == 3
    assert result['reasons'] == ['activity_outside_estimate_windows']
    window, = result['windows']
    assert window['host_process'] == PROCESS
    assert window['status'] == 'complete'
    assert window['final_device_drain']['reason'] is None
    assert window['final_device_drain']['api_name'] == 'cudaDeviceSynchronize_v3020'
    assert window['host_apis']['linked_launches']['count'] == 2
    assert window['host_apis']['linked_launches']['sum'] == 3
    device, peer = window['devices']
    assert device['work']['kernel'] == dict(count=4, raw_sum_ns=24, union_ns=10)
    assert device['idle'] == dict(leading_ns=2, interior_ns=0, trailing_ns=14, total_ns=16)
    assert device['copy_bytes_by_direction'] == {'DtoH': 16}
    assert device['memset_bytes'] == 32
    assert device['lanes'] == [
        dict(context=1, stream=7, count=4), dict(context=1, stream=8, count=1),
        dict(context=2, stream=7, count=1),
    ]
    assert peer['work']['kernel'] == dict(count=1, raw_sum_ns=6, union_ns=6)
    assert_tick_partitions(device, [(2, 8, 'kernel', 'clean'), (6, 12, 'kernel', 'direct'),
                                    (11, 14, 'memory', 'direct'), (13, 16, 'memory', 'direct')], 30)


def test_optional_tables_and_duplicate_activity_rows(export):
    empty = reduce_trace(*read_nsys(export)[0])
    assert empty['status'] == 'unavailable'
    assert empty['reasons'] == ['no_gpu_activity', 'no_estimate_window']

    with closing(sqlite3.connect(export)) as db, db:
        db.execute(f'CREATE TABLE {DRIVER}({API_FIELDS})')
        db.execute(f'INSERT INTO {DRIVER} VALUES (1, 2, ?, 1, 3, 201)', (THREAD,))
        db.executemany(f'INSERT INTO {KERNEL} VALUES (2, 2, 0, 1, 7, 1, ?, 1)', [(PROCESS,)] * 2)
    result = reduce_trace(*read_nsys(export)[0])
    assert result['activity_count'] == 2
    assert result['attribution'] == dict(linked=2, missing_phase=2)
    assert result['host_apis']['raw_by_domain']['cuda_driver']['count'] == 1
    assert result['indistinguishable_activity_rows'] == 1
    device, = result['windows'][0]['devices']
    assert device['work']['kernel'] == dict(count=2, raw_sum_ns=0, union_ns=0)
    assert 'no_kernel_activity' in device['reasons']
    assert device['idle']['total_ns'] is None


@pytest.mark.parametrize(('statement', 'message'), [
    ("UPDATE META_DATA_EXPORT SET value='9.0.0' WHERE name='EXPORT_SCHEMA_VERSION'", 'schema.*9.0.0'),
    ("DELETE FROM META_DATA_EXPORT WHERE name='EXPORT_PRODUCT_VERSION'", 'EXPORT_PRODUCT_VERSION'),
    (f'DROP TABLE {RUNTIME}', RUNTIME),
    (f'ALTER TABLE {KERNEL} DROP COLUMN deviceId', 'deviceId'),
    (f'ALTER TABLE {KERNEL} ADD COLUMN rowid INTEGER', 'rowid'),
    (f'ALTER TABLE {RUNTIME} RENAME TO original; CREATE VIEW {RUNTIME} AS SELECT * FROM original', RUNTIME),
    (f'INSERT INTO {KERNEL} VALUES (2, 1, 0, 1, 7, 1, {PROCESS}, 1)', 'negative duration'),
    (f'INSERT INTO {KERNEL} VALUES (1, 2, 0, 1, 7, 1, {THREAD}, 1)', 'globalPid'),
    (f'INSERT INTO {KERNEL} VALUES (1, 2, 0, 1, 7, 1, {PROCESS}, 99)', 'demangledName'),
    (f'INSERT INTO {RUNTIME} VALUES (1, 2, {PROCESS}, 1, 2, 0, 0)', 'globalTid'),
    (f'INSERT INTO {RUNTIME} VALUES (1, 2, {THREAD}, 1, 2, 0, 34)', 'eventClass'),
    (f'ALTER TABLE {RUNTIME} DROP COLUMN returnValue', 'returnValue'),
    (f'INSERT INTO {RUNTIME} VALUES (1, 2, {THREAD}, 1, 6, NULL, 0)', 'returnValue'),
    (f"INSERT INTO {RUNTIME} VALUES (1, 2, {THREAD}, 1, 6, 'failed', 0)", 'returnValue'),
    (f'CREATE TABLE {DRIVER}({API_FIELDS}); INSERT INTO {DRIVER} VALUES (1, 2, {THREAD}, 1, 3, 0.5)',
     'returnValue'),
    (f'CREATE TABLE {DRIVER}({API_FIELDS}); ALTER TABLE {DRIVER} DROP COLUMN returnValue', 'returnValue'),
    (f"INSERT INTO NVTX_EVENTS VALUES (0, NULL, 59, 'dust/estimate', {THREAD}, NULL, NULL)", 'unclosed'),
    (f"INSERT INTO NVTX_EVENTS VALUES (0, 9, 60, 'dust/estimate', {THREAD}, {PROCESS | 11}, NULL)", 'same thread'),
    (f"INSERT INTO NVTX_EVENTS VALUES (2, 1, 59, 'dust/estimate', {THREAD}, NULL, NULL)", 'negative duration'),
])
def test_rejects_invalid_export(export, statement, message):
    with closing(sqlite3.connect(export)) as db, db:
        db.executescript(statement)
    with pytest.raises(ValueError, match=message):
        read_nsys(export)


def test_wal_export_is_rejected_without_writing_sidecars(export):
    with closing(sqlite3.connect(export)) as db:
        db.execute('PRAGMA journal_mode=WAL')
    before = set(export.parent.iterdir())
    with pytest.raises(ValueError, match='WAL'):
        read_nsys(export)
    assert set(export.parent.iterdir()) == before == {export}


def test_input_change_during_read_is_rejected(export, monkeypatch):
    connect = sqlite3.connect

    def change_export_before_open(*args, **kwargs):
        with closing(connect(export)) as db, db:
            db.execute("UPDATE META_DATA_EXPORT SET value='2023.3.3.43' WHERE name='EXPORT_PRODUCT_VERSION'")
        return connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', change_export_before_open)
    with pytest.raises(ValueError, match='changed'):
        read_nsys(export)


def test_cli_preserves_inputs_reports_hash_and_rejects_existing_output(export):
    output = export.with_name('summary.json')
    before = export.read_bytes()
    argv = ['--nsys-sqlite', str(export), '--output', str(output)]
    result = run_cli(*argv)
    assert result.returncode == 0, result.stderr
    first = output.read_bytes()
    report = json.loads(first)
    assert report['argv'] == [SCRIPT, *argv]
    assert report['input'] == dict(format='nsys-sqlite', path=str(export),
                                   product_name='NVIDIA Nsight Systems', product_version='2023.3.3.42',
                                   schema_version='3.4.0', sha256=hashlib.sha256(before).hexdigest())
    assert report['status'] == 'unavailable'
    assert run_cli(*argv).returncode == 2
    assert output.read_bytes() == first
    assert run_cli('--nsys-sqlite', export, '--output', export).returncode == 2
    assert export.read_bytes() == before
    assert set(export.parent.iterdir()) == {export, output}


def test_cli_rejects_invalid_input_and_conflicting_flags(export):
    output = export.with_name('summary.json')
    result = run_cli('--nsys-sqlite', export, '--kineto', export, '--output', output)
    assert result.returncode == 2
    assert 'not allowed' in result.stderr
    export.write_bytes(b'invalid')
    result = run_cli('--nsys-sqlite', export, '--output', output)
    assert result.returncode == 2
    assert 'SQLite' in result.stderr
    assert not output.exists()
