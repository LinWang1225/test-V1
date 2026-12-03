"""Operational request deadlines; frozen inference and quality records stay intact."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_EXIT = 75


def read(path):
    return json.loads(Path(path).read_text())


def policy(root=ROOT):
    path = root / 'operations/timeout_policy.json'
    value = read(path)
    if (value.get('authorized_by') != 'user' or value.get('request_timeout_seconds') != 7200
            or value.get('retry_automatically') is not False):
        raise ValueError('Invalid authorized timeout policy')
    return dict(value, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def valid_timeout(record, root=ROOT):
    config = policy(root)
    return (record.get('finish_reason') == 'request_timeout'
            and record.get('status') == 'timed_out'
            and record.get('natural_completion') is False
            and record.get('excluded_from_successful_results') is True
            and record.get('timeout_policy_sha256') == config['sha256']
            and record.get('request_timeout_seconds') == config['request_timeout_seconds']
            and record.get('elapsed_seconds', -1) >= config['request_timeout_seconds']
            and record.get('generated_tokens') == len(record.get('generated_ids', []))
            and record.get('input_truncated') is False
            and record.get('artificial_output_limit') is None
            and record.get('native_context_length') == 40960
            and 0 <= record.get('generated_tokens', -1)
            and record.get('input_tokens', 40961) + record.get('generated_tokens', 0) <= 40960)


def timeout_records(root, run_id):
    """Timeouts share the existing durable failure ledger, never the result folder."""
    records = []
    for path in sorted((root / 'failures' / run_id).glob('[0-9]*.json')):
        record = read(path)
        if record.get('finish_reason') == 'request_timeout':
            if not valid_timeout(record):
                raise ValueError(f'Invalid timeout evidence: {path}')
            if (root / 'results' / run_id / path.name).exists():
                raise ValueError(f'Duplicate completed/timeout case: {path}')
            records.append((path, record))
    return records


class RequestTimedOut(TimeoutError):
    def __init__(self, record):
        super().__init__('Request exceeded the authorized 7200-second execution budget')
        self.record = record


def generate_with_deadline(runner, generate, row, *args, clock=time.monotonic, config=None, **kwargs):
    """Check between native engine steps; a finished step wins over its deadline.

    Reuse native cumulative token outputs, abort the actual engine request, and
    force a fresh worker after timeout. No sampler, graph, or allocator changes.
    """
    config = policy() if config is None else config
    validation = kwargs.get('validation_max_tokens', args[0] if args else None)
    if not config['enabled'] or runner.state.identity is None or validation is not None:
        return generate(row, *args, **kwargs)
    engine = runner.engine
    original_add, original_step = engine.add_request, engine.step
    started, request_id, ids = None, None, []

    def add(identifier, *values, **options):
        nonlocal started, request_id
        started, request_id = clock(), identifier
        return original_add(identifier, *values, **options)

    def expire():
        elapsed = clock() - started
        engine.abort_request([request_id])
        runner.state.active_device.zero_()
        runner.state.active = False
        from common import GENERATION
        st = runner.state
        raise RequestTimedOut(dict(
            index=row['index'], case_id=row['case_id'], dataset=row['dataset'],
            input_tokens=row['input_tokens'], input_ids_sha256=row['input_ids_sha256'],
            sampling_seed=row['sampling_seed'], generation_config=GENERATION,
            generated_ids=list(ids), generated_tokens=len(ids),
            partial_output_available=True, observed_generated_tokens=len(ids),
            **runner.response(runner.tokenizer, ids),
            method=dict(identity=st.identity, controller=st.controller, budget=st.budget,
                        uniform=st.uniform, representation=st.representation),
            status='timed_out', finish_reason='request_timeout', natural_completion=False,
            input_truncated=False, artificial_output_limit=None, native_context_length=40960,
            elapsed_seconds=elapsed, request_timeout_seconds=config['request_timeout_seconds'],
            timeout_policy_sha256=config['sha256'], excluded_from_successful_results=True,
            action='Skip durably; screen as cap-equivalent; continue in a fresh worker',
            execution_id=request_id))

    def step():
        nonlocal ids
        if started is not None and clock() - started >= config['request_timeout_seconds']:
            expire()
        outputs = original_step()
        finished = False
        for output in outputs:
            if output.request_id == request_id:
                if output.outputs:
                    ids = list(output.outputs[0].token_ids)
                finished |= output.finished
        if not finished and clock() - started >= config['request_timeout_seconds']:
            expire()
        return outputs

    engine.add_request, engine.step = add, step
    try:
        result = generate(row, *args, **kwargs)
        result['execution_policy'] = dict(request_timeout_seconds=config['request_timeout_seconds'],
                                          timeout_policy_sha256=config['sha256'])
        return result
    finally:
        engine.add_request, engine.step = original_add, original_step


def install_runner():
    import graph_runner
    original = graph_runner.Runner.generate
    if getattr(original, 'timeout_control', False):
        return

    def generate(self, row, *args, **kwargs):
        return generate_with_deadline(self, lambda r, *a, **k: original(self, r, *a, **k),
                                      row, *args, **kwargs)

    generate.timeout_control = True
    graph_runner.Runner.generate = generate


def verify_timeout(record, row, fingerprint, method):
    if (not valid_timeout(record) or record.get('run_fingerprint') != fingerprint
            or record.get('method') != method):
        raise ValueError('Timeout policy/method identity mismatch')
    for key in ('index', 'case_id', 'input_tokens', 'input_ids_sha256', 'sampling_seed'):
        if record.get(key) != row[key]:
            raise ValueError(f'Timeout request identity mismatch: {key}')
    from common import GENERATION
    if record.get('generation_config') != GENERATION:
        raise ValueError('Timeout generation identity mismatch')


def install_completion():
    """Release scheduling after all cases are scored or durably timed out.

    Keep official scoring_status.complete false for incomplete quality panels.
    Ordinary failures and other missing records still block the extension.
    """
    import phase_order
    import run_queue
    from common import atomic, requests, sha
    from generate import configuration
    from quality_io import fingerprint_for_config, verify_result
    original = phase_order.primary_completion

    def completion(base=None, verify_hashes=True):
        root = ROOT if base is None else Path(base)
        value = original(base=base, verify_hashes=verify_hashes)
        remaining, accounted = [], []
        rows = None
        ready = read(ROOT / 'readiness.json')
        for missing in value['missing']:
            run = missing['run_id']
            timed = dict((r['index'], (p, r)) for p, r in timeout_records(root, run))
            if not timed:
                remaining.append(missing)
                continue
            rows = requests() if rows is None else rows
            method = configuration(run)
            fingerprint = fingerprint_for_config(method, ready)
            valid = True
            for row in rows:
                index = row['index']
                if index in timed:
                    if timed[index][1].get('run_id') != run:
                        raise ValueError('Timeout run identity mismatch')
                    verify_timeout(timed[index][1], row, fingerprint, method)
                    continue
                path = root / 'results' / run / f'{index:06d}.json'
                score = path.parent / 'scores' / path.name
                if not path.exists() or not score.exists():
                    valid = False
                    break
                record, grade = read(path), read(score)
                verify_result(record, row, fingerprint)
                if (grade.get('grading_status') != 'graded' or grade.get('case_id') != row['case_id']
                        or (verify_hashes and grade.get('generation_sha256') != sha(path))):
                    valid = False
                    break
            if valid:
                accounted.append(dict(run_id=run, timed_out=len(timed), scored=90-len(timed),
                                      quality_complete=False))
            else:
                remaining.append(missing)
        value.update(complete=not remaining, missing=remaining,
                     complete_configs=value['expected_configs']-len(remaining),
                     quality_complete=not remaining and not accounted,
                     budget_accounted_configurations=accounted,
                     completion_semantics='Scheduling only; timeout cases remain unscored and quality-incomplete')
        atomic(ROOT / 'operations/completion_status.json', value)
        return value

    phase_order.primary_completion = run_queue.primary_completion = completion
