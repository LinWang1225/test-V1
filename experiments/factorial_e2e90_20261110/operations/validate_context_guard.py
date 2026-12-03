"""Isolated checks of thresholds, method identities, and exclusion scope."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('guard', ROOT / 'operations/context_limit_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def populate(root, row, count, caps):
    folder = root / 'results' / row['run_id']
    for path in folder.glob('[0-9]*.json'):
        path.unlink()
    for i in range(count):
        method = dict(identity='_'.join(row[k] for k in ('encoding', 'basis', 'reconstruction')),
                      controller=row['controller'] or 'C0',
                      budget=2 if row['K_payload_cap'] == '2' else 3,
                      uniform=int(row['K_payload_cap']) if row['policy'] == 'uniform' else None,
                      representation='S0')
        record = dict(run_id=row['run_id'], index=i, case_id=f'fixture/{i}', input_tokens=40950,
                      input_ids_sha256=f'fixture-{i}', sampling_seed=i, generation_config={}, method=method,
                      finish_reason='native_context_limit' if i < caps else 'eos',
                      input_truncated=False, artificial_output_limit=None, native_context_length=40960,
                      generated_tokens=10 if i < caps else 5, generated_ids=[1] * (10 if i < caps else 5))
        baseline = dict(record, run_id='fp16', finish_reason='eos', generated_tokens=2, generated_ids=[2, 2])
        guard.atomic(folder / f'{i:06d}.json', record)
        guard.atomic(root / 'results/fp16' / f'{i:06d}.json', baseline)


def main():
    rows = guard.plans(ROOT)
    checks = []
    configurations = ['E0_B0_R3_full4', 'E0_B0_R3_uniform3', 'E0_B0_R3_uniform2',
                      'E0_B0_R3_C2_budget3_S0', 'E0_B0_R3_C3_budget2_S0']
    for run in configurations:
        row = next(p for p in rows if p['run_id'] == run)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            shutil.copyfile(ROOT / 'run_matrix.csv', root / 'run_matrix.csv')
            guard.atomic(root / 'run_controls.json', dict(excluded_runs={}))
            guard.atomic(root / 'operations/context_limit_policy.json', guard.policy(ROOT))
            for count, caps, expected in [(1, 1, False), (9, 1, False), (10, 1, True),
                                          (11, 1, False), (20, 1, False), (20, 2, True)]:
                populate(root, row, count, caps)
                found = guard.find_trigger(root)
                assert bool(found) == expected, (run, count, caps, found)
            populate(root, row, 10, 1)
            ref = root / 'results/fp16/000000.json'
            baseline = guard.read(ref)
            guard.atomic(ref, dict(baseline, finish_reason='native_context_limit'))
            assert guard.find_trigger(root) is None
            guard.atomic(ref, baseline)
            path = root / 'results' / run / '000000.json'
            original = guard.read(path)
            for key, value in [('sampling_seed', -1), ('case_id', 'wrong'),
                               ('input_ids_sha256', 'wrong'), ('generation_config', {'wrong': 1}),
                               ('artificial_output_limit', 10), ('input_truncated', True),
                               ('generated_tokens', 1), ('native_context_length', 8192), ('run_id', 'different')]:
                assert not guard.is_paired_sample(dict(original, **{key: value}), baseline, row), (run, key)
            bad = copy.deepcopy(original)
            bad['method']['controller'] = 'wrong'
            assert not guard.is_paired_sample(bad, baseline, row)
            trigger = guard.find_trigger(root)
            before = {p.name: guard.file_sha(p) for p in path.parent.glob('[0-9]*.json')}
            decision = guard.apply_exclusions(root, trigger)
            excluded = guard.read(root / 'run_controls.json')['excluded_runs']
            full4 = run.endswith('_full4')
            assert len(excluded) == (11 if full4 else 1)
            if full4:
                assert all(k.startswith('E0_B0_R3_') for k in excluded)
                assert decision['exclusion_scope'] == 'E_B_R_family'
            else:
                assert list(excluded) == [run]
                assert decision['exclusion_scope'] == 'single_configuration'
                assert 'E0_B0_R3_full4' not in excluded
            assert guard.find_trigger(root) is None
            marker = guard.read(path.parent / 'run_status.json')
            assert marker['generated_cases'] == 10 and marker['complete'] is False
            guard.apply_exclusions(root, trigger)
            assert {p.name: guard.file_sha(p) for p in path.parent.glob('[0-9]*.json')} == before
            assert len(guard.read(root / 'run_controls.json')['excluded_runs']) == len(excluded)
        checks.append(dict(run_id=run, min_sample_and_rate_boundaries=True,
                           paired_identity_and_method_guards=True, correct_exclusion_scope=True,
                           partial_results_preserved=True, idempotent_retry=True))
    ready = guard.read(ROOT / 'readiness.json')
    source_checks = 0
    for name, expected in ready['frozen_files'].items():
        if name.startswith('src/'):
            assert guard.file_sha(ROOT / name) == expected, name
            source_checks += 1
    report = dict(passed=True, checks=checks, unchanged_frozen_source_files=source_checks,
                  inference_or_grading_changed=False, readiness_fingerprint=ready['fingerprint'],
                  guard_source_sha256=guard.file_sha(ROOT / 'operations/context_limit_guard.py'),
                  policy_sha256=guard.file_sha(ROOT / 'operations/context_limit_policy.json'))
    guard.atomic(ROOT / 'operations/context_guard_validation.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
