"""CPU integration checks for deadlines, durable skips, screening and gating."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'operations'), str(ROOT / 'src')]
import timeout_control as control
import context_limit_guard as guard
from common import GENERATION, atomic, sha

METHOD = dict(identity='E0_B1_R2', controller='C2', budget=3, uniform=None, representation='S0')
PLAN = dict(run_id='test_dynamic', policy='dynamic', encoding='E0', basis='B1', reconstruction='R2',
            controller='C2', K_payload_cap='3', V_payload_cap='3', phase='primary')


def request(index=0):
    return dict(index=index, case_id=f'case/{index}', dataset='humaneval', input_tokens=10,
                input_ids_sha256=f'input-{index}', sampling_seed=index)


def record(index=0, reason='eos', run='test_dynamic'):
    ids = [1] * (40950 if reason == 'native_context_limit' else 2)
    return dict(request(index), run_id=run, run_fingerprint='fp', method=METHOD,
                generation_config=GENERATION, generated_ids=ids, generated_tokens=len(ids),
                input_truncated=False, artificial_output_limit=None, native_context_length=40960,
                natural_completion=reason == 'eos', finish_reason=reason)


def timeout(index=0):
    return dict(record(index, 'request_timeout'), status='timed_out', elapsed_seconds=7200,
                request_timeout_seconds=7200, timeout_policy_sha256=control.policy()['sha256'],
                excluded_from_successful_results=True)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'operations').mkdir()
        for name in ('timeout_policy.json', 'context_limit_policy.json'):
            shutil.copyfile(ROOT / 'operations' / name, self.root / 'operations' / name)

    def tearDown(self):
        self.temp.cleanup()

    def screen(self, n=10, timeout_index=9, cap_indices=(), timeout_indices=()):
        import csv
        with (self.root / 'run_matrix.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(PLAN))
            writer.writeheader(); writer.writerow(PLAN)
        atomic(self.root / 'run_controls.json', dict(excluded_runs={}))
        for index in range(n):
            atomic(self.root / 'results/fp16' / f'{index:06d}.json', record(index, run='fp16'))
            if index == timeout_index or index in timeout_indices:
                atomic(self.root / 'failures/test_dynamic' / f'{index:06d}.json', timeout(index))
            else:
                atomic(self.root / 'results/test_dynamic' / f'{index:06d}.json',
                       record(index, 'native_context_limit' if index in cap_indices else 'eos'))


class DeadlineTests(unittest.TestCase):
    def runner(self, durations, finish_at=None):
        now = [0.]
        aborted = []
        counters = [0]
        class Engine:
            def add_request(self, identifier, *a, **k):
                self.identifier = identifier
            def step(self):
                index = counters[0]; counters[0] += 1
                now[0] += durations[index]
                return [SimpleNamespace(request_id=self.identifier,
                         outputs=[SimpleNamespace(token_ids=list(range(index+1)))],
                         finished=index+1 == finish_at)]
            def abort_request(self, identifiers):
                aborted.extend(identifiers)
        state = SimpleNamespace(**METHOD, active=True, active_device=SimpleNamespace(zero_=lambda: None))
        runner = SimpleNamespace(engine=Engine(), state=state, tokenizer=None,
                                 response=lambda tokenizer, ids: dict(text=str(ids)))
        def generate(row, **kwargs):
            # Initial capture is excluded from the execution deadline.
            now[0] += 100000
            runner.engine.add_request('req')
            for _ in durations:
                outputs = runner.engine.step()
                if outputs[0].finished:
                    return {'generated_ids': outputs[0].outputs[0].token_ids}
            return {'done': True}
        return runner, generate, lambda: now[0], aborted, counters

    def test_expiration_preserves_tokens_and_aborts_engine(self):
        runner, generate, clock, aborted, count = self.runner([3600, 3600, 1])
        original = runner.engine.step
        with self.assertRaises(control.RequestTimedOut) as caught:
            control.generate_with_deadline(runner, generate, request(), clock=clock)
        evidence = caught.exception.record
        self.assertTrue(control.valid_timeout(evidence))
        self.assertEqual(evidence['elapsed_seconds'], 7200)
        self.assertEqual(evidence['generated_ids'], [0, 1])
        self.assertEqual(aborted, ['req'])
        self.assertEqual(count[0], 2)
        self.assertFalse(runner.state.active)
        self.assertEqual(runner.engine.step, original)

    def test_natural_completion_at_boundary_wins(self):
        runner, generate, clock, aborted, _ = self.runner([7201], finish_at=1)
        result = control.generate_with_deadline(runner, generate, request(), clock=clock)
        self.assertEqual(result['generated_ids'], [0])
        self.assertEqual(aborted, [])

    def test_before_deadline_preserves_output(self):
        runner, generate, clock, aborted, _ = self.runner([1, 1], finish_at=2)
        result = control.generate_with_deadline(runner, generate, request(), clock=clock)
        self.assertEqual(result['generated_ids'], [0, 1])
        self.assertEqual(result['execution_policy']['request_timeout_seconds'], 7200)

    def test_validation_and_fp16_are_unlimited(self):
        for validation, identity in ((4, METHOD['identity']), (None, None)):
            runner, generate, clock, aborted, _ = self.runner([8000], finish_at=1)
            runner.state.identity = identity
            result = control.generate_with_deadline(runner, generate, request(),
                     validation_max_tokens=validation, clock=clock)
            self.assertNotIn('execution_policy', result)
            self.assertEqual(aborted, [])

    def test_runtime_failure_does_not_become_timeout(self):
        runner, _, clock, aborted, _ = self.runner([1])
        original = runner.engine.step
        def fail(row):
            raise RuntimeError('GPU error')
        with self.assertRaisesRegex(RuntimeError, 'GPU error'):
            control.generate_with_deadline(runner, fail, request(), clock=clock)
        self.assertEqual(aborted, [])
        self.assertEqual(runner.engine.step, original)


class ScreeningTests(Fixture):
    def test_one_abnormal_in_ten_does_not_prune(self):
        self.screen()
        self.assertIsNone(guard.find_trigger(self.root))

    def test_four_abnormal_in_ninety_does_not_prune(self):
        self.screen(n=90, timeout_index=None, cap_indices=range(4))
        self.assertIsNone(guard.find_trigger(self.root))

    def test_fifth_abnormal_prunes_without_waiting_for_ten(self):
        self.screen(n=5, timeout_index=4, cap_indices=range(4))
        trigger = guard.find_trigger(self.root)
        self.assertEqual(trigger['paired_cases'], 5)
        self.assertEqual(trigger['timeout_cases'], 1)
        self.assertEqual(trigger['actual_context_limit_cases'], 4)
        self.assertEqual(trigger['screen_equivalent_cases'], 5)
        self.assertEqual(trigger['threshold_cases'], 5)
        decision = guard.apply_exclusions(self.root, trigger)
        self.assertEqual(decision['excluded_run_ids'], ['test_dynamic'])
        self.assertIn('4 real caps, 1 timeouts', decision['reason'])
        self.assertIn('5 abnormal cases', decision['reason'])
        self.assertTrue((self.root / trigger['record']).exists())

    def test_four_out_of_four_does_not_prune_despite_high_rate(self):
        self.screen(n=4, timeout_index=None, cap_indices=range(4))
        self.assertIsNone(guard.find_trigger(self.root))

    def test_caps_and_timeouts_are_added(self):
        self.screen(n=90, cap_indices=(0, 1, 2), timeout_index=3, timeout_indices=(4,))
        trigger = guard.find_trigger(self.root)
        self.assertEqual(trigger['context_limit_cases'], 5)
        self.assertEqual(trigger['actual_context_limit_cases'], 3)
        self.assertEqual(trigger['timeout_cases'], 2)
        self.assertEqual(trigger['paired_cases'], 90)

    def test_five_actual_caps_and_five_timeouts_both_trigger(self):
        for timeouts in (False, True):
            with self.subTest(timeouts=timeouts):
                self.screen(n=5, timeout_index=4 if timeouts else None,
                            cap_indices=() if timeouts else range(5),
                            timeout_indices=range(5) if timeouts else ())
                self.assertEqual(guard.find_trigger(self.root)['screen_equivalent_cases'], 5)
                for path in (self.root/'results/test_dynamic').glob('*.json'):
                    path.rename(path.with_suffix('.previous'))
                for path in (self.root/'failures/test_dynamic').glob('*.json'):
                    path.rename(path.with_suffix('.previous'))

    def test_unpaired_baseline_not_counted(self):
        self.screen(n=5, timeout_index=4, cap_indices=range(4))
        atomic(self.root / 'results/fp16/000004.json', record(4, 'native_context_limit', 'fp16'))
        self.assertIsNone(guard.find_trigger(self.root))

    def test_old_pending_one_case_trigger_cannot_be_applied(self):
        self.screen()
        path = self.root/'failures/test_dynamic/000009.json'
        baseline = self.root/'results/fp16/000009.json'
        pending = dict(row=PLAN, record=str(path.relative_to(self.root)), record_sha256=sha(path),
                       baseline=str(baseline.relative_to(self.root)), baseline_sha256=sha(baseline))
        with self.assertRaisesRegex(ValueError, 'no longer meets'):
            guard.apply_exclusions(self.root, pending)

    def test_invalid_timeout_rejected(self):
        for key, value in [('elapsed_seconds', 7199), ('timeout_policy_sha256', 'wrong'),
                           ('request_timeout_seconds', 1800), ('generated_tokens', 9)]:
            self.assertFalse(control.valid_timeout(dict(timeout(), **{key: value})))
        self.assertFalse(guard.is_paired_sample(dict(timeout(), sampling_seed=100), record(run='fp16'), PLAN))
        self.assertFalse(guard.is_paired_sample(dict(timeout(), method={}), record(run='fp16'), PLAN))

    def test_no_duplicate_or_ordinary_failure_count(self):
        atomic(self.root / 'failures/test_dynamic/000000.json', dict(status='failed'))
        self.assertEqual(control.timeout_records(self.root, 'test_dynamic'), [])
        atomic(self.root / 'failures/test_dynamic/000000.json', timeout())
        atomic(self.root / 'results/test_dynamic/000000.json', record())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            control.timeout_records(self.root, 'test_dynamic')

    def family(self):
        self.screen(n=5, timeout_index=4, cap_indices=range(4))
        import csv
        plans = [dict(PLAN, run_id=f'family{i}') for i in range(11)]
        plans[0].update(PLAN, policy='uniform', K_payload_cap='4', V_payload_cap='4', controller='')
        method = dict(METHOD, controller='C0', uniform=4)
        for p in (self.root/'results/test_dynamic').glob('*.json'):
            atomic(p, dict(guard.read(p), method=method))
        path = self.root/'failures/test_dynamic/000004.json'
        atomic(path, dict(guard.read(path), method=method))
        with (self.root/'run_matrix.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(PLAN));writer.writeheader();writer.writerows(plans)
    def test_full4_still_prunes_family(self):
        self.family()
        decision=guard.apply_exclusions(self.root,guard.find_trigger(self.root))
        self.assertEqual(len(decision['excluded_run_ids']),11)

    def test_full4_preserves_manual_exclusion(self):
        self.family()
        manual=dict(status='user_skipped',authorized_by='user',reason='Explicit manual cancellation',
                    exclude_from_main_comparison=True)
        atomic(self.root/'run_controls.json',dict(excluded_runs={'family10':manual}))
        decision=guard.apply_exclusions(self.root,guard.find_trigger(self.root))
        self.assertEqual(len(decision['excluded_run_ids']),10)
        self.assertEqual(guard.read(self.root/'run_controls.json')['excluded_runs']['family10'],manual)


class ResumeTests(Fixture):
    def test_timeout_is_durable_before_worker_shutdown(self):
        import generate_with_timeout as worker
        import generate
        evidence = timeout()
        owner = self
        class Runner:
            def configure(self, **method):
                pass
            def generate(self, row):
                raise control.RequestTimedOut(evidence)
            def close(self):
                owner.assertTrue((owner.root/'failures/test_dynamic/000000.json').exists())
        with patch.object(worker, 'ROOT', self.root), patch.object(generate, 'configuration', return_value=METHOD), \
             patch.object(generate, 'requests', return_value=[request()]), \
             patch('quality_io.run_identity', return_value='fp'), \
             patch.object(generate, 'require_allowed'), patch.object(worker, 'install_completion'), \
             patch.object(worker, 'install_runner'), patch.object(worker, 'status'), \
             patch.object(generate, 'gpu_lock', return_value=SimpleNamespace(close=lambda: None)), \
             patch.object(sys, 'argv', ['worker', '--run-id', 'test_dynamic']), \
             patch.dict(sys.modules, graph_runner=SimpleNamespace(Runner=Runner)):
            self.assertEqual(worker.main(), control.TIMEOUT_EXIT)
        self.assertTrue(control.valid_timeout(control.read(self.root/'failures/test_dynamic/000000.json')))
        self.assertFalse((self.root/'results/test_dynamic/000000.json').exists())

    def test_primary_skips_saved_timeout_without_loading_gpu(self):
        import generate_with_timeout as worker
        import generate
        atomic(self.root / 'failures/test_dynamic/000000.json', timeout())
        fake_runner = SimpleNamespace(Runner=lambda: self.fail('GPU must not load for a durable skip'))
        with patch.object(worker, 'ROOT', self.root), patch.object(generate, 'configuration', return_value=METHOD), \
             patch.object(generate, 'requests', return_value=[request()]), \
             patch('quality_io.run_identity', return_value='fp'), \
             patch.object(generate, 'require_allowed'), patch.object(worker, 'install_completion'), \
             patch.object(worker, 'install_runner'), patch.object(worker, 'status'), \
             patch.object(sys, 'argv', ['worker', '--run-id', 'test_dynamic']), \
             patch.dict(sys.modules, graph_runner=fake_runner):
            self.assertEqual(worker.main(), 0)

    def test_gate_accepts_accounted_timeouts_but_not_missing_scores(self):
        import phase_order, run_queue
        import quality_io, common, generate
        rows = [request(i) for i in range(90)]
        atomic(self.root / 'readiness.json', {})
        atomic(self.root / 'failures/test_dynamic/000089.json', timeout(89))
        for i in range(89):
            path = self.root / 'results/test_dynamic' / f'{i:06d}.json'
            atomic(path, record(i))
            atomic(path.parent/'scores'/path.name, dict(case_id=f'case/{i}', grading_status='graded',generation_sha256=sha(path)))
        original = lambda **kw: dict(complete=False, missing=[dict(run_id='test_dynamic',reason='scoring_incomplete')], expected_configs=1, complete_configs=0)
        with patch.object(control, 'ROOT', self.root), patch.object(phase_order, 'primary_completion', original), \
             patch.object(run_queue, 'primary_completion'), patch.object(common, 'requests', return_value=rows), \
             patch.object(generate, 'configuration', return_value=METHOD), \
             patch.object(quality_io, 'fingerprint_for_config', return_value='fp'):
            control.install_completion()
            result = phase_order.primary_completion(base=self.root)
            self.assertTrue(result['complete'])
            self.assertFalse(result['quality_complete'])
            self.assertEqual(result['budget_accounted_configurations'][0]['timed_out'], 1)
            score = self.root/'results/test_dynamic/scores/000000.json'
            score.rename(score.with_suffix('.missing'))
            self.assertFalse(phase_order.primary_completion(base=self.root)['complete'])


class ReconciliationTests(Fixture):
    def automatic(self):
        entry=dict(status='user_skipped',authorized_by='user',
                   authorization_policy='operations/context_limit_policy.json',
                   trigger_run_id='test_dynamic',reason='Historical rate-based exclusion',
                   exclude_from_main_comparison=True)
        atomic(self.root/'run_controls.json',dict(excluded_runs={'test_dynamic':entry}))
        return entry

    def test_restore_below_five_and_preserve_outputs(self):
        import reconcile_fixed_count as migration
        self.screen()
        old=self.automatic()
        path=self.root/'results/test_dynamic/000000.json'
        checksum=sha(path)
        review=migration.review_primary(self.root)
        self.assertEqual(list(review['restored']),['test_dynamic'])
        migration.apply_primary(review,self.root)
        self.assertEqual(guard.read(self.root/'run_controls.json')['excluded_runs'],{})
        self.assertEqual(sha(path),checksum)
        marker=guard.read(self.root/'skipped_runs/test_dynamic.json')
        self.assertFalse(marker['exclude_from_main_comparison'])
        self.assertEqual(marker['previous_exclusion'],old)

    def test_retain_automatic_with_five(self):
        import reconcile_fixed_count as migration
        self.screen(n=5,timeout_index=4,cap_indices=range(4))
        old=self.automatic()
        review=migration.review_primary(self.root)
        self.assertEqual(review['restored'],{})
        self.assertEqual(review['retained_automatic'],{'test_dynamic':'test_dynamic'})
        entry=review['revised_controls']['excluded_runs']['test_dynamic']
        self.assertEqual(entry['historical_exclusion_reason'],old['reason'])
        self.assertEqual(entry['threshold_cases'],5)
        self.assertIn('4 real caps, 1 timeouts',entry['reason'])
        self.assertIn('threshold of 5',entry['reason'])

    def test_later_manual_cancellation_covers_previously_excluded_run(self):
        import reconcile_fixed_count as migration
        self.screen()
        self.automatic()
        atomic(self.root/'control_decisions/manual_skip_uniform3.json',dict(
            status='applied',authorized_by='user',target_run_ids=['test_dynamic'],
            user_instruction='Cancel all uniform 3-bit configurations',
            reason='Explicit user cancellation',timestamp='2026-11-17',exclusion_scope='all_uniform3_configurations'))
        review=migration.review_primary(self.root)
        self.assertEqual(review['restored'],{})
        self.assertIn('test_dynamic',review['manual_cancellations_preserved'])
        entry=review['revised_controls']['excluded_runs']['test_dynamic']
        self.assertNotIn('authorization_policy',entry)
        self.assertEqual(entry['user_instruction'],'Cancel all uniform 3-bit configurations')

    def test_manual_exclusions_are_unchanged(self):
        import reconcile_fixed_count as migration
        self.screen()
        manual=dict(status='user_skipped',authorized_by='user',reason='Manual skip',exclude_from_main_comparison=True)
        atomic(self.root/'run_controls.json',dict(excluded_runs={'test_dynamic':manual}))
        review=migration.review_primary(self.root)
        self.assertEqual(review['restored'],{})
        self.assertEqual(review['revised_controls']['excluded_runs']['test_dynamic'],manual)


class StudyTests(Fixture):
    def test_study_screening_adds_timeout_without_completing_quality(self):
        import study_with_timeout as overlay
        baseline_root = self.root/'primary'
        atomic(baseline_root/'results/fp16/000009.json', record(9, run='fp16'))
        (baseline_root/'operations').mkdir()
        shutil.copyfile(self.root/'operations/context_limit_policy.json',baseline_root/'operations/context_limit_policy.json')
        method = dict(overlay.BASE_CONFIG, representation='study_ess_k')
        evidence = dict(timeout(9), method=method, run_id='c3_stability/ess_k', study_manifest_fingerprint='manifest')
        atomic(self.root/'failures/ess_k/000009.json', evidence)
        state = dict(generated=9, paired_cases=9, paired_caps=0, status='pending', complete=False)
        with patch.object(overlay, 'ROOT', self.root), patch.object(overlay, 'PRIMARY', baseline_root), \
             patch.object(overlay.frozen, 'arm_state', return_value=state), \
             patch.object(overlay, 'study_fp', return_value='fp'):
            result = overlay.arm_state('ess_k', [request(i) for i in range(30)], {'fingerprint':'manifest'})
        self.assertEqual(result['status'], 'pending')
        self.assertEqual(result['screen_equivalent_cases'], 1)
        self.assertEqual(result['paired_cases'], 10)
        self.assertEqual(result['paired_caps'], 0)
        self.assertFalse(result['complete'])

    def test_study_uses_five_cases_independent_of_sample_count(self):
        import study_with_timeout as overlay
        config=guard.policy(self.root)
        for generated, caps, expected in ((5, 5, 'screened_out'), (30, 4, 'complete'), (10, 1, 'pending')):
            with self.subTest(generated=generated,caps=caps), \
                 patch.object(overlay,'ROOT',self.root), \
                 patch.object(overlay,'screening_policy',return_value=config), \
                 patch.object(overlay.frozen,'arm_state',return_value=dict(generated=generated,paired_cases=generated,paired_caps=caps)):
                result=overlay.arm_state('ess_kv',[request(i) for i in range(30)],{'fingerprint':'manifest'})
                self.assertEqual(result['status'],expected)

    def test_table_separates_timeout_and_quality_counts(self):
        spec = importlib.util.spec_from_file_location('quality_table_under_test', ROOT/'reports/build_quality_big_table.py')
        table = importlib.util.module_from_spec(spec); spec.loader.exec_module(table)
        atomic(self.root/'failures/test_dynamic/000000.json', timeout())
        plan=dict(PLAN,cohort='主实验',expected=90)
        with patch.object(table,'PRIMARY',self.root):
            row=table.row_for(plan,[],{}, {},{}, {0:record(run='fp16')})
        self.assertEqual(row['已完成题数'],0)
        self.assertEqual(row['超时中止题数'],1)
        self.assertEqual(row['淘汰计数_有效配对分母'],1)
        self.assertEqual(row['触顶题数'],0)
        self.assertIsNone(row['整套计划题平均质量'])

    def test_study_table_uses_fixed_count(self):
        spec=importlib.util.spec_from_file_location('quality_table_fixed_count',ROOT/'reports/build_quality_big_table.py')
        table=importlib.util.module_from_spec(spec);spec.loader.exec_module(table)
        plan=dict(run_id='study/ess_kv',cohort='C3验证',arm='ess_kv',expected=30)
        for n, caps, excluded in ((10,1,'否'),(30,4,'否'),(5,5,'是')):
            rows=[dict(capped=i<caps) for i in range(n)]
            with self.subTest(n=n,caps=caps),patch.object(table,'PRIMARY',self.root),patch.object(table,'STUDY',self.root):
                state=table.state_for(plan,rows,{}, {}, {'stage':'finished'})
                self.assertEqual(state['excluded'],excluded)


if __name__ == '__main__':
    unittest.main()
