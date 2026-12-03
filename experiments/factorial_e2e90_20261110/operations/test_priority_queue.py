"""CPU checks for ordering, restart gating and honest scope completion."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'operations'), str(ROOT / 'src')]
import priority_queue as priority
import run_queue_with_studies as queue_wrapper
from common import GENERATION, requests, sha
from generate import configuration
from quality_io import fingerprint_for_config
from timeout_control import policy as timeout_policy


class OrderingTests(unittest.TestCase):
    def setUp(self):
        self.config = priority.policy(ROOT)
        with (ROOT / 'run_matrix.csv').open() as stream:
            self.plans = list(csv.DictReader(stream))

    def test_exact_priority_then_original_e0_without_duplicates(self):
        ordered = priority.ordered_plans(self.plans, self.config)
        self.assertEqual([r['run_id'] for r in ordered[:3]], list(priority.SELECTED))
        self.assertEqual(len(ordered), len(self.plans))
        self.assertEqual(sum(r['phase'] != 'extension' for r in ordered), 145)
        self.assertEqual(sum(r['phase'] == 'extension' for r in ordered), 120)
        self.assertEqual([r for r in ordered if r['encoding'] == 'E0'],
                         [r for r in self.plans if r['encoding'] == 'E0'])
        self.assertEqual(len(set(r['run_id'] for r in ordered)), len(ordered))

    def test_disabled_policy_preserves_all_original_rows(self):
        self.assertEqual(priority.ordered_plans(self.plans, None), self.plans)

    def test_extension_cannot_be_prioritized(self):
        config = dict(self.config, priority_runs=[next(r['run_id'] for r in self.plans if r['phase'] == 'extension')])
        with self.assertRaises(ValueError):
            priority.ordered_plans(self.plans, config)

    def test_incomplete_e1_blocks_e0_but_allows_selected_e1(self):
        for run in priority.SELECTED:
            priority.gate(run, self.config, dict(complete=False))
        with self.assertRaises(priority.PriorityIncomplete):
            priority.gate('E0_B1_R2_C0_budget3_S0', self.config, dict(complete=False))
        priority.gate('E0_B1_R2_C0_budget3_S0', self.config, dict(complete=True))

    def test_unselected_e1_is_deferred_even_after_priority_success(self):
        with self.assertRaises(priority.DeferredE1):
            priority.gate('E1_B0_R0_full4', self.config, dict(complete=True))

    def test_wrapper_never_starts_e0_when_priority_score_is_missing(self):
        with patch.object(queue_wrapper, 'priority_config', self.config), \
             patch.object(queue_wrapper, 'priority_verified', False), \
             patch.object(priority, 'priority_completion', return_value=dict(complete=False)), \
             patch.object(queue_wrapper, 'atomic'), patch.object(queue_wrapper, 'original_worker') as worker:
            with self.assertRaises(priority.PriorityIncomplete):
                queue_wrapper.worker(['python', str(ROOT/'src/generate.py')], None, 'E0_B1_R2_C0_budget3_S0')
            worker.assert_not_called()

    def test_wrapper_runs_priority_with_deadlines_before_study(self):
        with patch.object(queue_wrapper, 'priority_config', self.config), \
             patch.object(priority, 'run_is_complete', return_value=False), \
             patch.object(queue_wrapper, 'ready_for_study') as study, \
             patch.object(queue_wrapper, 'original_worker', return_value=0) as worker:
            result = queue_wrapper.worker(['python', str(ROOT/'src/generate.py')], None, priority.SELECTED[0])
            self.assertEqual(result, 0)
            self.assertEqual(worker.call_args.args[0][1], str(ROOT/'operations/generate_with_timeout.py'))
            study.assert_not_called()

    def test_wrapper_releases_e0_only_after_verified_completion(self):
        with patch.object(queue_wrapper, 'priority_config', self.config), \
             patch.object(priority, 'run_is_complete', return_value=False), \
             patch.object(queue_wrapper, 'priority_verified', False), \
             patch.object(priority, 'priority_completion', return_value=dict(complete=True)), \
             patch.object(queue_wrapper, 'ready_for_study', return_value=False), \
             patch.object(queue_wrapper, 'atomic'), patch.object(queue_wrapper, 'original_worker', return_value=0) as worker:
            self.assertEqual(queue_wrapper.worker(['python', str(ROOT/'src/generate.py')], None, 'E0_B1_R2_C0_budget3_S0'), 0)
            worker.assert_called_once()

    def test_completed_run_is_reused_without_starting_a_worker(self):
        with patch.object(queue_wrapper, 'priority_config', self.config), \
             patch.object(queue_wrapper, 'reused_runs', set()), \
             patch.object(priority, 'run_is_complete', return_value=True), \
             patch.object(queue_wrapper, 'atomic'), patch.object(queue_wrapper, 'original_worker') as worker:
            self.assertEqual(queue_wrapper.worker(['python', str(ROOT/'src/generate.py')], None, priority.SELECTED[0]), 0)
            worker.assert_not_called()


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = priority.policy(ROOT)
        self.run = priority.SELECTED[0]
        self.ready = json.loads((ROOT / 'readiness.json').read_text())
        (self.root / 'readiness.json').write_text(json.dumps(self.ready))
        self.method = configuration(self.run)
        self.fingerprint = fingerprint_for_config(self.method, self.ready)
        self.rows = requests()
        excluded = {run: dict(status='user_skipped', authorized_by='user',
                    exclude_from_main_comparison=True, reason='Fixture screening') for run in priority.SELECTED[1:]}
        (self.root / 'run_controls.json').write_text(json.dumps(dict(excluded_runs=excluded)))
        self.folder = self.root / 'results' / self.run
        (self.folder / 'scores').mkdir(parents=True)
        for row in self.rows:
            record = dict(case_id=row['case_id'], input_ids_sha256=row['input_ids_sha256'],
                          sampling_seed=row['sampling_seed'], run_fingerprint=self.fingerprint,
                          artificial_output_limit=None, input_truncated=False, finish_reason='eos')
            path = self.folder / f"{row['index']:06d}.json"
            path.write_text(json.dumps(record))
            grade = dict(generation_sha256=sha(path), grading_status='graded',
                         case_id=row['case_id'], index=row['index'], dataset=row['dataset'])
            (self.folder / 'scores' / path.name).write_text(json.dumps(grade))

    def tearDown(self):
        self.temp.cleanup()

    def test_all_cases_verified_and_exclusions_are_terminal(self):
        state = priority.priority_completion(self.config, self.root)
        self.assertTrue(state['complete'])
        self.assertEqual(state['configurations'][0]['scored'], 90)

    def test_reuse_checks_real_grades_instead_of_only_a_marker(self):
        self.assertTrue(priority.run_is_complete(self.run, self.root))
        (self.folder / 'scoring_status.json').write_text(json.dumps(dict(complete=True, scored=90)))
        (self.folder / 'scores/000007.json').unlink()
        self.assertFalse(priority.run_is_complete(self.run, self.root))

    def test_reuse_accepts_no_unverified_ordinary_failure(self):
        (self.folder / 'scores/000007.json').unlink()
        folder = self.root / 'failures' / self.run
        folder.mkdir(parents=True)
        (folder / '000007.json').write_text(json.dumps(dict(status='failed')))
        self.assertFalse(priority.run_is_complete(self.run, self.root))

    def test_formal_marker_does_not_hide_a_missing_score(self):
        (self.folder / 'scoring_status.json').write_text(json.dumps(dict(complete=True, scored=90)))
        (self.folder / 'scores/000007.json').unlink()
        state = priority.priority_completion(self.config, self.root)
        self.assertFalse(state['complete'])
        self.assertEqual(state['configurations'][0]['missing'], [7])

    def test_corrupt_grade_hash_is_rejected(self):
        path = self.folder / 'scores/000007.json'
        grade = json.loads(path.read_text()); grade['generation_sha256'] = 'invalid'
        path.write_text(json.dumps(grade))
        with self.assertRaises(ValueError):
            priority.priority_completion(self.config, self.root)

    def test_verified_timeout_counts_but_unknown_failure_does_not(self):
        row = self.rows[7]
        (self.folder / '000007.json').unlink()
        directory = self.root / 'failures' / self.run
        directory.mkdir(parents=True)
        path = directory / '000007.json'
        path.write_text(json.dumps(dict(status='failed', error='fixture')))
        self.assertFalse(priority.priority_completion(self.config, self.root)['complete'])
        record = dict(index=7, case_id=row['case_id'], dataset=row['dataset'],
                      input_tokens=row['input_tokens'], input_ids_sha256=row['input_ids_sha256'],
                      sampling_seed=row['sampling_seed'], generation_config=GENERATION,
                      method=self.method, run_id=self.run, run_fingerprint=self.fingerprint,
                      generated_ids=[], generated_tokens=0, status='timed_out', finish_reason='request_timeout',
                      natural_completion=False, input_truncated=False, artificial_output_limit=None,
                      native_context_length=40960, elapsed_seconds=7200, request_timeout_seconds=7200,
                      timeout_policy_sha256=timeout_policy()['sha256'], excluded_from_successful_results=True)
        path.write_text(json.dumps(record))
        state = priority.priority_completion(self.config, self.root)
        self.assertTrue(state['complete'])
        self.assertEqual(state['configurations'][0]['timeouts'], 1)


if __name__ == '__main__':
    unittest.main()
