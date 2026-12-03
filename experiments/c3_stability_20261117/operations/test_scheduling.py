"""Exercise boundary decisions without touching live services or queue state."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

STUDY = Path(__file__).resolve().parents[1]
PRIMARY = STUDY.parents[1] / 'experiments/factorial_e2e90_20261110'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Scheduling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.wrapper = module('study_queue_test', PRIMARY / 'operations/run_queue_with_studies.py')
        self.wrapper.ROOT = self.base / 'primary'
        self.wrapper.STUDY = self.base / 'study'
        self.write(self.wrapper.STUDY / 'schedule.json', dict(enabled=True, after_configuration='anchor'))
        self.write(self.wrapper.ROOT / 'run_controls.json', dict(excluded_runs={}))
        self.write(self.wrapper.ROOT / 'operations/queue_scope_policy.json',
                   dict(authorized_by='user', defer_budget2=True))

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_wait_for_anchor_and_score(self):
        self.assertFalse(self.wrapper.ready_for_study('anchor'))
        self.assertFalse(self.wrapper.ready_for_study('next'))
        self.write(self.wrapper.ROOT / 'results/anchor/scoring_status.json', dict(complete=False))
        self.assertFalse(self.wrapper.ready_for_study('next'))
        self.write(self.wrapper.ROOT / 'results/anchor/scoring_status.json', dict(complete=True))
        self.assertTrue(self.wrapper.ready_for_study('next'))
        self.assertFalse(self.wrapper.ready_for_study('anchor'))

    def test_pruning_and_restart(self):
        self.write(self.wrapper.ROOT / 'run_controls.json', dict(excluded_runs={'anchor': {}}))
        self.assertTrue(self.wrapper.ready_for_study('next'))
        self.write(self.wrapper.STUDY / 'queue_state.json', dict(stage='running'))
        self.assertTrue(self.wrapper.ready_for_study('next'))
        for state in ('finished', 'failed'):
            self.write(self.wrapper.STUDY / 'queue_state.json', dict(stage=state))
            self.assertFalse(self.wrapper.ready_for_study('next'))

    def test_only_generation_boundaries_invoke_study(self):
        events = []
        self.wrapper.ready_for_study = lambda run: True
        self.wrapper.execute_study = lambda run: events.append(('study', run))
        self.wrapper.original_worker = lambda cmd, log, run: events.append(('worker', run)) or 0
        self.wrapper.worker(['python', str(self.wrapper.ROOT / 'src/score.py')], None, 'next')
        self.assertEqual(events, [('worker', 'next')])
        events.clear()
        self.wrapper.worker(['python', str(self.wrapper.ROOT / 'src/generate.py')], None, 'next')
        self.assertEqual(events, [('study', 'next'), ('worker', 'next')])

    def test_budget2_hold_overrides_explicit_extension_request(self):
        self.assertEqual(self.wrapper.effective_through('extension', self.wrapper.ROOT), 'primary')
        self.assertEqual(self.wrapper.effective_through('primary', self.wrapper.ROOT), 'primary')

    def test_queue_main_passes_primary_to_frozen_scheduler(self):
        with patch.object(sys, 'argv', ['queue', '--through', 'extension']), \
             patch.object(self.wrapper, 'install_completion'), \
             patch.object(self.wrapper.run_queue, 'run_worker'), \
             patch.object(self.wrapper.run_queue, 'main') as scheduler:
            self.wrapper.main()
            self.assertEqual(sys.argv[1:], ['--through', 'primary'])
            scheduler.assert_called_once()
            state = json.loads((self.wrapper.ROOT / 'operations/queue_scope_status.json').read_text())
            self.assertTrue(state['budget2_deferred'])

    def test_budget2_is_reported_as_deferred_without_elimination(self):
        table = module('scope_table_test', PRIMARY / 'reports/build_quality_big_table.py')
        plan = dict(run_id='example_budget2', cohort='主实验', phase='extension', expected=90)
        with patch.object(table, 'PRIMARY', self.wrapper.ROOT):
            state = table.state_for(plan, [], {}, {}, {})
        self.assertEqual(state['state'], '暂缓运行')
        self.assertEqual(state['excluded'], '否')
        self.assertEqual(json.loads((self.wrapper.ROOT / 'run_controls.json').read_text())['excluded_runs'], {})

    def test_zombie_worker_does_not_block_handoff(self):
        import os
        handoff = module('handoff_test', STUDY / 'operations/handoff_at_boundary.py')
        child = subprocess.Popen([sys.executable, '-c', 'pass'])
        try:
            for _ in range(100):
                path = Path(f'/proc/{child.pid}/status')
                if path.exists() and '\nState:\tZ' in path.read_text():
                    break
                time.sleep(.01)
            self.assertNotIn(child.pid, handoff.children(os.getpid()))
        finally:
            child.wait()


if __name__ == '__main__':
    unittest.main()
