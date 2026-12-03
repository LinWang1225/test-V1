"""C3 orchestration overlay; preserve its frozen study manifest and GPU checks."""
import sys
from pathlib import Path
PRIMARY_ROOT = Path(__file__).resolve().parents[1]
STUDY_ROOT = PRIMARY_ROOT.parent / 'c3_stability_20261117'
sys.path.insert(0, str(STUDY_ROOT / 'src'))
import study as frozen
from study import *
from timeout_control import (RequestTimedOut, TIMEOUT_EXIT, install_runner,
                             verify_timeout, timeout_records)
from screening_policy import policy as screening_policy


def timeout_path(arm, index):
    return ROOT / 'failures' / arm / f'{index:06d}.json'


def verify_study_timeout(record, row, arm, manifest):
    method = dict(BASE_CONFIG, representation='study_' + arm)
    verify_timeout(record, row, study_fp(manifest, arm), method)
    if (record.get('run_id') != 'c3_stability/' + arm
            or record.get('study_manifest_fingerprint') != manifest['fingerprint']):
        raise ValueError('Study timeout identity mismatch')


def arm_state(arm, rows, manifest):
    result = frozen.arm_state(arm, rows, manifest)
    paired_timeouts = 0
    timed = timeout_records(ROOT, arm)
    by_index = {r['index']: r for r in rows}
    for _, record in timed:
        verify_study_timeout(record, by_index[record['index']], arm, manifest)
        baseline = read(PRIMARY / 'results/fp16' / f"{record['index']:06d}.json")
        for key in ('index', 'case_id', 'input_tokens', 'input_ids_sha256', 'sampling_seed', 'generation_config'):
            assert record[key] == baseline[key]
        paired_timeouts += baseline['finish_reason'] == 'eos'
    paired = result['paired_cases'] + paired_timeouts
    abnormal = result['paired_caps'] + paired_timeouts
    config = screening_policy(PRIMARY)
    screened = abnormal >= config['prune_at_abnormal_cases']
    accounted = result['generated'] + len(timed)
    result.update(timeout_cases=len(timed), paired_timeouts=paired_timeouts,
                  paired_cases=paired, screen_equivalent_cases=abnormal,
                  paired_cap_rate=result['paired_caps'] / paired if paired else None,
                  screening_rate=abnormal / paired if paired else None,
                  screening_mode=config['screening_mode'], threshold_cases=config['prune_at_abnormal_cases'],
                  accounted_cases=accounted,
                  status='screened_out' if screened else 'complete_with_timeouts' if accounted == len(rows) and timed
                         else 'complete' if accounted == len(rows) else 'pending',
                  complete=not screened and not timed and accounted == len(rows),
                  quality_complete=not timed and accounted == len(rows))
    return result


def run():
    import numpy as np
    manifest = check_manifest()
    assert read(ROOT / 'cpu_validation.json')['manifest_fingerprint'] == manifest['fingerprint']
    rows = requests()[:30]
    for index, entry in manifest['reuse_raw'].items():
        destination = ROOT / 'results/raw' / f'{int(index):06d}.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            assert sha(Path(entry['path'])) == entry['sha256']
            temporary = destination.with_suffix('.tmp')
            shutil.copyfile(entry['path'], temporary)
            os.replace(temporary, destination)
    states = [arm_state(a, rows, manifest) for a in ARMS]
    if all(s['status'] != 'pending' for s in states):
        atomic(ROOT / 'generation_status.json', dict(stage='finished', arms=states))
        return
    from common import gpu_lock
    lock = gpu_lock()
    import assets
    original_loader = assets.load_assets
    def loader(identity, layer, controller, representation='S0', device='cuda'):
        loaded = original_loader(identity, layer, controller, 'S0', device)
        if representation.startswith('study_'):
            assert identity == IDENTITY and controller == 'C3'
            arm = representation[len('study_'):]
            import torch
            with np.load(ROOT / 'assets' / f'layer{layer:02}.npz') as archive:
                cv = archive['mse' if arm == 'endpoint_mse' else arm]
                for side in range(2):
                    loaded[side]['curve'] = torch.tensor(cv[side], device=device, dtype=torch.float32)
        return loaded
    assets.load_assets = loader
    import graph_runner
    graph_runner.status = live
    install_runner()
    runner = graph_runner.Runner()
    def configure(arm):
        runner.configure(**dict(BASE_CONFIG, representation='study_' + arm), diagnostics=True)
    try:
        # Each fresh process validates the new loader and every intervention on GPU.
        gate = []
        for arm in ('raw', 'endpoint_mse', 'ess_k', 'ess_kv', 'constant_kv'):
            configure(arm)
            result = runner.generate(rows[0], validation_max_tokens=4, probe_positions=(1,))
            assert len(result['diagnostics']) == 36 and set(result['decode_graph_modes']) == {'FULL'}
            if arm in ('raw', 'endpoint_mse'):
                baseline_arm = 'E0_B0_R3_C3_budget3_S0' if arm == 'raw' else 'E0_B0_R3_C1_budget3_S0'
                reference = read(PRIMARY / 'results' / baseline_arm / '000000.json')
                assert result['generated_ids'] == reference['generated_ids'][:4]
            else:
                again = runner.generate(rows[0], validation_max_tokens=4, probe_positions=(1,))
                assert again['generated_ids'] == result['generated_ids']
                assert [v['hist'] for v in result['layer_dispatch'].values()] == [v['hist'] for v in again['layer_dispatch'].values()]
            gate.append(dict(arm=arm, layers=36, full_graph=True, deterministic=True))
        atomic(ROOT / 'gpu_validation.json', dict(passed=True, manifest_fingerprint=manifest['fingerprint'], checks=gate))
        for arm in ARMS:
            state = arm_state(arm, rows, manifest)
            if state['status'] != 'pending':
                continue
            configure(arm)
            for row in rows:
                path = ROOT / 'results' / arm / f"{row['index']:06d}.json"
                if path.exists() or timeout_path(arm, row['index']).exists():
                    continue
                live('request_active', arm=arm, case_id=row['case_id'], index=row['index'])
                atomic(ROOT / 'checkpoint.json', dict(arm=arm, index=row['index'], state='request_active'))
                try:
                    result = runner.generate(row)
                except RequestTimedOut as error:
                    record = dict(error.record, run_id='c3_stability/' + arm,
                                  run_fingerprint=study_fp(manifest, arm),
                                  study_manifest_fingerprint=manifest['fingerprint'])
                    verify_study_timeout(record, row, arm, manifest)
                    atomic(timeout_path(arm, row['index']), record)
                    atomic(ROOT / 'checkpoint.json', dict(arm=arm, index=row['index'], state='request_timed_out'))
                    atomic(ROOT / 'generation_status.json', dict(stage='timeout_restart', active_arm=arm,
                           arms=[arm_state(a, rows, manifest) for a in ARMS]))
                    live('request_timed_out', arm=arm, case_id=row['case_id'],
                         elapsed_seconds=record['elapsed_seconds'], request_timeout_seconds=7200)
                    return TIMEOUT_EXIT
                result.update(run_id='c3_stability/' + arm, run_fingerprint=study_fp(manifest, arm),
                              study_manifest_fingerprint=manifest['fingerprint'])
                atomic(path, result)
                verify(result, row, arm, manifest, path)
                atomic(ROOT / 'checkpoint.json', dict(arm=arm, index=row['index'], state='request_complete'))
                state = arm_state(arm, rows, manifest)
                atomic(ROOT / 'generation_status.json', dict(stage='running', active_arm=arm,
                       arms=[arm_state(a, rows, manifest) for a in ARMS]))
                if state['status'] != 'pending':
                    break
        atomic(ROOT / 'generation_status.json', dict(stage='finished', arms=[arm_state(a, rows, manifest) for a in ARMS]))
    finally:
        runner.close()
        lock.close()



if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        sys.exit(run() or 0)
    if sys.argv[1:] == ['score']:
        # Score only original successful records; append explicit timeout coverage.
        frozen.score()
        report = read(ROOT / 'report.json')
        report['timeout_policy'] = '120-minute execution deadline; unscored partial outputs remain in failures/'
        report['states'] = [arm_state(a, requests()[:30], read(ROOT / 'manifest.json')) for a in ARMS]
        atomic(ROOT / 'report.json', report)
    else:
        raise SystemExit('Expected run or score')
