"""CPU-only snapshot of context caps, repeated output, and saved attention probes.

Reads completed atomic generations only; never changes the queue or runs inference.
"""
import collections
import csv
import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ('K_mse', 'V_mse', 'score_rmse', 'softmax_mean_l1', 'attention_output_rmse')


def read(path):
    return json.loads(path.read_text())


def repetition(ids):
    grams = collections.Counter(tuple(ids[i:i + 16]) for i in range(len(ids) - 15))
    return dict(duplicate_16gram_fraction=1 - len(grams) / max(1, sum(grams.values())),
                most_common_16gram_count=max(grams.values(), default=0))


def summarize(rows):
    caps = [r for r in rows if r['capped']]
    paired = [r for r in rows if r['paired_fp16_eos']]
    return dict(n=len(rows), caps=len(caps),
                paired_n=len(paired), paired_caps=sum(r['capped'] for r in paired),
                paired_cap_rate=sum(r['capped'] for r in paired) / len(paired) if paired else None,
                caps_before_thinking_end=sum(not r['thinking_complete'] for r in caps),
                caps_after_thinking_end=sum(r['thinking_complete'] for r in caps),
                caps_with_tail_duplicate_16grams_ge_80pct=sum(r['tail_duplicate_16gram_fraction'] >= .8 for r in caps),
                mean_output_tokens=sum(r['generated_tokens'] for r in rows) / len(rows) if rows else None,
                mean_baseline_output_tokens=sum(r['fp16_generated_tokens'] for r in rows) / len(rows) if rows else None,
                scored_n=sum(r['score'] is not None for r in rows),
                cap_scored_n=sum(r['score'] is not None for r in caps),
                cap_score_sum=sum(r['score'] or 0 for r in caps),
                datasets=dict(collections.Counter(r['dataset'] for r in rows)))


def main():
    now = datetime.datetime.now().astimezone()
    # Freeze paths before reading, so the live worker cannot change denominators.
    paths = [(d.name, f) for d in sorted((ROOT / 'results').iterdir()) if d.is_dir()
             for f in sorted(d.glob('[0-9]*.json'))]
    baseline = {f.name: read(f) for run, f in paths if run == 'fp16'}
    controls = read(ROOT / 'run_controls.json')['excluded_runs']
    with (ROOT / 'run_matrix.csv').open() as stream:
        plans = {r['run_id']: r for r in csv.DictReader(stream)}
    spec = importlib.util.spec_from_file_location('cap_guard_readonly', ROOT / 'operations/context_limit_guard.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    records = []
    probe_sums = collections.defaultdict(lambda: collections.defaultdict(float))
    probe_counts = collections.Counter()
    probe_comparisons = collections.defaultdict(lambda: collections.defaultdict(float))
    for run, path in paths:
        blob = path.read_bytes()
        r = json.loads(blob)
        b = baseline[path.name]
        capped = r['finish_reason'] == 'native_context_limit'
        assert r['generated_tokens'] == len(r['generated_ids'])
        assert r['input_truncated'] is False and r['artificial_output_limit'] is None
        if capped:
            assert r['input_tokens'] + r['generated_tokens'] == r['native_context_length'] == 40960
        keys = ('index', 'case_id', 'input_tokens', 'input_ids_sha256', 'sampling_seed', 'generation_config')
        assert all(r[k] == b[k] for k in keys)
        paired = guard.is_paired_sample(r, b, plans[run]) if run != 'fp16' else False
        if run != 'fp16':
            assert paired == (b['finish_reason'] == 'eos')
        checksum = hashlib.sha256(blob).hexdigest()
        score = None
        for score_path in (path.parent / 'scores' / path.name,
                           ROOT / 'reports/supplemental_scores' / run / path.name):
            if score_path.exists():
                s = read(score_path)
                assert s['generation_sha256'] == checksum
                score = s['score']
                break
        rep = repetition(r['generated_ids'])
        tail_rep = repetition(r['generated_ids'][-2048:])
        a = r.get('aggregate') or {}
        hist = a.get('depth_element_counts')
        fractions = [[x / sum(side) for x in side] for side in hist] if hist else None
        row = dict(run_id=run, index=r['index'], case_id=r['case_id'], dataset=r['dataset'],
                   generation_file=str(path.relative_to(ROOT)), generation_sha256=checksum,
                   input_tokens=r['input_tokens'], generated_tokens=r['generated_tokens'],
                   fp16_generated_tokens=b['generated_tokens'], fp16_finish_reason=b['finish_reason'],
                   capped=capped, paired_fp16_eos=paired, thinking_complete=r['thinking_complete'],
                   thinking_tokens=r['thinking_tokens'], final_tokens=r['final_tokens'], score=score,
                   **rep, tail_duplicate_16gram_fraction=tail_rep['duplicate_16gram_fraction'],
                   mean_bits=a.get('K_V_mean_bits'), depth_fractions=fractions)
        if capped:
            row.update(output_head=r['raw_text'][:180], output_tail=r['raw_text'][-400:])
        records.append(row)
        # These are local references on each run's own compressed trajectory,
        # not distance to the independent FP16 generation trajectory.
        for probe in r.get('diagnostics', []):
            depths = {str(v['depth']): v for v in probe['rows']}
            panel = 'first9' if r['index'] < 9 else 'rest'
            for depth, values in depths.items():
                key = (run, panel, depth)
                probe_counts[key] += 1
                for metric in METRICS:
                    probe_sums[key][metric] += values[metric]
            key = (run, panel)
            for depth in ('dynamic', '3', '4'):
                probe_comparisons[key][depth] += depths[depth]['attention_output_rmse'] ** 2
    output = ROOT / 'reports' / ('context_limit_analysis_' + now.strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    groups = collections.defaultdict(list)
    for row in records:
        groups[row['run_id']].append(row)
    runs = []
    for run, rows in groups.items():
        runs.append(dict(run_id=run, excluded=run in controls,
                         exclusion_reason=controls.get(run, {}).get('reason'),
                         all=summarize(rows), first9=summarize([r for r in rows if r['index'] < 9]),
                         first10=summarize([r for r in rows if r['index'] < 10]),
                         humaneval=summarize([r for r in rows if r['dataset'] == 'humaneval'])))
    probe_reports = []
    for (run, panel), sums in sorted(probe_comparisons.items()):
        report = dict(run_id=run, panel=panel,
                      dynamic_to_uniform3_attention_output_rms_ratio=math.sqrt(sums['dynamic'] / sums['3']),
                      dynamic_to_full4_attention_output_rms_ratio=math.sqrt(sums['dynamic'] / sums['4']))
        report['depth_means'] = {depth: dict(n=probe_counts[(run, panel, depth)],
                                           **{m: v / probe_counts[(run, panel, depth)]
                                              for m, v in probe_sums[(run, panel, depth)].items()})
                                 for depth in ('dynamic', '3', '4')}
        probe_reports.append(report)
    quantized = [r for r in records if r['run_id'] != 'fp16']
    report = dict(snapshot_at=now.isoformat(timespec='seconds'),
                  queue=read(ROOT / 'queue_status.json'), live_status=read(ROOT / 'status.json'),
                  source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  definitions=dict(paired='Uses existing guard.is_paired_sample, including matching generation identity and FP16 EOS.',
                                   duplicate_16gram_fraction='1 - distinct sliding 16-token windows / total sliding 16-token windows; tail uses last 2048 tokens.',
                                   attention_probe='Four early decode probes (1,8,32,64), 36 layers, on own compressed trajectory; no late-loop probes.',
                                   panel='first9/first10 are the same frozen indices, all HumanEval.',
                                   limitations='Partial, ordered, early-pruned samples; not full benchmark estimates. No new inference or grading.'),
                  snapshot_generations=len(records), quantized_totals=summarize(quantized),
                  runs=runs, probes=probe_reports, capped_records=[r for r in records if r['capped']])
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    fields = [k for k in records[0] if k not in ('output_head', 'output_tail')]
    with (output / 'per_case.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    print('OUTPUT', output)
    print('TOTAL', json.dumps(report['quantized_totals'], ensure_ascii=False))
    for r in runs:
        print(r['run_id'], 'ALL', json.dumps(r['all'], ensure_ascii=False),
              'FIRST9', json.dumps(r['first9'], ensure_ascii=False))
    print('FIRST9 PROBES')
    for r in probe_reports:
        if r['panel'] == 'first9':
            print(json.dumps(r, ensure_ascii=False))


if __name__ == '__main__':
    main()
