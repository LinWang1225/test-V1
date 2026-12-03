"""Snapshot existing generations and report official quality without touching the queue."""
import collections
import csv
import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from common import LEGACY, atomic, requests, sha
from generate import configuration
from phase_order import matrix
from quality_io import fingerprint_for_config, load_scorers, verify_result
sys.path.insert(0, str(ROOT / 'operations'))
from timeout_control import timeout_records
from screening_policy import policy as screening_policy


def summarize(rows):
    datasets = collections.defaultdict(list)
    for r in rows:
        datasets[r['dataset']].append(r)
    by_dataset = {
        k: dict(n=len(v), score_sum=sum(r['score'] for r in v),
                score_percent=100 * sum(r['score'] for r in v) / len(v),
                context_limit_cases=sum(r['capped'] for r in v))
        for k, v in sorted(datasets.items())
    }
    lb = [r for r in rows if r['dataset'] not in ('humaneval', 'math500')]
    lb_tasks = [v['score_percent'] for k, v in by_dataset.items()
                if k not in ('humaneval', 'math500')]
    total = sum(r['score'] for r in rows)
    he = by_dataset.get('humaneval', {})
    math = by_dataset.get('math500', {})
    macro = sum(lb_tasks) / len(lb_tasks) if lb_tasks else None
    aggregate = dict(n=len(rows), context_limit_cases=sum(r['capped'] for r in rows),
                     total_score=total, mean_quality_percent=100 * total / len(rows) if rows else None,
                     humaneval=he, math500=math,
                     longbench=dict(n=len(lb), observed_subtasks=len(lb_tasks),
                                    macro_percent=macro,
                                    micro_percent=100 * sum(r['score'] for r in lb) / len(lb) if lb else None),
                     datasets=by_dataset)
    aggregate['three_dataset_macro_percent'] = (
        (he['score_percent'] + math['score_percent'] + macro) / 3
        if he and math and macro is not None else None)
    return aggregate


def main():
    cutoff = datetime.datetime.now().astimezone()
    output = ROOT / 'reports' / ('quality_summary_' + cutoff.strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    ready = json.loads((ROOT / 'readiness.json').read_text())
    assert ready['passed']
    assert sha(LEGACY / 'src/score.py') == ready['external_files'][str(LEGACY / 'src/score.py')]
    inputs = {r['index']: r for r in requests()}
    gold = {r['index']: r for r in map(json.loads, (ROOT / 'inputs/cases.jsonl').read_text().splitlines())}
    controls = json.loads((ROOT / 'run_controls.json').read_text())['excluded_runs']
    snapshot = []
    # Capture paths first so a running worker's later outputs cannot change denominators.
    paths = [(d.name, f) for d in sorted((ROOT / 'results').iterdir()) if d.is_dir()
             for f in sorted(d.glob('[0-9]*.json'))]
    scorers = None
    extra_count = 0
    for run, path in paths:
        data = path.read_bytes()
        record = json.loads(data)
        fingerprint = fingerprint_for_config(configuration(run), ready)
        verify_result(record, inputs[record['index']], fingerprint)
        checksum = hashlib.sha256(data).hexdigest()
        formal_score = path.parent / 'scores' / path.name
        cached_score = ROOT / 'reports' / 'supplemental_scores' / run / path.name
        score_path = formal_score if formal_score.exists() else cached_score
        if score_path.exists():
            score = json.loads(score_path.read_text())
            assert score['generation_sha256'] == checksum, score_path
        else:
            if scorers is None:
                scorers = load_scorers()
            case = gold[record['index']]
            if record['dataset'] == 'humaneval':
                grade = scorers.human_score(record['text'], case['source_row'])
            elif record['dataset'] == 'math500':
                grade = scorers.math_score(record['text'], case['source_row'])
            else:
                grade = scorers.longbench_score(record['text'], case['source_row'], record['dataset'])
            score = dict(case_id=record['case_id'], index=record['index'], dataset=record['dataset'],
                         generation_sha256=checksum, **grade)
            atomic(cached_score, score)
            extra_count += 1
            print('supplemental_grade', run, record['case_id'], grade['score'], flush=True)
        assert score['grading_status'] == 'graded'
        assert (score['case_id'], score['dataset'], score['index']) == (
            record['case_id'], record['dataset'], record['index'])
        assert 0 <= score['score'] <= 1
        capped = record['finish_reason'] == 'native_context_limit'
        if capped:
            assert record['input_tokens'] + record['generated_tokens'] == record['native_context_length'] == 40960
        snapshot.append(dict(run_id=run, index=record['index'], case_id=record['case_id'],
                             dataset=record['dataset'], score=score['score'], capped=capped,
                             finish_reason=record['finish_reason'], generated_tokens=record['generated_tokens'],
                             generation_file=str(path.relative_to(ROOT)), generation_sha256=checksum,
                             score_file=str(score_path.relative_to(ROOT))))
    groups = collections.defaultdict(list)
    for row in snapshot:
        groups[row['run_id']].append(row)
    full = [run for run, rows in groups.items() if len(rows) == 90 and run not in controls]
    baseline = {r['case_id']: r for r in groups['fp16']}
    common = set.intersection(*[{r['case_id'] for r in groups[run] if not r['capped']} for run in full])
    configurations = []
    for run, rows in groups.items():
        no_cap = [r for r in rows if not r['capped']]
        paired = [r for r in no_cap if not baseline[r['case_id']]['capped']]
        configurations.append(dict(
            run_id=run, complete=len(rows) == 90, excluded=run in controls,
            timeout_cases=len(timeout_records(ROOT, run)),
            exclusion_reason=controls.get(run, {}).get('reason'),
            all=summarize(rows), no_self_cap=summarize(no_cap),
            fp16_same_cases=summarize([baseline[r['case_id']] for r in rows]),
            paired_no_cap=summarize(paired),
            fp16_paired_no_cap=summarize([baseline[r['case_id']] for r in paired]),
            common_no_cap=summarize([r for r in rows if r['case_id'] in common]) if run in full else None))
    timeout_counts = {row['run_id']: len(timeout_records(ROOT, row['run_id'])) for row in matrix()}
    report = dict(snapshot_at=cutoff.isoformat(timespec='seconds'),
                  screening_policy=screening_policy(ROOT),
                  definitions=dict(total_score='Sum of per-case official scores in [0,1]; maximum equals n.',
                                   mean_quality_percent='100 * total_score / n; each case has equal weight.',
                                   longbench_macro='Equal weight to observed LongBench subtasks, each averaged over its cases.',
                                   three_dataset_macro='Equal weight to HumanEval accuracy, MATH accuracy, and LongBench subtask macro.',
                                   no_self_cap='Exclude only this configuration\'s native_context_limit cases; denominators differ by configuration.',
                                   common_no_cap='Same case IDs, excluding the union of caps across all five fully completed configurations.',
                                   partial_results='Partial and excluded configurations are descriptive only; they are not full 90-case estimates.'),
                  snapshot_generations=len(snapshot), supplemental_grades_added=extra_count,
                  complete_configurations=full, common_no_cap_case_ids=sorted(common),
                  timeout_cases_by_run={run: count for run, count in timeout_counts.items() if count},
                  timeout_definition='Execution stopped at 7200 seconds; unscored durable failures count only toward screening and scheduling coverage.',
                  configurations=configurations)
    atomic(output / 'summary.json', report)
    with (output / 'per_case.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(snapshot[0]))
        writer.writeheader(); writer.writerows(snapshot)
    aggregates = []
    details = []
    for c in configurations:
        for variant in ('all', 'no_self_cap', 'common_no_cap', 'paired_no_cap', 'fp16_same_cases', 'fp16_paired_no_cap'):
            s = c[variant]
            if s is None:
                continue
            aggregates.append(dict(run_id=c['run_id'], complete=c['complete'], excluded=c['excluded'],
                                   variant=variant, n=s['n'], context_limit_cases=s['context_limit_cases'],
                                   total_score=s['total_score'], mean_quality_percent=s['mean_quality_percent'],
                                   three_dataset_macro_percent=s['three_dataset_macro_percent'],
                                   humaneval_n=s['humaneval'].get('n',0), humaneval_correct=s['humaneval'].get('score_sum'),
                                   humaneval_accuracy_percent=s['humaneval'].get('score_percent'),
                                   math_n=s['math500'].get('n',0), math_correct=s['math500'].get('score_sum'),
                                   math_accuracy_percent=s['math500'].get('score_percent'),
                                   longbench_n=s['longbench']['n'], longbench_subtasks=s['longbench']['observed_subtasks'],
                                   longbench_macro_percent=s['longbench']['macro_percent'],
                                   longbench_micro_percent=s['longbench']['micro_percent']))
            for task, v in s['datasets'].items():
                details.append(dict(run_id=c['run_id'], variant=variant, dataset=task, **v))
    for name, rows in [('combinations.csv',aggregates), ('datasets.csv',details)]:
        with (output / name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    def fmt(value):
        if value is None: return '—'
        return f'{value:.2f}' if isinstance(value,float) else str(value)
    def table(rows):
        fields=list(rows[0])
        return '<table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(r[k]))+'</td>' for k in fields)+'</tr>' for r in rows)+'</tbody></table>'
    view=[]
    for r in aggregates:
        if r['variant'] in ('all','no_self_cap','common_no_cap'):
            view.append({k:r[k] for k in ('run_id','complete','excluded','variant','n','context_limit_cases','total_score','mean_quality_percent','three_dataset_macro_percent','humaneval_n','humaneval_correct','humaneval_accuracy_percent','math_n','math_correct','math_accuracy_percent','longbench_n','longbench_macro_percent')})
    document='<html lang="zh-CN"><meta charset="utf-8"><title>90题实验质量汇总</title><style>body{font-family:system-ui;margin:32px}table{border-collapse:collapse;margin:24px 0;font-size:13px}th,td{padding:8px;border:1px solid #ccc;text-align:right}th{background:#eef2f6;position:sticky;top:0}td:first-child{text-align:left}</style><h1>90题实验质量汇总</h1><p>'+html.escape(report['snapshot_at'])+'</p><p>总分为逐题[0,1]得分之和，平均质量=总分/题数×100。LongBench宏平均按子任务等权。no_self_cap仅排除本组合触顶题，common_no_cap为完整组合共同未触顶题集。部分结果不代表90题成绩。</p>'+table(view)+'<h2>各数据集/子任务</h2>'+table(details)+'</html>'
    (output/'report.html').write_text(document)
    print('OUTPUT',output,flush=True)
    print(json.dumps(dict(snapshot_at=report['snapshot_at'],n=len(snapshot),extra_grades=extra_count,common_no_cap_n=len(common)),ensure_ascii=False))
    for c in configurations:
        print(json.dumps({k:v for k,v in c.items() if k not in ('exclusion_reason','fp16_same_cases','paired_no_cap','fp16_paired_no_cap')},ensure_ascii=False))


if __name__ == '__main__':
    main()
