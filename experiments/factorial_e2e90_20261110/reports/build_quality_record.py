"""Build readable, spreadsheet-ready quality tables from verified snapshots.

Primary missing scores are supplied by summarize_quality.py. This script grades
completed study outputs only, without invoking study.report or changing live status.
"""
import argparse
import collections
import csv
import datetime
import html
import importlib.util
import json
from pathlib import Path
import sys

PRIMARY = Path(__file__).resolve().parents[1]
REPO = PRIMARY.parents[1]
STUDY = REPO / 'experiments/c3_stability_20261117'
sys.path.insert(0, str(PRIMARY / 'src'))
from common import atomic, sha, requests
from quality_io import load_scorers
sys.path.insert(0, str(PRIMARY / 'operations'))
from timeout_control import timeout_records
from screening_policy import policy as screening_policy


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    datasets = collections.defaultdict(list)
    for r in rows:
        datasets[r['dataset']].append(r)
    detail = {name: dict(n=len(rs), correct_or_score_sum=sum(r['score'] for r in rs),
                        percent=100 * sum(r['score'] for r in rs) / len(rs))
              for name, rs in datasets.items()}
    he, math = detail.get('humaneval'), detail.get('math500')
    lb = [v for name, v in detail.items() if name not in ('humaneval', 'math500')]
    lb_rows = [r for r in rows if r['dataset'] not in ('humaneval', 'math500')]
    lb_macro = sum(v['percent'] for v in lb) / len(lb) if lb else None
    return dict(n=len(rows), humaneval=he, math500=math, datasets=detail,
                longbench_n=len(lb_rows), longbench_tasks=len(lb), longbench_macro=lb_macro,
                longbench_micro=100 * sum(r['score'] for r in lb_rows) / len(lb_rows) if lb_rows else None,
                mean_quality=100 * sum(r['score'] for r in rows) / len(rows) if rows else None,
                family_macro=(he['percent'] + math['percent'] + lb_macro) / 3 if he and math and lb else None,
                caps=sum(r['capped'] for r in rows),
                mean_output_tokens=sum(r['generated_tokens'] for r in rows) / len(rows) if rows else None)


def summary_row(run, cohort, state, rows):
    s = summarize(rows)
    he, math = s['humaneval'], s['math500']
    root = STUDY if run.startswith('study/') else PRIMARY
    timed = timeout_records(root, run.split('/')[1] if run.startswith('study/') else run)
    return dict(方法=run, 实验=cohort, 状态=state, 已评分题数=s['n'], 超时中止题数=len(timed),
                HumanEval题数=he['n'] if he else 0,
                HumanEval正确数=he['correct_or_score_sum'] if he else None,
                HumanEval准确率=he['percent'] if he else None,
                MATH题数=math['n'] if math else 0,
                MATH正确数=math['correct_or_score_sum'] if math else None,
                MATH准确率=math['percent'] if math else None,
                LongBench题数=s['longbench_n'], LongBench子任务数=s['longbench_tasks'],
                LongBench宏平均=s['longbench_macro'], LongBench逐题平均=s['longbench_micro'],
                平均质量_逐题=s['mean_quality'], 三类数据集宏平均=s['family_macro'],
                触顶题数=s['caps'], 平均输出token=s['mean_output_tokens'])


def table(rows):
    if not rows:
        return '<p>暂无完成结果。</p>'
    fields = list(rows[0])
    def fmt(v):
        if v is None:
            return '—'
        return f'{v:.2f}' if isinstance(v, float) else str(v)
    return '<table><thead><tr>' + ''.join('<th>' + html.escape(k) + '</th>' for k in fields) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + html.escape(fmt(r[k])) + '</td>' for k in fields) + '</tr>' for r in rows) + '</tbody></table>'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--primary-report', type=Path, required=True)
    args = parser.parse_args()
    base = read(args.primary_report)
    snapshot = datetime.datetime.now().astimezone()
    output = PRIMARY / 'reports' / ('quality_record_' + snapshot.strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    # Freeze study paths before any scoring, so a live worker cannot grow the panel.
    paths = [(folder.name, path) for folder in sorted((STUDY / 'results').glob('*'))
             if folder.is_dir() for path in sorted(folder.glob('[0-9]*.json'))]
    rows = []
    with (args.primary_report.parent / 'per_case.csv').open() as stream:
        for r in csv.DictReader(stream):
            rows.append(dict(cohort='主实验', run_id=r['run_id'], index=int(r['index']),
                             case_id=r['case_id'], dataset=r['dataset'], score=float(r['score']),
                             capped=r['capped'] == 'True', generated_tokens=int(r['generated_tokens']),
                             generation_file=str(PRIMARY / r['generation_file']),
                             generation_sha256=r['generation_sha256'], score_file=str(PRIMARY / r['score_file'])))
    spec = importlib.util.spec_from_file_location('c3_study_for_scoring', STUDY / 'src/study.py')
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    manifest = study.check_manifest(role='score')
    input_rows = {r['index']: r for r in requests()}
    gold = {r['index']: r for r in map(json.loads, (PRIMARY / 'inputs/cases.jsonl').read_text().splitlines())}
    scorers = None
    new_scores = 0
    for arm, path in paths:
        r = read(path)
        study.verify(r, input_rows[r['index']], arm, manifest, path)
        checksum = sha(path)
        destination = path.parent / 'scores' / path.name
        candidates = [destination]
        reuse = manifest['reuse_raw'].get(str(r['index'])) if arm == 'raw' else None
        if reuse:
            source = Path(reuse['path'])
            candidates.extend([source.parent / 'scores' / source.name,
                               PRIMARY / 'reports/supplemental_scores' / source.parent.name / source.name])
        grade = None
        for candidate in candidates:
            if candidate.exists():
                grade = read(candidate)
                assert grade['generation_sha256'] == checksum
                break
        if grade is None:
            if scorers is None:
                scorers = load_scorers()
            result = scorers.human_score(r['text'], gold[r['index']]['source_row'])
            grade = dict(case_id=r['case_id'], index=r['index'], dataset=r['dataset'],
                         generation_sha256=checksum, **result)
            new_scores += 1
            print('study_grade', arm, r['case_id'], grade['score'], flush=True)
        assert grade['grading_status'] == 'graded' and grade['score'] in (0, 1)
        assert (grade['case_id'], grade['index'], grade['dataset']) == (r['case_id'], r['index'], r['dataset'])
        if not destination.exists():
            atomic(destination, grade)
        rows.append(dict(cohort='C3验证', run_id='study/' + arm, index=r['index'], case_id=r['case_id'],
                         dataset=r['dataset'], score=grade['score'],
                         capped=r['finish_reason'] == 'native_context_limit', generated_tokens=r['generated_tokens'],
                         generation_file=str(path), generation_sha256=checksum, score_file=str(destination)))
    grouped = collections.defaultdict(list)
    for r in rows:
        grouped[r['run_id']].append(r)
    configs = {c['run_id']: c for c in base['configurations']}
    study_state = {s['arm']: s for s in read(STUDY / 'generation_status.json')['arms']}
    aggregates = []
    details = []
    for run, rs in grouped.items():
        if run.startswith('study/'):
            state = study_state[run.split('/')[1]]['status']
            state = {'complete': '30题完成', 'complete_with_timeouts': '预算内处理完毕，含超时缺失',
                     'screened_out': '提前淘汰，部分结果', 'pending': '进行中，部分结果'}[state]
            cohort = 'C3验证'
        else:
            c = configs[run]
            state = '90题完成' if c['complete'] and not c['excluded'] else '已排除，部分结果' if c['excluded'] else '进行中，部分结果'
            cohort = '主实验'
        aggregates.append(summary_row(run, cohort, state, rs))
        for dataset, result in sorted(summarize(rs)['datasets'].items()):
            details.append(dict(方法=run, 实验=cohort, 状态=state, 数据集=dataset,
                                指标='pass@1' if dataset == 'humaneval' else '答案准确率' if dataset == 'math500' else 'LongBench官方任务分',
                                题数=result['n'], 正确数或得分之和=result['correct_or_score_sum'],
                                准确率或质量分=result['percent']))
    aggregates.sort(key=lambda r: (r['实验'] != '主实验', r['状态'] != '90题完成', r['方法'] != 'fp16', r['方法']))
    complete = [r for r in aggregates if r['状态'] == '90题完成']
    partial = [r for r in aggregates if r['实验'] == '主实验' and r['状态'] != '90题完成']
    intervention = [r for r in aggregates if r['实验'] == 'C3验证']
    # Verify the derived summary against the primary report rather than trusting display formatting.
    for r in aggregates:
        if r['实验'] == '主实验':
            expected = configs[r['方法']]['all']
            assert r['已评分题数'] == expected['n']
            assert abs(r['平均质量_逐题'] - expected['mean_quality_percent']) < 1e-9
    matched = []
    raw_indices = {r['index'] for r in grouped['study/raw']}
    for run in ('fp16', 'E0_B0_R3_C1_budget3_S0', 'study/raw', 'study/ess_k'):
        subset = [r for r in grouped[run] if r['index'] in raw_indices]
        assert len(subset) == len(raw_indices)
        matched.append(summary_row(run, 'C3同题对照', f'原C3共同已完成题，n={len(subset)}', subset))
    write_csv(output / '方法汇总.csv', aggregates)
    write_csv(output / '完整结果.csv', complete)
    write_csv(output / '部分结果.csv', partial)
    write_csv(output / 'C3验证.csv', intervention)
    write_csv(output / 'C3同题对照.csv', matched)
    write_csv(output / '逐数据集.csv', details)
    write_csv(output / '逐题.csv', rows)
    definitions = dict(
        scope='Current 90-case factorial experiment and C3 stability study; historical experiments excluded.',
        scale='All accuracy/quality columns are on a 0-100 scale.',
        HumanEval='Official pass@1: correct cases / scored cases * 100.',
        MATH='Official answer-equivalence accuracy.',
        LongBench='Official score per task (F1/ROUGE/etc.); macro averages observed subtasks equally and is not exact-match accuracy.',
        mean_quality='100 * sum(per-case score in [0,1]) / scored cases, including context-capped cases.',
        family_macro='Mean of HumanEval accuracy, MATH accuracy, LongBench subtask macro, only when all three families are represented.',
        partial='Counts and composition differ; partial rows are descriptive and cannot be ranked as complete benchmark estimates.',
        timeout='7200-second execution budget. Timeout outputs are unscored and incomplete; screening counts them as cap-equivalent, separately from actual context caps.',
        study='Known first nine C3 cases are retrospective. Same-case table controls coverage; prospective results remain exploratory.')
    document = dict(snapshot_at=snapshot.isoformat(timespec='seconds'),
                    screening_policy=screening_policy(PRIMARY),
                    primary_snapshot_at=base['snapshot_at'], primary_source=str(args.primary_report),
                    definitions=definitions, methods=aggregates, dataset_details=details, matched_study=matched,
                    study_new_scores=new_scores, study_manifest_fingerprint=manifest['fingerprint'],
                    source_sha256=sha(Path(__file__)), rows=len(rows))
    atomic(output / 'summary.json', document)
    def view(rs):
        return [{k: r[k] for k in ('方法', '状态', '已评分题数', 'HumanEval题数', 'HumanEval准确率',
                'MATH题数', 'MATH准确率', 'LongBench题数', 'LongBench宏平均', '平均质量_逐题', '触顶题数', '超时中止题数')} for r in rs]
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>组合实验质量记录</title><style>body{font:15px system-ui;margin:32px;color:#17212b}table{border-collapse:collapse;margin:20px 0;font-size:13px}th,td{border:1px solid #ccd3db;padding:8px;text-align:right}th{background:#edf2f7}td:first-child{text-align:left}p{max-width:1000px;line-height:1.7}.scroll{overflow-x:auto}</style>'
    page += '<h1>组合实验质量记录</h1><p>快照：' + html.escape(document['snapshot_at']) + '。所有分数范围为0—100；HumanEval用pass@1、MATH用答案准确率、LongBench用官方任务分。LongBench宏平均按子任务等权；平均质量按已评分题目逐题平均，包含触顶题。部分结果的样本数与组成不同，须保留题数解释。</p>'
    for title, data in [('完整90题结果', complete), ('主实验部分结果', partial), ('C3补充实验', intervention), ('C3共同题目对照', matched), ('各数据集与LongBench子任务', details)]:
        page += '<h2>' + title + '</h2><div class="scroll">' + table(data if data is details else view(data)) + '</div>'
    page += '<p>CSV使用UTF-8 BOM，可直接用Excel打开；空白表示尚无该数据集结果。</p></html>'
    (output / 'report.html').write_text(page)
    atomic(PRIMARY / 'reports/latest_quality_record.json', dict(snapshot_at=document['snapshot_at'],
           output=str(output), summary=str(output / 'summary.json'), table=str(output / '方法汇总.csv')))
    print('OUTPUT', output, flush=True)
    print(json.dumps(aggregates, ensure_ascii=False, indent=2), flush=True)
    print('MATCHED', json.dumps(matched, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
