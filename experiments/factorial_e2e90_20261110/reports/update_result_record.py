"""Render the result record with caps/timeouts scored zero; preserve raw grades.

Consumes summarize_quality.py's verified official-score snapshot. This report
policy changes no frozen inference, official scoring, screening or queue files.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
STUDY = REPO / 'experiments/c3_stability_20261117'
sys.path.insert(0, str(ROOT / 'operations'))
from timeout_control import timeout_records
from priority_queue import policy as priority_policy


def read(path):
    return json.loads(path.read_text())


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label(run):
    if run == 'fp16':
        return 'FP16'
    return run.replace('_full4', '/full4bit').replace('_uniform3', '/均匀3bit').replace('_budget3_S0', '/3bit').replace('_', '/')


def summarize(rows, expected):
    assert len({r['index'] for r in rows}) == len(rows)
    assert len(rows) <= expected
    datasets = collections.defaultdict(list)
    for row in rows:
        assert row['finish_reason'] in ('eos', 'native_context_limit', 'request_timeout')
        assert row['score'] == (row['official_score'] if row['finish_reason'] == 'eos' else 0)
        datasets[row['dataset']].append(row)
    detail = {k: dict(n=len(v), score_sum=sum(r['score'] for r in v),
                      percent=100 * sum(r['score'] for r in v) / len(v)) for k, v in datasets.items()}
    lb = [v for k, v in detail.items() if k not in ('humaneval', 'math500')]
    lb_macro = sum(v['percent'] for v in lb) / len(lb) if lb else None
    he, ma = detail.get('humaneval'), detail.get('math500')
    n = len(rows)
    return dict(handled=n, expected=expected, remaining=expected-n,
                generated=sum(r['finish_reason'] != 'request_timeout' for r in rows),
                officially_scored=sum(r['official_score'] is not None for r in rows),
                caps=sum(r['finish_reason'] == 'native_context_limit' for r in rows),
                timeouts=sum(r['finish_reason'] == 'request_timeout' for r in rows),
                score_sum=sum(r['score'] for r in rows),
                mean_quality=100 * sum(r['score'] for r in rows) / n if n else None,
                three_dataset_macro=(he['percent'] + ma['percent'] + lb_macro) / 3 if he and ma and lb else None,
                elapsed_seconds=sum(r['elapsed_seconds'] for r in rows),
                humaneval=detail.get('humaneval'), math500=detail.get('math500'),
                longbench=dict(n=sum(v['n'] for v in lb), tasks=len(lb),
                               macro=lb_macro), datasets=detail)


def task(s):
    return f"{s['percent']:.2f}%（{s['score_sum']:.0f}/{s['n']}）" if s else '—'


def duration(seconds):
    seconds = round(seconds)
    return f'{seconds//3600:02}:{seconds%3600//60:02}:{seconds%60:02}'


def macro_quality(stats):
    value = stats.get('three_dataset_macro')
    if value is None:
        return '—'
    return f"{value:.2f}" + ('（部分）' if stats['handled'] < stats['expected'] else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-report', type=Path, required=True)
    args = parser.parse_args()
    source = args.primary_report.resolve()
    official = read(source)
    now = datetime.datetime.now().astimezone()
    output = ROOT / 'reports' / ('unified_quality_' + now.strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    document = REPO / '结果记录表.md'
    before = document.read_text()
    (output / '结果记录表_填写前.md').write_text(before)
    queue, heartbeat, checkpoint = [read(ROOT / f) for f in ('queue_status.json', 'status.json', 'checkpoint.json')]
    controls = read(ROOT / 'run_controls.json')['excluded_runs']
    priority_config = priority_policy(ROOT)
    matrix = list(csv.DictReader((ROOT / 'run_matrix.csv').open()))
    # Freeze all timeout paths before loading, then use that same cohort throughout.
    timed = {r['run_id']: timeout_records(ROOT, r['run_id']) for r in matrix}
    rows = []
    for row in csv.DictReader((source.parent / 'per_case.csv').open()):
        path = ROOT / row['generation_file']
        grade_path = ROOT / row['score_file']
        assert checksum(path) == row['generation_sha256']
        record, grade = read(path), read(grade_path)
        assert grade['generation_sha256'] == row['generation_sha256']
        assert float(row['score']) == grade['score']
        assert record['finish_reason'] == row['finish_reason']
        rows.append(dict(run_id=row['run_id'], index=int(row['index']), case_id=row['case_id'], dataset=row['dataset'],
                         finish_reason=row['finish_reason'], official_score=grade['score'],
                         score=grade['score'] if row['finish_reason'] == 'eos' else 0.0,
                         elapsed_seconds=record['elapsed_seconds'], evidence_file=row['generation_file'],
                         evidence_sha256=row['generation_sha256'], official_score_file=row['score_file']))
    assert len(rows) == official['snapshot_generations']
    for run, entries in timed.items():
        for path, record in entries:
            rows.append(dict(run_id=run, index=record['index'], case_id=record['case_id'], dataset=record['dataset'],
                             finish_reason='request_timeout', official_score=None, score=0.0,
                             elapsed_seconds=record['elapsed_seconds'], evidence_file=str(path.relative_to(ROOT)),
                             evidence_sha256=checksum(path), official_score_file=None))
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['run_id']].append(row)
    stats = {run: summarize(rs, 90) for run, rs in grouped.items()}
    names = {label(r['run_id']): r['run_id'] for r in matrix if r['phase'] != 'extension'}
    active = queue['configuration']
    changed, lines = [], []
    for line in before.splitlines():
        if line.startswith('|方法|触顶题数|'):
            line = '|方法|触顶题数|超时题数|HumanEval|MATH500|LongBench|逐题平均质量|三类数据集宏平均|耗时|已生成/已评分|已处理/计划|状态|'
        elif lines and lines[-1].startswith('|方法|触顶题数|') and line.startswith('|---|'):
            line = '|' + '|'.join(['---'] * 12) + '|'
        elif line.startswith('|E') or line.startswith('|FP16|'):
            old = line.split('|')[1:-1]
            run = names[old[0]]
            s = stats.get(run)
            status = old[-1]
            entry = controls.get(run, {})
            if entry.get('exclusion_scope') == 'remaining_E_B_R_family_after_C0':
                status = '手动取消（该族后续配置；保留C0结果）'
            elif entry.get('exclusion_scope') == 'single_configuration' and not entry.get('authorization_policy'):
                status = '手动淘汰；保留部分结果'
            elif entry.get('authorization_policy') and entry.get('exclusion_scope') == 'E_B_R_family':
                status = '自动淘汰（full4整族）'
            elif entry.get('authorization_policy') and entry.get('exclusion_scope') == 'single_configuration':
                status = '自动淘汰；保留部分结果'
                if entry.get('timeout_cases_preserved') == 5:
                    status = '自动淘汰（5道有效配对超时）；保留部分结果'
            if priority_config and run.startswith('E1_') and not entry:
                if run not in priority_config['priority_runs']:
                    status = '暂缓（本轮仅验证所选3组E1）'
                elif run == active:
                    status = '正在启动或生成；暂无已完成结果'
                else:
                    status = f"优先验证待运行（第{priority_config['priority_runs'].index(run)+1}组）"
            if s:
                if run in controls:
                    if run == 'E0_B0_R2_C0_budget3_S0':
                        status = '自动淘汰（5道有效配对超时）；保留部分结果'
                elif s['handled'] == 90:
                    status = '90题已处理（含超时计0）' if s['timeouts'] else '完整完成'
                elif run == active:
                    status = f"正在生成第{checkpoint['index']+1}题；{s['handled']}题已处理"
                elif s['handled']:
                    status = '部分结果；待续跑'
                lb = s['longbench']
                lb_text = f"{lb['macro']:.2f}（{lb['n']}题/{lb['tasks']}子任务）" if lb['n'] else '—'
                quality = f"{s['mean_quality']:.2f}（{s['handled']}题{'，部分' if s['handled']<90 else ''}）"
                values = [old[0], str(s['caps']), str(s['timeouts']), task(s['humaneval']), task(s['math500']), lb_text,
                          quality, macro_quality(s), duration(s['elapsed_seconds']), f"{s['generated']}/{s['officially_scored']}", f"{s['handled']}/90", status]
            else:
                values = [old[0]] + ['—'] * 8 + ['0/0', '0/90', status]
            line = '|' + '|'.join(values) + '|'
            if line != '|'+ '|'.join(old) + '|':
                changed.append(old[0])
        lines.append(line)
    after = '\n'.join(lines) + '\n'
    full_generated = sum(s['generated'] == 90 and s['officially_scored'] == 90 for s in stats.values())
    full_handled = sum(s['handled'] == 90 for s in stats.values())
    prefix = f'''## 结果填写口径

- 已完成生成与官方评分的快照：{official['snapshot_at']}；超时、状态及排程核对时间：{now.isoformat(timespec='seconds')}。主表为固定90题组合实验，HumanEval、MATH500、LongBench各30题。
- **2026-11-23按用户要求统一统计：正常EOS结束题使用官方得分；真实触顶题、120分钟超时题均计0分，并全部计入分母。** 此为表格统计规则，原始生成、触顶官方得分、超时证据及官方评分文件均保留。
- **逐题平均质量＝100×正常EOS结束题的官方得分之和÷已处理题数；已处理题数＝正常EOS题数＋触顶题数＋超时题数。** 每道题等权；无已处理题时显示“—”，不足90题标为“部分”。正在执行、尚未运行、提前淘汰后未运行及其他未解决失败均为缺失，不计0、不进入分母。
- HumanEval与MATH500列采用相同的异常计0规则，分别显示正确数/该数据集已处理题数；LongBench先将触顶、超时题置0，再按已处理题计算各子任务分，最后对已覆盖子任务做宏平均。LongBench为连续质量分，不是二值准确率；这几列均为按本实验终止规则调整后的统计，不再是仅已生成输出的原始官方均分。
- **三类数据集宏平均＝（HumanEval准确率＋MATH500准确率＋LongBench子任务宏平均）÷3。** 三类数据集等权，LongBench内部各已覆盖子任务等权；计算使用未四舍五入的分数。仅三类均有已处理题时填写，不足90题标为“部分”；缺少任一类时显示“—”，不把缺失类补0。完整90题覆盖LongBench全部21个子任务。
- 两列均为0～100的综合质量分，采用相同的触顶、超时计0规则。逐题平均质量不能由三列数据集显示分数简单平均得到；三类数据集宏平均可以由三列的未舍入值平均得到。原始官方逐题分与调整后逐题分在本次明细中分列保存。
- “已生成/已评分”仅统计正常EOS及触顶输出，超时中间输出不算完整生成；“已处理/计划”包含超时，直接给出平均质量的分母。处理满90题可报告完整90题统一统计，但仍须注明超时，不能称为90题全部生成并评分。
- 触顶为真实到达40960总上下文边界；超时为执行满120分钟主动中止。两类分别记录。表中所有触顶/超时均计0，淘汰机制另需同题FP16正常EOS等有效配对条件；计分规则不改变淘汰政策。
- 耗时为快照内已生成请求及超时请求的elapsed_seconds之和，格式为时:分:秒；不含当前未完成请求、模型初始化、评分、等待和重启，不用作硬件吞吐比较。
- FP16在两个编码表重复展示，统计只计一次。主实验累计{official['snapshot_generations']}条生成结果、{sum(s['timeouts'] for s in stats.values())}条超时记录；{full_generated}组全部90题生成并有官方评分（含FP16），另按统一规则共有{full_handled}组处理满90题。累计数含已取消/淘汰配置的历史结果，不含C3补充实验。
- 部分配置只覆盖了较早的HumanEval或MATH题，不能与完整90题均分直接排名；部分三类数据集宏平均还可能缺少LongBench子任务，仅作观察，正式比较应使用完整相同题集。均匀3-bit取消状态继续保留；C3稳定性补充实验仅有HumanEval，在文末独立记录，不计算三类数据集宏平均。

'''
    start, end = after.index('## 结果填写口径'), after.index('|方法|触顶题数|')
    after = after[:start] + prefix + after[end:]
    active_stats = stats.get(active)
    if active_stats and checkpoint['run_id'] == active:
        token_status = f"已生成{heartbeat['generated_tokens']}个token" if 'generated_tokens' in heartbeat else f"状态为`{heartbeat['stage']}`"
        current = f"当前队列配置：**{label(active)}**；快照内{active_stats['generated']}题已生成并有报告评分、{active_stats['timeouts']}题超时，共处理{active_stats['handled']}/90题，统一平均质量为{active_stats['mean_quality']:.2f}（部分）。实时心跳正在第{checkpoint['index']+1}题`{heartbeat['case_id']}`，{token_status}（{heartbeat['updated']}）；当前未结束请求不计入分数、分母或耗时。"
        after = re.sub(r'^当前队列配置：.*$', current, after, flags=re.M)
        remaining = [r for r in matrix if r['phase'] != 'extension' and r['run_id'].startswith('E0_')
                     and r['run_id'] not in controls and stats.get(r['run_id'], {}).get('handled', 0) < 90]
        basis_counts = collections.Counter(r['basis'] for r in remaining)
        schedule = '''## 当前实验顺序

1. 当前只运行完整4-bit与动态3-bit主阶段。2-bit扩展按用户要求暂缓，不会在主阶段结束后自动启动；均匀3-bit全部取消。
2. 固定顺序为FP16 → E0 → E1；编码内按B0 → B1 → B2，基底内按R0 → R1 → R2 → R3；每族先full4bit，再C0 → C1 → C2 → C3。已完成输出复用，已取消/淘汰配置跳过。
3. 每个配置按30道HumanEval → 30道MATH500 → 30道LongBench的固定题单生成，处理结束后正式评分，再进入下一配置。报告缓存评分不表示后台正式评分阶段已经结束。
4. 同一配置累计5道有效配对异常题（真实触顶或120分钟超时，同题只计一次）则淘汰；须满足同题FP16正常EOS等身份核对条件。full4触发时排除同E/B/R整族，动态配置触发时只排除自身。手动取消另行记录。
5. 2026-11-20的新规则恢复了部分旧自动淘汰项，队列因此回补较早配置。E0/B0现已处理完毕（含淘汰项）；E0/B1/R1 full4已完成90题，统一平均质量65.17。
6. 2026-11-24按用户确认，保留E0/B1/R1的full4和C0结果，跳过该族尚未开始的C1～C3动态3-bit及5组2-bit配置；当前C0若未结束则继续收尾。不将此次人工筛选表述为动态配置已被实验证明劣于full4。
7. C3稳定性补充实验首轮已结束；按新规则`ess_kv`、`constant_kv`待补跑，`raw`淘汰，`ess_k`已完成30题。补充排程仍由独立状态控制，不混入主配置计数。

'''
        r1_c0 = stats.get('E0_B1_R1_C0_budget3_S0', {})
        if r1_c0.get('handled') == 90:
            schedule = schedule.replace('当前C0若未结束则继续收尾。',
                f"该族C0现已处理满90题（{r1_c0['generated']}题已生成、{r1_c0['timeouts']}题超时），统一平均质量{r1_c0['mean_quality']:.2f}。")
        schedule += current + '\n\n'
        schedule += f"快照内E0尚有{len(remaining)}组待运行或续跑（含当前配置），其中B1为{basis_counts['B1']}组、B2为{basis_counts['B2']}组；后续触发淘汰时数量还会减少。B1剩余顺序为：\n\n"
        for i, row in enumerate((r for r in remaining if r['basis'] == 'B1'), 1):
            run = row['run_id']; n = stats.get(run, {}).get('handled', 0)
            schedule += f"{i}. `{label(run)}`（{'当前；' if run == active else ''}已处理{n}/90题）\n"
        schedule += '\n随后运行E0/B2的R0～R3：每族full4后接C0～C3，目前共20组尚未开始；剩余E0配置完成或被淘汰后，才进入E1。\n\n'
        latest_decisions = sorted((ROOT / 'control_decisions').glob('manual_skip_E0_B1_R1_after_C0_*.json'))
        if latest_decisions:
            schedule += f"[E0/B1/R1后续配置取消记录]({latest_decisions[-1].relative_to(REPO)})。\n\n"
        start, end = after.index('## 当前实验顺序'), after.index('## C3稳定性补充实验')
        after = after[:start] + schedule + after[end:]
    if priority_config:
        # Render scheduling even while the first E1 worker has no completed output.
        priorities = priority_config['priority_runs']
        remaining_e0 = [r for r in matrix if r['phase'] != 'extension' and r['run_id'].startswith('E0_')
                        and r['run_id'] not in controls and stats.get(r['run_id'], {}).get('handled', 0) < 90]
        schedule = '''## 当前实验顺序

2026-11-24按用户要求，先验证下列3组E1，再恢复剩余E0；其他E1暂缓，不记为淘汰。2-bit继续暂缓，均匀3-bit仍取消。原矩阵中的配置、输入、采样参数、评分器及E1专属码本与曲线保持原样，执行次序由独立调度政策覆盖。

|优先级|E1配置|已处理/计划|逐题平均质量|三类数据集宏平均|状态|
|---|---|---|---|---|---|
'''
        for i, run in enumerate(priorities, 1):
            s = stats.get(run, {})
            n = s.get('handled', 0)
            quality = f"{s['mean_quality']:.2f}" + ('（部分）' if n < 90 else '') if n else '—'
            state = ('已排除，保留已有结果' if run in controls else
                     '90题已处理' if n == 90 else '运行中' if run == active else '待运行')
            schedule += f'|{i}|{label(run)}|{n}/90|{quality}|{macro_quality(s)}|{state}|\n'
        if all(stats.get(run, {}).get('handled') == 90 for run in priorities):
            schedule += '\n三组E1均已处理满90题，已生成输出的正式评分完成，队列已自动恢复剩余E0。对应E0与E1使用相同90题、触顶/超时均计0，比较如下；差值由未四舍五入的逐题均分计算。\n\n'
            schedule += '|B/R/C配置|E0逐题均分|E1逐题均分|E1−E0|E0三类宏平均|E1三类宏平均|\n|---|---|---|---|---|---|\n'
            for e1, e0 in zip(priorities, priority_config['e0_counterparts']):
                a, b = stats[e0], stats[e1]
                assert a['handled'] == b['handled'] == 90
                schedule += f"|{label(e1).removeprefix('E1/')}|{a['mean_quality']:.2f}|{b['mean_quality']:.2f}|{b['mean_quality']-a['mean_quality']:+.2f}|{macro_quality(a)}|{macro_quality(b)}|\n"
        s = stats.get(active, {})
        n = s.get('handled', 0)
        quality = f"{s['mean_quality']:.2f}（{'部分' if n<90 else '90题'}）" if n else '—'
        current = f"当前队列配置：**{label(active)}**；快照内已生成{s.get('generated', 0)}题、超时{s.get('timeouts', 0)}题，共处理{n}/90题，统一平均质量{quality}。"
        if checkpoint.get('run_id') == active and heartbeat.get('case_id') == checkpoint.get('case_id'):
            progress = f"已生成{heartbeat['generated_tokens']}个token" if 'generated_tokens' in heartbeat else f"状态`{heartbeat['stage']}`"
            current += f"实时心跳为第{checkpoint['index']+1}题`{checkpoint['case_id']}`，{progress}（{heartbeat['updated']}）。"
        else:
            current += '当前请求与模型准备状态以实时队列及心跳文件为准。'
        schedule += '\n' + current + '\n\n'
        anchor = priority_config['resume_configuration']
        schedule += f"三组E1全部完成正式评分并覆盖90题（允许持久记录的超时），或依既有规则被淘汰后，自动恢复E0原顺序；恢复锚点为`{label(anchor)}`，快照内该配置已处理{stats.get(anchor, {}).get('handled', 0)}/90题。切换前已经落盘的E0结果复用；切换时未完成的那一题恢复后重跑，不因调度切换计超时或失败。普通失败、缺失或未评分结果会阻止放行E0。\n\n"
        schedule += f"快照内E0尚有{len(remaining_e0)}组待运行或续跑（含当前配置），剩余顺序如下；后续触发淘汰时数量还会减少：\n\n"
        for i, row in enumerate(remaining_e0, 1):
            run = row['run_id']
            schedule += f"{i}. `{label(run)}`（{'当前；' if run == active else ''}已处理{stats.get(run, {}).get('handled', 0)}/90题）\n"
        schedule += '\nE0/B1/R1的full4和C0已收尾，后续C1～C3及对应5组2-bit仍按人工决定取消。所选E1与剩余E0完成后，本轮队列结束，其他E1须后续指令才恢复。C3稳定性补充实验状态与结果见下节，不混入主配置计数。累计5道有效配对异常淘汰规则和触顶/超时计0规则继续生效。\n\n'
        schedule += '[优先验证政策](experiments/factorial_e2e90_20261110/operations/priority_schedule.json)、[实时优先状态](experiments/factorial_e2e90_20261110/operations/priority_status.json)、[CPU与资产验证](experiments/factorial_e2e90_20261110/operations/priority_validation.json)。\n\n'
        start, end = after.index('## 当前实验顺序'), after.index('## C3稳定性补充实验')
        after = after[:start] + schedule + after[end:]
    # The study contains only HumanEval; preserve its independent cohort and protocol.
    study = read(STUDY / 'report.json')
    study_queue = read(STUDY / 'queue_state.json')
    (output / 'study_report.json').write_text(json.dumps(study, ensure_ascii=False, indent=2) + '\n')
    (output / 'study_queue.json').write_text(json.dumps(study_queue, ensure_ascii=False, indent=2) + '\n')
    study_adjusted = {}
    study_rows, study_grade_hashes = [], {}
    for arm, cases in study['per_case'].items():
        records = list(cases.values())
        scored = [c for c in records if c.get('score') is not None]
        assert len(scored) == len(records)
        score_sum = sum(c['score'] for c in scored if not c['capped'])
        study_timeouts = timeout_records(STUDY, arm)
        n = len(records) + len(study_timeouts)
        study_adjusted[arm] = dict(handled=n, score_sum=score_sum, mean=100*score_sum/n if n else None,
                                   caps=sum(c['capped'] for c in records), timeouts=len(study_timeouts))
        for index, case in cases.items():
            folder = (ROOT / 'results/E0_B0_R3_C1_budget3_S0' if arm == 'C1_reference'
                      else STUDY / 'results' / arm)
            path = folder / f'{int(index):06d}.json'
            grade_path = folder / 'scores' / path.name
            record, grade = read(path), read(grade_path)
            assert grade['generation_sha256'] == checksum(path)
            assert grade['score'] == case['score'] and record['case_id'] == case['case_id']
            assert (record['finish_reason'] == 'native_context_limit') == case['capped']
            study_grade_hashes[str(grade_path)] = checksum(grade_path)
            study_rows.append(dict(arm=arm, index=int(index), case_id=case['case_id'],
                retrospectively_observed=case['retrospectively_observed'],
                finish_reason=record['finish_reason'], official_score=grade['score'],
                score=0.0 if case['capped'] else grade['score'],
                generation_file=str(path), generation_sha256=checksum(path), score_file=str(grade_path)))
    with (output / 'study_per_case.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(study_rows[0]))
        writer.writeheader(); writer.writerows(study_rows)
    arm_names = {'raw':'原C3（raw）', 'ess_k':'仅K做ESS收缩（ess_k）',
                 'ess_kv':'K/V均做ESS收缩（ess_kv）', 'constant_kv':'固定混合对照（constant_kv）',
                 'C1_reference':'C1参照（复用主实验）'}
    states = {s['arm']:s for s in study['states']}
    section = '## C3稳定性补充实验\n\n'
    section += '固定E0/B0/R3和3-bit预算，使用相同30道HumanEval及逐题种子，独立于主表的90题配置。触顶、超时均计0并纳入已处理分母；原始评分保留。\n\n'
    if study_queue['stage'] == 'finished':
        section += f"补充队列已于{study_queue['finished_at']}结束：原C3达到5道异常门槛后淘汰，其余三种修正均补齐30题并评分；C1参照复用主实验同题结果。\n\n"
    else:
        section += f"补充队列状态：`{study_queue['stage']}`；以下为本次读取的已落盘结果。\n\n"
    section += '|方法|已生成/计划|已评分|HumanEval pass@1|触顶题数|超时题数|状态|\n|---|---|---|---|---|---|---|\n'
    for arm, name in arm_names.items():
        a = study_adjusted[arm]
        generated = len(study['per_case'][arm])
        status = ('完整30题参照' if arm == 'C1_reference' else
                  '5道异常，已淘汰；保留部分结果' if states[arm]['status'] == 'screened_out' else
                  '完整30题完成' if states[arm]['complete'] else '待续跑')
        section += f"|{name}|{generated}/30|{generated}|{a['mean']:.2f}%（{a['score_sum']:.0f}/{a['handled']}）|{a['caps']}|{a['timeouts']}|{status}|\n"
    section += '\n原C3前9题为事后观察的既有结果；第10题为补充生成。以下分别列出前9题和其余21题，原C3的其余题只完成1题，不作完整30题成绩比较。\n\n'
    section += '|方法|前9题正确数/已评分|前9题触顶|其余21题正确数/已评分|其余题触顶|\n|---|---|---|---|---|\n'
    for arm, name in arm_names.items():
        values = []
        for flag in (True, False):
            subset = [r for r in study_rows if r['arm'] == arm and r['retrospectively_observed'] == flag]
            values += [f"{sum(r['score'] for r in subset):.0f}/{len(subset)}",
                       str(sum(r['finish_reason']=='native_context_limit' for r in subset))]
        section += '|' + '|'.join([name]+values) + '|\n'
    if study_queue['stage'] == 'finished':
        section += '\n仅K收缩为27/30正确、零触顶；K/V收缩与固定混合均为28/30正确、1题触顶，C1参照为28/30正确、零触顶。本次任务质量未显示ESS收缩优于固定混合对照；结果限于这一30题面板及单个采样种子。原C3的10题部分结果与其余30题结果分开解释，不能据不同题数直接宣布整体提升幅度。\n\n'
    section += f'[本次补充实验逐题快照]({(output / "study_per_case.csv").relative_to(REPO)})、[补充实验报告](experiments/c3_stability_20261117/report.json)、[补充队列状态](experiments/c3_stability_20261117/queue_state.json)、[协议](experiments/c3_stability_20261117/protocol.json)。当前筛选口径以共享的累计5题政策为准；协议内原10题/10%字段为历史记录。\n\n'
    start, end = after.index('## C3稳定性补充实验'), after.index('## 数据与排程来源')
    after = after[:start] + section + after[end:]
    rel = output.relative_to(REPO)
    source_line = f'- [本次统一统计逐题明细]({rel}/per_case.csv)；[统一统计汇总与定义]({rel}/summary.json)；[各配置汇总CSV]({rel}/configurations.csv)。\n- [原始官方评分快照]({source.parent.relative_to(REPO)}/per_case.csv)；[原始评分口径]({source.relative_to(REPO)})。'
    if '- [本次统一统计逐题明细]' in after:
        after = re.sub(r'^- \[本次统一统计逐题明细\].*\n- \[原始官方评分快照\].*$', source_line, after, flags=re.M)
    else:
        after = re.sub(r'^- \[本次逐题评分快照\].*$', source_line, after, flags=re.M)
    assert before[before.index('## 90条数据的选取规则'):before.index('## 当前实验顺序')] == after[after.index('## 90条数据的选取规则'):after.index('## 当前实验顺序')]
    main_rows = [l for l in after.splitlines() if l.startswith('|E') or l.startswith('|FP16|')]
    assert len(main_rows) == 146
    assert all(len(l.split('|')) == 14 for l in main_rows)
    report = dict(snapshot_at=now.isoformat(timespec='seconds'), official_snapshot=str(source.relative_to(REPO)),
                  definition='100 * sum(official scores for EOS cases) / (EOS + actual context caps + durable timeouts); caps and timeouts score zero; other missing cases excluded',
                  three_dataset_macro_definition='(HumanEval percent + MATH500 percent + LongBench subtask macro percent) / 3; same zero-score policy; requires all three dataset families; partial if fewer than 90 handled cases',
                  authorisation='2026-11-23 user: 按照建议的统一规则去算平均质量并更新表中信息',
                  dual_metric_authorisation='2026-11-24 user: 保留逐题平均质量和三类数据集宏平均两列指标，在结果记录表中修改',
                  official_grade_files_modified=False, queue=queue, heartbeat=heartbeat, checkpoint=checkpoint,
                  configurations=stats, study=study_adjusted, study_queue=study_queue)
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    with (output / 'per_case.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (output / 'configurations.csv').open('w', newline='') as f:
        fields = ['run_id', 'handled', 'expected', 'remaining', 'generated', 'officially_scored', 'caps', 'timeouts', 'score_sum', 'mean_quality', 'three_dataset_macro']
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for run, s in stats.items():
            writer.writerow(dict(run_id=run, **{k:s[k] for k in fields[1:]}))
    document.write_text(after)
    (output / 'validation.json').write_text(json.dumps(dict(passed=True, rows_preserved=len(main_rows),
        document_sha256=checksum(document), cap_timeout_scores_all_zero=all(r['score']==0 for r in rows if r['finish_reason']!='eos'),
        original_official_grade_sha256={**{r['official_score_file']:checksum(ROOT/r['official_score_file']) for r in rows if r['official_score_file']}, **study_grade_hashes}), indent=2)+'\n')
    print('OUTPUT', output)
    for run, s in stats.items():
        print(run, s['handled'], round(s['mean_quality'], 4), 'timeouts', s['timeouts'])


if __name__ == '__main__':
    main()
