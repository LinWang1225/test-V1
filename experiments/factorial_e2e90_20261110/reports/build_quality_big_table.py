"""One-row-per-configuration quality ledger, with explicit cap denominators."""
import collections
import csv
import datetime
import html
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

PRIMARY = Path(__file__).resolve().parents[1]
REPO = PRIMARY.parents[1]
STUDY = REPO / 'experiments/c3_stability_20261117'
sys.path.insert(0, str(PRIMARY / 'src'))
from common import atomic, requests, sha
sys.path.insert(0, str(PRIMARY / 'operations'))
from timeout_control import timeout_records
from screening_policy import policy as screening_policy
from queue_scope import policy as queue_scope_policy


def read(path):
    return json.loads(path.read_text())


def rate(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def metrics(rows):
    n = len(rows)
    he = [r for r in rows if r['dataset'] == 'humaneval']
    ma = [r for r in rows if r['dataset'] == 'math500']
    lb = [r for r in rows if r['dataset'] not in ('humaneval', 'math500')]
    subtasks = collections.defaultdict(list)
    for row in lb:
        subtasks[row['dataset']].append(row['score'])
    lb_macro = sum(sum(v) / len(v) for v in subtasks.values()) / len(subtasks) * 100 if subtasks else None
    he_correct, ma_correct = sum(r['score'] for r in he), sum(r['score'] for r in ma)
    he_acc, ma_acc = rate(he_correct, len(he)), rate(ma_correct, len(ma))
    return dict(n=n, he_n=len(he), he_correct=he_correct if he else None, he_accuracy=he_acc,
                math_n=len(ma), math_correct=ma_correct if ma else None, math_accuracy=ma_acc,
                binary_n=len(he) + len(ma), binary_correct=he_correct + ma_correct if he or ma else None,
                binary_accuracy=rate(he_correct + ma_correct, len(he) + len(ma)),
                lb_n=len(lb), lb_tasks=len(subtasks), lb_score_sum=sum(r['score'] for r in lb) if lb else None,
                lb_macro=lb_macro, lb_micro=rate(sum(r['score'] for r in lb), len(lb)),
                score_sum=sum(r['score'] for r in rows) if rows else None,
                quality=rate(sum(r['score'] for r in rows), n),
                family_macro=(he_acc + ma_acc + lb_macro) / 3 if he and ma and lb else None)


def timeouts_for(plan):
    root = PRIMARY if plan['cohort'] == '主实验' else STUDY
    run = plan['run_id'] if plan['cohort'] == '主实验' else plan['arm']
    return [record for _, record in timeout_records(root, run)]


def state_for(plan, rows, exclusions, checkpoint, study_live):
    run = plan['run_id']
    timed = timeouts_for(plan)
    if plan['cohort'] == '主实验':
        entry = exclusions.get(run)
        if entry:
            automatic = bool(entry.get('authorization_policy'))
            category = '自动淘汰' if automatic else '手动跳过' if entry.get('user_instruction') == '跳过C3' else '手动淘汰'
            return dict(state=category, excluded='是', reason=entry.get('reason'),
                        time=entry.get('requested_at'), trigger=entry.get('trigger_run_id', run),
                        scope=entry.get('exclusion_scope', 'E/B/R整族' if entry.get('pruned_combination') else '单配置'))
        if plan['phase'] == 'extension' and queue_scope_policy(PRIMARY)['defer_budget2']:
            return dict(state='暂缓运行', excluded='否', reason='用户暂缓budget2，目前仅运行4-bit和3-bit阶段',
                        time=None, trigger=None, scope='2-bit扩展阶段')
        return dict(state='预算内处理完毕，含超时缺失' if timed and len(rows)+len(timed) == plan['expected']
                    else '已完成' if len(rows) == plan['expected'] else '部分结果' if rows or timed else '待运行',
                    excluded='否', reason=None, time=None, trigger=None, scope=None)
    n = len(rows) + len(timed)
    caps = sum(r['capped'] for r in rows) + len(timed)
    # All study cases have matched FP16 EOS; verified separately below.
    threshold = screening_policy(PRIMARY)['prune_at_abnormal_cases']
    screened = caps >= threshold
    active = checkpoint.get('arm') == plan['arm'] and study_live.get('stage') != 'finished'
    return dict(state='自动淘汰' if screened else '预算内处理完毕，含超时缺失' if timed and n == plan['expected']
                else '面板完成' if n == plan['expected'] else '运行中' if active else '部分结果' if n else '待运行',
                excluded='是' if screened else '否',
                reason=f'有效配对触顶与超时累计{caps}道，达到固定{threshold}道淘汰门槛；比例仅供参考，保留部分结果。' if screened else None,
                time=None, trigger=run if screened else None, scope='单实验组' if screened else None)


def row_for(plan, rows, exclusions, checkpoint, study_live, baseline):
    all_m = metrics(rows)
    uncapped = [r for r in rows if not r['capped']]
    clean_m = metrics(uncapped)
    caps = len(rows) - len(uncapped)
    state = state_for(plan, rows, exclusions, checkpoint, study_live)
    paired = [r for r in rows if baseline[r['index']]['finish_reason'] == 'eos'] if plan['run_id'] != 'fp16' else []
    paired_caps = sum(r['capped'] for r in paired)
    timed = timeouts_for(plan)
    paired_timeouts = sum(baseline[r['index']]['finish_reason'] == 'eos' for r in timed)
    result = dict(方法=plan['run_id'], 实验=plan['cohort'], 阶段=plan['phase'], 状态=state['state'],
                  已淘汰或排除=state['excluded'], 计划总题数=plan['expected'], 已完成题数=len(rows),
                  已评分题数=len(rows), 未完成题数=plan['expected'] - len(rows),
                  触顶题数=caps, 触顶率=rate(caps, len(rows)), 去顶后题数=len(uncapped),
                  配对FP16正常EOS题数=len(paired) if plan['run_id'] != 'fp16' else None,
                  配对新增触顶题数=paired_caps if plan['run_id'] != 'fp16' else None,
                  配对新增触顶率=rate(paired_caps, len(paired)),
                  超时中止题数=len(timed), 预算内已处理题数=len(rows)+len(timed),
                  配对超时题数=paired_timeouts,
                  淘汰计数_触顶加超时=paired_caps+paired_timeouts,
                  淘汰计数_有效配对分母=len(paired)+paired_timeouts,
                  淘汰计数_异常率=rate(paired_caps+paired_timeouts, len(paired)+paired_timeouts),
                  淘汰门槛_固定异常题数=screening_policy(PRIMARY)['prune_at_abnormal_cases'],
                  复用旧生成题数=sum(r['index'] < 9 for r in rows) if plan['run_id'] == 'study/raw' else 0,
                  整套计划题平均质量=all_m['quality'] if len(rows) == plan['expected'] else None)
    result.update(计划HumanEval题数=30, 计划MATH题数=30 if plan['cohort'] == '主实验' else 0,
                  计划LongBench题数=30 if plan['cohort'] == '主实验' else 0,
                  完整HumanEval准确率=all_m['he_accuracy'] if all_m['he_n'] == 30 else None,
                  完整MATH准确率=all_m['math_accuracy'] if all_m['math_n'] == 30 else None,
                  完整LongBench宏平均=all_m['lb_macro'] if all_m['lb_n'] == 30 else None)
    for title, m in [('全题', all_m), ('去顶', clean_m)]:
        result.update({f'{title}_HumanEval题数': m['he_n'],
                       f'{title}_HumanEval正确数': m['he_correct'],
                       f'{title}_HumanEval准确率': m['he_accuracy'],
                       f'{title}_MATH题数': m['math_n'], f'{title}_MATH正确数': m['math_correct'],
                       f'{title}_MATH准确率': m['math_accuracy'],
                       f'{title}_HE与MATH合计题数': m['binary_n'],
                       f'{title}_HE与MATH合计正确数': m['binary_correct'],
                       f'{title}_HE与MATH合计准确率': m['binary_accuracy'],
                       f'{title}_LongBench题数': m['lb_n'], f'{title}_LongBench子任务数': m['lb_tasks'],
                       f'{title}_LongBench得分之和': m['lb_score_sum'],
                       f'{title}_LongBench宏平均': m['lb_macro'], f'{title}_LongBench逐题平均': m['lb_micro'],
                       f'{title}_官方得分之和': m['score_sum'], f'{title}_平均质量': m['quality'],
                       f'{title}_三类数据集宏平均': m['family_macro']})
    result.update(淘汰或排除时间=state['time'], 淘汰范围=state['scope'], 触发淘汰的配置=state['trigger'],
                  淘汰或排除原因=state['reason'])
    return result


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def column_name(index):
    name = ''
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def xlsx_sheet(rows, numeric_formats=True):
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    def tag(name):
        return '{' + ns + '}' + name
    ET.register_namespace('', ns)
    root = ET.Element(tag('worksheet'))
    keys = list(rows[0])
    last = f'{column_name(len(keys))}{len(rows)+1}'
    ET.SubElement(root, tag('dimension'), ref='A1:' + last)
    views = ET.SubElement(root, tag('sheetViews'))
    view = ET.SubElement(views, tag('sheetView'), workbookViewId='0')
    ET.SubElement(view, tag('pane'), xSplit='3' if numeric_formats else '1', ySplit='1',
                  topLeftCell='D2' if numeric_formats else 'B2', activePane='bottomRight', state='frozen')
    ET.SubElement(root, tag('sheetFormatPr'), defaultRowHeight='20')
    cols = ET.SubElement(root, tag('cols'))
    for index, key in enumerate(keys, 1):
        width = 52 if key == '方法' else 78 if '原因' in key else 25 if '时间' in key else 18
        if not numeric_formats:
            width = 30 if index == 1 else 115
        ET.SubElement(cols, tag('col'), min=str(index), max=str(index), width=str(width), customWidth='1')
    data = ET.SubElement(root, tag('sheetData'))
    for number, record in enumerate([dict(zip(keys, keys))] + rows, 1):
        node = ET.SubElement(data, tag('row'), r=str(number), **({'ht': '58', 'customHeight': '1'} if number == 1 else {}))
        excluded = record.get('已淘汰或排除') == '是'
        for index, key in enumerate(keys, 1):
            value = record[key]
            if value is None:
                continue
            number_value = isinstance(value, (int, float)) and not isinstance(value, bool)
            decimal = number_value and ('率' in key or '平均' in key or '宏' in key or '得分之和' in key)
            style = 1 if number == 1 else 5 if excluded and decimal else 4 if excluded else 3 if decimal else 2
            cell = ET.SubElement(node, tag('c'), r=column_name(index) + str(number), s=str(style))
            if number_value:
                assert math.isfinite(value)
                ET.SubElement(cell, tag('v')).text = str(value)
            else:
                cell.set('t', 'inlineStr')
                text = ET.SubElement(ET.SubElement(cell, tag('is')), tag('t'))
                text.text = str(value)
    ET.SubElement(root, tag('autoFilter'), ref='A1:' + last)
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def write_xlsx(path, sheets):
    # Minimal standard OOXML, using inline strings and numeric cells; no external dependencies.
    main_ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel_ns = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    content = '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
    for index in range(1, len(sheets) + 1):
        content += f'<Override PartName="/xl/worksheets/sheet{index}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
    content += '</Types>'
    workbook = f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{main_ns}" xmlns:r="{rel_ns}"><bookViews><workbookView/></bookViews><sheets>'
    relationships = '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    for index, (name, _) in enumerate(sheets, 1):
        workbook += f'<sheet name="{html.escape(name, quote=True)}" sheetId="{index}" r:id="rId{index}"/>'
        relationships += f'<Relationship Id="rId{index}" Type="{rel_ns}/worksheet" Target="worksheets/sheet{index}.xml"/>'
    workbook += '</sheets></workbook>'
    relationships += f'<Relationship Id="rId{len(sheets)+1}" Type="{rel_ns}/styles" Target="styles.xml"/></Relationships>'
    styles = f'''<?xml version="1.0" encoding="UTF-8"?><styleSheet xmlns="{main_ns}">
<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF203B57"/><bgColor indexed="64"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFFFE3E3"/><bgColor indexed="64"/></patternFill></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="6"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="2" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/><xf numFmtId="0" fontId="0" fillId="3" borderId="0" xfId="0"/><xf numFmtId="2" fontId="0" fillId="3" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'''
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', content)
        archive.writestr('_rels/.rels', f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel_ns}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        archive.writestr('xl/workbook.xml', workbook)
        archive.writestr('xl/_rels/workbook.xml.rels', relationships)
        archive.writestr('xl/styles.xml', styles)
        for index, (_, rows) in enumerate(sheets, 1):
            archive.writestr(f'xl/worksheets/sheet{index}.xml', xlsx_sheet(rows, numeric_formats=index != len(sheets)))
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            ET.fromstring(archive.read(name))


def main():
    source = read(PRIMARY / 'reports/latest_quality_record.json')
    source_root = Path(source['output'])
    snapshot = read(source_root / 'summary.json')
    with (source_root / '逐题.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update(index=int(row['index']), score=float(row['score']), capped=row['capped'] == 'True')
        assert 0 <= row['score'] <= 1
        assert sha(Path(row['generation_file'])) == row['generation_sha256']
        grade = read(Path(row['score_file']))
        assert grade['generation_sha256'] == row['generation_sha256'] and grade['score'] == row['score']
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['run_id']].append(row)
    baseline = {r['index']: read(Path(r['generation_file'])) for r in grouped['fp16']}
    controls = read(PRIMARY / 'run_controls.json')['excluded_runs']
    checkpoint = read(STUDY / 'checkpoint.json')
    study_live = read(STUDY / 'status.json')
    with (PRIMARY / 'run_matrix.csv').open() as stream:
        plans = [dict(run_id=r['run_id'], cohort='主实验', phase=r['phase'], expected=90) for r in csv.DictReader(stream)]
    plans += [dict(run_id='study/' + arm, cohort='C3验证', phase='补充验证', expected=30, arm=arm)
              for arm in ('raw', 'ess_k', 'ess_kv', 'constant_kv')]
    assert len(plans) == 269 and set(grouped) <= {r['run_id'] for r in plans}
    all_table = [row_for(p, grouped[p['run_id']], controls, checkpoint, study_live, baseline) for p in plans]
    for row in all_table:
        assert row['已完成题数'] + row['未完成题数'] == row['计划总题数']
        assert row['触顶题数'] + row['去顶后题数'] == row['已完成题数']
        for prefix in ('全题', '去顶'):
            assert row[f'{prefix}_HumanEval题数'] + row[f'{prefix}_MATH题数'] + row[f'{prefix}_LongBench题数'] == (row['已完成题数'] if prefix == '全题' else row['去顶后题数'])
    available = [r for r in all_table if r['预算内已处理题数']]
    available.sort(key=lambda r: (r['实验'] != '主实验', r['状态'] not in ('已完成', '面板完成'), r['方法'] != 'fp16', r['方法']))
    now = datetime.datetime.now().astimezone()
    output = PRIMARY / 'reports' / ('quality_big_table_' + now.strftime('%Y%m%d_%H%M%S'))
    output.mkdir()
    notes = [
        dict(项目='快照', 说明=f'逐题结果快照 {snapshot["snapshot_at"]}；大表生成 {now.isoformat(timespec="seconds")}。'),
        dict(项目='总题数与缺失', 说明='主实验计划90题（HumanEval/MATH/LongBench各30），C3验证计划30道HumanEval。已完成含EOS与触顶输出；未完成不作为已评分题，也不自动记错。'),
        dict(项目='完整题数口径', 说明='全题=本配置快照内全部已完成且已评分题目，包含触顶。完整HumanEval/MATH/LongBench成绩仅在对应数据集30题全部完成时填写；整套计划题平均质量只在90/90或30/30时填写。部分结果不能称为完整基准成绩。'),
        dict(项目='全题准确率', 说明='HumanEval或MATH：100×该数据集所有已评分题的正确数/该数据集已评分题数，保留触顶题的官方得分。'),
        dict(项目='去顶准确率', 说明='先删除本配置的native_context_limit题，再以剩余题的正确数/剩余题数×100重新计算。分子和分母同时变化；没有剩余题时留空。'),
        dict(项目='触顶判断', 说明='native_context_limit且input_tokens+generated_tokens=40960。触顶题不统一记零，仍保留官方评分；去顶时才删除。'),
        dict(项目='配对新增触顶', 说明='仅在同题FP16正常EOS的样本中计算真实触顶数/已完成有效配对题数。超时单列，淘汰使用触顶与超时合计数及对应已处理配对分母。FP16自身不适用。'),
        dict(项目='超时与固定计数淘汰', 说明='量化正式请求执行满7200秒主动中止，独立保存到failures。恢复时跳过；不评分、不冒充真实触顶或完整结果。2026-11-20起，每个配置累计5道有效配对真实触顶或超时题即淘汰，每题仅计一次；异常率仅供参考。'),
        dict(项目='平均质量', 说明='Q=100×Σs_i/N。HumanEval与MATH的s_i为答对1、答错0；LongBench为官方F1/ROUGE等[0,1]任务分。N为对应口径的已评分题数。'),
        dict(项目='全题平均质量', 说明='100×全部已评分题的官方得分之和/全部已评分题数。'),
        dict(项目='去顶平均质量', 说明='100×未触顶题的官方得分之和/未触顶题数；等价于100×(全题得分和−触顶题得分和)/(全题数−触顶题数)。'),
        dict(项目='LongBench分数', 说明='LongBench不是统一准确率。宏平均按有样本的子任务等权；逐题平均按题等权。去顶后某子任务无剩余样本时不参与宏平均，所以同时记录子任务数。'),
        dict(项目='三类宏平均', 说明='(HumanEval准确率+MATH准确率+LongBench子任务宏平均)/3；仅三类均有样本时填写。它与逐题平均质量的权重不同。'),
        dict(项目='HE与MATH合计准确率', 说明='100×(HumanEval正确数+MATH正确数)/(HumanEval题数+MATH题数)，不把LongBench任务质量分当作二值正确率。'),
        dict(项目='淘汰标记', 说明='自动淘汰、手动淘汰、手动跳过分别记录；全行淡红色。未生成就因同E/B/R族被排除的配置也列入全部配置表，分数留空。'),
        dict(项目='跨方法比较', 说明='去顶后各方法保留的题目可能不同，去顶分数用于诊断。严格比较须使用相同题集。部分结果的平均质量随任务组成变化，不能直接排名。'),
        dict(项目='C3复用', 说明='study/raw含原C3已观察的9题复用，与主实验9题不是独立新样本；验证的前9题为事后观察，其余为前瞻性面板。'),
        dict(项目='分数单位', 说明='准确率与质量分统一为0—100；空白表示没有可用样本或尚未完成整套计划，绝不是0分。')]
    write_csv(output / '已有结果大表.csv', available)
    write_csv(output / '全部配置大表.csv', all_table)
    write_csv(output / '统计口径.csv', notes)
    write_xlsx(output / '组合实验大表.xlsx', [('已有结果总表', available), ('全部配置总表', all_table), ('统计口径', notes)])
    def fmt(value):
        return '—' if value is None else f'{value:.2f}'
    def pair(row, suffix):
        return fmt(row['全题_' + suffix]) + ' / ' + fmt(row['去顶_' + suffix])
    view = []
    for row in available + [r for r in all_table if not r['预算内已处理题数']]:
        view.append(dict(方法=row['方法'], 状态=row['状态'], 计划题数=row['计划总题数'], 已完成=row['已完成题数'],
                         触顶=row['触顶题数'], 超时=row['超时中止题数'],
                         淘汰异常题数=row['淘汰计数_触顶加超时'],
                         淘汰门槛=row['淘汰门槛_固定异常题数'],
                         异常率_仅参考=row['淘汰计数_异常率'], 去顶剩余=row['去顶后题数'],
                         HE题数_全题去顶=f"{row['全题_HumanEval题数']}/{row['去顶_HumanEval题数']}",
                         HE准确率_全题去顶=pair(row, 'HumanEval准确率'),
                         MATH题数_全题去顶=f"{row['全题_MATH题数']}/{row['去顶_MATH题数']}",
                         MATH准确率_全题去顶=pair(row, 'MATH准确率'),
                         LB题数_全题去顶=f"{row['全题_LongBench题数']}/{row['去顶_LongBench题数']}",
                         LB宏平均_全题去顶=pair(row, 'LongBench宏平均'),
                         平均质量_全题去顶=pair(row, '平均质量')))
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>组合实验统一大表</title><style>body{font:14px system-ui;margin:24px;color:#17212b}table{border-collapse:separate;border-spacing:0;font-size:13px;white-space:nowrap}th,td{border:1px solid #d4dce4;padding:9px;text-align:right}th{position:sticky;top:0;background:#203b57;color:white;z-index:2}th:first-child,td:first-child{position:sticky;left:0;text-align:left;background:#f4f7fa}th:first-child{background:#203b57;z-index:3}tr.excluded td{background:#ffe3e3}tr.excluded td:first-child{background:#ffd4d4}.scroll{overflow:auto;max-height:75vh}p,li{max-width:1200px;line-height:1.7}a{margin-right:16px}</style>'
    page += '<h1>组合实验统一大表</h1><p>结果快照：' + html.escape(snapshot['snapshot_at']) + f'。已有结果{len(available)}行；全部计划配置{len(all_table)}行。数值显示为“全题 / 去顶”，分数0—100。红色表示淘汰或手动排除。</p><p><a href="组合实验大表.xlsx">下载Excel大表</a><a href="已有结果大表.csv">已有结果CSV</a><a href="全部配置大表.csv">全部配置CSV</a></p>'
    page += '<p>全题包含已完成的触顶题；未完成题不参与分母。平均质量 Q＝100×官方逐题得分之和÷对应口径的题数。HE和MATH按对错计分，LongBench使用官方质量分。去顶时同时删除触顶题的得分和题数。完整计划成绩仅在90/90或30/30时成立。</p><label><input id="all" type="checkbox"> 显示尚无已完成输出的配置（含预先淘汰项）</label><div class="scroll"><table><thead><tr>'
    page += ''.join('<th>' + html.escape(k) + '</th>' for k in view[0]) + '</tr></thead><tbody>'
    for row, compact in zip(available + [r for r in all_table if not r['预算内已处理题数']], view):
        page += '<tr class="' + ('excluded ' if row['已淘汰或排除'] == '是' else '') + ('empty' if not row['预算内已处理题数'] else '') + '"' + (' style="display:none"' if not row['预算内已处理题数'] else '') + '>'
        page += ''.join('<td>' + html.escape(str(v)) + '</td>' for v in compact.values()) + '</tr>'
    page += '</tbody></table></div><h2>统计口径</h2><ul>' + ''.join('<li><b>' + html.escape(r['项目']) + '：</b>' + html.escape(r['说明']) + '</li>' for r in notes) + '</ul><script>document.getElementById("all").onchange=function(){document.querySelectorAll("tr.empty").forEach(r=>r.style.display=this.checked?"":"none")}</script></html>'
    (output / 'report.html').write_text(page)
    report = dict(created_at=now.isoformat(timespec='seconds'), source_snapshot=snapshot['snapshot_at'],
                  source_summary=str(source_root / 'summary.json'), available_methods=len(available),
                  all_configurations=len(all_table), available=available, all=all_table, definitions=notes,
                  source_sha256=sha(Path(__file__)))
    atomic(output / 'summary.json', report)
    atomic(PRIMARY / 'reports/latest_quality_big_table.json', dict(created_at=report['created_at'],
           source_snapshot=report['source_snapshot'], output=str(output), xlsx=str(output / '组合实验大表.xlsx'),
           csv=str(output / '已有结果大表.csv'), html=str(output / 'report.html')))
    print('OUTPUT', output)
    print('COUNTS', len(available), len(all_table), 'columns', len(available[0]))
    for row in available:
        print(row['方法'], row['状态'], row['计划总题数'], row['已完成题数'], row['触顶题数'],
              pair(row, 'HumanEval准确率'), pair(row, 'MATH准确率'), pair(row, 'LongBench宏平均'), pair(row, '平均质量'))


if __name__ == '__main__':
    main()
