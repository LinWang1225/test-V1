"""Freeze a coverage-oriented 90-case subset; never consult answers or scores.

Run with the repository Python. Repeated runs verify existing bytes and refuse
to replace a different sample. No model loading, tokenization, or GPU use.
"""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
SOURCE = REPO / "experiments/staged_vllm_recovery_20261106/inputs"
SEED = 20261110

# Primary task labels, manually assigned from public prompts, not official
# HumanEval difficulty labels. Remaining prompts concern collection operations.
HUMAN_TOPICS = {
    "numerical_geometry_float": [0, 2, 4, 20, 21, 32, 45, 47, 71, 77, 92, 97, 99, 103, 127, 133, 137, 144, 157],
    "integers_number_theory_digits": [13, 24, 25, 31, 36, 44, 49, 59, 75, 76, 78, 79, 82, 83, 84, 96, 102, 107, 131, 139, 150, 155, 156, 163],
    "string_processing": [7, 10, 11, 14, 15, 16, 18, 23, 27, 28, 29, 38, 48, 50, 51, 54, 64, 65, 66, 80, 86, 89, 91, 93, 98, 101, 112, 113, 117, 118, 125, 134, 140, 143, 148, 154, 161, 162],
    "parsing_validation": [1, 6, 17, 56, 61, 67, 95, 119, 124, 132, 141, 160],
    "recurrence_search_state_combinatorics": [3, 39, 40, 41, 43, 46, 55, 60, 63, 72, 73, 94, 100, 106, 109, 114, 115, 123, 129, 130, 138, 147],
}
LONGBENCH_FAMILIES = {
    "single_document_qa": ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh"],
    "multi_document_qa": ["hotpotqa", "2wikimqa", "musique", "dureader"],
    "summarization": ["gov_report", "qmsum", "multi_news", "vcsum"],
    "few_shot": ["trec", "triviaqa", "samsum", "lsht"],
    "synthetic_retrieval_counting": ["passage_count", "passage_retrieval_en", "passage_retrieval_zh"],
    "code_completion": ["lcc", "repobench-p"],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def stable_key(*values):
    return digest([SEED, *values])


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def jsonl_bytes(rows):
    return "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode()


def rank_strata(records, count):
    ordered = sorted(records, key=lambda r: (r["input_tokens"], r["case_id"]))
    return {r["case_id"]: min(count - 1, i * count // len(ordered)) for i, r in enumerate(ordered)}


def select_human(records):
    topic = {}
    for name, numbers in HUMAN_TOPICS.items():
        for number in numbers:
            case = f"HumanEval/{number}"
            if case in topic:
                raise ValueError(f"Duplicate primary topic: {case}")
            topic[case] = name
    all_ids = {r["case_id"] for r in records}
    if not set(topic) <= all_ids:
        raise ValueError("HumanEval candidate identities changed")
    groups = defaultdict(list)
    for row in records:
        groups[topic.get(row["case_id"], "collections_sorting_filtering")].append(row)
    if len(groups) != 6:
        raise ValueError("Expected six HumanEval topic groups")
    chosen, labels = [], {}
    for name, members in sorted(groups.items()):
        # Five rank quintiles in each topic, one seeded draw in each quintile.
        bins = rank_strata(members, 5)
        for quintile in range(5):
            candidates = [r for r in members if bins[r["case_id"]] == quintile]
            row = min(candidates, key=lambda r: stable_key("human", name, quintile, r["case_id"]))
            chosen.append(row)
            labels[row["case_id"]] = dict(topic=name, within_topic_length_quintile=quintile + 1)
    return chosen, labels


def select_math(records):
    groups = defaultdict(list)
    for row in records:
        raw = row["source_row"]
        groups[raw["subject"], int(raw["level"])].append(row)
    subjects = sorted({s for s, _ in groups})
    expected = {(s, level) for s in subjects for level in range(1, 6)} - {("Geometry", 1)}
    if len(subjects) != 7 or set(groups) != expected:
        raise ValueError("MATH subject/level availability changed; review stratification")
    # 34 available subject-level cells -> 30 distinct cells. All six available
    # level-1 cells stay. Omit one different subject at each of levels 2..5.
    # Algebra and Intermediate Algebra retain five levels; other subjects four.
    reduced = sorted(set(subjects) - {"Algebra", "Intermediate Algebra", "Geometry"},
                     key=lambda s: stable_key("math_subject", s))
    levels = sorted(range(2, 6), key=lambda level: stable_key("math_level", level))
    omitted = set(zip(reduced, levels))
    lengths = rank_strata(records, 3)
    length_counts = Counter()
    chosen, labels = [], {}
    cells = sorted(set(groups) - omitted, key=lambda cell: stable_key("math_cell", *cell))
    for subject, level in cells:
        row = min(groups[subject, level], key=lambda r: (
            length_counts[lengths[r["case_id"]]], stable_key("math_case", r["case_id"])))
        length_counts[lengths[row["case_id"]]] += 1
        chosen.append(row)
        labels[row["case_id"]] = dict(subject=subject, level=level,
                                     parent_math_length_tercile=lengths[row["case_id"]] + 1,
                                     diagram_markup="[asy]" in row["source_row"]["problem"])
    return chosen, labels


def select_longbench(records):
    by_task = defaultdict(list)
    for row in records:
        by_task[row["dataset"]].append(row)
    expected = {task for tasks in LONGBENCH_FAMILIES.values() for task in tasks}
    if set(by_task) != expected:
        raise ValueError("Expected all 21 LongBench tasks")
    minimum = min(records, key=lambda r: (r["input_tokens"], r["case_id"]))
    maximum = max(records, key=lambda r: (r["input_tokens"], r["case_id"]))
    chosen, labels = [], {}
    quotas = {}
    for family, tasks in sorted(LONGBENCH_FAMILIES.items()):
        # Exactly five per task family. Give remaining slots to tasks with the
        # widest input-length range, keeping quotas within one of each other.
        spreads = {task: max(r["input_tokens"] for r in by_task[task]) -
                         min(r["input_tokens"] for r in by_task[task]) for task in tasks}
        extras = set(sorted(tasks, key=lambda task: (-spreads[task], stable_key("lb_extra", task)))[:5 % len(tasks)])
        for task in sorted(tasks):
            count = 5 // len(tasks) + int(task in extras)
            quotas[task] = count
            members = sorted(by_task[task], key=lambda r: (r["input_tokens"], r["case_id"]))
            if count == 1:
                if task == minimum["dataset"]:
                    bins, selected = [0], [minimum]
                    mode = "global_shortest_prompt"
                elif task == maximum["dataset"]:
                    bins, selected = [2], [maximum]
                    mode = "global_longest_prompt"
                else:
                    target = int(stable_key("lb_single_bin", task)[:8], 16) % 3
                    strata = rank_strata(members, 3)
                    candidates = [r for r in members if strata[r["case_id"]] == target]
                    selected = [min(candidates, key=lambda r: stable_key("lb_single", r["case_id"]))]
                    bins, mode = [target], "seeded_draw_in_length_tercile"
            else:
                # Paired endpoints (and median for three cases) stress length
                # differences without choosing on observed model performance.
                positions = [i * (len(members) - 1) // (count - 1) for i in range(count)]
                selected = [members[i] for i in positions]
                bins, mode = positions, "within_task_length_endpoints_and_median"
            for row, position in zip(selected, bins):
                chosen.append(row)
                labels[row["case_id"]] = dict(family=family, language=row["source_row"]["language"],
                                             selection_mode=mode, selection_bin_or_rank=position)
    return chosen, labels, quotas


def prepare():
    source_bytes = (SOURCE / "cases.jsonl").read_bytes()
    parent_manifest_bytes = (SOURCE / "manifest.json").read_bytes()
    parent_manifest = json.loads(parent_manifest_bytes)
    if sha(source_bytes) != parent_manifest["cases_sha256"]:
        raise ValueError("Frozen parent input hash mismatch")
    rows = [json.loads(line) for line in source_bytes.splitlines() if line.strip()]
    if len(rows) != 464 or len({r["case_id"] for r in rows}) != 464:
        raise ValueError("Parent candidates changed")
    if any(r["used_in_codec_calibration"] or r["input_truncated"] for r in rows):
        raise ValueError("Calibration overlap or truncated parent input")
    for row in rows:
        if row["input_tokens"] != len(row["input_ids"]) or digest(row["input_ids"]) != row["input_ids_sha256"]:
            raise ValueError(f"Parent token identity mismatch: {row['case_id']}")
    human, human_labels = select_human([r for r in rows if r["dataset"] == "humaneval"])
    math, math_labels = select_math([r for r in rows if r["dataset"] == "math500"])
    lb, lb_labels, quotas = select_longbench([r for r in rows if r["dataset"] not in {"humaneval", "math500"}])
    labels = {**human_labels, **math_labels, **lb_labels}
    selected = sorted(human + math + lb, key=lambda r: r["index"])
    frozen = []
    for index, original in enumerate(selected):
        row = dict(original, parent_index=original["index"], index=index,
                   selection=labels[original["case_id"]])
        frozen.append(row)
    if len(frozen) != 90 or len({r["case_id"] for r in frozen}) != 90:
        raise ValueError("Need exactly 90 unique cases")
    if Counter(r["source_row"]["level"] for r in math) != {level: 6 for level in range(1, 6)}:
        raise ValueError("MATH difficulty quotas violated")
    # The inference file deliberately contains no source_row, answer, tests,
    # selection labels, or historical performance information.
    inference_fields = ("index", "parent_index", "case_id", "dataset", "input_ids", "input_tokens",
                        "input_ids_sha256", "prompt_sha256", "sampling_seed", "input_truncated")
    inference = [{key: row[key] for key in inference_fields} for row in frozen]
    case_data, inference_data = jsonl_bytes(frozen), jsonl_bytes(inference)
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["index", "parent_index", "dataset", "case_id", "input_tokens", "entry_point",
                     "subject", "level", "topic_or_family", "language", "selection"])
    for row in frozen:
        meta = row["selection"]
        raw = row["source_row"]
        writer.writerow([row["index"], row["parent_index"], row["dataset"], row["case_id"],
                         row["input_tokens"], raw.get("entry_point", ""), raw.get("subject", ""),
                         raw.get("level", ""), meta.get("topic", meta.get("family", "")),
                         meta.get("language", ""), json.dumps(meta, ensure_ascii=False, sort_keys=True)])
    manifest = dict(
        schema_version=1, seed=SEED, total_cases=90,
        dataset_families={"humaneval": 30, "math500": 30, "longbench": 30},
        datasets=dict(sorted(Counter(r["dataset"] for r in frozen).items())),
        human_topic_counts=dict(sorted(Counter(v["topic"] for v in human_labels.values()).items())),
        math_subject_counts=dict(sorted(Counter(r["source_row"]["subject"] for r in math).items())),
        math_level_counts=dict(sorted(Counter(r["source_row"]["level"] for r in math).items())),
        math_subject_level_counts=dict(sorted(Counter(f"{r['source_row']['subject']}/L{r['source_row']['level']}" for r in math).items())),
        longbench_quotas=dict(sorted(quotas.items())),
        longbench_family_counts=dict(sorted(Counter(v["family"] for v in lb_labels.values()).items())),
        longbench_language_counts=dict(sorted(Counter(v["language"] for v in lb_labels.values()).items())),
        input_tokens={name: dict(min=min(r["input_tokens"] for r in group),
                                max=max(r["input_tokens"] for r in group),
                                total=sum(r["input_tokens"] for r in group))
                      for name, group in (("humaneval", human), ("math500", math), ("longbench", lb))},
        parent_cases=str((SOURCE / "cases.jsonl").relative_to(REPO)),
        parent_cases_sha256=sha(source_bytes), parent_manifest_sha256=sha(parent_manifest_bytes),
        preparation_code_sha256=sha(Path(__file__).read_bytes()),
        cases_sha256=sha(case_data), inference_sha256=sha(inference_data),
        case_ids=[r["case_id"] for r in frozen],
        generation=parent_manifest["generation"],
        native_context_length=parent_manifest["native_context_length"],
        eos_token_ids=parent_manifest["eos_token_ids"],
        input_truncation=False, artificial_output_limit=None,
        calibration_overlap=0,
        historical_exploratory_overlap=sum(r["previous_exploratory_case"] for r in frozen),
        identity_policy="Keep full parent token IDs, input hashes, and per-case sampling seeds; reindex 0..89 and preserve parent_index.",
        selection_policy={
            "source": "Subset of the existing frozen 464 candidates; no new benchmark examples.",
            "human": "Six prompt-based primary topics, five each; one seeded draw per within-topic token-length rank quintile. These are manual topic labels, not difficulty labels.",
            "math": "30 distinct subject-level cells; seven subjects (four or five each) and levels 1..5 (six each). Within cells balance parent token-length terciles with seeded ties.",
            "longbench": "All 21 tasks, five cases per each of six task families. Within-family task quotas differ by at most one; extra slots favor wider length ranges. Multi-case tasks retain length endpoints (and median); single-case tasks use seeded length-tercile draws. Preserve global shortest and longest candidates.",
            "rng": "SHA256 ordering of [seed, stratum, case identity]; no runtime-dependent random state.",
            "excluded_selection_signals": ["canonical_solution", "test", "answer", "answers", "solution", "historical generation", "historical scores", "observed model error"],
        },
        reporting_policy={
            "purpose": "Coverage-oriented development panel for factorial interactions; exploratory, not a full-benchmark estimate.",
            "dataset_scores": "Report three dataset families separately; retain all 21 LongBench subtask scores and per-task n.",
            "longbench_aggregate": "Macro-average over 21 subtasks; do not pool the 30 unequal task quotas as the official aggregate.",
            "uncertainty": "Use case-paired comparisons, stratified paired bootstrap intervals and explicitly flag small per-task samples; no significance claims from one case per task.",
            "reuse": "Only reuse exact selected case IDs with matching inputs, generation, scoring and complete method/parameter identity.",
        },
    )
    return {"cases.jsonl": case_data, "inference.jsonl": inference_data,
            "selection.csv": table.getvalue().encode(), "manifest.json": json_bytes(manifest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify frozen files without writing")
    args = parser.parse_args()
    outputs = prepare()
    destination = ROOT / "inputs"
    for name, data in outputs.items():
        path = destination / name
        if path.exists():
            if path.read_bytes() != data:
                raise RuntimeError(f"Refuse to replace changed frozen file: {path}")
        elif args.check:
            raise FileNotFoundError(path)
    if not args.check:
        destination.mkdir(parents=True, exist_ok=True)
        for name, data in outputs.items():
            path = destination / name
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(data)
    manifest = json.loads(outputs["manifest.json"])
    print(json.dumps({"verified": True, "total_cases": manifest["total_cases"],
                      "dataset_families": manifest["dataset_families"],
                      "longbench_tasks": len(manifest["longbench_quotas"]),
                      "cases_sha256": manifest["cases_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
