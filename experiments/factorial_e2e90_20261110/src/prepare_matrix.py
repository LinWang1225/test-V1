"""Generate a planning inventory, not an executable GPU job queue."""
import csv
import io
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads((ROOT / "experiment.json").read_text())
    manifest = json.loads((ROOT / config["inputs"]).read_text())
    if manifest["total_cases"] != config["total_cases"]:
        raise ValueError("Experiment/input sample count mismatch")
    dims = config["dimensions"]
    rows = [dict(run_id="fp16", phase="shared", policy="fp16", encoding="", basis="",
                 reconstruction="", controller="", K_payload_cap="", V_payload_cap="")]
    for e, b, r in product(dims["encoding"], dims["basis"], dims["reconstruction"]):
        base = dict(encoding=e, basis=b, reconstruction=r)
        identity = f"{e}_{b}_{r}"
        rows.append(dict(run_id=f"{identity}_full4", phase="shared", policy="uniform",
                         controller="", K_payload_cap=4, V_payload_cap=4, **base))
        for budget, phase in [(3, "primary"), (2, "extension")]:
            rows.append(dict(run_id=f"{identity}_uniform{budget}", phase=phase, policy="uniform",
                             controller="", K_payload_cap=budget, V_payload_cap=budget, **base))
            for c in dims["controller"]:
                rows.append(dict(run_id=f"{identity}_{c}_budget{budget}_S0", phase=phase,
                                 policy="dynamic", controller=c, K_payload_cap=budget,
                                 V_payload_cap=budget, **base))
    for row in rows:
        row.update(cases=manifest["total_cases"], cases_sha256=manifest["cases_sha256"],
                   state="planned_not_launched")
    # Keep each E/B/R group's primary controls together with its controllers,
    # but move every 2-bit extension after the entire 3-bit primary stage.
    rows.sort(key=lambda row: row['phase'] == 'extension')
    ids = {row["run_id"] for row in rows}
    primary = [row for row in rows if row["phase"] in {"shared", "primary"}]
    counts = config["planned_run_counts"]
    if len(ids) != len(rows) or len(rows) != counts["both_budgets_total"] or len(primary) != counts["primary_total"]:
        raise ValueError("Matrix count or uniqueness mismatch")
    if sum(row["policy"] == "dynamic" for row in primary) != counts["primary_dynamic"]:
        raise ValueError("Primary dynamic matrix mismatch")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    destination = ROOT / "run_matrix.csv"
    data = output.getvalue().encode()
    if destination.exists() and destination.read_bytes() != data:
        raise RuntimeError("Frozen matrix differs; review identity changes explicitly")
    if not destination.exists():
        with destination.open("xb") as stream:
            stream.write(data)
    print(json.dumps(dict(total_configurations=len(rows), primary_configurations=len(primary),
                          cases_per_configuration=manifest["total_cases"],
                          primary_case_generations=sum(row["cases"] for row in primary),
                          launched=False)))


if __name__ == "__main__":
    main()
