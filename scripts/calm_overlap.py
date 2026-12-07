"""Which CaLM correlation and explaining-away questions occur in CLadder v1.5, and how the audit reads them.

    python -B scripts/calm_overlap.py

CaLM (Chen et al., arXiv:2405.00622) evaluates 1,476 CLadder correlation and 168 explaining-away questions taken
from an early cladder-v1-aggregate.json. Its English files (pinned in inputs.json, fetched by fetch_cladder.py)
are matched with full_v1.5_default.csv: a CaLM question matches a v1.5 task of the same query type when its
`given_info + " " + question` is the end of the v1.5 prompt, ignoring case and runs of whitespace.
Writes results/calm_overlap.json.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALM = ROOT / "data" / "raw" / "calm"
SETS = {
    "correlation": "association/correlation/CORR-B_correlation_EN.json",
    "exp_away": "association/explaining_away_effect/EAE-B_exp-away_EN.json",
}


def norm(text):
    return " ".join(text.split()).lower()


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    csv.field_size_limit(10**8)
    with open(ROOT / "data/raw/cladder/full_v1.5_default.csv", encoding="utf-8", newline="") as f:
        tasks = list(csv.DictReader(f))
    with open(ROOT / "results/label_readings.csv", encoding="utf-8", newline="") as f:
        readings = {r["id"]: r for r in csv.DictReader(f)}
    with open(ROOT / "results/cladder_v15_defects.csv", encoding="utf-8", newline="") as f:
        defective = {r["id"] for r in csv.DictReader(f)}
    out = {}
    for qtype, rel in SETS.items():
        prompts = [(norm(t["prompt"]), t) for t in tasks if t["query_type"] == qtype]
        gold = {r["index"]: r["gt_answer"] for r in jsonl(CALM / "calm_dataset_gt_label" / rel)}
        items = jsonl(CALM / "calm_dataset" / rel)
        matched, same, ids = 0, 0, []
        read_e, read_r = Counter(), Counter()
        for item in items:
            tail = norm(item["given_info"] + " " + item["question"])
            hit = [t for p, t in prompts if p.endswith(tail)]
            if not hit:
                continue
            task = hit[0]
            matched += 1
            same += task["label"] == gold[item["index"]]
            ids.append(task["id"])
            read_e[readings[task["id"]]["reading_E"]] += 1
            read_r[readings[task["id"]]["reading_R"]] += 1
        out[qtype] = {
            "calm_questions": len(items),
            "in_v15": matched,
            "same_label": same,
            "reading_E": dict(sorted(read_e.items())),
            "reading_R": dict(sorted(read_r.items())),
            "with_defect": sum(i in defective for i in ids),
            "v15_ids": sorted(ids, key=int),
        }
        print(qtype, len(items), "CaLM questions,", matched, "in v1.5,", same, "with the same label")
    (ROOT / "results/calm_overlap.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
