# Purpose:
# Build one hardest Spider dev example per DB and save shortlist artifacts.
#
# Inputs:
# --dev path to Spider dev.json; optional Spider data roots under project/spider_data
#
# Outputs:
# Writes hardest_questions.jsonl, hardest_gold.txt, hardest_summary.txt
#
# Run:
# python spider1_text2sql_cwq/questions/hardest_dev_per_db/select_hardest_dev_per_db.py

import argparse
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent.parent
SPIDER_ROOT = PROJECT_ROOT.parent / "spider"
LOCAL_DATA_ROOT = PROJECT_ROOT / "spider_data"
FALLBACK_DATA_ROOT = SPIDER_ROOT / "spider_data"
DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else FALLBACK_DATA_ROOT


HARDNESS_RANK = {
    "easy": 0,
    "medium": 1,
    "hard": 2,
    "extra": 3,
}


def select_hardest_per_db(dev_examples: list[dict]) -> list[dict]:
    """Select one hardest example per db_id (extra > hard > medium > easy).

    Tie-breaker: earliest example index in source file.
    """
    best_by_db: dict[str, tuple[int, int, dict]] = {}

    for idx, ex in enumerate(dev_examples):
        db_id = ex.get("db_id")
        if not db_id:
            continue

        hardness = (ex.get("hardness") or "").lower()
        score = HARDNESS_RANK.get(hardness, -1)

        current = best_by_db.get(db_id)
        candidate = (score, -idx, ex)
        if current is None or candidate > current:
            best_by_db[db_id] = candidate

    selected = []
    for db_id in sorted(best_by_db.keys()):
        score, neg_idx, ex = best_by_db[db_id]
        source_index = -neg_idx
        selected.append(
            {
                "db_id": db_id,
                "hardness": (ex.get("hardness") or "").lower(),
                "source_index": source_index,
                "question": ex.get("question", ""),
                "query": ex.get("query", ""),
            }
        )

    return selected


def write_outputs(selected: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    questions_jsonl = out_dir / "hardest_questions.jsonl"
    gold_txt = out_dir / "hardest_gold.txt"
    summary_txt = out_dir / "hardest_summary.txt"

    with questions_jsonl.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with gold_txt.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(f"{row['query']}\t{row['db_id']}\n")

    with summary_txt.open("w", encoding="utf-8") as f:
        f.write(f"db_count={len(selected)}\n")
        f.write("shortlist:\n")
        for row in selected:
            f.write(
                f"- {row['db_id']}\tindex={row['source_index']}\thardness={row['hardness']}\n"
            )
            f.write(f"  Q: {row['question']}\n")
            f.write(f"  SQL: {row['query']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select one hardest dev example per DB and write shortlist artifacts."
    )
    parser.add_argument(
        "--dev",
        type=Path,
        default=DATA_ROOT / "dev.json",
        help="Path to Spider dev.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BASE_DIR,
        help="Output directory for hardest-per-db artifacts",
    )
    args = parser.parse_args()

    dev_path: Path = args.dev
    out_dir: Path = args.out_dir

    if not dev_path.exists():
        raise FileNotFoundError(f"dev.json not found: {dev_path}")

    examples = json.loads(dev_path.read_text(encoding="utf-8"))
    selected = select_hardest_per_db(examples)
    write_outputs(selected, out_dir)

    print(f"Loaded dev examples: {len(examples)}")
    print(f"Selected one per db: {len(selected)}")
    print(f"Wrote: {out_dir / 'hardest_questions.jsonl'}")
    print(f"Wrote: {out_dir / 'hardest_gold.txt'}")
    print(f"Wrote: {out_dir / 'hardest_summary.txt'}")


if __name__ == "__main__":
    main()
