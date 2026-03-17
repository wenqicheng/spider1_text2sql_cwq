# Purpose:
# Build a diverse hardest-training shortlist (hard/extra) and write artifacts.
#
# Inputs:
# --train Spider train_spider.json, --db-root Spider databases, sampling args
#
# Outputs:
# Writes hardest_questions.jsonl, hardest_gold.txt, hardest_summary.txt
#
# Run:
# python spider1_text2sql_cwq/questions/hardest_training_per_db/select_hardest_training.py

import argparse
import json
import random
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent.parent
SPIDER_ROOT = PROJECT_ROOT.parent / "spider"

LOCAL_DATA_ROOT = PROJECT_ROOT / "spider_data"
FALLBACK_DATA_ROOT = SPIDER_ROOT / "spider_data"
DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else FALLBACK_DATA_ROOT

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(SPIDER_ROOT) not in sys.path:
    sys.path.insert(0, str(SPIDER_ROOT))

from evaluation import Evaluator
from process_sql import Schema, get_schema, get_sql


def sample_diverse_by_db(
    examples: list[dict], k: int, rng: random.Random
) -> list[dict]:
    """Sample k examples while trying to maximize db_id diversity first.

    Pass 1: choose at most one example per db_id (db order shuffled).
    Pass 2: fill remaining quota from leftover examples.
    """
    if k <= 0 or not examples:
        return []

    shuffled = examples[:]
    rng.shuffle(shuffled)

    by_db: dict[str, list[dict]] = {}
    for ex in shuffled:
        db_id = ex.get("db_id") or ""
        by_db.setdefault(db_id, []).append(ex)

    selected: list[dict] = []
    db_ids = list(by_db.keys())
    rng.shuffle(db_ids)

    # Diversity-first: one from each DB
    for db_id in db_ids:
        if len(selected) >= k:
            break
        bucket = by_db[db_id]
        if bucket:
            selected.append(bucket.pop())

    if len(selected) >= k:
        return selected[:k]

    # Fill from leftovers
    leftovers: list[dict] = []
    for bucket in by_db.values():
        leftovers.extend(bucket)
    rng.shuffle(leftovers)

    need = k - len(selected)
    selected.extend(leftovers[:need])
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

    hard_rows = [r for r in selected if r.get("hardness") == "hard"]
    extra_rows = [r for r in selected if r.get("hardness") == "extra"]
    hard_db_count = len({r.get("db_id") for r in hard_rows})
    extra_db_count = len({r.get("db_id") for r in extra_rows})
    all_db_count = len({r.get("db_id") for r in selected})

    with summary_txt.open("w", encoding="utf-8") as f:
        f.write(f"total_selected={len(selected)}\n")
        f.write(f"hard_selected={len(hard_rows)}\n")
        f.write(f"extra_selected={len(extra_rows)}\n")
        f.write(f"unique_db_hard={hard_db_count}\n")
        f.write(f"unique_db_extra={extra_db_count}\n")
        f.write(f"unique_db_all={all_db_count}\n")
        f.write("shortlist:\n")
        for row in selected:
            f.write(
                f"- {row['db_id']}\tindex={row['source_index']}\thardness={row['hardness']}\n"
            )
            f.write(f"  Q: {row['question']}\n")
            f.write(f"  SQL: {row['query']}\n")


def compute_hardness_for_example(
    query: str,
    db_id: str,
    db_root: Path,
    schema_cache: dict[str, Schema],
    evaluator: Evaluator,
) -> str | None:
    db_path = db_root / db_id / f"{db_id}.sqlite"
    if not db_path.exists():
        return None

    schema = schema_cache.get(db_id)
    if schema is None:
        schema = Schema(get_schema(str(db_path)))
        schema_cache[db_id] = schema

    try:
        sql = get_sql(schema, query)
        return evaluator.eval_hardness(sql)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample 50 hard + 50 extra from train_spider.json with diversity-first db coverage."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=DATA_ROOT / "train_spider.json",
        help="Path to Spider train_spider.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BASE_DIR,
        help="Output directory for hardest training artifacts",
    )
    parser.add_argument(
        "--hard-k",
        type=int,
        default=50,
        help="Number of hard examples to sample",
    )
    parser.add_argument(
        "--extra-k",
        type=int,
        default=50,
        help="Number of extra examples to sample",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling",
    )
    parser.add_argument(
        "--db-root",
        type=Path,
        default=DATA_ROOT / "database",
        help="Path to Spider database directory",
    )
    args = parser.parse_args()

    if not args.train.exists():
        raise FileNotFoundError(f"train_spider.json not found: {args.train}")

    rows = json.loads(args.train.read_text(encoding="utf-8"))

    if not args.db_root.exists():
        raise FileNotFoundError(f"database root not found: {args.db_root}")

    evaluator = Evaluator()
    schema_cache: dict[str, Schema] = {}

    hard_pool = []
    extra_pool = []
    skipped = 0
    for idx, ex in enumerate(rows):
        db_id = ex.get("db_id", "")
        query = ex.get("query", "")
        hardness = compute_hardness_for_example(
            query=query,
            db_id=db_id,
            db_root=args.db_root,
            schema_cache=schema_cache,
            evaluator=evaluator,
        )
        if hardness is None:
            skipped += 1
            continue
        if hardness not in {"hard", "extra"}:
            continue
        row = {
            "db_id": db_id,
            "hardness": hardness,
            "source_index": idx,
            "question": ex.get("question", ""),
            "query": query,
        }
        if hardness == "hard":
            hard_pool.append(row)
        else:
            extra_pool.append(row)

    rng_hard = random.Random(args.seed)
    rng_extra = random.Random(args.seed + 1)

    hard_selected = sample_diverse_by_db(hard_pool, args.hard_k, rng_hard)
    extra_selected = sample_diverse_by_db(extra_pool, args.extra_k, rng_extra)

    if len(hard_selected) < args.hard_k:
        raise ValueError(
            f"Requested {args.hard_k} hard examples, but only {len(hard_selected)} available"
        )
    if len(extra_selected) < args.extra_k:
        raise ValueError(
            f"Requested {args.extra_k} extra examples, but only {len(extra_selected)} available"
        )

    selected = hard_selected + extra_selected
    write_outputs(selected, args.out_dir)

    print(f"Loaded train_spider examples: {len(rows)}")
    print(f"Skipped (parse/db issues): {skipped}")
    print(f"Hard pool: {len(hard_pool)} | selected: {len(hard_selected)}")
    print(f"Extra pool: {len(extra_pool)} | selected: {len(extra_selected)}")
    print(f"Total selected: {len(selected)}")
    print(f"Wrote: {args.out_dir / 'hardest_questions.jsonl'}")
    print(f"Wrote: {args.out_dir / 'hardest_gold.txt'}")
    print(f"Wrote: {args.out_dir / 'hardest_summary.txt'}")


if __name__ == "__main__":
    main()
