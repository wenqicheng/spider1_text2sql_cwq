# Purpose:
# Append issue-case mismatch analysis to an existing evaluation result text file.
#
# Inputs:
# - CLI args: --eval-file, --gold-file, --pred-file, --question-file,
#   --tables-file, --db-root, and preview/case limits
# - Gold/pred SQL line files and question JSONL aligned by index
# - test-suite schema JSON and SQLite database folder
#
# Outputs:
# - Appends a "MISMATCH APPENDIX" section into --eval-file
# - Optionally creates a one-time backup: <eval-file>.bak
# - Optional filtering to append only execution mismatches (execution_match = 0)
#
# Run:
# python spider1_text2sql_cwq/generate_issue_case_analysis.py --eval-file spider1_text2sql_cwq/evaluation/Project-Spider1Text2SqlCwq__Evaluator-TestSuiteSqlEval__Split-HardestDev__EvalType-All__Gold-GoldHardest__Pred-PredHardest__RunAt-20260313T111449.txt --gold-file spider1_text2sql_cwq/output/output_hardest_dev/gold_hardest.txt --pred-file spider1_text2sql_cwq/output/output_hardest_dev/pred_hardest.txt --question-file spider1_text2sql_cwq/questions/hardest_dev_per_db/hardest_questions.jsonl --tables-file test-suite-sql-eval/tables.json --db-root test-suite-sql-eval/database

import argparse
import json
import re
import shutil
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path


def normalize_sql(sql: str) -> str:
    s = sql.strip().rstrip(";")
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def load_questions(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def load_pred_sql(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_gold_sql(path: Path) -> tuple[list[str], list[str]]:
    sqls: list[str] = []
    db_ids: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            if "\t" in raw:
                sql, db_id = raw.rsplit("\t", 1)
                sqls.append(sql.strip())
                db_ids.append(db_id.strip())
            else:
                sqls.append(raw)
                db_ids.append("")
    return sqls, db_ids


def load_schema_summary(tables_file: Path) -> dict[str, str]:
    data = json.loads(tables_file.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for db in data:
        db_id = db["db_id"]
        table_names = db.get("table_names_original", [])
        column_names = db.get("column_names_original", [])

        table_to_cols: dict[int, list[str]] = {i: [] for i in range(len(table_names))}
        for table_idx, col in column_names:
            if table_idx >= 0:
                table_to_cols.setdefault(table_idx, []).append(col)

        chunks = []
        for idx, tname in enumerate(table_names):
            cols = table_to_cols.get(idx, [])
            chunks.append(f"{tname}({', '.join(cols)})")
        out[db_id] = " | ".join(chunks)
    return out


def run_sql(db_path: Path, sql: str, max_preview_rows: int) -> dict:
    conn = None
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        return {
            "ok": True,
            "row_count": len(rows),
            "rows_preview": rows[:max_preview_rows],
            "rows": rows,
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "row_count": None,
            "rows_preview": None,
            "rows": None,
            "error": str(e),
        }
    finally:
        if conn:
            conn.close()


def exec_match(gold_rows: list[tuple], pred_rows: list[tuple]) -> bool:
    if gold_rows == pred_rows:
        return True
    # If ordering differs, compare as multisets of row repr.
    return Counter(map(repr, gold_rows)) == Counter(map(repr, pred_rows))


def append_mismatch_appendix(eval_file: Path, cases: list[dict], backup: bool) -> None:
    if backup:
        bak = Path(str(eval_file) + ".bak")
        if not bak.exists():
            shutil.copy2(eval_file, bak)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with eval_file.open("a", encoding="utf-8") as f:
        f.write("\n\n")
        f.write("=" * 78 + "\n")
        f.write("MISMATCH APPENDIX (AUTO-GENERATED)\n")
        f.write(f"GeneratedAt: {ts}\n")
        f.write(f"MismatchCaseCount: {len(cases)}\n")
        f.write("=" * 78 + "\n\n")

        if not cases:
            f.write("No mismatch cases found.\n")
            return

        for c in cases:
            f.write(
                f"[Case index={c['case_index']} | db_id={c['db_id']} | exact_match={c['exact_match']} | execution_match={c['execution_match']}]\n"
            )
            f.write(f"Question: {c['question']}\n")
            f.write(f"Input schema (db): {c['db_schema_summary']}\n")
            f.write(f"Gold SQL: {c['gold_sql']}\n")
            f.write(f"Pred SQL: {c['pred_sql']}\n")
            f.write(
                "Gold execution: "
                + (
                    f"ok=True, row_count={c['gold_exec']['row_count']}, preview={c['gold_exec']['rows_preview']}"
                    if c["gold_exec"]["ok"]
                    else f"ok=False, error={c['gold_exec']['error']}"
                )
                + "\n"
            )
            f.write(
                "Pred execution: "
                + (
                    f"ok=True, row_count={c['pred_exec']['row_count']}, preview={c['pred_exec']['rows_preview']}"
                    if c["pred_exec"]["ok"]
                    else f"ok=False, error={c['pred_exec']['error']}"
                )
                + "\n\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Append mismatch issue-case analysis to an existing evaluation result file "
            "using flexible input files."
        )
    )
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--gold-file", type=Path, required=True)
    parser.add_argument("--pred-file", type=Path, required=True)
    parser.add_argument("--question-file", type=Path, required=True)
    parser.add_argument("--tables-file", type=Path, required=True)
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--max-preview-rows", type=int, default=5)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument(
        "--only-execution-mismatch",
        action="store_true",
        help="Append only cases where execution_match = 0.",
    )
    args = parser.parse_args()

    if not args.eval_file.exists():
        raise FileNotFoundError(f"Eval file not found: {args.eval_file}")

    questions = load_questions(args.question_file)
    gold_sqls, gold_db_ids = load_gold_sql(args.gold_file)
    pred_sqls = load_pred_sql(args.pred_file)
    schema_map = load_schema_summary(args.tables_file)

    n = min(len(questions), len(gold_sqls), len(pred_sqls))
    mismatch_cases: list[dict] = []

    for i in range(n):
        q = questions[i]
        gold_sql = gold_sqls[i]
        pred_sql = pred_sqls[i]

        db_id = (q.get("db_id") or "").strip() or gold_db_ids[i]
        db_path = args.db_root / db_id / f"{db_id}.sqlite"
        if not db_id or not db_path.exists():
            continue

        exact = 1 if normalize_sql(gold_sql) == normalize_sql(pred_sql) else 0

        gold_exec = run_sql(db_path, gold_sql, args.max_preview_rows)
        pred_exec = run_sql(db_path, pred_sql, args.max_preview_rows)
        execution = (
            1
            if gold_exec["ok"]
            and pred_exec["ok"]
            and exec_match(gold_exec["rows"], pred_exec["rows"])
            else 0
        )

        if exact == 1 and execution == 1:
            continue

        # Optional strict filter requested by users who only care about
        # semantic execution errors rather than exact-match formatting gaps.
        if args.only_execution_mismatch and execution == 1:
            continue

        mismatch_cases.append(
            {
                "case_index": i,
                "db_id": db_id,
                "question": q.get("question", ""),
                "db_schema_summary": schema_map.get(db_id, "(schema not found)"),
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
                "exact_match": exact,
                "execution_match": execution,
                "gold_exec": {
                    "ok": gold_exec["ok"],
                    "row_count": gold_exec["row_count"],
                    "rows_preview": gold_exec["rows_preview"],
                    "error": gold_exec["error"],
                },
                "pred_exec": {
                    "ok": pred_exec["ok"],
                    "row_count": pred_exec["row_count"],
                    "rows_preview": pred_exec["rows_preview"],
                    "error": pred_exec["error"],
                },
            }
        )

        if args.max_cases is not None and len(mismatch_cases) >= args.max_cases:
            break

    append_mismatch_appendix(
        eval_file=args.eval_file,
        cases=mismatch_cases,
        backup=(not args.no_backup),
    )

    print(f"Loaded questions: {len(questions)}")
    print(f"Loaded gold SQL: {len(gold_sqls)}")
    print(f"Loaded pred SQL: {len(pred_sqls)}")
    print(f"Matched by index count: {n}")
    print(f"Mismatch cases appended: {len(mismatch_cases)}")
    print(f"Updated eval file: {args.eval_file}")


if __name__ == "__main__":
    main()
