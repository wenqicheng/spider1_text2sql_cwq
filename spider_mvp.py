# Purpose:
# Run the text2SQL MVP on Spider questions (single-example or batch JSONL) and
# generate prediction/gold/debug artifacts for downstream evaluation.
#
# Inputs:
# - CLI args: --questions-jsonl, --output-dir, --single-example, selection flags
# - Env var: OPENAI_API_KEY (optionally loaded from spider1_text2sql_cwq/.env)
# - Data files: Spider tables/dev/database under project spider_data fallback paths
#
# Outputs:
# - Writes pred/gold/report files under --output-dir
# - Executes predicted SQL on per-db SQLite files for debug execution_result
#
# Run:
# python spider1_text2sql_cwq/spider_mvp.py --questions-jsonl spider1_text2sql_cwq/questions/hardest_dev_per_db/hardest_questions.jsonl --output-dir spider1_text2sql_cwq/output/output_hardest_dev
import argparse
import json
import os
import re
import sqlite3
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


# ===== Single source of truth (Step 1) =====
PROJECT_ROOT = Path(__file__).resolve().parent
SPIDER_ROOT = PROJECT_ROOT.parent / "spider"

LOCAL_DATA_ROOT = PROJECT_ROOT / "spider_data"
FALLBACK_DATA_ROOT = SPIDER_ROOT / "spider_data"

DATA_ROOT = LOCAL_DATA_ROOT if LOCAL_DATA_ROOT.exists() else FALLBACK_DATA_ROOT
DEV_FILE = DATA_ROOT / "dev.json"
TABLES_FILE = DATA_ROOT / "tables.json"
DB_ROOT = DATA_ROOT / "database"

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "output_hardest_dev"
DEFAULT_HARDEST_DIR = PROJECT_ROOT / "questions" / "hardest_dev_per_db"
BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

MODEL_NAME = "gpt-4o-mini"

# Smoke-test scope first: 1 question / 1 DB
SAMPLE_SIZE = 1
TARGET_DB_ID = None  # e.g. "concert_singer"
EXAMPLE_INDEX = 0
TARGET_QUESTION = None  # exact match, e.g. "How many singers do we have?"

# Batch mode over hardest-per-db shortlist
RUN_BATCH_FROM_JSONL = True
HARDEST_QUESTIONS_FILE = DEFAULT_HARDEST_DIR / "hardest_questions.jsonl"
PRED_FILENAME = "pred_hardest.txt"
GOLD_FILENAME = "gold_hardest.txt"
REPORT_FILENAME = "report_hardest.jsonl"


def load_env_file(env_path: Path) -> None:
    """Lightweight .env loader (KEY=VALUE)."""
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def init_llm(model_name: str = MODEL_NAME, temperature: float = 0.0) -> ChatOpenAI:
    """Initialize OpenAI chat model using OPENAI_API_KEY from env/.env."""
    load_env_file(ENV_FILE)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            f"OPENAI_API_KEY not found. Set it in environment or {ENV_FILE}."
        )

    return ChatOpenAI(api_key=api_key, model=model_name, temperature=temperature)


def run_sql_query(query: str, db_path: Path) -> dict:
    """Execute SQL query and return structured result."""
    conn = None
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in (cursor.description or [])]

        return {
            "ok": True,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
        }
    except sqlite3.Error as err:
        return {"ok": False, "error": str(err)}
    finally:
        if conn:
            conn.close()


def load_tables_metadata() -> dict:
    """Load Spider tables metadata and map by db_id."""
    with TABLES_FILE.open("r", encoding="utf-8") as f:
        table_entries = json.load(f)

    return {entry["db_id"]: entry for entry in table_entries}


def format_schema(db_id: str, schema_map: dict) -> str:
    """Format compact schema text for one db_id (Option B: tables/columns/types + PK/FK)."""
    if db_id not in schema_map:
        available = ", ".join(sorted(schema_map.keys())[:10])
        raise KeyError(
            f"db_id '{db_id}' not found in tables metadata. Examples: {available}..."
        )

    schema = schema_map[db_id]
    table_names = schema.get("table_names_original") or schema.get("table_names")
    column_names = schema.get("column_names_original") or schema.get("column_names")
    column_types = schema.get("column_types", [])
    primary_keys = schema.get("primary_keys", [])
    foreign_keys = schema.get("foreign_keys", [])

    # Build table -> [(col_idx, col_name, col_type)]
    table_to_cols = {i: [] for i in range(len(table_names))}
    for col_idx, col in enumerate(column_names):
        table_idx, col_name = col
        if table_idx < 0:
            # Skip global '*' column at index 0
            continue
        col_type = column_types[col_idx] if col_idx < len(column_types) else "text"
        table_to_cols[table_idx].append((col_idx, col_name, col_type))

    lines = [f"Database: {db_id}", "", "Tables:"]
    for table_idx, table_name in enumerate(table_names):
        cols = table_to_cols.get(table_idx, [])
        col_fragments = [f"{name}:{ctype}" for _, name, ctype in cols]
        lines.append(f"- {table_name}({', '.join(col_fragments)})")

    lines.append("")
    lines.append("Primary Keys:")
    if primary_keys:
        for col_idx in primary_keys:
            table_idx, col_name = column_names[col_idx]
            if table_idx >= 0:
                lines.append(f"- {table_names[table_idx]}.{col_name}")
    else:
        lines.append("- (none)")

    lines.append("")
    lines.append("Foreign Keys:")
    if foreign_keys:
        for src_idx, dst_idx in foreign_keys:
            src_t_idx, src_col = column_names[src_idx]
            dst_t_idx, dst_col = column_names[dst_idx]
            if src_t_idx >= 0 and dst_t_idx >= 0:
                lines.append(
                    f"- {table_names[src_t_idx]}.{src_col} -> "
                    f"{table_names[dst_t_idx]}.{dst_col}"
                )
    else:
        lines.append("- (none)")

    return "\n".join(lines)


def clean_sql_output(raw_text: str) -> str:
    """Normalize model output into one SQL statement suitable for Spider predictions."""
    text = (raw_text or "").strip()

    text = re.sub(r"</?SQL>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```sql", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "")
    text = text.strip()

    if not text:
        return ""

    first_stmt = text.split(";", 1)[0].strip()
    if not first_stmt:
        return ""

    first_stmt = re.sub(r"\s+", " ", first_stmt).strip()
    return first_stmt + ";"


def generate_sql(question: str, db_id: str, schema_text: str, llm: ChatOpenAI) -> str:
    """Generate SQL using one direct LLM call with strict SQL-only instruction."""
    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are an expert SQLite SQL generator. "
                    "Return ONLY one executable SQL query and nothing else. "
                    "Do not include explanations, markdown, or extra text."
                ),
            ),
            (
                "human",
                (
                    "Database ID: {db_id}\n"
                    "Schema:\n{schema}\n\n"
                    "Question: {question}\n\n"
                    "Output only SQL."
                ),
            ),
        ]
    )

    prompt_value = prompt_template.invoke(
        {"db_id": db_id, "schema": schema_text, "question": question}
    )
    raw = llm.invoke(prompt_value).content
    return clean_sql_output(raw)


def load_dev_examples(
    limit: int | None = 1,
    target_db_id: str | None = None,
    target_question: str | None = None,
) -> list:
    """Load Spider dev examples with optional db/question filtering and limit."""
    with DEV_FILE.open("r", encoding="utf-8") as f:
        dev_examples = json.load(f)

    filtered = dev_examples

    if target_db_id:
        filtered = [ex for ex in filtered if ex.get("db_id") == target_db_id]

    if target_question:
        needle = target_question.strip().lower()
        filtered = [
            ex
            for ex in filtered
            if (ex.get("question") or "").strip().lower() == needle
        ]

    if limit is not None:
        filtered = filtered[:limit]

    return filtered


def load_jsonl_examples(jsonl_path: Path) -> list:
    """Load JSONL examples (one JSON object per line)."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    examples = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.strip()
            if not raw:
                continue
            try:
                examples.append(json.loads(raw))
            except json.JSONDecodeError as err:
                raise ValueError(
                    f"Invalid JSON on line {line_no} in {jsonl_path}: {err}"
                ) from err

    return examples


def write_batch_outputs(
    report_rows: list[dict],
    output_dir: Path,
    pred_filename: str,
    gold_filename: str,
    report_filename: str,
) -> tuple[Path, Path, Path]:
    """Write batch artifacts for evaluation and debugging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / pred_filename
    gold_path = output_dir / gold_filename
    report_path = output_dir / report_filename

    with pred_path.open("w", encoding="utf-8") as f:
        for row in report_rows:
            f.write((row.get("pred_sql") or "") + "\n")

    with gold_path.open("w", encoding="utf-8") as f:
        for row in report_rows:
            f.write(f"{row.get('gold_sql', '')}\t{row.get('db_id', '')}\n")

    with report_path.open("w", encoding="utf-8") as f:
        for row in report_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return pred_path, gold_path, report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spider MVP runner with flexible input/output paths."
    )
    parser.add_argument(
        "--questions-jsonl",
        type=Path,
        default=HARDEST_QUESTIONS_FILE,
        help="Batch JSONL input file (e.g., hardest_dev_per_db or hardest_training_per_db)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write pred/gold/report artifacts",
    )
    parser.add_argument(
        "--pred-file",
        type=str,
        default=PRED_FILENAME,
        help="Predicted SQL filename under --output-dir",
    )
    parser.add_argument(
        "--gold-file",
        type=str,
        default=GOLD_FILENAME,
        help="Gold SQL filename under --output-dir",
    )
    parser.add_argument(
        "--report-file",
        type=str,
        default=REPORT_FILENAME,
        help="Debug report JSONL filename under --output-dir",
    )
    parser.add_argument(
        "--single-example",
        action="store_true",
        help="Run single-example mode (uses dev.json selection settings)",
    )
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--target-db-id", type=str, default=TARGET_DB_ID)
    parser.add_argument("--example-index", type=int, default=EXAMPLE_INDEX)
    parser.add_argument("--target-question", type=str, default=TARGET_QUESTION)
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    return parser.parse_args()


def validate_paths() -> None:
    """Validate required Spider paths and create outputs directory."""
    missing = []

    if not DEV_FILE.exists():
        missing.append(str(DEV_FILE))
    if not TABLES_FILE.exists():
        missing.append(str(TABLES_FILE))
    if not DB_ROOT.exists():
        missing.append(str(DB_ROOT))

    if missing:
        raise FileNotFoundError(
            "Missing required path(s):\n- "
            + "\n- ".join(missing)
            + "\n\n"
            + "Tip: place Spider data under either:\n"
            + f"- {LOCAL_DATA_ROOT}\n"
            + f"- {FALLBACK_DATA_ROOT}"
        )


def main() -> None:
    args = parse_args()
    run_batch_from_jsonl = not args.single_example

    print("Step 1 config/path validation passed.")
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"DATA_ROOT: {DATA_ROOT}")
    print(f"DEV_FILE: {DEV_FILE}")
    print(f"TABLES_FILE: {TABLES_FILE}")
    print(f"DB_ROOT: {DB_ROOT}")
    print(f"OUTPUT_DIR: {args.output_dir}")
    print(f"MODEL_NAME: {args.model_name}")
    print(f"SAMPLE_SIZE: {args.sample_size}")
    print(f"TARGET_DB_ID: {args.target_db_id}")
    print(f"EXAMPLE_INDEX: {args.example_index}")
    print(f"TARGET_QUESTION: {args.target_question}")
    print(f"RUN_BATCH_FROM_JSONL: {run_batch_from_jsonl}")
    print(f"QUESTIONS_JSONL: {args.questions_jsonl}")
    print(f"OUTPUT_FILES: {args.pred_file}, {args.gold_file}, {args.report_file}")

    validate_paths()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("\nStep 2 utility wiring: initializing LLM client...")
    llm = init_llm(model_name=args.model_name)
    print("LLM initialization passed.")

    sanity_db = DB_ROOT / "concert_singer" / "concert_singer.sqlite"
    if sanity_db.exists():
        sanity_result = run_sql_query("SELECT 1 as ok;", sanity_db)
        print(f"SQLite sanity check on {sanity_db.name}: {sanity_result}")
    else:
        print(f"SQLite sanity check skipped, file not found: {sanity_db}")

    schema_map = load_tables_metadata()

    if run_batch_from_jsonl:
        batch_examples = load_jsonl_examples(args.questions_jsonl)
        if not batch_examples:
            raise ValueError(f"No examples found in {args.questions_jsonl}")

        if args.target_db_id:
            batch_examples = [
                ex for ex in batch_examples if ex.get("db_id") == args.target_db_id
            ]
            if not batch_examples:
                raise ValueError(
                    f"No batch examples match TARGET_DB_ID={args.target_db_id}"
                )

        report_rows = []
        gen_error_count = 0
        exec_error_count = 0

        for idx, ex in enumerate(batch_examples):
            db_id = ex.get("db_id", "")
            question = ex.get("question", "")
            gold_sql = ex.get("query", "")

            row = {
                "idx": idx,
                "source_index": ex.get("source_index"),
                "hardness": ex.get("hardness"),
                "db_id": db_id,
                "question": question,
                "gold_sql": gold_sql,
                "pred_sql": "",
                "generation_error": None,
                "execution_result": None,
            }

            try:
                schema_text = format_schema(db_id, schema_map)
                pred_sql = generate_sql(question, db_id, schema_text, llm)
                if not pred_sql:
                    raise ValueError("Empty SQL generated")
                row["pred_sql"] = pred_sql
            except Exception as err:
                gen_error_count += 1
                row["generation_error"] = str(err)
                row["pred_sql"] = "SELECT 1;"

            db_file = DB_ROOT / db_id / f"{db_id}.sqlite"
            exec_result = run_sql_query(row["pred_sql"], db_file)
            if not exec_result.get("ok", False):
                exec_error_count += 1
            row["execution_result"] = exec_result

            report_rows.append(row)

        pred_path, gold_path, report_path = write_batch_outputs(
            report_rows=report_rows,
            output_dir=args.output_dir,
            pred_filename=args.pred_file,
            gold_filename=args.gold_file,
            report_filename=args.report_file,
        )

        print("\nBatch run complete (hardest_questions.jsonl):")
        print(f"- total_examples: {len(report_rows)}")
        print(f"- generation_errors: {gen_error_count}")
        print(f"- execution_errors: {exec_error_count}")
        print(f"- pred_file: {pred_path}")
        print(f"- gold_file: {gold_path}")
        print(f"- report_file: {report_path}")
        return

    # Selection policy:
    # - If TARGET_DB_ID / TARGET_QUESTION is set, filter first and do not apply SAMPLE_SIZE.
    # - If no filters are set, keep prior smoke-test behavior (first SAMPLE_SIZE examples).
    use_filters = bool(args.target_db_id or args.target_question)
    dev_examples = load_dev_examples(
        limit=None if use_filters else args.sample_size,
        target_db_id=args.target_db_id,
        target_question=args.target_question,
    )
    if not dev_examples:
        raise ValueError(
            "No matching examples found in dev.json for current selection settings: "
            f"TARGET_DB_ID={args.target_db_id}, TARGET_QUESTION={args.target_question}"
        )

    if args.example_index < 0 or args.example_index >= len(dev_examples):
        raise IndexError(
            f"EXAMPLE_INDEX={args.example_index} out of range for {len(dev_examples)} "
            "selected example(s)."
        )

    example = dev_examples[args.example_index]
    ex_db_id = example["db_id"]
    ex_question = example["question"]
    ex_gold = example["query"]

    schema_text = format_schema(ex_db_id, schema_map)
    print(f"\nSchema formatter smoke test ({ex_db_id}):")
    print(schema_text)

    pred_sql = generate_sql(ex_question, ex_db_id, schema_text, llm)

    print("\nStep 3 SQL generation smoke test:")
    print(f"db_id: {ex_db_id}")
    print(f"question: {ex_question}")
    print(f"gold_sql: {ex_gold}")
    print(f"pred_sql: {pred_sql}")

    ex_db_file = DB_ROOT / ex_db_id / f"{ex_db_id}.sqlite"
    exec_result = run_sql_query(pred_sql, ex_db_file)
    print(f"execution_result: {exec_result}")


if __name__ == "__main__":
    main()
