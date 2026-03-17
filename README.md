# spider1_text2sql_cwq: Spider MVP Notes

## Goal

This folder contains our learning + MVP implementation for Spider text-to-SQL evaluation:

1. Pick a focused dev subset (hardest-per-db shortlist)
2. Generate SQL with an LLM
3. Execute predicted SQL on SQLite databases
4. Evaluate with Spider official `evaluation.py`


## What we built

### 1) `questions/hardest_dev_per_db/select_hardest_dev_per_db.py`

Builds one-example-per-database shortlist from Spider `dev.json`.

- Hardness rank used: `extra > hard > medium > easy`
- Tie-breaker: earliest source index

Outputs under `questions/hardest_dev_per_db/`:

- `hardest_questions.jsonl` (question/query metadata per DB)
- `hardest_gold.txt` (Spider eval format: `gold_sql\t<db_id>`)
- `hardest_summary.txt` (human-readable shortlist)


### 2) `spider_mvp.py`

End-to-end MVP runner:

- loads `.env` (`OPENAI_API_KEY`)
- formats schema from `spider_data/tables.json`
- prompts model (`gpt-4o-mini`) to generate SQL
- executes SQL on corresponding SQLite DB
- writes artifacts for evaluation/debugging

Current batch mode reads:

- `questions/hardest_dev_per_db/hardest_questions.jsonl`

Current outputs are written to:

- `output/output_hardest_dev/pred_hardest.txt`
- `output/output_hardest_dev/gold_hardest.txt`
- `output/output_hardest_dev/report_hardest.jsonl`


## Output artifacts and what each means

In `output/output_hardest_dev/`:

- `pred_hardest.txt`: one predicted SQL per line
- `gold_hardest.txt`: Spider evaluator gold format (`gold_sql\t<db_id>`)
- `report_hardest.jsonl`: per-example debug records including:
  - question, db_id, gold_sql, pred_sql
  - generation_error
  - `execution_result` (ok/columns/rows/row_count from MVP direct execution)
- `eval.txt`: optional local evaluation output

For hardest training runs, use a separate directory:

- `output/output_hardest_training/`


## Evaluation we ran

Evaluator command pattern:

```bash
python ../spider/evaluation.py \
  --gold output/output_hardest_dev/gold_hardest.txt \
  --pred output/output_hardest_dev/pred_hardest.txt \
  --db ../spider/spider_data/database \
  --table ../spider/spider_data/tables.json \
  --etype all > output/output_hardest_dev/eval.txt 2>&1
```

`--etype all` includes:

- execution accuracy
- exact match
- partial/component matching metrics


## Current results snapshot (example from `eval.txt`)

- total examples: `20`
- execution accuracy: `0.800`
- exact match: `0.800`
- counts by hardness:
  - easy: 18
  - medium: 1
  - hard: 1
  - extra: 0

The evaluator also logged `eval_err_num: 3` (3 predictions could not be fully parsed by Spider SQL parser during matching evaluation).


## Key learnings

1. **Spider evaluator is strict**
   - SQLs can be semantically close yet fail exact match due to structural differences.

2. **Execution accuracy is result-based**
   - Evaluator runs predicted and gold SQL and compares returned values under its comparison logic.

3. **Environment dependencies matter**
   - `evaluation.py` depends on NLTK tokenization resources through `process_sql.py`.
   - Missing `punkt_tab` initially blocked evaluation.

4. **Alias/format variants can affect parser/evaluator behavior**
   - Some generated SQL forms are executable but can still produce parse/eval errors in official matching pipeline.


## Recommended next steps

1. Case-by-case inspect the 4 problematic examples (rows returned by pred vs gold).
2. Add SQL normalization/rewrite rules before evaluation (e.g., reduce alias variance when possible).
3. Improve prompt constraints for Spider-safe SQL forms.
4. Add a retry path when generated SQL fails parser compatibility.


## Quick run checklist

1. Generate dev shortlist:

```bash
python spider1_text2sql_cwq/questions/hardest_dev_per_db/select_hardest_dev_per_db.py
```

2. Generate predictions + execution report:

```bash
python spider_mvp.py \
  --questions-jsonl questions/hardest_dev_per_db/hardest_questions.jsonl \
  --output-dir output/output_hardest_dev
```

3. Evaluate dev run with Spider official script:

```bash
python ../spider/evaluation.py --gold output/output_hardest_dev/gold_hardest.txt --pred output/output_hardest_dev/pred_hardest.txt --db ../spider/spider_data/database --table ../spider/spider_data/tables.json --etype all > output/output_hardest_dev/eval.txt 2>&1
```

4. Run hardest training 100-question batch:

```bash
python spider_mvp.py \
  --questions-jsonl questions/hardest_training_per_db/hardest_questions.jsonl \
  --output-dir output/output_hardest_training
```

5. Evaluate hardest training run:

```bash
python ../spider/evaluation.py --gold output/output_hardest_training/gold_hardest.txt --pred output/output_hardest_training/pred_hardest.txt --db ../spider/spider_data/database --table ../spider/spider_data/tables.json --etype all > output/output_hardest_training/eval.txt 2>&1
```

## End-to-End Workflow Commands (Exact runbook used)

Use these commands from:

`/Users/mingzhoufu/Documents/Workspace`

### Step 1) Run Spider MVP and write outputs

```bash
/Users/mingzhoufu/Documents/Workspace/spider1_text2sql_cwq/.venv_eval/bin/python spider1_text2sql_cwq/spider_mvp.py \
  --questions-jsonl spider1_text2sql_cwq/questions/hardest_dev_per_db/hardest_questions.jsonl \
  --output-dir spider1_text2sql_cwq/output/output_hardest_dev
```

Produces:
- `spider1_text2sql_cwq/output/output_hardest_dev/pred_hardest.txt`
- `spider1_text2sql_cwq/output/output_hardest_dev/gold_hardest.txt`
- `spider1_text2sql_cwq/output/output_hardest_dev/report_hardest.jsonl`

### Step 2) Run test-suite evaluation and save into `evaluation/`

```bash
TS=$(date +%Y%m%dT%H%M%S)
OUT="spider1_text2sql_cwq/evaluation/Project-Spider1Text2SqlCwq__Evaluator-TestSuiteSqlEval__Split-HardestDev__EvalType-All__Gold-GoldHardest__Pred-PredHardest__RunAt-${TS}.txt"

/Users/mingzhoufu/Documents/Workspace/spider1_text2sql_cwq/.venv_eval/bin/python test-suite-sql-eval/evaluation.py \
  --gold spider1_text2sql_cwq/output/output_hardest_dev/gold_hardest.txt \
  --pred spider1_text2sql_cwq/output/output_hardest_dev/pred_hardest.txt \
  --db test-suite-sql-eval/database \
  --table test-suite-sql-eval/tables.json \
  --etype all \
  > "$OUT" 2>&1
```

Produces:
- `spider1_text2sql_cwq/evaluation/Project-...__RunAt-${TS}.txt`

### Step 3) Append issue-case mismatch analysis into eval file

```bash
/Users/mingzhoufu/Documents/Workspace/spider1_text2sql_cwq/.venv_eval/bin/python spider1_text2sql_cwq/generate_issue_case_analysis.py \
  --eval-file "$OUT" \
  --gold-file spider1_text2sql_cwq/output/output_hardest_dev/gold_hardest.txt \
  --pred-file spider1_text2sql_cwq/output/output_hardest_dev/pred_hardest.txt \
  --question-file spider1_text2sql_cwq/questions/hardest_dev_per_db/hardest_questions.jsonl \
  --tables-file test-suite-sql-eval/tables.json \
  --db-root test-suite-sql-eval/database
```

Produces:
- Appended `MISMATCH APPENDIX` at end of `"$OUT"`
- One-time backup `"$OUT".bak` (if not already present)

### Step 4) Verify appendix exists

```bash
tail -n 80 "$OUT"
```

You should see:
- `MISMATCH APPENDIX (AUTO-GENERATED)`
- `MismatchCaseCount: ...`
