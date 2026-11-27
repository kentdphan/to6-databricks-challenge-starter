# Databricks notebook source
# /// script
# [tool.databricks.environment]
# base_environment = "databricks_ai_v6"
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Prepare the next team's dataset
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and verify each stage yourself.

# COMMAND ----------

import hashlib

INPUT_SCHEMA = "training.to6_challenge3_inputs"
INITIAL_TABLE = f"{INPUT_SCHEMA}.returns_initial"
CORRECTED_TABLE = f"{INPUT_SCHEMA}.returns_corrected"
LINEAGE_VIEW = f"{INPUT_SCHEMA}.source_lineage"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
OUTPUT_SCHEMA = "training.to6_c3_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]
print({"input_schema": INPUT_SCHEMA, "output_schema": OUTPUT_SCHEMA})

# COMMAND ----------

# DBTITLE 1,Practice: SQL connection check
# MAGIC %sql
# MAGIC SELECT 1 AS connection_check

# COMMAND ----------

# DBTITLE 1,Practice: save connection result to file
from pathlib import Path
import json

# Absolute path of this Git folder (includes /Workspace/).
repo_root = Path("/Workspace/Users/kent.d.phan2.irs@catalyte.ai/to6-databricks-challenge-starter")
assert (repo_root / "README.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(repo_root / "outputs").mkdir(exist_ok=True)
(repo_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

# DBTITLE 1,Run context, output names and export paths
import json
import uuid
from datetime import datetime, timezone
from functools import reduce
from pathlib import Path

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

# --- Run reference (notebook URL + execution timestamp) ---
_ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
NOTEBOOK_PATH = _ctx.notebookPath().get()
_host = _ctx.browserHostName().get()
try:
    _nb_id = _ctx.tags().get("notebookId").get()
except Exception:
    _nb_id = None
NOTEBOOK_URL = f"https://{_host}/editor/notebooks/{_nb_id}" if _nb_id else f"https://{_host}/#workspace{NOTEBOOK_PATH}"
RUN_STARTED_AT = datetime.now(timezone.utc)
RUN_STAMP = RUN_STARTED_AT.strftime("%Y%m%dT%H%M%SZ")
RUN_ID = f"{RUN_STAMP}_{uuid.uuid4().hex[:6]}"

# --- Git folder paths for exports (relative to this notebook's folder) ---
REPO_ROOT = Path("/Workspace" + NOTEBOOK_PATH).parent
assert (REPO_ROOT / "README.md").is_file(), "Check the Git folder path"
OUTPUTS = REPO_ROOT / "outputs"
RUNS_DIR = OUTPUTS / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

# --- Output tables (all in the assigned schema only) ---
FEATURES_TABLE = f"{OUTPUT_SCHEMA}.return_features"
REJECTED_TABLE = f"{OUTPUT_SCHEMA}.initial_rejected_records"
SPLITS = {"features_train": 2022, "features_validation": 2023, "features_test": 2024}
SPLIT_TABLES = {name: f"{OUTPUT_SCHEMA}.{name}" for name in SPLITS}
FEATURE_COLUMNS = ["return_id", "tax_year", "deduction_to_income"]
REQUIRED_FIELDS = ["return_id", "tax_year", "income", "deduction"]


def export_csv(df, filename):
    """Small synthetic export, sorted for stable diffs; nulls written as empty cells."""
    pdf = df.orderBy("return_id").toPandas().convert_dtypes()
    pdf.to_csv(OUTPUTS / filename, index=False)
    return pdf


print(json.dumps({"run_id": RUN_ID, "executed_at_utc": RUN_STARTED_AT.isoformat(timespec="seconds"),
                  "notebook_url": NOTEBOOK_URL, "output_schema": OUTPUT_SCHEMA, "repo_root": str(REPO_ROOT)}, indent=2))

# COMMAND ----------

# DBTITLE 1,Section 1 overview and source references
# MAGIC %md
# MAGIC ## 1. Understand the input
# MAGIC Record Catalog descriptions, sample observations and the supplied lineage source.
# MAGIC
# MAGIC **Source references**
# MAGIC * Inputs: `training.to6_challenge3_inputs.returns_initial` and `training.to6_challenge3_inputs.returns_corrected` (read-only, managed Delta tables).
# MAGIC * Lineage: the supplied view `training.to6_challenge3_inputs.source_lineage` maps both deliveries to the upstream table `training.to6_challenge3_inputs.parsed_source` ("created by SQL from the named upstream table"; the view does not claim a Catalog UI lineage check).
# MAGIC * Catalog descriptions (queried below from `information_schema.tables`) state that one row is one return, `return_id` identifies the return and `taxpayer_id` identifies a filer who may recur across years; amounts are nonnegative and zero income is valid.
# MAGIC
# MAGIC **Relevant fields**: `return_id` (uniqueness key), `tax_year` (split key), `income` and `deduction` (ratio inputs). `taxpayer_id` is not needed downstream and is excluded from outputs under the need-to-know rule.

# COMMAND ----------

# DBTITLE 1,Catalog descriptions of input tables
# Table-level descriptions as recorded in Unity Catalog
display(spark.sql("""
    SELECT table_name, table_type, comment
    FROM training.information_schema.tables
    WHERE table_schema = 'to6_challenge3_inputs'
    ORDER BY table_name
"""))

# Column types of the two deliveries (identical schemas expected)
for t in [INITIAL_TABLE, CORRECTED_TABLE]:
    print(t, spark.table(t).dtypes)

# COMMAND ----------

# DBTITLE 1,Supplied lineage view
display(spark.table(LINEAGE_VIEW))

# COMMAND ----------

# DBTITLE 1,Sample rows from both batches
# At least three sample rows from each delivery
print("returns_initial sample")
display(spark.table(INITIAL_TABLE).orderBy("return_id", "tax_year").limit(5))
print("returns_corrected sample")
display(spark.table(CORRECTED_TABLE).orderBy("return_id", "tax_year").limit(5))

# COMMAND ----------

# DBTITLE 1,Full-batch profile: rows by year, missing, duplicates, zero income
def profile_by_year(table_name):
    df = spark.table(table_name)
    any_missing = reduce(lambda a, b: a | b, [F.col(c).isNull() for c in REQUIRED_FIELDS])
    return (df.groupBy("tax_year")
              .agg(F.count("*").alias("rows"),
                   F.countDistinct("return_id").alias("distinct_return_ids"),
                   F.sum(any_missing.cast("int")).alias("rows_missing_required"),
                   F.sum((F.col("income") == 0).cast("int")).alias("zero_income_rows"))
              .withColumn("batch", F.lit(table_name.split(".")[-1]))
              .select("batch", "tax_year", "rows", "distinct_return_ids", "rows_missing_required", "zero_income_rows"))

print("Returns by year (full batch)")
display(profile_by_year(INITIAL_TABLE).unionByName(profile_by_year(CORRECTED_TABLE)).orderBy("batch", "tax_year"))

print("Missing required values per field (full batch)")
display(spark.createDataFrame(
    [(t.split(".")[-1], c, spark.table(t).where(F.col(c).isNull()).count())
     for t in [INITIAL_TABLE, CORRECTED_TABLE] for c in REQUIRED_FIELDS],
    "batch string, field string, null_rows long"))

for t in [INITIAL_TABLE, CORRECTED_TABLE]:
    df = spark.table(t)
    dups = df.groupBy("return_id").count().where("count > 1")
    print(f"{t}: duplicated return_ids")
    display(df.join(dups.select("return_id"), "return_id").orderBy("return_id"))
    print(f"{t}: rows with a missing required value")
    display(df.where(reduce(lambda a, b: a | b, [F.col(c).isNull() for c in REQUIRED_FIELDS])))
    print(f"{t}: zero-income rows (valid, ratio will be null)")
    display(df.where(F.col("income") == 0).orderBy("return_id"))

# COMMAND ----------

# DBTITLE 1,Section 1 findings
# MAGIC %md
# MAGIC **Findings and how they shape the next steps**
# MAGIC * `returns_initial` has 13 rows but only 12 distinct `return_id`s: `R01` (2022) appears twice as an exact duplicate, and `R02` (2022) has a null `income`. 2022 therefore shows 5 rows / 4 IDs / 1 missing. This batch breaks both the completeness and uniqueness rules, so Section 2 must reject it before any feature write.
# MAGIC * `returns_corrected` has 12 rows (4 per year 2022, 2023, 2024), 12 distinct IDs and no missing required values; the same rules are reapplied to it in Section 2 rather than trusting this profile.
# MAGIC * Zero income occurs in both batches for `R03` (2022) and `R09` (2024). Zero income is valid, so these rows are kept and their `deduction_to_income` must be null (no division by zero, no imputation). `R03` becomes the zero-income readback case in Section 3.
# MAGIC * No negative amounts appear; nonnegativity is still enforced as a check.
# MAGIC * `R02` in the corrected batch has `income = 200`; the null in the initial batch must not be replaced with zero, which would wrongly produce a null ratio instead of 0.165.

# COMMAND ----------

# DBTITLE 1,Section 2 overview and rules
# MAGIC %md
# MAGIC ## 2. Decide which batch is usable
# MAGIC Keep the initial rejection evidence and apply the same checks to the replacement.
# MAGIC
# MAGIC **Rules (same code for both batches)**
# MAGIC * Completeness: `return_id`, `tax_year`, `income` and `deduction` must all be non-null.
# MAGIC * Uniqueness: each non-null `return_id` must occur exactly once.
# MAGIC * Validity: `income` and `deduction` must be nonnegative (zero allowed).
# MAGIC
# MAGIC The feature writer `save_return_features()` calls the gate first, so a failing batch raises `DataQualityError` and nothing is written. Failing rows are kept as-is (no deletion, no zero-filling) in `initial_rejected_records` with their reasons.

# COMMAND ----------

# DBTITLE 1,Quality rules, gate and gated feature writer
class DataQualityError(Exception):
    """Raised when a batch fails a required-value, uniqueness or validity rule."""


def find_violations(table_name):
    """Every input row that breaks at least one rule, unchanged, with all reasons it fails."""
    df = spark.table(table_name)
    id_count = F.count(F.lit(1)).over(Window.partitionBy("return_id"))
    reasons = F.array(
        *[F.when(F.col(c).isNull(), F.lit(f"completeness: required field {c} is null")) for c in REQUIRED_FIELDS],
        F.when(F.col("return_id").isNotNull() & (F.col("_id_count") > 1),
               F.format_string("uniqueness: return_id %s occurs %d times", F.col("return_id"), F.col("_id_count"))),
        F.when((F.col("income") < 0) | (F.col("deduction") < 0), F.lit("validity: negative amount")),
    )
    return (df.withColumn("_id_count", id_count)
              .withColumn("_reasons", F.filter(reasons, lambda r: r.isNotNull()))
              .where(F.size("_reasons") > 0)
              .select(*df.columns, F.array_join("_reasons", "; ").alias("rejection_reason"))
              .withColumn("source_table", F.lit(table_name)))


def check_summary(table_name):
    """Rule-level results for a whole batch."""
    df = spark.table(table_name)
    s = df.agg(
        F.count("*").alias("rows"),
        F.countDistinct("return_id").alias("distinct_return_ids"),
        *[F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in REQUIRED_FIELDS],
        F.sum(((F.col("income") < 0) | (F.col("deduction") < 0)).cast("int")).alias("negative_amount_rows"),
    ).first().asDict()
    s["duplicated_return_ids"] = df.where("return_id IS NOT NULL").groupBy("return_id").count().where("count > 1").count()
    s["completeness_pass"] = all(s[f"null_{c}"] == 0 for c in REQUIRED_FIELDS)
    s["uniqueness_pass"] = s["duplicated_return_ids"] == 0
    s["validity_pass"] = s["negative_amount_rows"] == 0
    s["affected_rows"] = find_violations(table_name).count()
    s["batch_usable"] = s["completeness_pass"] and s["uniqueness_pass"] and s["validity_pass"] and s["affected_rows"] == 0
    return {"table": table_name, **s}


def assert_batch_usable(table_name):
    s = check_summary(table_name)
    if not s["batch_usable"]:
        failed = [r for r in ("completeness", "uniqueness", "validity") if not s[f"{r}_pass"]]
        raise DataQualityError(f"{table_name} rejected: failed {failed}; {s['affected_rows']} affected rows")
    return s


def build_features(df):
    """deduction_to_income = deduction / income; null when income is 0."""
    ratio = F.when(F.col("income") == 0, F.lit(None).cast("double")) \
             .otherwise(F.col("deduction").cast("double") / F.col("income").cast("double"))
    return df.select("return_id", "tax_year", ratio.alias("deduction_to_income"))


def save_return_features(source_table):
    """Gate first; only a batch that passes every rule is written (overwrite, never append)."""
    summary = assert_batch_usable(source_table)
    (build_features(spark.table(source_table))
        .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(FEATURES_TABLE))
    return summary


def table_version(name):
    if not spark.catalog.tableExists(name):
        return None
    return spark.sql(f"DESCRIBE HISTORY {name} LIMIT 1").first()["version"]

# COMMAND ----------

# DBTITLE 1,Attempt initial batch: gate rejects it before any feature write
features_version_before = table_version(FEATURES_TABLE)
initial_summary = check_summary(INITIAL_TABLE)

try:
    save_return_features(INITIAL_TABLE)
    raise AssertionError("Initial batch unexpectedly passed the gate")
except DataQualityError as err:
    rejection_message = str(err)
print("REJECTED:", rejection_message)

# The feature table must be untouched by the rejected attempt
features_version_after = table_version(FEATURES_TABLE)
assert features_version_after == features_version_before, "Feature table changed during rejected run"

# Preserve the affected records exactly as delivered, with reasons
(find_violations(INITIAL_TABLE)
    .withColumn("rejected_run_id", F.lit(RUN_ID))
    .withColumn("rejected_at_utc", F.lit(RUN_STARTED_AT.isoformat(timespec="seconds")))
    .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(REJECTED_TABLE))
saved_rejected = spark.table(REJECTED_TABLE)
assert saved_rejected.count() == initial_summary["affected_rows"] == 3
display(saved_rejected.orderBy("return_id"))
export_csv(saved_rejected, "initial_rejected_records.csv")

initial_rejection = {
    "run_id": RUN_ID,
    "executed_at_utc": RUN_STARTED_AT.isoformat(timespec="seconds"),
    "notebook_url": NOTEBOOK_URL,
    "source_table": INITIAL_TABLE,
    "source_table_version": table_version(INITIAL_TABLE),
    "decision": "REJECTED",
    "error": rejection_message,
    "rule_results": initial_summary,
    "feature_table_version_before": features_version_before,
    "feature_table_version_after": features_version_after,
    "affected_records_table": REJECTED_TABLE,
    "affected_records_export": "outputs/initial_rejected_records.csv",
    "next_action": "Use returns_corrected after it passes the same rules.",
}
(OUTPUTS / "initial_rejection.json").write_text(json.dumps(initial_rejection, indent=2, default=str) + "\n", encoding="utf-8")
print(json.dumps(initial_rejection, indent=2, default=str))

# COMMAND ----------

# DBTITLE 1,Assess corrected batch with the same rules
corrected_summary = check_summary(CORRECTED_TABLE)
display(pd.DataFrame([initial_summary, corrected_summary]).set_index("table").T.reset_index(names="check").astype(str))

assert find_violations(CORRECTED_TABLE).count() == 0
assert corrected_summary["batch_usable"], corrected_summary
print("ACCEPTED:", CORRECTED_TABLE, "passes completeness, uniqueness and validity;",
      corrected_summary["rows"], "returns accepted")

# COMMAND ----------

# DBTITLE 1,Section 2 decision
# MAGIC %md
# MAGIC **Decision**
# MAGIC * `returns_initial` is **rejected**. Three of its 13 rows are affected: both copies of `R01` (2022, income 100, deduction 20) break uniqueness (`return_id R01 occurs 2 times`), and `R02` (2022, income null, deduction 33) breaks completeness (`required field income is null`). The gate raised before the writer ran, and the feature table version is asserted unchanged. The affected rows and reasons are kept in `initial_rejected_records`, `outputs/initial_rejected_records.csv` and `outputs/initial_rejection.json`.
# MAGIC * Dropping the duplicate or setting `R02` income to 0 would hide the defect and give `R02` the wrong ratio. Instead, the next step is to use the replacement delivery.
# MAGIC * `returns_corrected` passes all three rules: 12 rows, 12 distinct IDs, no nulls, no negative amounts. It is the only source used for the features below.

# COMMAND ----------

# DBTITLE 1,Section 3 overview
# MAGIC %md
# MAGIC ## 3. Deliver a checked feature table
# MAGIC Implement the task's data contract and verify the saved result by reading it back.
# MAGIC
# MAGIC **Contract for `return_features`**: exactly `return_id` (string), `tax_year` (int), `deduction_to_income` (double) = `deduction / income`, null when `income = 0`. One row per accepted return. `taxpayer_id`, `income` and `deduction` are excluded (need-to-know).

# COMMAND ----------

# DBTITLE 1,Write return_features from corrected batch
accepted_summary = save_return_features(CORRECTED_TABLE)  # gate runs first inside
print("Wrote", FEATURES_TABLE, "version", table_version(FEATURES_TABLE))

# COMMAND ----------

# DBTITLE 1,Read back saved features and verify contract
saved = spark.table(FEATURES_TABLE)  # read back from the catalog, not the in-memory DataFrame
source = spark.table(CORRECTED_TABLE)

# 1. Exact columns and types; no filer identifier or raw amounts
assert saved.columns == FEATURE_COLUMNS, saved.columns
assert dict(saved.dtypes) == {"return_id": "string", "tax_year": "int", "deduction_to_income": "double"}, saved.dtypes

# 2. Every accepted return exactly once
n_saved, n_ids, n_src = saved.count(), saved.select("return_id").distinct().count(), source.count()
assert n_saved == n_ids == n_src == 12, (n_saved, n_ids, n_src)
assert saved.select("return_id", "tax_year").exceptAll(source.select("return_id", "tax_year")).count() == 0
assert source.select("return_id", "tax_year").exceptAll(saved.select("return_id", "tax_year")).count() == 0

# 3. Nonzero case: expected value derived from the source row with plain Python arithmetic
r01_src = source.where("return_id = 'R01'").first()
expected_r01 = r01_src["deduction"] / r01_src["income"]           # 20 / 100
assert (r01_src["income"], r01_src["deduction"]) == (100, 20) and expected_r01 == 0.2
actual_r01 = saved.where("return_id = 'R01'").first()["deduction_to_income"]
assert abs(actual_r01 - expected_r01) < 1e-12, (actual_r01, expected_r01)

# 4. Zero-income case: kept, ratio null
zero_ids = sorted(r["return_id"] for r in source.where("income = 0").collect())
zero_rows = {r["return_id"]: r["deduction_to_income"] for r in saved.where(F.col("return_id").isin(zero_ids)).collect()}
assert zero_ids == ["R03", "R09"] and set(zero_rows) == set(zero_ids) and all(v is None for v in zero_rows.values()), zero_rows

# 5. Every row matches an independent Python recomputation from the source
expected_all = {r["return_id"]: (r["tax_year"], None if r["income"] == 0 else r["deduction"] / r["income"]) for r in source.collect()}
actual_all = {r["return_id"]: (r["tax_year"], r["deduction_to_income"]) for r in saved.collect()}
mismatches = [k for k in expected_all if actual_all.get(k) != expected_all[k]]
assert not mismatches, mismatches

feature_checks = {
    "columns": saved.columns, "rows": n_saved, "distinct_return_ids": n_ids, "source_rows": n_src,
    "nonzero_case": {"return_id": "R01", "income": 100, "deduction": 20, "expected": expected_r01, "actual": actual_r01},
    "zero_income_cases": zero_rows, "row_level_mismatches": mismatches,
}
print(json.dumps(feature_checks, indent=2))
display(saved.orderBy("return_id"))
export_csv(saved, "return_features.csv")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Make the handoff usable
# MAGIC Save the required year tables. Keep references and IDs-and-values evidence for two successful runs.
# MAGIC Write SUBMISSION.md and the small exports inside this Databricks Git folder.

# COMMAND ----------

# DBTITLE 1,Save year splits from saved features and verify
features = spark.table(FEATURES_TABLE)
for name, year in SPLITS.items():
    (features.where(F.col("tax_year") == year)
        .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(SPLIT_TABLES[name]))

split_checks = {}
split_dfs = {name: spark.table(SPLIT_TABLES[name]) for name in SPLITS}
for name, year in SPLITS.items():
    df = split_dfs[name]
    assert df.columns == FEATURE_COLUMNS
    wrong_year = df.where(F.col("tax_year") != year).count()
    rows, ids = df.count(), df.select("return_id").distinct().count()
    expected_rows = features.where(F.col("tax_year") == year).count()
    assert wrong_year == 0 and rows == ids == expected_rows > 0, (name, wrong_year, rows, ids, expected_rows)
    split_checks[name] = {"tax_year": year, "rows": rows, "distinct_return_ids": ids, "wrong_year_rows": wrong_year}

# Every accepted return in exactly one split, with identical values
union = reduce(lambda a, b: a.unionByName(b), split_dfs.values())
assert union.count() == features.count() == union.select("return_id").distinct().count()
assert union.exceptAll(features).count() == 0 and features.exceptAll(union).count() == 0
assert features.where(~F.col("tax_year").isin(list(SPLITS.values()))).count() == 0, "Year outside 2022-2024"
split_checks["union_equals_return_features"] = True
print(json.dumps(split_checks, indent=2))

for name in SPLITS:
    export_csv(split_dfs[name], f"{name}.csv")
display(union.orderBy("tax_year", "return_id"))

# COMMAND ----------

# DBTITLE 1,Snapshot this run's IDs and values
import hashlib as _hl

SNAPSHOT_TABLES = {"return_features": FEATURES_TABLE, **SPLIT_TABLES}


def table_rows(name):
    return [r.asDict() for r in spark.table(name).orderBy("return_id").collect()]


def last_operation(name):
    h = spark.sql(f"DESCRIBE HISTORY {name} LIMIT 1").first()
    return {"version": h["version"], "operation": h["operation"], "mode": (h["operationParameters"] or {}).get("mode")}


snapshot = {
    "run_id": RUN_ID,
    "executed_at_utc": RUN_STARTED_AT.isoformat(timespec="seconds"),
    "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "notebook_url": NOTEBOOK_URL,
    "notebook_path": NOTEBOOK_PATH,
    "source_table": CORRECTED_TABLE,
    "source_table_version": table_version(CORRECTED_TABLE),
    "initial_batch_decision": initial_rejection["decision"],
    "tables": {},
}
for short, full in SNAPSHOT_TABLES.items():
    rows = table_rows(full)
    snapshot["tables"][short] = {
        "full_name": full,
        "row_count": len(rows),
        "distinct_return_ids": len({r["return_id"] for r in rows}),
        "sha256": _hl.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "last_write": last_operation(full),
        "rows": rows,
    }
    assert snapshot["tables"][short]["row_count"] == snapshot["tables"][short]["distinct_return_ids"], short

snap_path = RUNS_DIR / f"run_{RUN_ID}.json"
snap_path.write_text(json.dumps(snapshot, indent=2, default=str) + "\n", encoding="utf-8")

# Keep only the two most recent complete runs as evidence
for old in sorted(RUNS_DIR.glob("run_*.json"))[:-2]:
    old.unlink()
print("Saved", snap_path.relative_to(REPO_ROOT))
print({k: (v["row_count"], v["sha256"][:12], v["last_write"]) for k, v in snapshot["tables"].items()})

# COMMAND ----------

# DBTITLE 1,Compare the two most recent successful runs
run_files = sorted(RUNS_DIR.glob("run_*.json"))
if len(run_files) < 2:
    comparison = {"status": "PENDING", "reason": "Only one complete run snapshot exists; run the notebook again.",
                  "runs": [p.name for p in run_files]}
else:
    a, b = (json.loads(p.read_text()) for p in run_files[-2:])
    per_table = {}
    for t in SNAPSHOT_TABLES:
        ra, rb = a["tables"][t]["rows"], b["tables"][t]["rows"]
        ids_a, ids_b = [r["return_id"] for r in ra], [r["return_id"] for r in rb]
        per_table[t] = {
            "run_1_rows": len(ra), "run_2_rows": len(rb),
            "same_return_ids": ids_a == ids_b,
            "same_values": ra == rb,
            "no_duplicate_ids_run_2": len(ids_b) == len(set(ids_b)),
            "run_1_sha256": a["tables"][t]["sha256"], "run_2_sha256": b["tables"][t]["sha256"],
            "run_2_last_write": b["tables"][t]["last_write"],
            "differences": [x for x in ra if x not in rb] + [y for y in rb if y not in ra],
        }
    identical = all(v["same_return_ids"] and v["same_values"] and v["no_duplicate_ids_run_2"] and not v["differences"]
                    for v in per_table.values())
    comparison = {
        "status": "IDENTICAL" if identical else "DIFFERENT",
        "run_1": {k: a[k] for k in ("run_id", "executed_at_utc", "notebook_url")} | {"file": f"outputs/runs/{run_files[-2].name}"},
        "run_2": {k: b[k] for k in ("run_id", "executed_at_utc", "notebook_url")} | {"file": f"outputs/runs/{run_files[-1].name}"},
        "tables": per_table,
    }
    assert identical, json.dumps(per_table, indent=2, default=str)

(OUTPUTS / "run_comparison.json").write_text(json.dumps(comparison, indent=2, default=str) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in comparison.items() if k != "tables"}, indent=2, default=str))
if "tables" in comparison:
    display(pd.DataFrame({t: {k: v for k, v in d.items() if k not in ("differences",)} for t, d in comparison["tables"].items()}).T.astype(str))

# COMMAND ----------

# DBTITLE 1,Handoff
# MAGIC %md
# MAGIC **Handoff for the modelling team**
# MAGIC * Inputs: `training.to6_challenge3_inputs.returns_corrected` (accepted), `training.to6_challenge3_inputs.returns_initial` (rejected), lineage `training.to6_challenge3_inputs.source_lineage` (both from `parsed_source`).
# MAGIC * Outputs (schema `training.to6_c3_7a1f45658dc3`): `return_features` (12 rows), `features_train` (2022, 4), `features_validation` (2023, 4), `features_test` (2024, 4), and `initial_rejected_records` (3 affected initial rows with reasons).
# MAGIC * Ratio: `deduction_to_income = deduction / income` as double; null when `income = 0` (R03, R09). No filer ID or raw amounts in feature tables.
# MAGIC * Checks: completeness, uniqueness and nonnegativity gate (initial rejected, corrected accepted); exact schema; one row per accepted return; R01 = 20/100 = 0.2 from source; zero-income null readback; full row-level recomputation; split year assignment and union equality; two-run IDs-and-values comparison (`outputs/run_comparison.json`). All writes overwrite.
# MAGIC * Not verified: Catalog UI lineage tab (only the supplied view was used); the correctness of `parsed_source` itself; any labels or prediction-time leakage, which later modelling work must assess.