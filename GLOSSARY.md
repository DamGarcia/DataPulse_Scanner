# DataPulse Data Quality

The DataPulse context evaluates tabular data quality and records the outcomes of
each validation run.

## Dataset evaluation

**Target Dataset**

The dataset whose records are evaluated by a **Validation Run**.
_Avoid_: target table when referring to the logical dataset.

**Check Suite**

A named set of data-quality checks configured to evaluate a **Target Dataset**
within a **Validation Run**.

**Suite Preflight**

A readiness assessment of a **Check Suite** before a **Validation Run**. It
resolves check types and reports configuration issues without opening the
dataset, evaluating checks, or recording a run.

**Databricks Relation**

A fully qualified catalog, schema, and table address for a Databricks table that
supplies a **Target Dataset** or **Comparison Baseline**.
_Avoid_: relation when it means a relationship between datasets.

**Comparison Baseline**

A reference dataset used as the expected-value side when comparing a **Target
Dataset**. It is distinct from a **Schema Baseline**.

**Schema Baseline**

A recorded schema and statistical profile of a **Target Dataset** used by later
runs to assess structural or distribution drift.

**Baseline Steward**

A person authorized to seed or update the shared **Schema Baseline**.
_Avoid_: operator when the role governs baseline authority.

**Validation Run**

One execution of a **Check Suite** against a **Target Dataset**, including the
overall outcome and per-check results. "Scan" may describe the user action, but
**Validation Run** is the persisted execution record.

**Run Actor**

The authenticated person associated with a **Validation Run**.
_Avoid_: operator when referring to the accountable person.

**Audit Ledger**

The authoritative shared history of **Validation Runs**, check results, and
**Schema Baselines**.
_Avoid_: per-user ledger or local ledger.

**Shared Ledger Target**

The approved destination, identity, and connection policy for the **Audit
Ledger**, established before a run or profile activation begins.

## Checks and outcomes

**Check**

A configured evaluator that executes a validation rule against a target scope
and returns a **Check Status**, reason code, message, and metrics.

**Check Status**

The outcome of one check: `PASSED`, `FAILED`, or `ERROR`. `FAILED` means a
data-quality boundary was breached; `ERROR` means setup or execution prevented
normal evaluation.

**Severity**

The configured impact of a check: `INFO`, `WARNING`, or `CRITICAL`. A
**Critical Check Failure** blocks the quality gate; warning and informational
failures do not.

**Reason Code**

A machine-readable classification attached to a **Check Status**, such as a
missing column, threshold breach, or plugin load failure.

**Gate Outcome**

The aggregate process decision derived from all **Check Results**. It is
separate from finding counts and individual check statuses.

**Finding**

A reported diagnostic item supporting a check failure or indicator. A finding
may include the affected field, issue, observed values, detail, and request IDs.

**Health Indicator**

A report summary assembled from compatible check metrics. Its count represents
reported findings and may overlap counts from other indicators or checks.

**Assessed**

An indicator or check had the necessary source data and implementation available
and produced an evaluation result.

**Not Assessed**

The result could not be evaluated because the necessary check or data was
unavailable. It must not be interpreted as clean.

**Partial**

The report's displayed result does not cover every applicable check or field,
or its samples are truncated. Partial coverage is distinct from **Not
Assessed**.

**Clean**

An assessed indicator whose reported finding count is zero.

**Check Suite Preflight**

Another name for **Suite Preflight**. Use **Suite Preflight** for the canonical
term.

## Built-in check families

- **Not-Null Check** (`not_null`): checks whether null values exceed a configured
  ratio.
- **Unique Check** (`unique`): checks duplicate rows across configured columns.
- **Row-Count Check** (`row_count`): checks whether row count falls within
  configured bounds.
- **Schema-Regression Check** (`schema_regression`): checks schema changes against
  the applicable baseline.
- **Drift Check** (`drift`): checks numerical values or profiles for configured
  distribution drift.
- **Cross-Table Comparison** (`cross_table_comparison`): compares a target dataset
  with a reference dataset.
- **Cluster Detection** (`cluster_detection`): identifies groups of similar
  text values.
- **Levenshtein Match** (`levenshtein_match`): identifies near-matching text
  values.
- **Data Pattern Anomaly** (`data_pattern_anomaly`): identifies configured
  expression or pattern anomalies.
- **Domain Rule Scan** (`domain_rule_scan`): identifies recognized domain-value
  and relationship issues.

**Pattern Compliance**

The evaluation of configured structural or expression patterns against a
**Target Dataset**.
_Avoid_: domain rule scan when referring to recognized domain-value rules.

**Plugin Check**

An evaluator registered for a custom check type through the `datapulse.checks`
entry-point group. A type-name collision with a built-in or another plugin prevents
check registry initialization.
