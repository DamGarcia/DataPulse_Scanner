# DataPulse Data Quality

The DataPulse context evaluates data quality and records the outcomes of each validation run.

## Dataset evaluation

**Target Dataset**:
The dataset whose records are evaluated by a **Validation Run**.
_Avoid_: target table when referring to the logical dataset

**Check Suite**:
A named set of data-quality checks configured to evaluate a **Target Dataset** within a **Validation Run**.

**Suite Preflight**:
A readiness assessment of a **Check Suite** before a **Validation Run**; it establishes whether the suite can start without asserting a data-quality outcome.
_Avoid_: Validation Run

**Databricks Relation**:
The fully qualified catalog, schema, and table address of a physical Databricks table that supplies a **Target Dataset** or **Comparison Baseline**.
_Avoid_: relation when the intended meaning is a relationship between datasets

**Comparison Baseline**:
A reference dataset used as the expected-value side when comparing a **Target Dataset**. It is distinct from a **Schema Baseline**.
_Avoid_: schema baseline, target baseline

**Schema Baseline**:
A recorded schema and statistical profile of a **Target Dataset** against which later runs are checked for structural or distribution drift.
_Avoid_: comparison baseline

**Baseline Steward**:
A person authorized to seed or update the shared **Schema Baseline** for a **Target Dataset**.
_Avoid_: operator when referring to baseline authority

**Validation Run**:
One execution of a suite of checks against a **Target Dataset**, with an outcome and per-check results.
_Avoid_: scan when referring to the persisted execution record

**Run Actor**:
The person whose authenticated identity is associated with a **Validation Run**.
_Avoid_: operator when referring to the run's accountable person

**Audit Ledger**:
The authoritative shared history of **Validation Runs**, their results, and **Schema Baselines**.
_Avoid_: per-user ledger, local ledger

**Shared Ledger Target**:
The centrally approved destination and identity for the **Audit Ledger**, established before a scan or profile activation begins.

**Pattern Compliance**:
The evaluation of configured structural or expression patterns against a **Target Dataset**.
_Avoid_: domain-rule scanning

**Domain Rule Scan**:
The evaluation of recognized domain-value rules and relationship comparisons against a **Target Dataset**.
_Avoid_: pattern compliance
