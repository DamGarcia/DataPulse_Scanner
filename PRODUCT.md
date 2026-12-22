# Product

<!-- impeccable:product-schema 1 -->

## Platform

Desktop and web

## Users

- Data-quality reviewers run validation suites and investigate findings.
- Baseline stewards approve or update shared schema baselines.
- Deployment operators configure approved scanner profiles and ledger targets.

## Product Purpose

DataPulse evaluates tabular datasets, records validation runs in a shared audit
ledger, and presents check outcomes and supporting findings for review.

## Operating Context

- Reviewers primarily use desktop browsers.
- A Windows desktop launcher opens the local scanner in a browser window.
- Data sources include CSV files, DuckDB datasets, and Databricks SQL
  Warehouse tables.
- The interface must support keyboard navigation, responsive layouts, and
  standalone HTML report downloads.

## Capabilities and Constraints

- Configure a validation run from an environment and target scope.
- Execute built-in structural, reference, pattern, and drift checks, plus
  registered plugin checks.
- Before execution, preflight check types and configuration without opening the
  target dataset or recording a validation run.
- Show every executed check and the findings returned by it.
- Label unavailable assessments and partial or truncated findings explicitly.
- Keep the quality gate outcome separate from finding counts and check status.
- Support indicator drill-down, search, filters, expandable diagnostics, and
  standalone HTML report export.
- Record target and comparison identities, versions, run actors, profiles,
  baseline state, check results, and execution diagnostics in the audit ledger.
- Persist only approved ledger targets and profiles; do not silently substitute
  or reassign them.
- Browsing historical validation runs is outside the current redesign.

## Brand Commitments

- Use clear, neutral data-quality terminology.
- Present health indicators as an accessible summary, not as an unsupported
  claim that every applicable check or field was assessed.
- Preserve the relationship between an indicator, its source checks, and the
  reported findings.

## Evidence on Hand

- `README.md`
- `src/datapulse/ui/fastapi_app.py`
- `src/datapulse/presentation/html_report_generator.py`
- `src/datapulse/checks/`
- `src/datapulse/ledger/`

## Product Principles

- Make coverage and limitations visible instead of hiding unavailable data.
- Move reviewers from indicators to findings and from findings to diagnostics.
- Separate **check status**, **finding count**, and **gate outcome**.
- Preserve deterministic check behavior, exit codes, and audit history.
- Favor explicit approval, least-privilege access, and credential-free policy
  files over local assumptions.
