### DataPulse

A developer-centric, out-of-core data quality and observability engine engineered for local pre-approval gates, reproducible CI/CD pipelines, and zero-overhead data verification.

+-----------------------------------------------------------------------------------+
|                           DataPulse Architecture Contexts                         |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  [Specification Context]   ───▶   [Execution Context]   ───▶   [Ledger Context]  |
|   - Rule Suites                    - DuckDB Engine              - SQLite Ledger   |
|   - Pydantic Validators            - Pushdown Queries           - Metric History  |
|   - Schema Contracts               - Result Aggregation         - Drift Baselines |
|                                             │                                     |
+---------------------------------------------┼-------------------------------------+
                                              │
                                              ▼
                                   [Presentation Context]
                                    - Typer / Rich CLI
                                    - Static HTML Report
