# DataPulse UML

This overview groups representative classes by responsibility and shows their
principal relationships. It intentionally omits methods and implementation
details.

```mermaid
classDiagram
    direction TB

    namespace Configuration {
        class SuiteSpec
        class BaseDatasetSpec
        class _CheckSpecBase
    }

    namespace Execution {
        class SuiteRunCoordinator
        class CheckExecutionEngine
    }

    namespace Checks {
        class CheckRegistry
        class BaseCheck
        class NotNullCheck
    }

    namespace Data_Access {
        class DatasetLoaderRegistry
        class BaseDatasetLoader
    }

    namespace Audit_and_Baselines {
        class AuditLedgerRepository
        class PostgresAuditLedgerRepository
        class SchemaBaseline
    }

    namespace Results {
        class Run
        class CheckResult
    }

    namespace Presentation {
        class HtmlReportGenerator
        class ReportWriter
    }

    SuiteSpec o-- "1" BaseDatasetSpec
    SuiteSpec o-- "1..*" _CheckSpecBase
    SuiteRunCoordinator --> CheckExecutionEngine
    SuiteRunCoordinator ..> HtmlReportGenerator
    SuiteRunCoordinator ..> ReportWriter
    CheckExecutionEngine ..> SuiteSpec
    CheckExecutionEngine --> CheckRegistry
    CheckExecutionEngine --> DatasetLoaderRegistry
    CheckExecutionEngine --> AuditLedgerRepository
    CheckExecutionEngine ..> Run
    CheckRegistry ..> BaseCheck
    NotNullCheck --|> BaseCheck
    BaseCheck ..> CheckResult
    DatasetLoaderRegistry ..> BaseDatasetLoader
    BaseDatasetLoader ..> BaseDatasetSpec
    PostgresAuditLedgerRepository ..|> AuditLedgerRepository
    AuditLedgerRepository ..> SchemaBaseline
    AuditLedgerRepository ..> Run
    Run o-- "1..*" CheckResult
    HtmlReportGenerator ..> CheckResult
    ReportWriter ..> CheckResult
```

`NotNullCheck` is one example of a `BaseCheck` implementation; other built-in
and plugin checks are omitted. The specification relationships use shared base
classes to represent their concrete variants.

Solid arrows denote associations, hollow diamonds denote aggregation, hollow
triangles denote inheritance or protocol implementation, and dotted arrows
denote dependencies.
