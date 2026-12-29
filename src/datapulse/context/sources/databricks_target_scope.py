from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from datapulse.context.sources.databricks_source import _format_literal
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckValidationError,
)
from datapulse.core.sql_utils import (
    mkv_number_pattern,
    quote_column,
    quote_relation,
    validate_sql_identifier,
)
from datapulse.spec.specifications import DatabricksDatasetSpec, TargetEnvironment

_CATALOG_ENV_CASE_SQL = """
CASE
  WHEN UPPER(TRIM({cat_expr})) = 'SDCP_DCMC_DEV' THEN 'DEV'
  WHEN UPPER(TRIM({cat_expr})) = 'SDCP_DCMC_TEST' THEN 'TEST'
  WHEN UPPER(TRIM({cat_expr})) = 'SDCP_DCMC_UAT' THEN 'UAT'
  WHEN UPPER(TRIM({cat_expr})) = 'SDCP_DCMC_PROD' THEN 'PROD'
  ELSE UPPER(TRIM({env_expr}))
END
"""


@dataclass(frozen=True)
class DatabricksRawOcrSchema:
    """Unity Catalog raw OCR schema layout used by Data_acquisition.py."""

    raw_schema: str = "raw"
    extraction_data_table: str = "era_dcmc_ocr_extraction_data"
    request_table: str = "era_dcmc_ocr_request"
    mapping_definition_table: str = "era_dcmc_ocr_data_mapping_definition"
    mapping_block_table: str = "era_dcmc_ocr_data_mapping_block"
    mapping_field_table: str = "era_dcmc_ocr_data_mapping_field"
    mapping_row_table: str = "era_dcmc_ocr_data_mapping_row"
    mapping_row_header_table: str = "era_dcmc_ocr_data_mapping_row_header"
    mapping_column_table: str = "era_dcmc_ocr_data_mapping_column"
    request_batch_util_table: str = "era_dcmc_ocr_request_batch_utilization"
    ref_batch_util_table: str = "era_dcmc_ocr_ref_batch_utilization"

    def validate(self) -> None:
        for attr in (
            self.raw_schema,
            self.extraction_data_table,
            self.request_table,
            self.mapping_definition_table,
            self.mapping_block_table,
            self.mapping_field_table,
            self.mapping_row_table,
            self.mapping_row_header_table,
            self.mapping_column_table,
            self.request_batch_util_table,
            self.ref_batch_util_table,
        ):
            validate_sql_identifier(attr)


def _validate_positive_int_ids(
    request_ids: Sequence[int] | Iterable[int],
) -> tuple[int, ...]:
    ids: list[int] = []
    for raw_id in request_ids:
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
            raise CheckValidationError(
                "request_ids must contain strictly positive integers (> 0) before SQL generation.",
                details={"field": "request_id"},
            )
        ids.append(raw_id)
    deduped = tuple(dict.fromkeys(ids))
    if not deduped:
        raise CheckValidationError(
            "At least one positive integer request_id is required before SQL generation.",
            details={"field": "request_id"},
        )
    return deduped


def _normalize_mkv_for_sql(mkv_number: str) -> str:
    normalized = mkv_number.strip().lower() if isinstance(mkv_number, str) else ""
    if not normalized or ("mk" not in normalized and "v" not in normalized):
        raise CheckValidationError(
            "mkv_number must be non-empty and contain 'mk' or 'v' before SQL generation.",
            details={"field": "mkv_number"},
        )
    return normalized


def _mkv_predicate(column_sql: str, normalized_mkv: str) -> str:
    expression = f"LOWER(TRIM(CAST({column_sql} AS STRING)))"
    pattern = mkv_number_pattern(normalized_mkv)
    if pattern is None:
        return f"{expression} = {_format_literal(normalized_mkv)}"
    return f"{expression} RLIKE {_format_literal(pattern)}"


def build_distinct_source_systems_query(
    *,
    catalog: str,
    schema_name: str = "data_product",
    table_name: str = "stability_summary_results",
    source_system_column: str = "source_system_name",
    mkv_number: str | None = None,
    mkv_column: str = "mkv_number",
) -> str:
    """Build a read-only Databricks SQL query returning distinct source_system_filter values."""
    validate_sql_identifier(catalog)
    validate_sql_identifier(schema_name)
    validate_sql_identifier(table_name)
    validate_sql_identifier(source_system_column)
    validate_sql_identifier(mkv_column)

    relation = quote_relation(f"{catalog}.{schema_name}.{table_name}", quote_char="`")
    src_col = quote_column(source_system_column, strict_naming=False, quote_char="`")
    mkv_col = quote_column(mkv_column, strict_naming=False, quote_char="`")

    predicates = [f"{src_col} IS NOT NULL", f"TRIM(CAST({src_col} AS STRING)) <> ''"]
    if mkv_number is not None:
        predicates.append(_mkv_predicate(mkv_col, _normalize_mkv_for_sql(mkv_number)))

    where_sql = " WHERE " + " AND ".join(predicates)
    return (
        f"SELECT DISTINCT TRIM(CAST({src_col} AS STRING)) AS source_system_name "
        f"FROM {relation}{where_sql} ORDER BY 1"
    )


def build_scoped_target_ocr_sql(
    *,
    catalog: str,
    environment: TargetEnvironment,
    mkv_number: str,
    request_ids: Sequence[int] | Iterable[int],
    source_system_filter: str | None = None,
    raw_schema_spec: DatabricksRawOcrSchema | None = None,
) -> str:
    """Build scoped target SQL for the OCR dataset."""
    validate_sql_identifier(catalog)
    if environment not in ("DEV", "TEST", "UAT", "PROD"):
        raise CheckValidationError(
            "environment must be DEV, TEST, UAT, or PROD before generating target SQL.",
            details={"field": "environment"},
        )

    normalized_mkv = _normalize_mkv_for_sql(mkv_number)
    valid_ids = _validate_positive_int_ids(request_ids)

    src_filter_literal = "CAST(NULL AS STRING)"
    if source_system_filter is not None:
        cleaned_src = source_system_filter.strip()
        if not cleaned_src:
            raise CheckValidationError(
                "source_system_filter cannot be blank when provided.",
                details={"field": "source_system_filter"},
            )
        src_filter_literal = _format_literal(cleaned_src)

    schema_cfg = raw_schema_spec or DatabricksRawOcrSchema()
    schema_cfg.validate()

    def _raw_rel(tbl: str) -> str:
        return quote_relation(
            f"{catalog}.{schema_cfg.raw_schema}.{tbl}", quote_char="`"
        )

    ed_rel = _raw_rel(schema_cfg.extraction_data_table)
    rq_rel = _raw_rel(schema_cfg.request_table)
    md_rel = _raw_rel(schema_cfg.mapping_definition_table)
    mb_rel = _raw_rel(schema_cfg.mapping_block_table)
    mf_rel = _raw_rel(schema_cfg.mapping_field_table)
    mr_rel = _raw_rel(schema_cfg.mapping_row_table)
    rh_rel = _raw_rel(schema_cfg.mapping_row_header_table)
    mc_rel = _raw_rel(schema_cfg.mapping_column_table)
    rqb_rel = _raw_rel(schema_cfg.request_batch_util_table)
    rfb_rel = _raw_rel(schema_cfg.ref_batch_util_table)

    ids_sql = ", ".join(_format_literal(rid) for rid in valid_ids)
    mkv_predicate = _mkv_predicate("rq.mkv_number", normalized_mkv)
    cat_literal = _format_literal(catalog)
    env_literal = _format_literal(environment)
    env_expr_sql = _CATALOG_ENV_CASE_SQL.format(
        cat_expr=cat_literal,
        env_expr=env_literal,
    )

    return f"""
WITH source_query AS (
    SELECT
        ed.request_id,
        ed.key AS ed_key,
        rq.created_by,
        rq.transcription_author,
        rq.created_on,
        rq.approved_by,
        rq.approved_on,
        rq.batch_number,
        rq.product_name,
        rq.source_document_url,
        md.name AS definition_name,
        ed.mapping_table_name AS table_name,
        mf.name AS field_name,
        mf.key AS field_key,
        COALESCE(NULLIF(regexp_replace(TRIM(ed.mapping_row_key), '[^0-9]', ''), ''), '0') AS
    test_item_component_key,
        mr.name AS test,
        mr.key AS row_key,
        mf.value_type,
        mr.type,
        MAX(
            CASE
                WHEN UPPER(TRIM(mc.name)) IN ('ACCEPTANCE CRITERIA', 'RELEASE ACCEPTANCE CRITERIA')
                    OR mf.key = 'AC'
                    OR UPPER(TRIM(mf.key)) = 'ACCEPTANCE_CRITERIA'
                THEN ed.text_value
            END
        ) OVER (PARTITION BY ed.request_id, rh.name, mr.name, ed.version) AS acceptance_criteria,
        CASE WHEN mc.name <> 'Acceptance Criteria' THEN mc.name END AS timepoint,
        sc.text_value AS condition_level,
        rh.name AS row_header,
        ed.text_value,
        ed.integer_value,
        ed.decimal_value,
        ed.uom,
        ed.page_number,
        ed.gmp_indicator,
        ed.version,
        ed.is_approved,
        ed.is_active,
        rq.mkv_number,
        bu.batch_utilization,
        rq.manufacturing_process,
        ed.user_hidden
    FROM {ed_rel} AS ed
    INNER JOIN {rq_rel} AS rq ON ed.request_id = rq.id
    INNER JOIN {md_rel} AS md ON ed.mapping_definition_id = md.id
    INNER JOIN {mb_rel} AS mb ON mb.id = ed.mapping_block_id
    INNER JOIN {mf_rel} AS mf ON mf.id = ed.mapping_field_id
    LEFT JOIN {mr_rel} AS mr ON mr.id = ed.mapping_row_id
    LEFT JOIN {rh_rel} AS rh ON rh.id = mr.row_header_id
    LEFT JOIN {mc_rel} AS mc ON mc.id = ed.mapping_column_id
    LEFT JOIN (
        SELECT
            rqb.request_id,
            concat_ws(', ', collect_list(rfb.batch_utilization)) AS batch_utilization
        FROM {rqb_rel} AS rqb
        LEFT JOIN {rfb_rel} AS rfb
            ON TRY_CAST(rqb.batch_utilization AS BIGINT) = rfb.id AND rfb.is_active = 1
        GROUP BY rqb.request_id
    ) AS bu ON bu.request_id = ed.request_id
    LEFT JOIN (
        SELECT request_id, mapping_block_id, mapping_block_order, text_value
        FROM {ed_rel}
        WHERE key = 'CONDITION_LEVEL'
    ) AS sc
        ON sc.request_id = ed.request_id
        AND sc.mapping_block_id = ed.mapping_block_id
        AND sc.mapping_block_order = ed.mapping_block_order
    WHERE
        ed.request_id IN ({ids_sql})
        AND {mkv_predicate}
        AND ed.user_hidden IS NULL
),
analytical_results_pivot AS (
    SELECT
        sq.request_id,
        sq.batch_number,
        sq.product_name,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'ITEM_CODE' OR TRIM(UPPER(sq.field_name)) = 'ITEM
    CODE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS item_code,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'FORMULATION' OR TRIM(UPPER(sq.field_name)) =
    'FORMULATION' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    formulation,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'SPECIFICATION_NUMBER' OR
    TRIM(UPPER(sq.field_name)) = 'SPECIFICATION NUMBER' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version) AS specification_number,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STABILITY_PROTOCOL' OR TRIM(UPPER(sq.field_name))
    = 'STABILITY PROTOCOL' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    stability_protocol,
        sq.condition_level AS condition,
        SPLIT_PART(sq.table_name, '_', 4) AS stability_condition,
        sq.row_header AS test_item,
        sq.test AS test_item_component,
        sq.test_item_component_key,
        sq.acceptance_criteria,
        sq.timepoint,
        CASE WHEN (sq.type = 'str' OR sq.text_value IS NOT NULL) THEN 'Y' ELSE 'N' END AS
    text_value_indicator,
        CASE WHEN (sq.type = 'str' OR sq.text_value IS NOT NULL) THEN sq.text_value ELSE NULL END AS
    recorded_value_text,
        CASE
            WHEN sq.type = 'int' THEN CAST(sq.integer_value AS DOUBLE)
            WHEN sq.type = 'float' THEN TRY_CAST(sq.decimal_value AS DOUBLE)
            ELSE NULL
        END AS recorded_value_numeric_raw,
        CAST(COALESCE(
            CASE
                WHEN CASE sq.value_type WHEN 'object' THEN sq.type ELSE sq.value_type END = 'int'
    THEN CAST(sq.integer_value AS STRING)
                WHEN CASE sq.value_type WHEN 'object' THEN sq.type ELSE sq.value_type END = 'float'
    THEN sq.decimal_value
                WHEN CASE sq.value_type WHEN 'object' THEN sq.type ELSE sq.value_type END = 'str'
    THEN sq.text_value
                ELSE NULL
            END,
            sq.text_value,
            CAST(sq.integer_value AS STRING),
            sq.decimal_value
        ) AS VARCHAR(255)) AS recorded_value,
        sq.uom,
        sq.page_number,
        sq.created_by,
        sq.transcription_author,
        sq.created_on,
        sq.approved_by,
        sq.approved_on,
        sq.source_document_url,
        sq.gmp_indicator,
        sq.version,
        sq.is_approved,
        sq.is_active,
        sq.mkv_number,
        sq.batch_utilization,
        sq.manufacturing_process,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STORAGE_TEMPERATURE' OR
    TRIM(UPPER(sq.field_name)) = 'STORAGE TEMPERATURE' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version) AS temperature,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STORAGE_LIGHT_EXPOSURE' OR
    TRIM(UPPER(sq.field_name)) = 'STORAGE LIGHT EXPOSURE' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version) AS light_exposure,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'MANUFACTURING_DATE' OR TRIM(UPPER(sq.field_name))
    = 'DATE OF MANUFACTURE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    manufacturing_date,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'MANUFACTURER' OR TRIM(UPPER(sq.field_name)) =
    'MANUFACTURER' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    manufacturing_site_name,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'BATCH_QUANTITY' OR TRIM(UPPER(sq.field_name)) =
    'BATCH QUANTITY' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    batch_quantity,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'BATCH_QUANTITY_UOM' OR TRIM(UPPER(sq.field_name))
    = 'BATCH QUANTITY UOM' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    batch_quantity_uom,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR TRIM(UPPER(sq.field_name)) =
    'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS rc,
        CASE
            WHEN UPPER(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)) LIKE '%PROCESS%' THEN 'PROCESS'
            WHEN UPPER(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)) LIKE '%STABILITY%' OR UPPER(sq.definition_name) LIKE '%STABILITY%'
    THEN 'ANALYTICAL'
            WHEN UPPER(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)) LIKE '%RELEASE%' OR UPPER(sq.definition_name) LIKE '%COA%' THEN
    'ANALYTICAL'
            WHEN MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version) IS NOT NULL
                THEN UPPER(TRIM(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)))
            ELSE UPPER(TRIM(sq.definition_name))
        END AS result_class,
        CASE
            WHEN UPPER(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)) LIKE '%PROCESS%'
                THEN TRIM(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version))
            WHEN UPPER(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)) LIKE '%STABILITY%' OR UPPER(sq.definition_name) LIKE '%STABILITY%'
    THEN 'STABILITY'
            WHEN UPPER(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)) LIKE '%RELEASE%' OR UPPER(sq.definition_name) LIKE '%COA%' THEN
    'RELEASE'
            WHEN MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version) IS NOT NULL
                THEN UPPER(TRIM(MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' OR
    TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version)))
            ELSE UPPER(TRIM(sq.definition_name))
        END AS result_subclass,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'MANUFACTURING_STAGE_NODE' THEN sq.text_value END)
    OVER (PARTITION BY sq.request_id, sq.version) AS manufacturing_stage_node,
        MAX(CASE WHEN sq.field_key = 'SUPPLY_CHAIN_STAGE' THEN sq.text_value END) OVER (PARTITION BY
    sq.request_id, sq.version) AS supply_chain_stage,
        MAX(CASE WHEN UPPER(TRIM(sq.ed_key)) IN ('METHOD_NUMBER', 'ANALYTICAL_PROCEDURE') THEN
    sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS method_number,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'SUBBATCH_NUMBER' OR TRIM(UPPER(sq.field_name)) =
    'SUBBATCH NUMBER' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    subbatch_number,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STUDY_START_DATE' OR TRIM(UPPER(sq.field_name)) =
    'STUDY START DATE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS
    study_start_date,
        sq.definition_name AS template_name,
        MAX(CASE WHEN UPPER(TRIM(sq.field_key)) = 'TARGET_CONCENTRATION' OR
    TRIM(UPPER(sq.field_name)) = 'TARGET CONCENTRATION/STRENGTH' THEN sq.text_value END) OVER
    (PARTITION BY sq.request_id, sq.version) AS target_concentration
    FROM source_query AS sq
),
analytical_results_all_versions AS (
    SELECT
        srp.*,
        CASE
            WHEN srp.condition IS NULL AND srp.result_subclass = 'RELEASE' AND srp.temperature IS
    NOT NULL AND srp.light_exposure IS NOT NULL
                THEN TRIM(concat(COALESCE(srp.temperature, ''), ' ', COALESCE(srp.light_exposure,
    '')))
            WHEN srp.condition IS NULL AND srp.result_subclass = 'RELEASE' AND srp.temperature IS
    NOT NULL AND srp.light_exposure IS NULL
                THEN TRIM(srp.temperature)
            WHEN srp.condition IS NULL AND srp.result_subclass = 'RELEASE' AND srp.temperature IS
    NULL AND srp.light_exposure IS NOT NULL
                THEN TRIM(srp.light_exposure)
        END AS condition_release,
        CAST(
            CASE
                WHEN srp.recorded_value_numeric_raw IS NOT NULL THEN srp.recorded_value_numeric_raw
                WHEN TRY_CAST(TRIM(srp.recorded_value) AS DOUBLE) IS NOT NULL THEN
    TRY_CAST(TRIM(srp.recorded_value) AS DOUBLE)
                WHEN REGEXP_LIKE(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''),
    '^[<>]=?-?[0-9]')
                    THEN TRY_CAST(REGEXP_EXTRACT(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+',
    ''), '[<>]=?(-?[0-9]*\\.?[0-9]+)', 1) AS DOUBLE)
                WHEN REGEXP_LIKE(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''),
    '^-\\.?[0-9]')
                    THEN TRY_CAST(REGEXP_EXTRACT(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+',
    ''), '^(-[0-9]*\\.?[0-9]+)', 1) AS DOUBLE)
                WHEN REGEXP_LIKE(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''),
    '^[0-9]*\\.?[0-9]+[^0-9]')
                    THEN TRY_CAST(REGEXP_EXTRACT(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+',
    ''), '^([0-9]*\\.?[0-9]+)', 1) AS DOUBLE)
                ELSE NULL
            END AS DOUBLE
        ) AS recorded_value_numeric,
        dense_rank() OVER (PARTITION BY srp.request_id, srp.is_approved ORDER BY srp.version DESC)
    AS version_rank
    FROM analytical_results_pivot AS srp
)
SELECT
    CAST(s.request_id AS STRING) AS request_id,
    CAST(s.batch_number AS STRING) AS batch_number,
    CAST(s.manufacturing_site_name AS STRING) AS manufacturing_site_name,
    CAST(s.product_name AS STRING) AS product_name,
    CAST(s.item_code AS STRING) AS item_code,
    CAST(s.formulation AS STRING) AS formulation,
    CAST(s.specification_number AS STRING) AS specification_number,
    CAST(s.stability_protocol AS STRING) AS stability_protocol,
    CAST(CASE WHEN s.condition IS NULL AND s.result_subclass = 'RELEASE' THEN s.condition_release
    ELSE s.condition END AS STRING) AS condition,
    CAST(s.test_item AS STRING) AS test_item,
    CAST(s.test_item_component AS STRING) AS test_item_component,
    CAST(s.acceptance_criteria AS STRING) AS acceptance_criteria,
    CAST(s.timepoint AS STRING) AS timepoint,
    CAST(s.text_value_indicator AS STRING) AS text_value_indicator,
    CAST(s.recorded_value_text AS STRING) AS recorded_value_text,
    CAST(s.recorded_value_numeric AS DOUBLE) AS recorded_value_numeric,
    CAST(s.recorded_value AS STRING) AS recorded_value,
    CAST(s.uom AS STRING) AS uom,
    CAST(s.page_number AS INTEGER) AS page_number,
    CAST(s.created_by AS STRING) AS created_by,
    CAST(s.transcription_author AS STRING) AS transcription_author,
    CAST(s.created_on AS TIMESTAMP) AS created_on,
    CAST(s.approved_by AS STRING) AS approved_by,
    CAST(s.approved_on AS TIMESTAMP) AS approved_on,
    CAST(s.source_document_url AS STRING) AS source_document_url,
    sha2(concat(
        COALESCE(CAST(s.request_id AS STRING), ''),
        COALESCE(s.batch_number, ''),
        COALESCE(s.subbatch_number, ''),
        COALESCE(s.test_item, ''),
        COALESCE(s.test_item_component, ''),
        COALESCE(s.test_item_component_key, ''),
        COALESCE(s.acceptance_criteria, ''),
        COALESCE(s.uom, ''),
        COALESCE(s.condition, ''),
        COALESCE(s.method_number, ''),
        COALESCE(s.timepoint, ''),
        COALESCE(s.recorded_value, ''),
        COALESCE(CAST(s.version AS STRING), '')
    ), 256) AS hash_id,
    CASE WHEN s.gmp_indicator = 1 THEN 'Reviewed Data' ELSE 'Un-Reviewed Data' END AS gmp_indicator,
    COALESCE({src_filter_literal}, '') AS source_system_name,
    LOWER(TRIM(CAST(s.mkv_number AS STRING))) AS mkv_number,
    CAST(s.temperature AS STRING) AS temperature,
    CAST(s.light_exposure AS STRING) AS light_exposure,
    TRY_TO_DATE(s.manufacturing_date, 'M/d/yyyy') AS manufacturing_date,
    CAST(s.manufacturing_process AS STRING) AS manufacturing_process,
    CAST(s.batch_utilization AS STRING) AS batch_utilization,
    CAST(s.result_class AS STRING) AS result_class,
    CAST(s.batch_quantity AS STRING) AS batch_quantity,
    CAST(s.batch_quantity_uom AS STRING) AS batch_quantity_uom,
    CAST(s.supply_chain_stage AS STRING) AS supply_chain_stage,
    CAST(s.manufacturing_stage_node AS STRING) AS manufacturing_stage_node,
    CAST(s.method_number AS STRING) AS method_number,
    CAST(s.result_subclass AS STRING) AS result_subclass,
    CAST(s.subbatch_number AS STRING) AS subbatch_number,
    CAST(s.version AS STRING) AS version,
    TRY_TO_TIMESTAMP(s.study_start_date, 'M/d/yyyy') AS study_start_date,
    CAST(s.template_name AS STRING) AS template_name,
    CAST(s.target_concentration AS STRING) AS target_concentration,
    CAST(s.test_item_component_key AS STRING) AS test_item_component_key,
    CAST(s.is_approved AS INTEGER) AS is_approved,
    CAST(s.is_active AS INTEGER) AS is_active,
    s.version_rank,
    {env_expr_sql} AS environment
FROM analytical_results_all_versions AS s
WHERE
    s.timepoint IS NOT NULL
    AND s.timepoint NOT IN ('Acceptance Criteria', 'Specification', 'Analytical Procedure', 'Test
    ID')
    AND s.result_class = 'ANALYTICAL'
    AND s.recorded_value IS NOT NULL
    AND s.version_rank = 1
GROUP BY ALL
ORDER BY version DESC, test_item, test_item_component, timepoint
""".strip()


def build_target_dataset_spec(
    *,
    dataset_name: str,
    catalog: str,
    schema_name: str,
    table_name: str,
    mkv_number: str,
    request_ids: Sequence[int] | Iterable[int],
    columns: tuple[str, ...] | None = None,
    sample_size: int | None = None,
) -> DatabricksDatasetSpec:
    """Construct a DatabricksDatasetSpec for pre-filtered target records."""
    validate_sql_identifier(dataset_name)
    validate_sql_identifier(catalog)
    validate_sql_identifier(schema_name)
    validate_sql_identifier(table_name)
    _normalize_mkv_for_sql(mkv_number)
    _validate_positive_int_ids(request_ids)

    try:
        return DatabricksDatasetSpec.model_validate(
            {
                "name": dataset_name,
                "kind": "databricks",
                "catalog": catalog,
                "schema": schema_name,
                "table_name": table_name,
                "columns": columns,
                "sample_size": sample_size,
            }
        )
    except Exception as exc:
        raise CheckConfigurationError(
            f"Invalid DatabricksDatasetSpec parameters for '{dataset_name}': {exc}"
        ) from exc
