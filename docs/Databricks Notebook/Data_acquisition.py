from pyspark.sql import functions as F
from functools import reduce
import html as html_lib
import re as re_mod

_current_user = spark.sql("SELECT current_user()").collect()[0][0]
print(f"Executing as: {_current_user}\n")

# =====================================================
# STEP 1: Load approved baseline from L3 (in-memory)
# =====================================================
print("Loading approved baseline from L3 data product tables...")
baseline_dfs = []
for env in baseline_envs:
    catalog = env_catalog_map.get(env)
    table_path = f"{catalog}.data_product.stability_summary_results"
    try:
        df_env = spark.table(table_path).where(
            F.col('source_system_name') == source_system_filter
        ).withColumn('environment', F.lit(env))
        cnt = df_env.count()
        print(f"  {env}: {cnt:,} rows from {table_path}")
        baseline_dfs.append(df_env)
    except Exception as e:
        print(f"  SKIP {env}: {e}")

if not baseline_dfs:
    raise ValueError("No baseline data found in any environment!")

df_baseline_raw = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), baseline_dfs)

# Map L3 column names to scanner schema
df_approved = df_baseline_raw.select(
    F.col('era_document_id').cast('string').alias('request_id'),
    F.col('batch_number'),
    F.col('manufacturing_site_name'),
    F.col('product_proprietary_name').alias('product_name'),
    F.col('item_code'),
    F.col('formulation_description').alias('formulation'),
    F.col('quality_specification_identifier').alias('specification_number'),
    F.col('protocol_identifier').alias('stability_protocol'),
    F.col('stability_condition').alias('condition'),
    F.col('test_name').alias('test_item'),
    F.col('test_component').alias('test_item_component'),
    F.col('test_component_key').alias('test_item_component_key'),
    F.col('acceptance_criteria'),
    F.col('time_point').alias('timepoint'),
    F.col('test_value_reported_indicator').alias('text_value_indicator'),
    F.col('value_text').alias('recorded_value_text'),
    F.col('value_numeric').alias('recorded_value_numeric'),
    F.col('recorded_value'),
    F.col('unit_of_measure_for_recorded_value').alias('uom'),
    F.col('page_number').cast('integer').alias('page_number'),
    F.col('author').alias('created_by'),
    F.col('uploader').alias('transcription_author'),
    F.col('creation_date').alias('created_on'),
    F.col('approver').alias('approved_by'),
    F.col('approved_date').alias('approved_on'),
    F.col('source_document_url'),
    F.col('hash_id'),
    F.col('gxp_indicator').alias('gmp_indicator'),
    F.col('source_system_name'),
    F.col('mkv_number'),
    F.col('temperature'),
    F.col('light_exposure'),
    F.col('manufacturing_date').cast('date').alias('manufacturing_date'),
    F.col('manufacturing_process'),
    F.col('batch_utilization'),
    F.col('result_class'),
    F.col('batch_quantity').cast('string').alias('batch_quantity'),
    F.col('batch_quantity_uom'),
    F.col('supply_chain_stage'),
    F.col('manufacturing_stage_node'),
    F.col('method_number'),
    F.col('result_subclass'),
    F.col('subbatch_number'),
    F.col('study_start_date'),
    F.col('target_concentration'),
    F.col('environment')
)
# Serverless manages caching automatically - no manual .cache() needed
approved_count = df_approved.count()
print(f"\nApproved baseline: {approved_count:,} rows (cached in-memory)")

display(
    df_approved.groupBy('environment', 'mkv_number')
    .agg(F.count('*').alias('rows'), F.countDistinct('request_id').alias('requests'))
    .orderBy('environment', 'mkv_number')
)

# =====================================================
# STEP 2: Load target records via raw OCR query (in-memory)
# =====================================================
print(f"\nLoading target records for request_id(s) {target_ids} from {target_catalog}...")
_rids_sql = ','.join(target_ids)
_cat = target_catalog

_target_sql = f"""
WITH source_query AS (
    SELECT    
        ed.request_id,
        ed.key as ed_key,
        rq.created_by,
        rq.transcription_author,
        rq.created_on,
        rq.approved_by,
        rq.approved_on,
        rq.batch_number,
        rq.product_name,
        rq.SOURCE_DOCUMNET_URL,
        md.name AS definition_name,
        ed.mapping_table_name AS table_name,
        mf.name AS field_name,
        mf.key AS field_key,
        COALESCE(NULLIF(regexp_replace(TRIM(ed.mapping_row_key), '[^0-9]', ''), ''), '0') as test_item_component_key,
        mr.name AS test,
        mr.key AS row_key,
        mf.value_type,
        mr.TYPE,
        MAX(CASE WHEN UPPER(TRIM(mc.name)) = 'ACCEPTANCE CRITERIA' or UPPER(TRIM(mc.name)) = 'RELEASE ACCEPTANCE CRITERIA' or mf.key = 'AC' or UPPER(TRIM(mf.key)) = 'ACCEPTANCE_CRITERIA' THEN ed.text_value END) OVER (PARTITION BY ed.request_id, rh.name, mr.name, ed.version) AS acceptance_criteria,
        CASE WHEN mc.name <> 'Acceptance Criteria' THEN mc.name END AS timepoint,
        sc.text_value as condition_level,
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
    FROM
        {_cat}.raw.era_dcmc_ocr_extraction_data ed
        INNER JOIN {_cat}.raw.era_dcmc_ocr_request rq ON ed.request_id = rq.id
        INNER JOIN {_cat}.raw.era_dcmc_ocr_data_mapping_definition md ON ed.mapping_definition_id = md.id
        INNER JOIN {_cat}.raw.era_dcmc_ocr_data_mapping_block mb ON mb.id = ed.mapping_block_id
        INNER JOIN {_cat}.raw.era_dcmc_ocr_data_mapping_field mf ON mf.id = ed.mapping_field_id
        LEFT JOIN {_cat}.raw.era_dcmc_ocr_data_mapping_row mr ON mr.id = ed.mapping_row_id
        LEFT JOIN {_cat}.raw.era_dcmc_ocr_data_mapping_row_header rh ON rh.id = mr.row_header_id
        LEFT JOIN {_cat}.raw.era_dcmc_ocr_data_mapping_column mc ON mc.id = ed.mapping_column_id
        LEFT JOIN (
            SELECT rqb.request_id, concat_ws(', ', collect_list(rfb.batch_utilization)) as batch_utilization 
            FROM {_cat}.raw.era_dcmc_ocr_request_batch_utilization rqb 
            LEFT JOIN {_cat}.raw.era_dcmc_ocr_ref_batch_utilization rfb 
                ON TRY_CAST(rqb.batch_utilization AS BIGINT) = rfb.id AND rfb.is_active = 1 
            GROUP BY rqb.request_id
        ) bu ON bu.request_id = ed.request_id
        LEFT JOIN (
            SELECT request_id, mapping_block_id, MAPPING_BLOCK_ORDER, text_value 
            FROM {_cat}.raw.era_dcmc_ocr_extraction_data 
            WHERE key = 'CONDITION_LEVEL'
        ) sc ON sc.request_id = ed.request_id 
            AND sc.mapping_block_id = ed.mapping_block_id 
            AND sc.MAPPING_BLOCK_ORDER = ed.MAPPING_BLOCK_ORDER
    WHERE 
        ed.request_id IN ({_rids_sql})
        AND ed.user_hidden IS NULL
),
analytical_results_pivot AS (
    SELECT
        sq.request_id,
        sq.batch_number,
        sq.product_name,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'ITEM_CODE' or TRIM(UPPER(sq.field_name)) = 'ITEM CODE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS item_code,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'FORMULATION' or TRIM(UPPER(sq.field_name)) = 'FORMULATION' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS formulation,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'SPECIFICATION_NUMBER' or TRIM(UPPER(sq.field_name)) = 'SPECIFICATION NUMBER' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS specification_number,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STABILITY_PROTOCOL' or TRIM(UPPER(sq.field_name)) = 'STABILITY PROTOCOL' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS stability_protocol,
        sq.condition_level AS condition,
        SPLIT_PART(sq.table_name, '_', 4) AS stability_condition,
        sq.row_header AS test_item,
        sq.test AS test_item_component,
        sq.test_item_component_key,
        sq.acceptance_criteria,
        sq.timepoint,
        CASE WHEN (sq.TYPE = 'str' or sq.text_value IS NOT NULL) THEN 'Y' ELSE 'N' END AS text_value_indicator,
        CASE WHEN (sq.TYPE = 'str' or sq.text_value IS NOT NULL) THEN sq.text_value ELSE NULL END AS recorded_value_text,
        CASE WHEN sq.TYPE = 'int' THEN CAST(sq.integer_value AS DOUBLE)
             WHEN sq.TYPE = 'float' THEN TRY_CAST(sq.decimal_value AS DOUBLE)
        ELSE NULL END AS recorded_value_numeric_raw,
        CAST(COALESCE(
            CASE WHEN CASE sq.value_type WHEN 'object' THEN sq.TYPE ELSE sq.value_type END = 'int' THEN CAST(sq.integer_value AS STRING)
                 WHEN CASE sq.value_type WHEN 'object' THEN sq.TYPE ELSE sq.value_type END = 'float' THEN sq.decimal_value
                 WHEN CASE sq.value_type WHEN 'object' THEN sq.TYPE ELSE sq.value_type END = 'str' THEN sq.text_value
            ELSE NULL END, sq.text_value, CAST(sq.integer_value AS STRING), sq.decimal_value) AS VARCHAR(255)) AS recorded_value,
        sq.uom,
        sq.page_number,
        sq.created_by,
        sq.transcription_author,
        sq.created_on,
        sq.approved_by,
        sq.approved_on,
        sq.SOURCE_DOCUMNET_URL AS source_document_url,
        sq.gmp_indicator,
        sq.version,
        sq.is_approved,
        sq.is_active,
        sq.mkv_number,
        sq.batch_utilization,
        sq.manufacturing_process,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STORAGE_TEMPERATURE' or TRIM(UPPER(sq.field_name)) = 'STORAGE TEMPERATURE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS temperature,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STORAGE_LIGHT_EXPOSURE' or TRIM(UPPER(sq.field_name)) = 'STORAGE LIGHT EXPOSURE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS light_exposure,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'MANUFACTURING_DATE' or TRIM(UPPER(sq.field_name)) = 'DATE OF MANUFACTURE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS manufacturing_date,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'MANUFACTURER' or TRIM(UPPER(sq.field_name)) = 'MANUFACTURER' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS manufacturing_site_name,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'BATCH_QUANTITY' or TRIM(UPPER(sq.field_name)) = 'BATCH QUANTITY' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS batch_quantity,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'BATCH_QUANTITY_UOM' or TRIM(UPPER(sq.field_name)) = 'BATCH QUANTITY UOM' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS batch_quantity_uom,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'RESULT_CLASS' or TRIM(UPPER(sq.field_name)) = 'RESULT CLASS' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS RC,
        CASE 
            WHEN UPPER(RC) like '%PROCESS%' THEN 'PROCESS'
            WHEN UPPER(RC) like '%STABILITY%' or UPPER(sq.definition_name) like '%STABILITY%' THEN 'ANALYTICAL'        
            WHEN UPPER(RC) like '%RELEASE%' OR UPPER(sq.definition_name) like '%COA%' THEN 'ANALYTICAL'
            WHEN RC IS NOT NULL THEN UPPER(TRIM(RC))
        ELSE UPPER(TRIM(sq.definition_name)) END AS result_class,
        CASE WHEN UPPER(RC) like '%PROCESS%' THEN TRIM(RC)
            WHEN UPPER(RC) like '%STABILITY%' or UPPER(sq.definition_name) like '%STABILITY%' THEN 'STABILITY'        
            WHEN UPPER(RC) like '%RELEASE%' OR UPPER(sq.definition_name) like '%COA%' THEN 'RELEASE'
            WHEN RC IS NOT NULL THEN UPPER(TRIM(RC))
        ELSE UPPER(TRIM(sq.definition_name)) END AS result_subclass,
        CASE 
            WHEN (sq.condition_level IS NULL and result_subclass = 'RELEASE' and temperature IS NOT NULL and light_exposure IS NOT NULL)
                THEN TRIM(concat(COALESCE(temperature, ''),' ',COALESCE(light_exposure,'')))
            WHEN (sq.condition_level IS NULL and result_subclass = 'RELEASE' and temperature IS NOT NULL and light_exposure IS NULL)
                THEN TRIM(temperature)
            WHEN (sq.condition_level IS NULL and result_subclass = 'RELEASE' and temperature IS NULL and light_exposure IS NOT NULL)
                THEN TRIM(light_exposure)            
        END AS condition_release,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'MANUFACTURING_STAGE_NODE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS manufacturing_stage_node,
        MAX(CASE WHEN sq.field_key = 'SUPPLY_CHAIN_STAGE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS supply_chain_stage,
        MAX(CASE WHEN UPPER(TRIM(sq.ed_key)) = 'METHOD_NUMBER' or UPPER(TRIM(sq.ed_key)) = 'ANALYTICAL_PROCEDURE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS method_number,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'SUBBATCH_NUMBER' or TRIM(UPPER(sq.field_name)) = 'SUBBATCH NUMBER' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS subbatch_number,
        MAX(CASE WHEN TRIM(UPPER(sq.field_key)) = 'STUDY_START_DATE' or TRIM(UPPER(sq.field_name)) = 'STUDY START DATE' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS study_start_date,
        sq.definition_name as template_name,
        MAX(CASE WHEN UPPER(TRIM(sq.field_key)) = 'TARGET_CONCENTRATION' or TRIM(UPPER(sq.field_name)) = 'TARGET CONCENTRATION/STRENGTH' THEN sq.text_value END) OVER (PARTITION BY sq.request_id, sq.version) AS target_concentration
    FROM source_query sq
),
analytical_results_all_versions AS (
    SELECT 
        srp.*,    
        CAST(
            CASE
              WHEN srp.recorded_value_numeric_raw IS NOT NULL THEN srp.recorded_value_numeric_raw
              WHEN TRY_CAST(TRIM(srp.recorded_value) AS DOUBLE) IS NOT NULL THEN TRY_CAST(TRIM(srp.recorded_value) AS DOUBLE)
              WHEN REGEXP_LIKE(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''), '^[<>]=?-?[0-9]')
                THEN TRY_CAST(REGEXP_EXTRACT(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''), '[<>]=?(-?[0-9]*\\.?[0-9]+)', 1) AS DOUBLE)
              WHEN REGEXP_LIKE(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''), '^-\\.?[0-9]')
                THEN TRY_CAST(REGEXP_EXTRACT(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''), '^(-[0-9]*\\.?[0-9]+)', 1) AS DOUBLE)
              WHEN REGEXP_LIKE(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''), '^[0-9]*\\.?[0-9]+[^0-9]')
                THEN TRY_CAST(REGEXP_EXTRACT(REGEXP_REPLACE(TRIM(srp.recorded_value), '\\s+', ''), '^([0-9]*\\.?[0-9]+)', 1) AS DOUBLE)
              ELSE NULL
            END AS DOUBLE
          ) AS recorded_value_numeric,
        dense_rank() OVER (PARTITION BY srp.request_id, srp.is_approved ORDER BY srp.version DESC) AS version_rank
    FROM analytical_results_pivot srp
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
    CAST(CASE WHEN s.condition IS NULL AND s.result_subclass = 'RELEASE' THEN s.condition_release ELSE s.condition END AS STRING) AS condition,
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
    '{source_system_filter}' AS source_system_name,
    CAST(s.mkv_number AS STRING) AS mkv_number,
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
    CASE 
      WHEN '{_cat}' = 'sdcp_dcmc_dev' THEN 'DEV'
      WHEN '{_cat}' = 'sdcp_dcmc_test' THEN 'TEST'
      WHEN '{_cat}' = 'sdcp_dcmc_uat' THEN 'UAT'
      WHEN '{_cat}' = 'sdcp_dcmc_prod' THEN 'PROD'
    END AS environment
FROM analytical_results_all_versions s
WHERE
    s.timepoint IS NOT NULL 
    AND s.timepoint NOT IN ('Acceptance Criteria', 'Specification', 'Analytical Procedure', 'Test ID')
    AND s.result_class = 'ANALYTICAL'
    AND s.recorded_value IS NOT NULL
    AND s.version_rank = 1
GROUP BY ALL
ORDER BY version DESC, test_item, test_item_component, timepoint
"""

df_unapproved = spark.sql(_target_sql)
unapproved_count = df_unapproved.count()
print(f"Target records: {unapproved_count:,} rows (cached in-memory)")

# Pre-compute column sets for performance
_approved_cols = set(df_approved.columns)
_unapproved_cols = set(df_unapproved.columns)

# =====================================================
# DATA SUMMARY
# =====================================================
print(f"\n{'='*60}")
print(f"DATA ACQUISITION COMPLETE (in-memory, no table writes)")
print(f"{'='*60}")
print(f"Approved baseline: {approved_count:,} rows")
print(f"  Environments: {baseline_envs}")
print(f"Target records: {unapproved_count:,} rows")
print(f"  Environment: {target_env_upper}")
print(f"  Request IDs: {target_ids}")
print(f"{'='*60}")

display(
    df_unapproved.groupBy('request_id', 'mkv_number', 'result_subclass')
    .agg(F.count('*').alias('rows'), F.countDistinct('test_item').alias('tests'))
    .orderBy('request_id')
)