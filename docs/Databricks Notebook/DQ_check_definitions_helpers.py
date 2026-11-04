from difflib import SequenceMatcher

# =====================================================
# df_approved, df_unapproved, approved_count, unapproved_count,
# _approved_cols, _unapproved_cols all from Data Acquisition cell
# =====================================================
print(f"Approved (baseline) rows: {approved_count:,}")
print(f"Unapproved (target) rows: {unapproved_count:,}")

# Environment summary
env_summary = (
    df_approved.groupBy("environment")
    .agg(
        F.count("*").alias("rows"),
        F.countDistinct("mkv_number").alias("programs"),
        F.countDistinct("request_id").alias("requests"),
    )
    .collect()
)
env_data = {
    r["environment"]: {
        "rows": r["rows"],
        "programs": r["programs"],
        "requests": r["requests"],
    }
    for r in env_summary
}
print("\nEnvironment breakdown:")
for env in ["DEV", "TEST", "UAT", "PROD"]:
    d = env_data.get(env, {"rows": 0, "programs": 0, "requests": 0})
    print(
        f"  {env}: {d['rows']:,} rows, {d['programs']} programs, {d['requests']} requests"
    )

target_mkvs = df_unapproved.select("mkv_number").distinct().collect()
target_mkv_list = [r[0] for r in target_mkvs if r[0]]
print(f"\nTarget MKV(s): {target_mkv_list}")

# =====================================================
# FIELD DEFINITIONS
# =====================================================
dedup_key_fields = [
    "test_item",
    "test_item_component",
    "test_item_component_key",
    "result_class",
    "result_subclass",
    "timepoint",
    "condition",
    "source_system_name",
    "batch_number",
    "subbatch_number",
    "mkv_number",
]
metadata_fields = [
    "manufacturing_site_name",
    "supply_chain_stage",
    "manufacturing_stage_node",
    "manufacturing_process",
    "batch_utilization",
    "product_name",
    "item_code",
    "formulation",
    "specification_number",
    "stability_protocol",
    "uom",
    "acceptance_criteria",
    "template_name",
    "method_number",
]
all_check_fields = dedup_key_fields + metadata_fields
cache_profile_fields = list(dict.fromkeys(all_check_fields))


# =====================================================
# HELPER FUNCTIONS
# =====================================================
def _get_cols(df):
    if df is df_approved:
        return _approved_cols
    elif df is df_unapproved:
        return _unapproved_cols
    return set(df.columns)


def _normalize_cache_value(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip()
    return str(value)


def _build_field_cache(df, fields):
    cols = _get_cols(df)
    valid_fields = [f for f in fields if f in cols]
    if not valid_fields:
        return {"distinct": {}, "counts": {}, "request_ids": {}}

    stack_parts = []
    for field in valid_fields:
        stack_parts.extend([f"'{field}'", f"CAST(`{field}` AS STRING)"])
    stack_sql = ", ".join(stack_parts)

    long_df = df.selectExpr(
        "CAST(request_id AS STRING) AS request_id",
        f"stack({len(valid_fields)}, {stack_sql}) AS (field, raw_value)",
    ).where(F.col("raw_value").isNotNull())

    agg_rows = (
        long_df.groupBy("field", "raw_value")
        .agg(
            F.count("*").alias("cnt"),
            F.slice(F.sort_array(F.collect_set("request_id")), 1, 30).alias(
                "request_ids"
            ),
        )
        .collect()
    )

    distinct_cache = {field: set() for field in valid_fields}
    counts_cache = {field: {} for field in valid_fields}
    request_ids_cache = {field: {} for field in valid_fields}

    for row in agg_rows:
        field = row["field"]
        norm_val = _normalize_cache_value(row["raw_value"])
        if norm_val is None:
            continue
        distinct_cache[field].add(norm_val)
        counts_cache[field][norm_val] = (
            counts_cache[field].get(norm_val, 0) + row["cnt"]
        )
        if norm_val not in request_ids_cache[field]:
            request_ids_cache[field][norm_val] = set()
        request_ids_cache[field][norm_val].update(
            str(rid) for rid in row["request_ids"] if rid is not None
        )

    return {
        "distinct": distinct_cache,
        "counts": counts_cache,
        "request_ids": request_ids_cache,
    }


def _get_field_cache(df):
    if df is df_approved:
        return approved_field_cache
    if df is df_unapproved:
        return unapproved_field_cache
    return None


def get_distinct_values(df, field):
    cache = _get_field_cache(df)
    if cache and field in cache["distinct"]:
        return cache["distinct"][field]
    if field not in _get_cols(df):
        return set()
    vals = df.select(field).where(F.col(field).isNotNull()).distinct().collect()
    return set(
        _normalize_cache_value(row[0])
        for row in vals
        if _normalize_cache_value(row[0]) is not None
    )


def get_value_counts(df, field):
    cache = _get_field_cache(df)
    if cache and field in cache["counts"]:
        return cache["counts"][field]
    if field not in _get_cols(df):
        return {}
    rows = (
        df.select(field)
        .where(F.col(field).isNotNull())
        .groupBy(field)
        .count()
        .collect()
    )
    counts = {}
    for row in rows:
        norm_val = _normalize_cache_value(row[0])
        if norm_val is not None:
            counts[norm_val] = counts.get(norm_val, 0) + row[1]
    return counts


def get_request_ids_for_value(df, field, value):
    cache = _get_field_cache(df)
    norm_value = _normalize_cache_value(value)
    if cache and field in cache["request_ids"]:
        return set(cache["request_ids"][field].get(norm_value, set()))
    cols = _get_cols(df)
    if "request_id" not in cols or field not in cols:
        return set()
    rows = (
        df.where(F.col(field) == value)
        .select("request_id")
        .distinct()
        .limit(20)
        .collect()
    )
    return set(str(r[0]) for r in rows if r[0] is not None)


def get_request_ids_for_values(df, field, values):
    cache = _get_field_cache(df)
    if cache and field in cache["request_ids"]:
        result = set()
        for value in values:
            result.update(
                cache["request_ids"][field].get(_normalize_cache_value(value), set())
            )
        return set(sorted(result)[:30])
    cols = _get_cols(df)
    if "request_id" not in cols or field not in cols:
        return set()
    rows = (
        df.where(F.col(field).isin(values))
        .select("request_id")
        .distinct()
        .limit(30)
        .collect()
    )
    return set(str(r[0]) for r in rows if r[0] is not None)


def batch_get_request_ids(df, field, values_list):
    cache = _get_field_cache(df)
    if cache and field in cache["request_ids"]:
        result = {}
        for value in values_list:
            result[value] = set(
                cache["request_ids"][field].get(_normalize_cache_value(value), set())
            )
        return result
    cols = _get_cols(df)
    if "request_id" not in cols or field not in cols or not values_list:
        return {}
    rows = (
        df.where(F.col(field).isin(values_list))
        .select(field, "request_id")
        .where(F.col("request_id").isNotNull())
        .distinct()
        .collect()
    )
    result = {}
    for r in rows:
        val = r[0].strip() if isinstance(r[0], str) else str(r[0])
        rid = str(r[1])
        if val not in result:
            result[val] = set()
        result[val].add(rid)
    return result


print("Building reusable field caches for DQ checks...")
approved_field_cache = _build_field_cache(df_approved, cache_profile_fields)
unapproved_field_cache = _build_field_cache(df_unapproved, cache_profile_fields)
print(f"  Approved cache fields: {len(approved_field_cache['distinct'])}")
print(f"  Unapproved cache fields: {len(unapproved_field_cache['distinct'])}")


def fuzzy_ratio(a, b):
    return int(SequenceMatcher(None, a.lower(), b.lower()).ratio() * 100)


def diagnose_new_value(value, field, df_unapproved_cols_cache=None):
    notes = []
    v = value.strip()
    if re_mod.search(r"[a-z] [a-z]", v) and len(v) > 5:
        parts = v.split()
        for i in range(len(parts) - 1):
            combined = parts[i] + parts[i + 1]
            if combined.isalpha() and len(combined) > 5:
                notes.append(
                    f'OCR line-break: "{parts[i]} {parts[i + 1]}" likely "{combined}"'
                )
                break
    if re_mod.search(r"\dpm\b", v) or v.endswith("pm"):
        notes.append('Possible OCR misread: "pm" should be "um" (micrometer)')
    if field == "acceptance_criteria":
        has_operator = bool(re_mod.search(r"[<>=]|NMT|NLT|Not more|Not less", v))
        has_number = bool(re_mod.search(r"\d", v))
        if not has_operator and not has_number and len(v) > 3:
            notes.append(
                "Likely field swap: value has no numeric limit/operator - may be test name"
            )
        elif has_number and not has_operator and len(v) < 10:
            notes.append("Possible field swap: looks like a test component value")
    if v.endswith("...") or v.endswith("-"):
        notes.append("Value appears truncated")
    if not notes:
        notes.append("New value not found in approved baseline")
    return " | ".join(notes)


def find_best_match(value, reference_set, threshold=80):
    if not reference_set:
        return None, 0
    best_match = None
    best_score = 0
    for ref in reference_set:
        score = fuzzy_ratio(value, ref)
        if score > best_score:
            best_score = score
            best_match = ref
    if best_score >= threshold:
        return best_match, best_score
    return None, best_score


def normalize_value(val):
    return re_mod.sub(r"[^a-zA-Z0-9]", "", val).lower()


def classify_difference(a, b):
    if a.lower().strip() == b.lower().strip():
        return "CASE/WHITESPACE"
    if re_mod.sub(r"[^a-zA-Z]", "", a) == re_mod.sub(r"[^a-zA-Z]", "", b):
        return "NUMERIC SUFFIX"
    ratio = SequenceMatcher(None, a, b).ratio()
    if ratio >= 0.9:
        return "SINGLE CHAR DIFF"
    return "NEAR MATCH"


# =====================================================
# CHECK 2 FUNCTIONS: CLUSTER DETECTION
# =====================================================
CLUSTER_EXCLUDE_FIELDS = {"uom", "timepoint", "batch_number", "subbatch_number"}


def detect_clusters(df, fields, table_label):
    clusters = []
    cols = _get_cols(df)
    for field in fields:
        if field not in cols or field in CLUSTER_EXCLUDE_FIELDS:
            continue
        val_counts = get_value_counts(df, field)
        if not val_counts:
            continue
        norm_groups = {}
        for val, cnt in val_counts.items():
            norm = normalize_value(val)
            if not norm:
                continue
            if norm not in norm_groups:
                norm_groups[norm] = []
            norm_groups[norm].append({"value": val, "count": cnt})
        for norm, group in norm_groups.items():
            if len(group) > 1:
                cluster_vals = [g["value"] for g in group]
                c_rids = get_request_ids_for_values(df, field, cluster_vals)
                clusters.append(
                    {
                        "field": field,
                        "table": table_label,
                        "distinct_spellings": len(group),
                        "total_rows": sum(g["count"] for g in group),
                        "variations": group,
                        "request_ids": sorted(c_rids),
                    }
                )
    return clusters


def _filter_false_positive_clusters(clusters):
    filtered = []
    for c in clusters:
        vals = [v["value"] for v in c["variations"]]
        if len(vals) >= 2:
            is_fp = False
            for i in range(len(vals)):
                for j in range(i + 1, len(vals)):
                    ratio = SequenceMatcher(
                        None, vals[i].lower(), vals[j].lower()
                    ).ratio()
                    if ratio < 0.7:
                        is_fp = True
                        break
                if is_fp:
                    break
            if is_fp:
                continue
        filtered.append(c)
    return filtered


# =====================================================
# CHECK 3 FUNCTIONS: LEVENSHTEIN NEAR-MATCH
# =====================================================
try:
    from Levenshtein import distance as lev_distance
except ImportError:

    def lev_distance(a, b):
        if len(a) < len(b):
            return lev_distance(b, a)
        if len(b) == 0:
            return len(a)
        prev_row = list(range(len(b) + 1))
        for i, ca in enumerate(a):
            curr_row = [i + 1]
            for j, cb in enumerate(b):
                curr_row.append(
                    min(prev_row[j + 1] + 1, curr_row[j] + 1, prev_row[j] + (ca != cb))
                )
            prev_row = curr_row
        return prev_row[-1]


LEV_EXCLUDE_FIELDS = {
    "acceptance_criteria",
    "timepoint",
    "batch_number",
    "subbatch_number",
    "mkv_number",
    "uom",
}


def detect_near_matches(df, fields, table_label, max_distance=3, max_pct=30):
    near_matches = []
    cols = _get_cols(df)
    for field in fields:
        if field not in cols or field in LEV_EXCLUDE_FIELDS:
            continue
        val_counts = get_value_counts(df, field)
        vals = list(val_counts.keys())
        if len(vals) > 500:
            continue
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                a, b = vals[i], vals[j]
                dist = lev_distance(a, b)
                max_len = max(len(a), len(b))
                if max_len == 0:
                    continue
                pct = dist * 100.0 / max_len
                if dist <= max_distance and pct <= max_pct:
                    nm_rids = get_request_ids_for_values(df, field, [a, b])
                    near_matches.append(
                        {
                            "field": field,
                            "table": table_label,
                            "value_a": a,
                            "value_b": b,
                            "rows_a": val_counts[a],
                            "rows_b": val_counts[b],
                            "edit_distance": dist,
                            "pct_difference": round(pct, 1),
                            "issue_type": classify_difference(a, b),
                            "request_ids": sorted(nm_rids),
                        }
                    )
    return near_matches


def _filter_intentional_numeric_variants(near_matches, min_rows=50):
    filtered = []
    for nm in near_matches:
        if (
            nm["issue_type"] == "NUMERIC SUFFIX"
            and nm["rows_a"] > min_rows
            and nm["rows_b"] > min_rows
        ):
            continue
        filtered.append(nm)
    return filtered


# =====================================================
# CHECK 4 FUNCTIONS: PATTERN ANOMALIES (pandas-optimized)
# =====================================================
import pandas as pd


def _pd_value_counts(pdf, field):
    if field not in pdf.columns:
        return {}
    series = pdf[field].dropna()
    if series.empty:
        return {}
    vc = series.value_counts()
    return {k: int(v) for k, v in vc.items()}


def _pd_rid_map(pdf, field, values_list):
    if field not in pdf.columns or "request_id" not in pdf.columns or not values_list:
        return {}
    mask = pdf[field].isin(values_list) & pdf["request_id"].notna()
    subset = pdf.loc[mask, [field, "request_id"]].copy()
    subset["request_id"] = subset["request_id"].astype(str)
    result = {}
    for val in values_list:
        rids = subset.loc[subset[field] == val, "request_id"].unique()
        result[val] = set(rids[:30])
    return result


def check_whitespace_anomalies(pdf, table_label):
    issues = []
    ws_fields = [
        "recorded_value",
        "recorded_value_text",
        "acceptance_criteria",
        "condition",
        "test_item",
        "test_item_component",
        "manufacturing_stage_node",
        "manufacturing_site_name",
        "formulation",
    ]
    valid_fields = [f for f in ws_fields if f in pdf.columns]
    if not valid_fields:
        return issues
    for field in valid_fields:
        series = pdf[field].dropna()
        if series.empty:
            continue
        multi_vals = set(
            series[series.str.contains(r"  +", regex=True, na=False)].unique()
        )
        trim_vals = set(series[series != series.str.strip()].unique())
        all_flagged = list(multi_vals | trim_vals)
        if not all_flagged:
            continue
        rid_map = _pd_rid_map(pdf, field, all_flagged)
        for val in multi_vals:
            issues.append(
                {
                    "table": table_label,
                    "field": field,
                    "value": val,
                    "issue": "MULTI_SPACE",
                    "detail": f"Contains {val.count('  ') + 1}+ consecutive spaces",
                    "request_ids": sorted(rid_map.get(val, set())),
                }
            )
        for val in trim_vals:
            if val in multi_vals:
                continue
            lead = len(val) - len(val.lstrip())
            trail = len(val) - len(val.rstrip())
            detail = []
            if lead > 0:
                detail.append(f"{lead} leading")
            if trail > 0:
                detail.append(f"{trail} trailing")
            issues.append(
                {
                    "table": table_label,
                    "field": field,
                    "value": val,
                    "issue": "WHITESPACE_PAD",
                    "detail": ", ".join(detail),
                    "request_ids": sorted(rid_map.get(val, set())),
                }
            )
    return issues


def check_uom_per_test(pd_appr, pd_unappr, table_label):
    issues = []
    if "test_item" not in pd_appr.columns or "uom" not in pd_appr.columns:
        return issues
    if "test_item" not in pd_unappr.columns or "uom" not in pd_unappr.columns:
        return issues
    appr_sub = pd_appr[["test_item", "test_item_component", "uom"]].dropna(
        subset=["test_item", "uom"]
    )
    appr_map = {}
    for (ti, tic), grp in appr_sub.groupby(["test_item", "test_item_component"]):
        appr_map[(ti, tic)] = set(grp["uom"].unique())
    unappr_sub = pd_unappr[["test_item", "test_item_component", "uom"]].dropna(
        subset=["test_item", "uom"]
    )
    for (ti, tic), grp in unappr_sub.groupby(["test_item", "test_item_component"]):
        new_uoms = set(grp["uom"].unique())
        approved_uoms = appr_map.get((ti, tic), set())
        if not approved_uoms:
            continue
        diff_uoms = new_uoms - approved_uoms
        if not diff_uoms:
            continue
        all_uoms = approved_uoms | new_uoms
        normalized = set(re_mod.sub(r"\s+", "", u.lower()) for u in all_uoms)
        issue_type = "UOM_FORMAT_VARIANT" if len(normalized) == 1 else "UOM_MISMATCH"
        uom_rids = _pd_rid_map(pd_unappr, "uom", list(diff_uoms))
        all_rids = set()
        for rset in uom_rids.values():
            all_rids.update(rset)
        cnt = len(grp)
        issues.append(
            {
                "table": table_label,
                "field": "uom",
                "value": f"{ti} | {tic or '(none)'}",
                "issue": issue_type,
                "detail": f"Approved: {', '.join(sorted(approved_uoms))} -> Unapproved: {', '.join(sorted(new_uoms))} ({cnt} rows)",
                "request_ids": sorted(all_rids),
            }
        )
    return issues


def check_condition_format(pdf, table_label):
    issues = []
    if "condition" not in pdf.columns:
        return issues
    val_counts = _pd_value_counts(pdf, "condition")
    flagged = []
    for val, cnt in val_counts.items():
        flags = []
        if "+-" in str(val) or "+/-" in str(val):
            flags.append("non-standard plus-minus (should be +/-)")
        if re_mod.search(r"\d\s*[/]\s*\d", str(val)):
            if bool(re_mod.search(r"\d\s/\s\d", str(val))) and bool(
                re_mod.search(r"\d/\d", str(val))
            ):
                flags.append("mixed spacing around /")
        if flags:
            flagged.append((val, cnt, flags))
    if flagged:
        rid_map = _pd_rid_map(pdf, "condition", [v for v, _, _ in flagged])
        for val, cnt, flags in flagged:
            issues.append(
                {
                    "table": table_label,
                    "field": "condition",
                    "value": val,
                    "issue": "CONDITION_FORMAT",
                    "detail": "; ".join(flags) + f" [{cnt} rows]",
                    "request_ids": sorted(rid_map.get(val, set())),
                }
            )
    return issues


def check_special_char_variants(pdf, table_label):
    issues = []
    check_fields = [
        "condition",
        "acceptance_criteria",
        "manufacturing_site_name",
        "formulation",
        "stability_protocol",
        "specification_number",
    ]
    special_regex = "[\u2013\u2014\u2018\u2019\u201c\u201d\u00ae\u00a0]"
    for field in check_fields:
        val_counts = _pd_value_counts(pdf, field)
        if not val_counts:
            continue
        flagged = []
        for val, cnt in val_counts.items():
            if not re_mod.search(special_regex, str(val)):
                continue
            flags = []
            if "\u2013" in str(val):
                flags.append("en-dash instead of hyphen")
            if "\u2014" in str(val):
                flags.append("em-dash instead of hyphen")
            if "\u2018" in str(val) or "\u2019" in str(val):
                flags.append("smart single quotes")
            if "\u201c" in str(val) or "\u201d" in str(val):
                flags.append("smart double quotes")
            if "\u00ae" in str(val):
                flags.append("registered symbol (may cause join mismatch)")
            if "\u00a0" in str(val):
                flags.append("non-breaking space")
            if flags:
                flagged.append((val, cnt, flags))
        if flagged:
            rid_map = _pd_rid_map(pdf, field, [v for v, _, _ in flagged])
            for val, cnt, flags in flagged:
                issues.append(
                    {
                        "table": table_label,
                        "field": field,
                        "value": val,
                        "issue": "SPECIAL_CHAR",
                        "detail": "; ".join(flags) + f" [{cnt} rows]",
                        "request_ids": sorted(rid_map.get(val, set())),
                    }
                )
    return issues


def check_embedded_uom_in_value(pdf, table_label):
    issues = []
    if "recorded_value" not in pdf.columns:
        return issues
    uom_pattern = r"^[0-9\.\-\s]+(mg/[mM][lL]|\s*%\s*$|\s*[pP][hH]$|\s*[kK][dD]a|\s*[cC][fF][uU]|\s*[mM][pP][aA]|\s*[cC][pP]$)"
    mask = pdf["recorded_value"].notna() & pdf["recorded_value"].astype(str).str.match(
        uom_pattern, na=False
    )
    cols_needed = ["recorded_value"]
    if "uom" in pdf.columns:
        cols_needed.append("uom")
    if "test_item" in pdf.columns:
        cols_needed.append("test_item")
    embedded = pdf.loc[mask, cols_needed].drop_duplicates().head(20)
    if not embedded.empty:
        flagged_vals = embedded["recorded_value"].tolist()
        rid_map = _pd_rid_map(pdf, "recorded_value", flagged_vals)
        for _, row in embedded.iterrows():
            issues.append(
                {
                    "table": table_label,
                    "field": "recorded_value",
                    "value": f"{row['recorded_value']} (test: {row.get('test_item', 'N/A')}, uom: {row.get('uom', 'N/A')})",
                    "issue": "EMBEDDED_UOM",
                    "detail": "Numeric value contains unit text - UOM should be in separate field",
                    "request_ids": sorted(rid_map.get(row["recorded_value"], set())),
                }
            )
    return issues


def check_acceptance_criteria_format(pdf, table_label):
    issues = []
    if "acceptance_criteria" not in pdf.columns:
        return issues
    criteria_regex = "[\u2265\u2264\u2013]|\\d\\s+%"
    val_counts = _pd_value_counts(pdf, "acceptance_criteria")
    if not val_counts:
        return issues
    flagged = []
    for val, cnt in val_counts.items():
        if not re_mod.search(criteria_regex, str(val)):
            continue
        flags = []
        if "\u2265" in str(val):
            flags.append("Unicode >= (consider >= for consistency)")
        if "\u2264" in str(val):
            flags.append("Unicode <= (consider <= for consistency)")
        if re_mod.search(r"\d\s+%", str(val)) and cnt > 5:
            flags.append("space before % symbol")
        if "\u2013" in str(val):
            flags.append("en-dash in range (use hyphen for consistency)")
        if flags:
            flagged.append((val, cnt, flags))
    if flagged:
        rid_map = _pd_rid_map(pdf, "acceptance_criteria", [v for v, _, _ in flagged])
        for val, cnt, flags in flagged:
            issues.append(
                {
                    "table": table_label,
                    "field": "acceptance_criteria",
                    "value": val,
                    "issue": "CRITERIA_FORMAT",
                    "detail": "; ".join(flags) + f" [{cnt} rows]",
                    "request_ids": sorted(rid_map.get(val, set())),
                }
            )
    return issues


def check_date_format_inconsistency(pdf, table_label):
    issues = []
    date_candidate_fields = [
        "recorded_value",
        "recorded_value_text",
        "acceptance_criteria",
        "condition",
        "stability_protocol",
        "specification_number",
        "template_name",
        "method_number",
    ]
    date_like_regex = r"^\d{4}-\d{2}-\d{2}|^\d{2}[/\.]\d{2}[/\.]\d{4}|^\d{1,2}-[A-Za-z]{3}-\d{4}|^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|^[A-Za-z]{3,9}\s+\d{1,2}|^[0-9]{8}[^0-9]"
    patterns = {
        "YYYY-MM-DD": r"^\d{4}-\d{2}-\d{2}",
        "DD/MM/YYYY": r"^\d{2}/\d{2}/\d{4}",
        "DD-Mon-YYYY": r"^\d{1,2}-[A-Za-z]{3}-\d{4}",
        "DD Mon YYYY": r"^\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}",
        "Mon DD, YYYY": r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}",
        "YYYYMMDD": r"^[0-9]{8}[^0-9]",
        "DD.MM.YYYY": r"^\d{2}\.\d{2}\.\d{4}",
    }
    for field in date_candidate_fields:
        if field not in pdf.columns:
            continue
        series = pdf[field].dropna().astype(str)
        date_mask = series.str.match(date_like_regex, na=False)
        date_vals = series[date_mask]
        if date_vals.empty:
            continue
        val_counts = date_vals.value_counts().to_dict()
        found_formats = {}
        mixed_sep_vals = []
        for val, cnt in val_counts.items():
            for fmt_name, pat in patterns.items():
                if re_mod.search(pat, str(val).strip()):
                    if fmt_name not in found_formats:
                        found_formats[fmt_name] = []
                    found_formats[fmt_name].append({"value": val, "count": cnt})
                    break
            date_seps = re_mod.findall(r"\d([\-/\.])\d", str(val))
            if len(set(date_seps)) > 1 and len(date_seps) >= 2:
                mixed_sep_vals.append((val, cnt, set(date_seps)))
        if len(found_formats) > 1:
            all_date_vals = [e["value"] for exs in found_formats.values() for e in exs][
                :10
            ]
            rids = set()
            for dv in all_date_vals:
                m = (pdf[field] == dv) & pdf["request_id"].notna()
                rids.update(pdf.loc[m, "request_id"].astype(str).unique()[:20])
            fmt_summary = "; ".join(
                f"{k}: {v[0]['value']}" for k, v in list(found_formats.items())[:4]
            )
            total_rows = sum(e["count"] for exs in found_formats.values() for e in exs)
            issues.append(
                {
                    "table": table_label,
                    "field": field,
                    "value": f"{len(found_formats)} formats detected",
                    "issue": "DATE_FORMAT_MIX",
                    "detail": f"{fmt_summary} [{total_rows} rows total]",
                    "request_ids": sorted(rids),
                }
            )
        if mixed_sep_vals:
            rid_map = _pd_rid_map(pdf, field, [v for v, _, _ in mixed_sep_vals])
            for val, cnt, seps in mixed_sep_vals:
                issues.append(
                    {
                        "table": table_label,
                        "field": field,
                        "value": val,
                        "issue": "DATE_SEPARATOR_MIX",
                        "detail": f"Mixed separators: {seps} [{cnt} rows]",
                        "request_ids": sorted(rid_map.get(val, set())),
                    }
                )
    ts_fields = ["created_on", "approved_on"]
    for field in ts_fields:
        if field not in pdf.columns:
            continue
        valid = pdf[field].notna()
        if valid.sum() == 0:
            continue
        try:
            ts = pd.to_datetime(pdf.loc[valid, field], errors="coerce")
            is_date_only = ts.dt.strftime("%H:%M:%S") == "00:00:00"
            do_cnt = is_date_only.sum()
            ht_cnt = (~is_date_only).sum()
            if do_cnt > 0 and ht_cnt > 0:
                tp_detail = f"DATE_ONLY: {do_cnt}, HAS_TIME: {ht_cnt}"
                do_idx = is_date_only[is_date_only].index
                rids = set(
                    pdf.loc[do_idx, "request_id"].dropna().astype(str).unique()[:20]
                )
                issues.append(
                    {
                        "table": table_label,
                        "field": field,
                        "value": f"Mixed time precision in {field}",
                        "issue": "TIMESTAMP_PRECISION",
                        "detail": f"{tp_detail} - some rows have truncated timestamps",
                        "request_ids": sorted(rids),
                    }
                )
        except Exception:
            pass
    return issues


def _is_valid_mdy(val):
    parts = val.split("/")
    if len(parts) != 3:
        return False
    month_s, day_s, year_s = parts
    if len(month_s) > 1 and month_s[0] == "0":
        return False
    if len(day_s) > 1 and day_s[0] == "0":
        return False
    if len(year_s) != 4:
        return False
    try:
        m, d, y = int(month_s), int(day_s), int(year_s)
    except ValueError:
        return False
    return 1 <= m <= 12 and 1 <= d <= 31 and 1900 <= y <= 2100


def check_date_fields_format(pd_appr, pd_unappr):
    issues = []
    DATE_KEYS = ["MANUFACTURING_DATE", "STUDY_START_DATE"]
    FIELD_MAP = {
        "MANUFACTURING_DATE": "manufacturing_date",
        "STUDY_START_DATE": "study_start_date",
    }
    appr_rids = set(pd_appr["request_id"].dropna().astype(str).unique())
    unappr_rids = set(pd_unappr["request_id"].dropna().astype(str).unique())
    all_rids = appr_rids | unappr_rids
    try:
        raw = spark.table(f"{target_catalog}.raw.era_dcmc_ocr_extraction_data")
        date_raw = (
            raw.where(
                F.col("key").isin(DATE_KEYS)
                & F.col("text_value").isNotNull()
                & (F.trim(F.col("text_value")) != "")
                & (F.lower(F.trim(F.col("text_value"))) != "none")
            )
            .select(
                F.col("request_id").cast("string").alias("request_id"),
                F.col("key").alias("date_key"),
                F.trim(F.col("text_value")).alias("date_text"),
            )
            .distinct()
            .collect()
        )
    except Exception as e:
        print(f"  [WARN] Cannot access raw table for date format check: {e}")
        return issues
    for row in date_raw:
        rid = str(row["request_id"])
        val = row["date_text"]
        key = row["date_key"]
        if rid not in all_rids:
            continue
        if _is_valid_mdy(val):
            continue
        field_name = FIELD_MAP.get(key, key.lower())
        if "/" in val and re_mod.match(r"^[0-9]{1,2}/0[0-9]/[0-9]{4}", val):
            detail = f'Zero-padded day: "{val}" (expected M/d/yyyy, no leading zeros)'
        elif "/" in val and re_mod.match(r"^0[0-9]/[0-9]{1,2}/[0-9]{4}", val):
            detail = f'Zero-padded month: "{val}" (expected M/d/yyyy, no leading zeros)'
        elif re_mod.match(r"^[0-9]{4}[.-][0-9]{2}[.-][0-9]{2}", val):
            detail = (
                f'Wrong format: "{val}" (yyyy.MM.dd or yyyy-MM-dd instead of M/d/yyyy)'
            )
        elif re_mod.match(r"^[A-Za-z]", val):
            detail = f'Non-numeric format: "{val}" (month name instead of M/d/yyyy)'
        elif re_mod.match(r"^[0-9]{1,2}[A-Za-z]", val):
            detail = f'Concatenated format: "{val}" (no separators, expected M/d/yyyy)'
        else:
            detail = f'Non-standard format: "{val}" (expected M/d/yyyy e.g., 6/7/2026)'
        table_label = "UNAPPROVED" if rid in unappr_rids else "APPROVED"
        issues.append(
            {
                "table": table_label,
                "field": field_name,
                "value": val,
                "issue": "MFG_DATE_FORMAT",
                "detail": f"[{key}] {detail}",
                "request_ids": [rid],
            }
        )
    none_raw = (
        raw.where(
            F.col("key").isin(DATE_KEYS)
            & (F.lower(F.trim(F.col("text_value"))) == "none")
        )
        .select(
            F.col("request_id").cast("string").alias("request_id"),
            F.col("key").alias("date_key"),
        )
        .distinct()
        .collect()
    )
    for row in none_raw:
        rid = str(row["request_id"])
        key = row["date_key"]
        if rid not in all_rids:
            continue
        field_name = FIELD_MAP.get(key, key.lower())
        table_label = "UNAPPROVED" if rid in unappr_rids else "APPROVED"
        issues.append(
            {
                "table": table_label,
                "field": field_name,
                "value": "None",
                "issue": "MFG_DATE_FORMAT",
                "detail": f'[{key}] Raw source contains "None" instead of valid date (expected M/d/yyyy)',
                "request_ids": [rid],
            }
        )
    if issues:
        mfg_count = sum(1 for i in issues if i["field"] == "manufacturing_date")
        study_count = sum(1 for i in issues if i["field"] == "study_start_date")
        print(
            f"  MFG_DATE_FORMAT: {len(issues)} violations (manufacturing_date: {mfg_count}, study_start_date: {study_count})"
        )
    else:
        print("  MFG_DATE_FORMAT: All dates conform to M/d/yyyy")
    return issues


# Convert to pandas for pattern checks (single toPandas replaces ~20+ Spark scans)
print("\nConverting to pandas for pattern checks...")
_pattern_cols = [
    "request_id",
    "recorded_value",
    "recorded_value_text",
    "acceptance_criteria",
    "condition",
    "test_item",
    "test_item_component",
    "test_item_component_key",
    "manufacturing_stage_node",
    "manufacturing_site_name",
    "formulation",
    "stability_protocol",
    "specification_number",
    "uom",
    "template_name",
    "method_number",
    "created_on",
    "approved_on",
]
_appr_pcols = [c for c in _pattern_cols if c in _approved_cols]
_unappr_pcols = [c for c in _pattern_cols if c in _unapproved_cols]
pd_approved = df_approved.select(*_appr_pcols).toPandas()
pd_unapproved = df_unapproved.select(*_unappr_pcols).toPandas()
print(f"  pd_approved: {len(pd_approved):,} rows x {len(pd_approved.columns)} cols")
print(
    f"  pd_unapproved: {len(pd_unapproved):,} rows x {len(pd_unapproved.columns)} cols"
)

print("\nAll DQ check functions defined. Run the next cell to execute checks.")
