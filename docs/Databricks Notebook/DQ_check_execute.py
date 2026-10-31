# =====================================================
# CHECK 1: CROSS-TABLE COMPARISON
# =====================================================
print("--- CHECK 1: Cross-Table Comparison (approved vs unapproved) ---")
results = []

for field in all_check_fields:
    field_type = "DEDUP KEY" if field in dedup_key_fields else "METADATA"
    approved_vals = get_distinct_values(df_approved, field)
    unapproved_vals = get_distinct_values(df_unapproved, field)
    if not unapproved_vals:
        results.append(
            {
                "field": field,
                "field_type": field_type,
                "approved_distinct": len(approved_vals),
                "unapproved_distinct": 0,
                "exact_matches": 0,
                "new_values": 0,
                "fuzzy_matches": 0,
                "no_match": 0,
                "status": "SKIP",
                "details": [],
            }
        )
        continue
    if not approved_vals:
        standalone_issues = []
        for val in unapproved_vals:
            issues_found = []
            if "  " in val:
                issues_found.append("Contains double space")
            if val != val.strip():
                issues_found.append("Leading/trailing whitespace")
            if re_mod.search(
                r"[\u2013\u2014\u2018\u2019\u201c\u201d\u00ae\u00a0]", val
            ):
                issues_found.append("Special unicode characters")
            if re_mod.search(r"[a-z] [a-z]", val) and len(val) > 20:
                parts = val.split()
                for k in range(len(parts) - 1):
                    combined = parts[k] + parts[k + 1]
                    if combined.isalpha() and len(combined) > 5:
                        issues_found.append(
                            f'Possible OCR line-break: "{parts[k]} {parts[k + 1]}"'
                        )
                        break
            if val.endswith("...") or val.endswith("-"):
                issues_found.append("Value appears truncated")
            if issues_found:
                standalone_issues.append(
                    {
                        "unapproved": val,
                        "best_candidate": None,
                        "best_score": 0,
                        "request_ids": sorted(
                            get_request_ids_for_value(df_unapproved, field, val)
                        ),
                        "diagnosis": " | ".join(issues_found),
                    }
                )
        if standalone_issues:
            rids_all = set()
            for si in standalone_issues:
                rids_all.update(si["request_ids"])
            results.append(
                {
                    "field": field,
                    "field_type": field_type,
                    "approved_distinct": 0,
                    "unapproved_distinct": len(unapproved_vals),
                    "exact_matches": 0,
                    "new_values": len(standalone_issues),
                    "fuzzy_matches": 0,
                    "no_match": 0,
                    "status": "WARN",
                    "request_ids": sorted(rids_all),
                    "details": {"exact": [], "fuzzy": [], "new": standalone_issues},
                }
            )
        else:
            results.append(
                {
                    "field": field,
                    "field_type": field_type,
                    "approved_distinct": 0,
                    "unapproved_distinct": len(unapproved_vals),
                    "exact_matches": 0,
                    "new_values": 0,
                    "fuzzy_matches": 0,
                    "no_match": 0,
                    "status": "SKIP",
                    "details": [],
                }
            )
        continue
    exact_matches, fuzzy_matches, new_values = [], [], []
    for val in unapproved_vals:
        if val in approved_vals:
            exact_matches.append(val)
        else:
            match, score = find_best_match(val, approved_vals)
            if match:
                fuzzy_matches.append(
                    {"unapproved": val, "approved_match": match, "score": score}
                )
            else:
                new_values.append(
                    {"unapproved": val, "best_candidate": match, "best_score": score}
                )
    if len(new_values) == 0 and len(fuzzy_matches) == 0:
        status = "PASS"
    elif len(new_values) == 0 and len(fuzzy_matches) > 0:
        status = "WARN"
    else:
        status = "FAIL"
    all_lookup_vals = [fm["unapproved"] for fm in fuzzy_matches] + [
        nv["unapproved"] for nv in new_values
    ]
    rid_map = (
        batch_get_request_ids(df_unapproved, field, all_lookup_vals)
        if all_lookup_vals
        else {}
    )
    fuzzy_req_ids = set()
    for fm in fuzzy_matches:
        rids = rid_map.get(fm["unapproved"], set())
        fm["request_ids"] = sorted(rids)
        fuzzy_req_ids.update(rids)
    new_req_ids = set()
    for nv in new_values:
        rids = rid_map.get(nv["unapproved"], set())
        nv["request_ids"] = sorted(rids)
        nv["diagnosis"] = diagnose_new_value(nv["unapproved"], field)
        new_req_ids.update(rids)
    results.append(
        {
            "field": field,
            "field_type": field_type,
            "approved_distinct": len(approved_vals),
            "unapproved_distinct": len(unapproved_vals),
            "exact_matches": len(exact_matches),
            "new_values": len(new_values),
            "fuzzy_matches": len(fuzzy_matches),
            "no_match": len(new_values),
            "status": status,
            "request_ids": sorted(fuzzy_req_ids | new_req_ids),
            "details": {
                "exact": exact_matches[:5],
                "fuzzy": fuzzy_matches[:10],
                "new": new_values[:10],
            },
        }
    )

print(f"Fields checked: {len(results)}")
print(
    f"PASS: {sum(1 for r in results if r['status'] == 'PASS')} | WARN: {sum(1 for r in results if r['status'] == 'WARN')} | FAIL: {sum(1 for r in results if r['status'] == 'FAIL')} | SKIP: {sum(1 for r in results if r['status'] == 'SKIP')}"
)

# =====================================================
# CHECK 2: WITHIN-TABLE CLUSTER DETECTION
# =====================================================
print("\n--- CHECK 2: Within-Table Inconsistency Clusters ---")
clusters_approved = _filter_false_positive_clusters(
    detect_clusters(df_approved, all_check_fields, "APPROVED")
)
clusters_unapproved = _filter_false_positive_clusters(
    detect_clusters(df_unapproved, all_check_fields, "UNAPPROVED")
)
all_clusters = clusters_approved + clusters_unapproved
print(f"Clusters in APPROVED: {len(clusters_approved)}")
print(f"Clusters in UNAPPROVED: {len(clusters_unapproved)}")

# =====================================================
# CHECK 3: LEVENSHTEIN NEAR-MATCH PAIRS
# =====================================================
print("\n--- CHECK 3: Within-Table Levenshtein Near-Matches ---")
near_matches_approved = _filter_intentional_numeric_variants(
    detect_near_matches(df_approved, all_check_fields, "APPROVED")
)
near_matches_unapproved = _filter_intentional_numeric_variants(
    detect_near_matches(df_unapproved, all_check_fields, "UNAPPROVED")
)
all_near_matches = near_matches_approved + near_matches_unapproved
print(f"Near-match pairs in APPROVED: {len(near_matches_approved)}")
print(f"Near-match pairs in UNAPPROVED: {len(near_matches_unapproved)}")

# =====================================================
# CHECK 4: DATA PATTERN ANOMALIES
# =====================================================
print("\n--- CHECK 4: Data Pattern Anomalies ---")
pattern_issues = []
for pd_df, label in [(pd_approved, "APPROVED"), (pd_unapproved, "UNAPPROVED")]:
    pattern_issues.extend(check_whitespace_anomalies(pd_df, label))
    pattern_issues.extend(check_condition_format(pd_df, label))
    pattern_issues.extend(check_special_char_variants(pd_df, label))
    pattern_issues.extend(check_embedded_uom_in_value(pd_df, label))
    pattern_issues.extend(check_acceptance_criteria_format(pd_df, label))
    pattern_issues.extend(check_date_format_inconsistency(pd_df, label))
pattern_issues.extend(
    check_uom_per_test(pd_approved, pd_unapproved, "APPROVED vs UNAPPROVED")
)
pattern_issues.extend(check_date_fields_format(pd_approved, pd_unapproved))

from collections import Counter

issue_counts = Counter(i["issue"] for i in pattern_issues)
print(f"Total pattern anomalies: {len(pattern_issues)}")
for issue_type, count in issue_counts.most_common():
    print(f"  {issue_type}: {count}")

# =====================================================
# SUMMARY
# =====================================================
print(f"\n{'=' * 60}")
print("SUMMARY")
print(f"{'=' * 60}")
print(f"Check 1 - Cross-table: {len(results)} fields checked")
print(f"Check 2 - Clusters: {len(all_clusters)} inconsistency groups")
print(f"Check 3 - Near-matches: {len(all_near_matches)} pairs")
print(f"Check 4 - Pattern anomalies: {len(pattern_issues)} issues")
print(f"{'=' * 60}")
