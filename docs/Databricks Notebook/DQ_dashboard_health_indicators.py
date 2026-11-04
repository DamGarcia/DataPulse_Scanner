import base64
from datetime import datetime
from difflib import SequenceMatcher as SM

file_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
download_filename = f"dq_pre_approval_gate_{file_ts}.html"


def highlight_diff(a, b):
    sm = SM(None, a, b)
    ra, rb = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            ra.append(html_lib.escape(a[i1:i2]))
            rb.append(html_lib.escape(b[j1:j2]))
        elif tag == "replace":
            ra.append(f'<span class="dd">{html_lib.escape(a[i1:i2])}</span>')
            rb.append(f'<span class="da">{html_lib.escape(b[j1:j2])}</span>')
        elif tag == "delete":
            ra.append(
                f'<span class="dd" style="text-decoration:line-through">{html_lib.escape(a[i1:i2])}</span>'
            )
        elif tag == "insert":
            rb.append(f'<span class="da">{html_lib.escape(b[j1:j2])}</span>')
    return "".join(ra), "".join(rb)


def get_remark(va, vb):
    u, a = va.strip(), vb.strip()
    if u.lower() == a.lower():
        return "Case difference only"
    if u.replace(" ", "") == a.replace(" ", ""):
        return "Spacing difference only"
    if u.replace("\u00b0", "").replace(" ", "") == a.replace("\u00b0", "").replace(
        " ", ""
    ):
        return "Degree symbol spacing"
    un = re_mod.sub(r"[\s\u00b1\+\-\/\u2013\u2014]", "", u.lower())
    an = re_mod.sub(r"[\s\u00b1\+\-\/\u2013\u2014]", "", a.lower())
    if un == an:
        return "Punctuation/symbol variation"
    if va != va.strip() or vb != vb.strip():
        return "Whitespace (leading/trailing)"
    if re_mod.sub(r"[0-9]+$", "", u) == re_mod.sub(r"[0-9]+$", "", a):
        return "Numeric suffix"
    r = int(SM(None, u.lower(), a.lower()).ratio() * 100)
    if r >= 90:
        return f"Minor ({100 - r}% diff)"
    elif r >= 70:
        return f"Moderate ({100 - r}% diff)"
    else:
        return f"Significant ({100 - r}% diff)"


def generate_dq_dashboard_v2(
    c1, c2, c3, c4, na, nu, env_data, target_mkv_list, target_scan_info=None
):
    pc = sum(1 for r in c1 if r["status"] == "PASS")
    wc = sum(1 for r in c1 if r["status"] == "WARN")
    fc = sum(1 for r in c1 if r["status"] == "FAIL")
    sc2 = sum(1 for r in c1 if r["status"] == "SKIP")
    nc, nn, np = len(c2), len(c3), len(c4)
    ov = (
        "PASS"
        if fc == 0 and wc == 0 and nc == 0 and np == 0
        else ("WARN" if fc == 0 else "FAIL")
    )
    ovc = {"PASS": "#28a745", "WARN": "#ffc107", "FAIL": "#dc3545"}[ov]
    ts = (
        spark.sql("SELECT current_timestamp()")
        .collect()[0][0]
        .strftime("%Y-%m-%d %H:%M:%S")
    )

    # --- DQ Health Indicators computation ---
    _c4_issues = {}
    for _p in c4:
        _c4_issues[_p["issue"]] = _c4_issues.get(_p["issue"], 0) + 1

    dqi_categories = [
        (
            "Cross-Table Integrity",
            fc,
            "Values not found in approved baseline",
            False,
            "dqiClick('1',['FAIL'])",
        ),
        (
            "Fuzzy Variants",
            wc,
            "Near-matches requiring review",
            False,
            "dqiClick('1',['WARN'])",
        ),
        (
            "Inconsistency Clusters",
            nc,
            "Same entity with different spellings",
            False,
            "dqiClick('2',[])",
        ),
        (
            "Near-Match Typos",
            nn,
            "Likely unintentional character variants",
            False,
            "dqiClick('3',[])",
        ),
        (
            "Whitespace Issues",
            _c4_issues.get("WHITESPACE_PAD", 0) + _c4_issues.get("MULTI_SPACE", 0),
            "Invisible padding or double spaces",
            False,
            "dqiClick('4',['WHITESPACE_PAD','MULTI_SPACE'])",
        ),
        (
            "UOM Issues",
            _c4_issues.get("UOM_FORMAT_VARIANT", 0) + _c4_issues.get("UOM_MISMATCH", 0),
            "Unit of measure anomalies",
            False,
            "dqiClick('4',['UOM_FORMAT_VARIANT','UOM_MISMATCH'])",
        ),
        (
            "Embedded UOM",
            _c4_issues.get("EMBEDDED_UOM", 0),
            "UOM in recorded_value - resolved at data product layer (R1.2)",
            True,
            "dqiClick('4',['EMBEDDED_UOM'])",
        ),
        (
            "Special Characters",
            _c4_issues.get("SPECIAL_CHAR", 0),
            "Unicode where ASCII expected",
            False,
            "dqiClick('4',['SPECIAL_CHAR'])",
        ),
        (
            "Format Issues",
            _c4_issues.get("CRITERIA_FORMAT", 0)
            + _c4_issues.get("CONDITION_FORMAT", 0),
            "Criteria or condition formatting",
            False,
            "dqiClick('4',['CRITERIA_FORMAT','CONDITION_FORMAT'])",
        ),
        (
            "Date Consistency",
            _c4_issues.get("DATE_FORMAT_MIX", 0)
            + _c4_issues.get("DATE_SEPARATOR_MIX", 0)
            + _c4_issues.get("TIMESTAMP_PRECISION", 0)
            + _c4_issues.get("MFG_DATE_FORMAT", 0),
            "Date format inconsistencies (expected M/d/yyyy)",
            False,
            "dqiClick('4',['DATE_FORMAT_MIX','DATE_SEPARATOR_MIX','TIMESTAMP_PRECISION','MFG_DATE_FORMAT'])",
        ),
    ]

    def _dqi_color(count):
        if count == 0:
            return "#00c853"  # bright green - healthy
        elif count <= 5:
            return "#f59e0b"  # yellow - attention
        elif count <= 20:
            return "#f97316"  # orange - moderate concern
        else:
            return "#ef4444"  # red - critical

    _all_critical_green = all(
        cnt == 0 for _, cnt, _, pot, _ in dqi_categories if not pot
    )
    _has_potential = any(cnt > 0 for _, cnt, _, pot, _ in dqi_categories if pot)
    if _all_critical_green and not _has_potential:
        _health_msg = "All indicators GREEN - Data quality verified, system is healthy"
        _health_bg = "#d1fae5"
        _health_color = "#065f46"
        _health_icon = "\u2705"
    elif _all_critical_green and _has_potential:
        _health_msg = "All critical indicators GREEN - potential issues handled at data product layer (R1.2)"
        _health_bg = "#dbeafe"
        _health_color = "#1e40af"
        _health_icon = "\u2705"
    else:
        _health_msg = "Action required - resolve highlighted issues before approval"
        _health_bg = "#fee2e2"
        _health_color = "#991b1b"
        _health_icon = "\u26a0\ufe0f"

    dq_indicators_html = (
        '<div class="dqi-section"><h3>Data Quality Health Indicators</h3>'
    )
    dq_indicators_html += f'<div class="dqi-health-banner" style="background:{_health_bg};color:{_health_color}">{_health_icon} {_health_msg}</div>'
    dq_indicators_html += '<div class="dqi-grid">'
    for _cat_name, _cat_count, _cat_desc, _is_potential, _onclick in dqi_categories:
        if _is_potential and _cat_count > 0:
            _dot_color = "#3b82f6"  # blue - potential/informational
            _count_txt = f"{_cat_count} potential (R1.2 handled)"
            _item_class = "dqi-item dqi-potential"
        else:
            _dot_color = _dqi_color(_cat_count)
            _count_txt = (
                f"{_cat_count} finding{'s' if _cat_count != 1 else ''}"
                if _cat_count > 0
                else "Clean"
            )
            _item_class = "dqi-item"
        dq_indicators_html += f'<div class="{_item_class}" title="{_cat_desc}" onclick="{_onclick}"><div class="dqi-dot" style="background:{_dot_color}"></div><div><div class="dqi-label">{_cat_name}</div><div class="dqi-count">{_count_txt}</div></div></div>'
    dq_indicators_html += "</div>"
    dq_indicators_html += '<div class="dqi-legend">'
    dq_indicators_html += '<span><span class="dqi-legend-dot" style="background:#00c853"></span> Green = Clean (0 issues)</span>'
    dq_indicators_html += '<span><span class="dqi-legend-dot" style="background:#f59e0b"></span> Yellow = Attention (1-5)</span>'
    dq_indicators_html += '<span><span class="dqi-legend-dot" style="background:#f97316"></span> Orange = Moderate (6-20)</span>'
    dq_indicators_html += '<span><span class="dqi-legend-dot" style="background:#ef4444"></span> Red = Critical (21+)</span>'
    dq_indicators_html += '<span><span class="dqi-legend-dot" style="background:#3b82f6"></span> Blue = Potential (R1.2 handled)</span>'
    dq_indicators_html += '<span style="margin-left:auto;cursor:pointer;color:#1a237e;font-weight:700;background:#e8eaf6;padding:4px 10px;border-radius:4px;font-size:11px" onclick="dqiReset()">\u21ba Reset All</span>'
    dq_indicators_html += "</div></div>"

    # Environment cards HTML
    env_colors = {
        "DEV": "#3b82f6",
        "TEST": "#f59e0b",
        "UAT": "#8b5cf6",
        "PROD": "#10b981",
    }
    env_cards = ""
    for env in ["DEV", "TEST", "UAT", "PROD"]:
        d = env_data.get(env, {"rows": 0, "programs": 0, "requests": 0})
        ec = env_colors[env]
        env_cards += f'<div class="crd" style="border-top:3px solid {ec}"><div class="n" style="color:{ec}">{d["rows"]:,}</div><div class="l">{env}</div><div style="font-size:9px;color:#999">{d["programs"]} pgm / {d["requests"]} req</div></div>'

    # MKV filter options
    mkv_opts = '<option value="">All Programs</option>'
    mkv_counts_data = (
        df_approved.groupBy("mkv_number")
        .agg(F.count("*").alias("rows"))
        .orderBy(F.desc("rows"))
        .collect()
    )
    for r in mkv_counts_data:
        mkv_opts += f'<option value="{html_lib.escape(str(r["mkv_number"]))}">{html_lib.escape(str(r["mkv_number"]))} ({r["rows"]:,})</option>'

    # Build request_id -> mkv_number mapping for JS filtering
    rid_mkv_rows = (
        df_approved.select("request_id", "mkv_number")
        .where(F.col("request_id").isNotNull() & F.col("mkv_number").isNotNull())
        .distinct()
        .collect()
    )
    rid_mkv_map = {}
    for r in rid_mkv_rows:
        rid_mkv_map[str(r["request_id"])] = str(r["mkv_number"])
    # Also add unapproved request_ids
    rid_mkv_unappr = (
        df_unapproved.select("request_id", "mkv_number")
        .where(F.col("request_id").isNotNull() & F.col("mkv_number").isNotNull())
        .distinct()
        .collect()
    )
    for r in rid_mkv_unappr:
        rid_mkv_map[str(r["request_id"])] = str(r["mkv_number"])
    # Build request_id -> environment mapping for JS filtering
    rid_env_rows = (
        df_approved.select("request_id", "environment")
        .where(F.col("request_id").isNotNull() & F.col("environment").isNotNull())
        .distinct()
        .collect()
    )
    rid_env_map = {}
    for r in rid_env_rows:
        rid_env_map[str(r["request_id"])] = str(r["environment"])
    import json as json_mod

    # Escape </script> sequences to prevent XSS in embedded JSON
    def safe_json_for_html(obj):
        """Serialize to JSON and escape sequences that could break out of <script> tags."""
        raw = json_mod.dumps(obj, ensure_ascii=True)
        return raw.replace("</", "<\\/")

    rid_mkv_json = safe_json_for_html(rid_mkv_map)
    rid_env_json = safe_json_for_html(rid_env_map)

    h = f"""<html><head><title>ERA Contextualizer Pre-Approval Data Quality Scanner</title><style>
*{{box-sizing:border-box}}body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:0;padding:20px;background:#f0f2f5}}
.hdr{{background:linear-gradient(135deg,#1a237e,#283593);color:#fff;padding:28px 32px;border-radius:10px;margin-bottom:24px}}
.hdr h1{{margin:0 0 6px;font-size:24px}}.hdr p{{margin:3px 0;opacity:.85;font-size:13px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;margin-bottom:20px}}
.crd{{background:#fff;border-radius:10px;padding:14px;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,.06);cursor:pointer;transition:transform .15s}}
.crd:hover{{transform:translateY(-2px);box-shadow:0 4px 12px rgba(0,0,0,.12)}}
.crd .n{{font-size:28px;font-weight:700}}.crd .l{{font-size:10px;color:#666;text-transform:uppercase;margin-top:4px}}
.ov{{font-size:14px;font-weight:bold;padding:8px 16px;border-radius:6px;color:#fff;display:inline-block;margin-bottom:12px}}
.tabs{{display:flex;gap:4px;margin-bottom:20px;background:#fff;border-radius:10px;padding:6px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
.tb{{flex:1;padding:12px;text-align:center;border-radius:8px;cursor:pointer;font-size:13px;font-weight:600;color:#555;transition:.2s}}
.tb:hover{{background:#f8f9fa}}.tb.act{{background:#1a237e;color:#fff}}
.tc{{display:none}}.tc.act{{display:block}}
table{{width:100%;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.06);margin-bottom:16px}}
th{{background:#f8f9fa;padding:9px 10px;text-align:left;font-size:11px;text-transform:uppercase;color:#495057;border-bottom:2px solid #e9ecef}}
td{{padding:9px 10px;border-bottom:1px solid #f1f3f5;font-size:12px}}tr:hover{{background:#f8f9fa}}
.bg{{display:inline-block;padding:2px 7px;border-radius:4px;font-size:10px;font-weight:bold;color:#fff}}
.bg-pass{{background:#28a745}}.bg-warn{{background:#ffc107;color:#333}}.bg-fail{{background:#dc3545}}.bg-skip{{background:#6c757d}}.bg-info{{background:#3b82f6}}
.dr{{cursor:pointer}}.dr:hover{{background:#e3f2fd!important}}
.dr td:first-child::before{{content:'\25B6';margin-right:6px;font-size:9px;color:#999;display:inline-block;transition:transform .2s}}
.dr.exp td:first-child::before{{transform:rotate(90deg)}}
.dp{{display:none;background:#fafbfc;border-left:3px solid #1a237e}}.dp.sh{{display:table-row}}
.dp td{{padding:12px 16px}}.di{{max-height:400px;overflow-y:auto}}
.dd{{background:#ffcccc;font-weight:bold;border-bottom:2px solid #dc3545;padding:0 2px}}
.da{{background:#ccffcc;font-weight:bold;border-bottom:2px solid #28a745;padding:0 2px}}
.dt td{{font-family:monospace;font-size:11px}}.rm{{font-style:italic;color:#555;font-family:sans-serif;font-size:11px}}
.ft{{font-size:10px;color:#666;background:#e9ecef;padding:2px 5px;border-radius:3px}}
.fb{{display:flex;gap:8px;margin-bottom:12px;align-items:center}}
.fb input{{padding:8px 12px;border:1px solid #dee2e6;border-radius:6px;font-size:12px;width:220px}}
.fb select{{padding:8px 12px;border:1px solid #dee2e6;border-radius:6px;font-size:12px}}
.cnt{{background:#e9ecef;color:#333;padding:2px 6px;border-radius:10px;font-size:10px;font-weight:600;margin-left:6px}}
.rid{{font-size:10px;color:#1565c0;font-family:monospace;max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
[title]{{cursor:help}}
.note{{position:relative;display:inline-block;margin-left:4px;width:14px;height:14px;background:#1565c0;color:#fff;border-radius:50%;text-align:center;font-size:9px;line-height:14px;cursor:help;vertical-align:middle}}
.note:hover::after{{content:attr(data-tip);position:absolute;left:18px;top:-4px;background:#333;color:#fff;padding:6px 10px;border-radius:4px;font-size:11px;white-space:pre-wrap;max-width:320px;z-index:999;box-shadow:0 2px 8px rgba(0,0,0,.3)}}
.ftr{{text-align:center;color:#666;font-size:12px;margin-top:32px;padding-top:16px;border-top:1px solid #dee2e6}}
.env-section{{background:#fff;border-radius:10px;padding:16px;margin-bottom:16px;box-shadow:0 2px 8px rgba(0,0,0,.06)}}
.env-section h3{{margin:0 0 8px;font-size:14px;color:#1a237e}}
.dqi-section{{background:#fff;border-radius:12px;padding:20px 24px;margin-bottom:20px;box-shadow:0 2px 12px rgba(0,0,0,.06)}}
.dqi-section h3{{margin:0 0 4px;font-size:14px;font-weight:700;color:#1a237e}}
.dqi-subtitle{{font-size:11px;color:#666;margin-bottom:14px}}
.dqi-grid{{display:flex;flex-wrap:nowrap;gap:8px;overflow-x:auto}}
.dqi-item{{display:flex;align-items:center;gap:6px;padding:8px 10px;border-radius:8px;background:#f8f9fa;border:1px solid #e9ecef;transition:all .2s;flex:1;min-width:0;cursor:pointer}}
.dqi-item:hover{{transform:translateY(-1px);box-shadow:0 2px 8px rgba(0,0,0,.08)}}
.dqi-dot{{width:12px;height:12px;border-radius:50%;flex-shrink:0;box-shadow:0 0 4px rgba(0,0,0,.15)}}
.dqi-label{{font-size:11px;font-weight:600;color:#333;line-height:1.2}}
.dqi-count{{font-size:10px;color:#666;margin-top:1px}}
.dqi-legend{{display:flex;gap:14px;margin-top:14px;padding-top:10px;border-top:1px solid #eee;font-size:10px;color:#666;flex-wrap:wrap}}
.dqi-legend span{{display:flex;align-items:center;gap:4px}}
.dqi-legend-dot{{width:8px;height:8px;border-radius:50%;display:inline-block}}
.dqi-health-banner{{padding:8px 14px;border-radius:6px;font-size:12px;font-weight:600;margin-bottom:14px;display:inline-block}}
.dqi-potential{{border:1px dashed #3b82f6;background:#eff6ff}}
.dqi-active{{box-shadow:0 0 0 2px #1a237e;transform:translateY(-1px)}}
</style><script>
function sw(id){{document.querySelectorAll('.tb').forEach(t=>t.classList.remove('act'));document.querySelectorAll('.tc').forEach(c=>c.classList.remove('act'));document.getElementById('t-'+id).classList.add('act');document.getElementById('c-'+id).classList.add('act')}}
function tg(id){{var p=document.getElementById('p-'+id),r=document.getElementById('r-'+id);if(p.classList.contains('sh')){{p.classList.remove('sh');r.classList.remove('exp')}}else{{p.classList.add('sh');r.classList.add('exp')}}}}
function ft(iid,tid){{var f=document.getElementById(iid).value.toLowerCase();document.getElementById(tid).querySelectorAll('tbody tr.dr').forEach(function(r){{var t=r.textContent.toLowerCase();r.style.display=t.indexOf(f)>-1?'':'none';var p=document.getElementById('p-'+r.id.replace('r-',''));if(p)p.style.display=t.indexOf(f)>-1?'':'none'}})}}
function fs(sid,tid){{var s=document.getElementById(sid).value;document.getElementById(tid).querySelectorAll('tbody tr.dr').forEach(function(r){{r.style.display=(!s||r.dataset.st===s)?'':'none';var p=document.getElementById('p-'+r.id.replace('r-',''));if(p&&s&&r.dataset.st!==s){{p.classList.remove('sh');r.classList.remove('exp')}}}});}}
function frid(rid){{document.querySelectorAll('.tc table tbody tr.dr').forEach(function(r){{var p=r.id?document.getElementById('p-'+r.id.replace('r-','')):null;if(!rid){{r.style.display='';return}};var rids=r.dataset.rids||'';var match=rids.split(',').some(function(x){{return x===rid}});r.style.display=match?'':'none';if(p&&!match){{p.classList.remove('sh');r.classList.remove('exp')}}}});}}
var ridMkv={rid_mkv_json};
var ridEnv={rid_env_json};
function fmkv(mkv){{document.querySelectorAll('.tc table tbody tr.dr').forEach(function(r){{var p=r.id?document.getElementById('p-'+r.id.replace('r-','')):null;if(!mkv){{r.style.display='';return}};var rids=(r.dataset.rids||'').split(',');var match=rids.some(function(rid){{return ridMkv[rid]===mkv}});r.style.display=match?'':'none';if(p&&!match){{p.classList.remove('sh');r.classList.remove('exp')}}}});}}
function fenv(env){{document.querySelectorAll('.tc table tbody tr.dr').forEach(function(r){{var p=r.id?document.getElementById('p-'+r.id.replace('r-','')):null;if(!env){{r.style.display='';return}};var rids=(r.dataset.rids||'').split(',').filter(function(x){{return x!==''}});if(rids.length===0){{r.style.display='';return}};var hasKnown=rids.some(function(rid){{return ridEnv[rid]!==undefined}});var match=!hasKnown||rids.some(function(rid){{return ridEnv[rid]===env}});r.style.display=match?'':'none';if(p&&!match){{p.classList.remove('sh');r.classList.remove('exp')}}}});}}
function dqiReset(){{document.querySelectorAll('.dqi-item').forEach(function(d){{d.classList.remove('dqi-active')}});['1','2','3','4'].forEach(function(t){{var tbl=document.getElementById('t'+t);if(tbl)tbl.querySelectorAll('tbody tr.dr').forEach(function(r){{r.style.display=''}})}});var s1=document.getElementById('s1');if(s1)s1.value='';var s4=document.getElementById('s4');if(s4)s4.value=''}}
function dqiClick(tab,types){{var el=event.currentTarget;if(el.classList.contains('dqi-active')){{el.classList.remove('dqi-active');['1','2','3','4'].forEach(function(t){{var tbl=document.getElementById('t'+t);if(tbl)tbl.querySelectorAll('tbody tr.dr').forEach(function(r){{r.style.display=''}})}});var s1=document.getElementById('s1');if(s1)s1.value='';var s4=document.getElementById('s4');if(s4)s4.value='';return}}document.querySelectorAll('.dqi-item').forEach(function(d){{d.classList.remove('dqi-active')}});el.classList.add('dqi-active');sw(tab);if(tab==='1'&&types.length===1){{var sel=document.getElementById('s1');if(sel){{sel.value=types[0];fs('s1','t1')}}}}else if(tab==='4'&&types.length>0){{var sel4=document.getElementById('s4');if(sel4)sel4.value='';document.getElementById('t4').querySelectorAll('tbody tr.dr').forEach(function(r){{var p=r.id?document.getElementById('p-'+r.id.replace('r-','')):null;var match=types.indexOf(r.dataset.st)>-1;r.style.display=match?'':'none';if(p&&!match){{p.classList.remove('sh');r.classList.remove('exp')}}}})}}else if(tab==='2'||tab==='3'){{var tid='t'+tab;var tbl=document.getElementById(tid);if(tbl)tbl.querySelectorAll('tbody tr.dr').forEach(function(r){{r.style.display=''}})}}}}
</script></head><body>
<div class="hdr"><h1>ERA Contextualizer Pre-Approval Data Quality Scanner</h1>
<p>Multi-Environment Pre-Approval Quality Gate - Interactive Drill-Down</p>
<p>Baseline: {na:,} approved ({len([e for e in env_data if env_data[e]["rows"] > 0])} env{"s" if len([e for e in env_data if env_data[e]["rows"] > 0]) > 1 else ""}) | Target: {nu:,} unapproved | MKV: {", ".join(target_mkv_list)} | {len(c1)} fields | Generated: {ts} UTC</p></div>
{dq_indicators_html}
<div style="display:flex;align-items:center;gap:20px;margin-bottom:16px;flex-wrap:wrap">
<div class="ov" style="background:{ovc}">Overall: {ov}</div>
<div style="background:#fff;border-radius:10px;padding:12px 20px;box-shadow:0 2px 8px rgba(0,0,0,.06);display:flex;gap:24px;align-items:center;flex:1">
<div style="font-size:11px;font-weight:700;color:#1a237e;text-transform:uppercase;letter-spacing:.5px">Target Scan</div>
<div style="font-size:12px"><span style="color:#666">Env:</span> <strong style="color:#10b981">{target_scan_info.get("environment", "?")}</strong></div>
<div style="font-size:12px"><span style="color:#666">Request:</span> <strong>{target_scan_info.get("request_ids", "?")}</strong></div>
<div style="font-size:12px"><span style="color:#666">Program:</span> <strong style="color:#1565c0">{target_scan_info.get("mkv", "?")}</strong></div>
<div style="font-size:12px"><span style="color:#666">Subclass:</span> <strong>{target_scan_info.get("subclass", "?")}</strong></div>
<div style="font-size:12px"><span style="color:#666">Rows:</span> <strong>{target_scan_info.get("rows", 0):,}</strong></div>
<div style="font-size:12px"><span style="color:#666">Tests:</span> <strong>{target_scan_info.get("tests", 0)}</strong></div>
</div>
</div>
<p style="font-size:12px;color:#555;margin-bottom:16px"><strong>Baseline Environments:</strong></p>
<div class="cards">{env_cards}</div>
<div class="cards">
<div class="crd" onclick="sw('1')"><div class="n" style="color:#28a745">{pc}</div><div class="l">Pass</div></div>
<div class="crd" onclick="sw('1')"><div class="n" style="color:#ffc107">{wc}</div><div class="l">Warn</div></div>
<div class="crd" onclick="sw('1')"><div class="n" style="color:#dc3545">{fc}</div><div class="l">Fail</div></div>
<div class="crd" onclick="sw('1')"><div class="n" style="color:#6c757d">{sc2}</div><div class="l">Skip</div></div>
<div class="crd" onclick="sw('2')"><div class="n" style="color:#e65100">{nc}</div><div class="l">Clusters</div></div>
<div class="crd" onclick="sw('3')"><div class="n" style="color:#4a148c">{nn}</div><div class="l">Near-Match</div></div>
<div class="crd" onclick="sw('4')"><div class="n" style="color:#0277bd">{np}</div><div class="l">Patterns</div></div>
</div>
<div class="fb" style="background:#fff;padding:12px 16px;border-radius:10px;box-shadow:0 2px 8px rgba(0,0,0,.06);margin-bottom:12px">
<strong style="font-size:12px;margin-right:8px">Request ID:</strong>
<input id="ridFilter" placeholder="Enter request_id (e.g. 452)" oninput="frid(this.value.trim())" style="width:180px" />
<span style="font-size:11px;color:#666;margin-left:8px">Filters ALL tabs</span>
<strong style="font-size:12px;margin-left:16px">Environment:</strong>
<select id="envFilter" onchange="fenv(this.value)" style="margin-left:4px">
<option value="">All Envs</option><option value="DEV">DEV</option><option value="TEST">TEST</option><option value="UAT">UAT</option><option value="PROD">PROD</option></select>
<strong style="font-size:12px;margin-left:16px">Program:</strong>
<select id="mkvFilter" onchange="fmkv(this.value)" style="margin-left:4px">{mkv_opts}</select>
</div>
<div class="tabs">
<div class="tb act" id="t-1" onclick="sw('1')">Check 1: Cross-Table<span class="cnt">{pc + wc + fc}</span></div>
<div class="tb" id="t-2" onclick="sw('2')">Check 2: Clusters<span class="cnt">{nc}</span></div>
<div class="tb" id="t-3" onclick="sw('3')">Check 3: Near-Match<span class="cnt">{nn}</span></div>
<div class="tb" id="t-4" onclick="sw('4')">Check 4: Patterns<span class="cnt">{np}</span></div>
</div>
"""
    # TAB 1: Cross-Table (sorted: FAIL -> WARN -> SKIP -> PASS)
    status_order = {"FAIL": 0, "WARN": 1, "SKIP": 2, "PASS": 3}
    c1_sorted = sorted(c1, key=lambda r: status_order.get(r["status"], 9))
    h += (
        '<div class="tc act" id="c-1"><div class="fb"><input id="f1" placeholder="Search field..." oninput="ft(\'f1\',\'t1\')" /><select id="s1" onchange="fs(\'s1\',\'t1\')">'
        '<option value="">All</option><option value="FAIL">FAIL</option><option value="WARN">WARN</option><option value="PASS">PASS</option><option value="SKIP">SKIP</option></select></div>'
    )
    h += '<table id="t1"><thead><tr><th>#</th><th>Field</th><th>Type</th><th>Status</th><th>Approved</th><th>Unapproved</th><th>Exact</th><th>Fuzzy</th><th>New</th><th>Request IDs</th></tr></thead><tbody>'
    for i, r in enumerate(c1_sorted):
        bc = f"bg-{r['status'].lower()}"
        rids_str = ",".join(r.get("request_ids", []))
        rids_display = ", ".join(r.get("request_ids", [])) or "-"
        h += (
            f'<tr class="dr" id="r-a{i}" data-st="{r["status"]}" data-rids="{rids_str}" onclick="tg(\'a{i}\')">'
            f'<td style="color:#999;font-size:10px">{i + 1}</td>'
            f'<td><strong>{r["field"]}</strong></td><td><span class="ft">{r["field_type"]}</span></td>'
            f'<td><span class="bg {bc}">{r["status"]}</span></td>'
            f"<td>{r['approved_distinct']}</td><td>{r['unapproved_distinct']}</td>"
            f"<td>{r['exact_matches']}</td><td>{r['fuzzy_matches']}</td><td>{r['no_match']}</td>"
            f'<td class="rid">{rids_display}</td></tr>'
        )
        # Detail panel
        h += f'<tr class="dp" id="p-a{i}"><td colspan="10"><div class="di">'
        if r["status"] == "PASS":
            h += f'<p style="color:#28a745;font-size:12px">All {r["exact_matches"]} values match exactly.</p>'
        elif r["status"] == "SKIP":
            h += '<p style="color:#6c757d;font-size:12px">Field empty in unapproved data.</p>'
        elif isinstance(r.get("details"), dict):
            if r["details"].get("fuzzy"):
                h += '<table class="dt"><tr><th>Unapproved</th><th>Closest Approved</th><th>Score</th><th>Remark</th><th>Requests</th></tr>'
                for fm in r["details"]["fuzzy"]:
                    du, da = highlight_diff(fm["unapproved"], fm["approved_match"])
                    fm_rids = ", ".join(fm.get("request_ids", []))
                    fm_rm = get_remark(fm["unapproved"], fm["approved_match"])
                    fm_tip = html_lib.escape(
                        f"Fuzzy match ({fm['score']}%): unapproved value differs from approved baseline"
                    )
                    h += f'<tr title="{fm_tip}"><td>{du}</td><td>{da}</td><td style="text-align:center">{fm["score"]}%</td><td class="rm">{fm_rm}</td><td class="rid">{fm_rids}</td></tr>'
                h += "</table>"
            if r["details"].get("new"):
                h += '<p style="font-size:11px;color:#dc3545;margin:8px 0 4px"><strong>New Values:</strong></p><table class="dt"><tr><th>Value</th><th>Best Candidate</th><th>Score</th><th>Remark</th><th>Requests</th></tr>'
                for nv in r["details"]["new"]:
                    nv_rids = ", ".join(nv.get("request_ids", []))
                    diag = html_lib.escape(nv.get("diagnosis", ""))
                    note_icon = (
                        f'<span class="note" data-tip="{diag}">i</span>' if diag else ""
                    )
                    if nv.get("best_candidate"):
                        du, da = highlight_diff(nv["unapproved"], nv["best_candidate"])
                        rm = get_remark(nv["unapproved"], nv["best_candidate"])
                    else:
                        du = f"<strong>{html_lib.escape(nv['unapproved'])}</strong>"
                        da = '<em style="color:#999">no match</em>'
                        rm = "New value"
                    h += f'<tr><td>{du}{note_icon}</td><td>{da}</td><td style="text-align:center">{nv["best_score"]}%</td><td class="rm">{rm}</td><td class="rid">{nv_rids}</td></tr>'
                h += "</table>"
        h += "</div></td></tr>"
    h += "</tbody></table></div>"

    # TAB 2: Clusters
    h += '<div class="tc" id="c-2"><div class="fb"><input id="f2" placeholder="Search..." oninput="ft(\'f2\',\'t2\')" /></div>'
    if c2:
        h += '<table id="t2"><thead><tr><th>#</th><th>Table</th><th>Field</th><th>Spellings</th><th>Rows</th><th>Variations</th><th>Request IDs</th></tr></thead><tbody>'
        for i, c in enumerate(sorted(c2, key=lambda x: -x["total_rows"])[:80]):
            vh = " | ".join(
                f'{html_lib.escape(v["value"])} <span style="color:#666">[{v["count"]}]</span>'
                for v in c["variations"]
            )
            c_rids_str = ",".join(c.get("request_ids", []))
            c_rids_display = ", ".join(c.get("request_ids", [])) or "-"
            h += (
                f'<tr class="dr" id="r-b{i}" data-st="WARN" data-rids="{c_rids_str}" onclick="tg(\'b{i}\')">'
                f'<td style="color:#999;font-size:10px">{i + 1}</td>'
                f"<td>{c['table']}</td><td><strong>{c['field']}</strong></td>"
                f'<td style="text-align:center">{c["distinct_spellings"]}</td>'
                f'<td style="text-align:center">{c["total_rows"]:,}</td><td style="font-size:11px">{vh}</td>'
                f'<td class="rid">{c_rids_display}</td></tr>'
            )
            h += f'<tr class="dp" id="p-b{i}"><td colspan="7"><div class="di"><table class="dt"><tr><th>Value A</th><th>Value B</th><th>Remark</th></tr>'
            vals = [v["value"] for v in c["variations"]]
            for x in range(len(vals)):
                for y in range(x + 1, len(vals)):
                    da, db = highlight_diff(vals[x], vals[y])
                    h += f'<tr><td>{da}</td><td>{db}</td><td class="rm">{get_remark(vals[x], vals[y])}</td></tr>'
            h += "</table></div></td></tr>"
        h += "</tbody></table>"
    else:
        h += '<p style="color:#28a745">No clusters found.</p>'
    h += "</div>"

    # TAB 3: Near-Match
    h += '<div class="tc" id="c-3"><div class="fb"><input id="f3" placeholder="Search..." oninput="ft(\'f3\',\'t3\')" /></div>'
    if c3:
        h += '<table id="t3" class="dt"><thead><tr><th>#</th><th>Table</th><th>Field</th><th>Value A</th><th>Value B</th><th>Type</th><th>Dist</th><th>Remark</th><th>Requests</th></tr></thead><tbody>'
        for idx3, nm in enumerate(
            sorted(c3, key=lambda x: (x["field"], x["edit_distance"]))[:150]
        ):
            da, db = highlight_diff(nm["value_a"], nm["value_b"])
            rm = get_remark(nm["value_a"], nm["value_b"])
            nm_rids_str = ",".join(nm.get("request_ids", []))
            nm_rids_display = ", ".join(nm.get("request_ids", [])) or "-"
            h += (
                f'<tr class="dr" data-st="WARN" data-rids="{nm_rids_str}"><td style="color:#999;font-size:10px">{idx3 + 1}</td><td>{nm["table"]}</td><td><strong>{nm["field"]}</strong></td>'
                f'<td>{da} <span style="color:#666;font-size:10px">[{nm["rows_a"]}]</span></td>'
                f'<td>{db} <span style="color:#666;font-size:10px">[{nm["rows_b"]}]</span></td>'
                f'<td><span class="bg bg-warn">{nm["issue_type"]}</span></td>'
                f'<td style="text-align:center">{nm["edit_distance"]}</td><td class="rm">{rm}</td>'
                f'<td class="rid">{nm_rids_display}</td></tr>'
            )
        h += "</tbody></table>"
    else:
        h += '<p style="color:#28a745">No near-matches found.</p>'
    h += "</div>"

    # TAB 4: Pattern Anomalies
    h += (
        '<div class="tc" id="c-4"><div class="fb"><input id="f4" placeholder="Search..." oninput="ft(\'f4\',\'t4\')" /><select id="s4" onchange="fs(\'s4\',\'t4\')">'
        '<option value="">All Types</option><option value="MULTI_SPACE">Multi-Space</option><option value="WHITESPACE_PAD">Whitespace Pad</option>'
        '<option value="UOM_FORMAT_VARIANT">UOM Format</option><option value="UOM_MISMATCH">UOM Mismatch</option>'
        '<option value="CONDITION_FORMAT">Condition Format</option><option value="SPECIAL_CHAR">Special Char</option>'
        '<option value="EMBEDDED_UOM">Embedded UOM</option><option value="CRITERIA_FORMAT">Criteria Format</option>'
        '<option value="DATE_FORMAT_MIX">Date Format Mix</option><option value="DATE_SEPARATOR_MIX">Date Separator</option>'
        '<option value="TIMESTAMP_PRECISION">Timestamp Precision</option><option value="MFG_DATE_FORMAT">Mfg/Study Date Format</option></select></div>'
    )
    if c4:
        h += '<p style="font-size:12px;color:#555;margin-bottom:12px">Formatting issues, embedded values, special characters, and cross-field inconsistencies.</p>'
        sev_map = {
            "UOM_MISMATCH": 0,
            "EMBEDDED_UOM": 0,
            "DATE_FORMAT_MIX": 0,
            "DATE_SEPARATOR_MIX": 0,
            "MFG_DATE_FORMAT": 0,
            "MULTI_SPACE": 1,
            "WHITESPACE_PAD": 1,
            "UOM_FORMAT_VARIANT": 1,
            "CONDITION_FORMAT": 1,
            "SPECIAL_CHAR": 1,
            "TIMESTAMP_PRECISION": 1,
            "CRITERIA_FORMAT": 2,
        }
        c4_sorted = sorted(
            c4, key=lambda x: (sev_map.get(x["issue"], 1), x["issue"], x["field"])
        )
        h += '<table id="t4"><thead><tr><th>#</th><th>Table</th><th>Field</th><th>Issue Type</th><th>Value</th><th>Detail</th><th>Request IDs</th></tr></thead><tbody>'
        for i, p in enumerate(c4_sorted[:200]):
            bg_map = {
                "MULTI_SPACE": "bg-warn",
                "WHITESPACE_PAD": "bg-warn",
                "UOM_FORMAT_VARIANT": "bg-warn",
                "UOM_MISMATCH": "bg-fail",
                "CONDITION_FORMAT": "bg-warn",
                "SPECIAL_CHAR": "bg-warn",
                "EMBEDDED_UOM": "bg-info",
                "CRITERIA_FORMAT": "bg-skip",
                "DATE_FORMAT_MIX": "bg-fail",
                "DATE_SEPARATOR_MIX": "bg-fail",
                "TIMESTAMP_PRECISION": "bg-warn",
                "MFG_DATE_FORMAT": "bg-fail",
            }
            bc = bg_map.get(p["issue"], "bg-warn")
            escaped_val = html_lib.escape(str(p["value"])[:80])
            p_rids_str = ",".join(p.get("request_ids", []))
            p_rids_display = ", ".join(p.get("request_ids", [])) or "-"
            _p_detail = html_lib.escape(str(p["detail"]))
            if p["issue"] == "EMBEDDED_UOM":
                _p_detail += ' <span style="color:#3b82f6;font-weight:600">[Potential - R1.2 data product resolves exact UOM extraction]</span>'
            h += (
                f'<tr class="dr" data-st="{p["issue"]}" data-rids="{p_rids_str}"><td style="color:#999;font-size:10px">{i + 1}</td><td>{p["table"]}</td><td><strong>{p["field"]}</strong></td>'
                f'<td><span class="bg {bc}">{p["issue"]}</span></td>'
                f'<td style="font-family:monospace;font-size:11px">{escaped_val}</td>'
                f'<td class="rm">{_p_detail}</td>'
                f'<td class="rid">{p_rids_display}</td></tr>'
            )
        h += "</tbody></table>"
    else:
        h += '<p style="color:#28a745">No pattern anomalies found.</p>'
    h += "</div>"

    mkv_str = ", ".join(target_mkv_list)
    active_env_names = ", ".join(sorted(e for e in env_data if env_data[e]["rows"] > 0))
    h += (
        f'<div class="ftr"><p>ERA Contextualizer Pre-Approval Data Quality Scanner</p>'
        f"<p>Source: In-Memory (read-only) | Baseline: {active_env_names} | Target MKV: {mkv_str}</p>"
        f"<p>Checks: Cross-Table ({len(c1)}) | Clusters ({nc}) | Near-Matches ({nn}) | Patterns ({np})</p></div></body></html>"
    )
    return h


# =====================================================
# GENERATE + DISPLAY WITH DOWNLOAD LINK TOP & BOTTOM
# =====================================================
# Build target scan info from unapproved data
_target_rids = [
    str(r["request_id"])
    for r in df_unapproved.select("request_id").distinct().collect()
]
_target_mkv = df_unapproved.select("mkv_number").distinct().collect()
_target_subclass = df_unapproved.select("result_subclass").distinct().collect()
_target_tests = df_unapproved.select("test_item").distinct().count()
# Target environment: read from unapproved table if column exists, else infer from baseline
if "environment" in df_unapproved.columns:
    _target_env_rows = df_unapproved.select("environment").distinct().collect()
    _target_env_str = ", ".join(
        sorted(str(r["environment"]) for r in _target_env_rows if r["environment"])
    )
else:
    _active_envs = [e for e, d in env_data.items() if d["rows"] > 0]
    _target_env_str = (
        _active_envs[0] if len(_active_envs) == 1 else ", ".join(sorted(_active_envs))
    )
target_scan_info = {
    "environment": _target_env_str,
    "request_ids": ", ".join(_target_rids),
    "mkv": ", ".join(str(r["mkv_number"]) for r in _target_mkv),
    "subclass": ", ".join(str(r["result_subclass"]) for r in _target_subclass),
    "rows": unapproved_count,
    "tests": _target_tests,
}

html_report = generate_dq_dashboard_v2(
    results,
    all_clusters,
    all_near_matches,
    pattern_issues,
    approved_count,
    unapproved_count,
    env_data,
    target_mkv_list,
    target_scan_info,
)
b64 = base64.b64encode(html_report.encode("utf-8")).decode("utf-8")
download_link = f"data:text/html;base64,{b64}"

download_btn = f'''
<div style="margin:16px 0;padding:12px;background:#e3f2fd;border-radius:6px;border:1px solid #90caf9;">
  <a href="{download_link}" download="{download_filename}"
     style="display:inline-block;padding:10px 20px;background:#1565c0;color:white;border-radius:4px;text-decoration:none;font-weight:bold;font-size:14px;">
     Download HTML Report
  </a>
  <span style="margin-left:12px;color:#333;font-size:13px">Self-contained interactive dashboard - {download_filename}</span>
</div>'''

displayHTML(download_btn + html_report + download_btn)
print(f"Dashboard generated: {len(html_report):,} chars | File: {download_filename}")

# =====================================================
# AUDIT LOG - Record scan execution
# =====================================================
try:
    from datetime import datetime as dt_mod

    _audit_user = spark.sql("SELECT current_user()").collect()[0][0]
    _audit_ts = dt_mod.now().strftime("%Y-%m-%d %H:%M:%S")
    _audit_record = spark.createDataFrame(
        [
            {
                "scan_timestamp": _audit_ts,
                "executed_by": _audit_user,
                "target_request_ids": ", ".join(_target_rids),
                "target_environment": target_scan_info.get("environment", "?"),
                "target_mkv": target_scan_info.get("mkv", "?"),
                "target_subclass": target_scan_info.get("subclass", "?"),
                "target_rows": int(unapproved_count),
                "baseline_rows": int(approved_count),
                "baseline_environments": ", ".join(
                    e for e in env_data if env_data[e]["rows"] > 0
                ),
                "check1_pass": int(sum(1 for r in results if r["status"] == "PASS")),
                "check1_warn": int(sum(1 for r in results if r["status"] == "WARN")),
                "check1_fail": int(sum(1 for r in results if r["status"] == "FAIL")),
                "check2_clusters": int(len(all_clusters)),
                "check3_near_matches": int(len(all_near_matches)),
                "check4_patterns": int(len(pattern_issues)),
                "overall_status": "FAIL"
                if any(r["status"] == "FAIL" for r in results)
                else (
                    "WARN"
                    if any(r["status"] == "WARN" for r in results)
                    or len(pattern_issues) > 0
                    else "PASS"
                ),
                "report_filename": download_filename,
            }
        ]
    )
    # Append to audit log table (create if not exists)
    print(
        f"Audit (in-memory, no table write): {_audit_user} @ {_audit_ts} | Status: {target_scan_info.get('mkv', '?')} / {', '.join(_target_rids)}"
    )
except Exception as e:
    print(f"Audit log warning (non-blocking): {e}")
