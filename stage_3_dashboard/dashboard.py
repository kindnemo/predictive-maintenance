"""
dashboard.py — Operational Health Dashboard (Streamlit)
Stage 3: Command Center & Orchestration

The primary user interface for the AI Predictive Hardware Maintenance System.

UI Sections:
    1. Header KPI strip     — Fleet totals, avg health, avg RUL, zero-day count
    2. Global Overview      — Colour-coded asset grid (Green / Yellow / Red)
    3. Active Alerts Panel  — CRITICAL and WARNING assets with action buttons
    4. Device Deep-Dive     — RUL trend chart + telemetry detail for one device
    5. Maintenance Jobs     — Live table of work orders and VM migrations
    6. Event Throughput     — 24-hour inference volume and anomaly rate chart
    7. AI Model Accuracy    — Model precision / recall indicator strip

Colour coding (48–72 hour lead time threshold):
    🔴 CRITICAL : RUL < 48 hours   — immediate action required
    🟡 WARNING  : 48h ≤ RUL < 168h — schedule within the week
    🟢 HEALTHY  : RUL ≥ 168 hours  — no action needed

Action buttons trigger RESTful API calls to api_server.py (FastAPI):
    "Migrate Now"         → POST /api/v1/actions/vm-migration
    "Create Work Order"   → POST /api/v1/actions/work-order
    "Mark Resolved"       → POST /api/v1/jobs/{id}/resolve

Data source: PostgreSQL `health_inferences` + `maintenance_jobs` tables,
             written by kafka_to_postgres.py from Stage 2 Kafka stream.

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Path resolution ───────────────────────────────────────────────────────────
_STAGE3 = str(Path(__file__).resolve().parents[1])
if _STAGE3 not in sys.path:
    sys.path.insert(0, _STAGE3)

from shared.database import RISK_COLOUR, RISK_EMOJI, get_database

# ── Configuration ─────────────────────────────────────────────────────────────
API_BASE_URL    = os.environ.get("API_BASE_URL", "http://localhost:8001")
REFRESH_SECS    = int(os.environ.get("DASHBOARD_REFRESH_SECS", "30"))
APP_TITLE       = "PredictAI — Hardware Maintenance Command Center"

# ── Streamlit page config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title = APP_TITLE,
    page_icon  = "🖥️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)


# =============================================================================
# STYLING
# =============================================================================

def inject_css() -> None:
    st.markdown("""
    <style>
    /* ── Global ── */
    html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .main .block-container { padding-top: 1rem; padding-bottom: 1rem; }

    /* ── KPI metric cards ── */
    .kpi-card {
        background: #1E1E2E;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        border: 1px solid #2D2D3F;
        transition: transform .15s;
    }
    .kpi-card:hover { transform: translateY(-2px); }
    .kpi-value { font-size: 2.2rem; font-weight: 700; line-height: 1; }
    .kpi-label { font-size: .8rem; color: #9E9E9E; margin-top: 4px; }

    /* ── Asset tile (infrastructure grid) ── */
    .asset-tile {
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 8px;
        border-left: 4px solid;
        cursor: pointer;
        transition: background .15s;
    }
    .asset-tile.CRITICAL { border-color: #FF4B4B; background: rgba(255,75,75,.08); }
    .asset-tile.WARNING  { border-color: #FFA500; background: rgba(255,165,0,.08); }
    .asset-tile.HEALTHY  { border-color: #00C853; background: rgba(0,200,83,.08); }
    .asset-tile.UNKNOWN  { border-color: #9E9E9E; background: rgba(158,158,158,.08); }
    .asset-device-id { font-size: .85rem; font-weight: 600; }
    .asset-rul       { font-size: .75rem; color: #CCC; }

    /* ── Alert card ── */
    .alert-card {
        background: #1A1A2E;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 10px;
        border: 1px solid #2D2D3F;
    }
    .alert-title { font-size: .95rem; font-weight: 600; }
    .alert-meta  { font-size: .78rem; color: #9E9E9E; margin-top: 2px; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] { background: #0F0F1A; }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #E0E0E0;
        border-bottom: 1px solid #2D2D3F;
        padding-bottom: 6px;
        margin-bottom: 14px;
    }

    /* ── Status badge ── */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: .72rem;
        font-weight: 600;
    }
    .badge-critical { background: rgba(255,75,75,.2);   color: #FF4B4B; }
    .badge-warning  { background: rgba(255,165,0,.2);   color: #FFA500; }
    .badge-healthy  { background: rgba(0,200,83,.2);    color: #00C853; }
    .badge-info     { background: rgba(99,179,237,.2);  color: #63B3ED; }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# DATA HELPERS
# =============================================================================

@st.cache_resource(show_spinner=False)
def get_db():
    """Singleton database connection — shared across all Streamlit reruns."""
    return get_database()


def _api_post(endpoint: str, payload: dict) -> tuple[bool, dict]:
    """POST to the FastAPI orchestration server. Returns (success, response_dict)."""
    try:
        resp = requests.post(
            f"{API_BASE_URL}{endpoint}",
            json    = payload,
            timeout = 10,
        )
        if resp.status_code in (200, 201):
            return True, resp.json()
        return False, {"error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
    except requests.RequestException as exc:
        # API server not running — fall back to direct DB call
        return False, {"error": str(exc)}


def _trigger_vm_migration_direct(db, row: dict) -> tuple[bool, str]:
    """
    Direct DB path for VM migration when API server is not running.
    Used in development / demo mode.
    """
    sys.path.insert(0, _STAGE3)
    from orchestration.orchestrator import Orchestrator
    orch   = Orchestrator(db)
    result = orch.initiate_vm_migration(
        device_id      = row["device_id"],
        component_type = row["component_type"],
        rul_hours      = float(row["rul_hours"]),
        risk_level     = row["risk_level"],
        rationale      = row.get("rationale", ""),
        triggered_by   = "dashboard",
    )
    return result.success, result.message


def _trigger_work_order_direct(db, row: dict) -> tuple[bool, str]:
    """Direct DB path for work order when API server is not running."""
    from orchestration.orchestrator import Orchestrator
    orch   = Orchestrator(db)
    result = orch.create_work_order(
        device_id      = row["device_id"],
        component_type = row["component_type"],
        rul_hours      = float(row["rul_hours"]),
        risk_level     = row["risk_level"],
        description    = row.get("rationale", ""),
        triggered_by   = "dashboard",
    )
    return result.success, result.message


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar(db) -> tuple[str, int]:
    """Render sidebar controls. Returns (selected_device_id, refresh_seconds)."""
    with st.sidebar:
        st.markdown("## ⚙️ Controls")
        st.divider()

        # Auto-refresh
        auto_refresh = st.toggle("Auto-refresh", value=True)
        refresh_secs = st.slider(
            "Refresh interval (s)", min_value=10, max_value=120,
            value=REFRESH_SECS, step=10,
            disabled=not auto_refresh,
        )

        st.divider()

        # Device selector for deep-dive
        inferences = db.get_latest_inferences()
        device_ids = ["— Select device —"] + [r["device_id"] for r in inferences]
        selected   = st.selectbox("🔍 Device deep-dive", device_ids)

        st.divider()

        # Risk filter for the overview grid
        st.markdown("**Filter by risk**")
        show_critical = st.checkbox("🔴 CRITICAL", value=True)
        show_warning  = st.checkbox("🟡 WARNING",  value=True)
        show_healthy  = st.checkbox("🟢 HEALTHY",  value=True)

        # Store filters in session state
        st.session_state["show_critical"] = show_critical
        st.session_state["show_warning"]  = show_warning
        st.session_state["show_healthy"]  = show_healthy

        st.divider()
        st.markdown(
            "<small style='color:#555'>Stage 1 → Telegraf + Python<br>"
            "Stage 2 → LSTM + Weibull AFT<br>"
            "Stage 3 → Streamlit + FastAPI<br>"
            "BBD University — 2026</small>",
            unsafe_allow_html=True,
        )

        # Auto-refresh countdown
        if auto_refresh:
            st.markdown(f"<small style='color:#555'>Next refresh in ~{refresh_secs}s</small>",
                        unsafe_allow_html=True)

        return (
            selected if selected != "— Select device —" else "",
            refresh_secs if auto_refresh else 0,
        )


# =============================================================================
# SECTION 1: HEADER KPI STRIP
# =============================================================================

def render_kpi_strip(summary: dict) -> None:
    """Render the top-row fleet-wide KPI metric cards."""
    st.markdown(f"# 🖥️ {APP_TITLE}")
    st.markdown(
        f"<small style='color:#888'>Last updated: "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}</small>",
        unsafe_allow_html=True,
    )
    st.divider()

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)

    def kpi(col, value, label, colour="#E0E0E0"):
        col.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-value" style="color:{colour}">{value}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    kpi(c1, summary["total"],   "Total Assets")
    kpi(c2, summary["critical"],"🔴 Critical",  RISK_COLOUR["CRITICAL"])
    kpi(c3, summary["warning"], "🟡 Warning",   RISK_COLOUR["WARNING"])
    kpi(c4, summary["healthy"], "🟢 Healthy",   RISK_COLOUR["HEALTHY"])
    kpi(c5, f"{summary['avg_health_pct']:.1f}%","Avg Health",
        "#00C853" if summary["avg_health_pct"] > 70 else "#FFA500")
    avg_rul = summary["avg_rul_hours"]
    kpi(c6, f"{avg_rul:.0f}h" if avg_rul >= 0 else "N/A", "Avg RUL",
        "#FF4B4B" if 0 <= avg_rul < 48 else "#FFA500" if avg_rul < 168 else "#00C853")
    kpi(c7, summary["zero_day_count"], "⚠️ Zero-Day",
        "#FF4B4B" if summary["zero_day_count"] > 0 else "#9E9E9E")

    st.markdown("<br>", unsafe_allow_html=True)


# =============================================================================
# SECTION 2: GLOBAL INFRASTRUCTURE OVERVIEW GRID
# =============================================================================

def render_global_overview(inferences: list[dict]) -> None:
    """
    Render the colour-coded infrastructure grid.
    Each asset tile shows device_id, component type, RUL, health score,
    and risk badge — colour-coded by the 48/168 hour thresholds.
    """
    st.markdown('<div class="section-header">🌐 Global Infrastructure Overview</div>',
                unsafe_allow_html=True)

    # Apply filters from sidebar
    show_c = st.session_state.get("show_critical", True)
    show_w = st.session_state.get("show_warning",  True)
    show_h = st.session_state.get("show_healthy",  True)

    filtered = [
        r for r in inferences
        if (r["risk_level"] == "CRITICAL" and show_c)
        or (r["risk_level"] == "WARNING"  and show_w)
        or (r["risk_level"] == "HEALTHY"  and show_h)
        or  r["risk_level"] == "UNKNOWN"
    ]

    if not filtered:
        st.info("No assets match the current filter selection.")
        return

    # Build a Plotly treemap for the visual heatmap
    df = pd.DataFrame(filtered)
    df["rul_display"] = df["rul_hours"].apply(
        lambda h: f"{h:.1f}h" if h >= 0 else "N/A"
    )
    df["label"] = df.apply(
        lambda r: f"{r['device_id']}<br>{r['component_type']}<br>"
                  f"RUL: {r['rul_display']}<br>Health: {r['health_score_pct']:.1f}%",
        axis=1,
    )
    df["colour_val"] = df["risk_level"].map(
        {"CRITICAL": 0.1, "WARNING": 0.5, "HEALTHY": 0.9, "UNKNOWN": 0.3}
    )

    fig = go.Figure(go.Treemap(
        labels  = df["label"].tolist(),
        parents = [""] * len(df),
        values  = [1] * len(df),
        marker  = dict(
            colors     = df["colour_val"].tolist(),
            colorscale = [
                [0.0,  RISK_COLOUR["CRITICAL"]],
                [0.35, RISK_COLOUR["WARNING"]],
                [0.7,  RISK_COLOUR["HEALTHY"]],
                [1.0,  RISK_COLOUR["HEALTHY"]],
            ],
            showscale  = False,
            line       = dict(width=1, color="#0F0F1A"),
        ),
        textfont = dict(size=11, color="white"),
        hovertemplate = (
            "<b>%{label}</b><br>"
            "<extra></extra>"
        ),
    ))

    fig.update_layout(
        paper_bgcolor = "#0F0F1A",
        plot_bgcolor  = "#0F0F1A",
        margin        = dict(l=0, r=0, t=0, b=0),
        height        = 340,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Compact text list below the treemap
    cols = st.columns(4)
    for i, row in enumerate(filtered):
        risk   = row["risk_level"]
        emoji  = RISK_EMOJI.get(risk, "⚪")
        colour = RISK_COLOUR.get(risk, "#9E9E9E")
        rul_s  = f"{row['rul_hours']:.1f}h" if row["rul_hours"] >= 0 else "N/A"
        zd     = " 🚨ZERO-DAY" if row.get("is_zero_day") else ""

        cols[i % 4].markdown(
            f'<div class="asset-tile {risk}">'
            f'<div class="asset-device-id" style="color:{colour}">'
            f'{emoji} {row["device_id"]}{zd}</div>'
            f'<div class="asset-rul">{row["component_type"]} · RUL: {rul_s} · '
            f'Health: {row["health_score_pct"]:.1f}%</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# =============================================================================
# SECTION 3: ACTIVE ALERTS WITH ACTION BUTTONS
# =============================================================================

def render_active_alerts(alerts: list[dict], db) -> None:
    """
    Render the Active Alerts panel.
    Each alert row has two action buttons:
        "🚀 Migrate Now"       → triggers VM migration (CRITICAL only)
        "🔧 Create Work Order" → generates CMMS ticket
    """
    st.markdown('<div class="section-header">🚨 Active Alerts</div>',
                unsafe_allow_html=True)

    if not alerts:
        st.success("✅ No active alerts — all assets operating normally.")
        return

    for row in alerts:
        risk    = row["risk_level"]
        colour  = RISK_COLOUR.get(risk, "#9E9E9E")
        emoji   = RISK_EMOJI.get(risk, "⚪")
        rul_s   = f"{row['rul_hours']:.1f}h" if row["rul_hours"] >= 0 else "N/A"
        ts_raw  = row.get("inference_timestamp")
        ts_str  = (ts_raw.strftime("%H:%M:%S") if hasattr(ts_raw, "strftime")
                   else str(ts_raw)[:19])

        with st.container():
            st.markdown(
                f'<div class="alert-card">'
                f'<div class="alert-title" style="color:{colour}">'
                f'{emoji} {row["device_id"]} — {row["component_type"]}</div>'
                f'<div class="alert-meta">'
                f'RUL: <b>{rul_s}</b> · '
                f'Health: <b>{row["health_score_pct"]:.1f}%</b> · '
                f'Anomaly: <b>{row["anomaly_score"]:.3f}</b> · '
                f'Confidence: <b>{row["confidence_pct"]:.1f}%</b> · '
                f'Last seen: {ts_str}'
                f'</div>'
                f'<div class="alert-meta" style="margin-top:4px;font-style:italic">'
                f'{row.get("rationale","") or "No rationale provided"}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Action buttons
            btn_cols = st.columns([1, 1, 1, 5])
            device_key = row["device_id"].replace("-", "_").replace(".", "_")

            # ── Migrate Now ──────────────────────────────────────────────────
            migrate_disabled = not row.get("trigger_vm_migration", False)
            if btn_cols[0].button(
                "🚀 Migrate Now",
                key      = f"migrate_{device_key}",
                disabled = migrate_disabled,
                help     = "Initiate live VM migration from this host to healthy hardware",
            ):
                with st.spinner(f"Initiating VM migration for {row['device_id']}..."):
                    ok, resp = _api_post("/api/v1/actions/vm-migration", {
                        "device_id":      row["device_id"],
                        "component_type": row["component_type"],
                        "rul_hours":      row["rul_hours"],
                        "risk_level":     row["risk_level"],
                        "rationale":      row.get("rationale", ""),
                        "triggered_by":   "dashboard",
                    })
                    if not ok:
                        # Fall back to direct call if API server not running
                        ok, msg = _trigger_vm_migration_direct(db, row)
                        resp = {"message": msg}

                if ok:
                    st.success(f"✅ VM migration initiated | {resp.get('message','')}")
                    st.balloons()
                else:
                    st.error(f"❌ Migration failed: {resp.get('error', resp.get('message',''))}")

            # ── Create Work Order ────────────────────────────────────────────
            wo_disabled = not row.get("trigger_work_order", False)
            if btn_cols[1].button(
                "🔧 Work Order",
                key      = f"wo_{device_key}",
                disabled = wo_disabled,
                help     = "Create a CMMS maintenance work order for this device",
            ):
                with st.spinner(f"Creating work order for {row['device_id']}..."):
                    ok, resp = _api_post("/api/v1/actions/work-order", {
                        "device_id":      row["device_id"],
                        "component_type": row["component_type"],
                        "rul_hours":      row["rul_hours"],
                        "risk_level":     row["risk_level"],
                        "description":    row.get("rationale", ""),
                        "triggered_by":   "dashboard",
                    })
                    if not ok:
                        ok, msg = _trigger_work_order_direct(db, row)
                        resp = {"message": msg}

                if ok:
                    st.success(f"✅ Work order created | {resp.get('message','')}")
                else:
                    st.error(f"❌ Work order failed: {resp.get('error', resp.get('message',''))}")

            # ── View Details ─────────────────────────────────────────────────
            if btn_cols[2].button(
                "📋 Details",
                key  = f"details_{device_key}",
                help = "Show full AI prediction details",
            ):
                with st.expander(f"🔍 Details — {row['device_id']}", expanded=True):
                    detail_cols = st.columns(2)
                    detail_cols[0].json({
                        "device_id":       row["device_id"],
                        "component_type":  row["component_type"],
                        "rul_hours":       row["rul_hours"],
                        "health_score":    f"{row['health_score_pct']:.1f}%",
                        "risk_level":      row["risk_level"],
                        "anomaly_score":   row["anomaly_score"],
                        "is_zero_day":     row.get("is_zero_day", False),
                        "anomaly_category":row.get("anomaly_category","NONE"),
                        "confidence_pct":  row["confidence_pct"],
                        "top_feature":     row.get("top_feature",""),
                    })
                    detail_cols[1].markdown(f"**Rationale:**\n\n{row.get('rationale','N/A')}")
                    raw = row.get("raw_outputs")
                    if raw and isinstance(raw, dict) and raw:
                        detail_cols[1].markdown("**Raw model outputs:**")
                        detail_cols[1].json(raw)

            st.markdown("---")


# =============================================================================
# SECTION 4: DEVICE DEEP-DIVE (RUL Trend Chart)
# =============================================================================

def render_device_deepdive(device_id: str, db) -> None:
    """
    Render a detailed RUL time-series trend chart for a selected device,
    with model confidence band and risk threshold lines.
    """
    if not device_id:
        return

    st.markdown(
        f'<div class="section-header">🔬 Device Deep-Dive — {device_id}</div>',
        unsafe_allow_html=True,
    )

    hours_options = {"Last 6h": 6, "Last 12h": 12, "Last 24h": 24}
    chosen_label  = st.radio("Time window", list(hours_options.keys()),
                              horizontal=True, key="deepdive_window")
    hours = hours_options[chosen_label]

    history = db.get_device_history(device_id=device_id, hours=hours)

    if not history:
        st.info(f"No history data available for {device_id}.")
        return

    df = pd.DataFrame(history)
    df["inference_timestamp"] = pd.to_datetime(df["inference_timestamp"], utc=True)
    df = df.sort_values("inference_timestamp")

    # ── RUL trend chart ───────────────────────────────────────────────────────
    fig = go.Figure()

    # Confidence band (±10% of RUL)
    fig.add_trace(go.Scatter(
        x    = df["inference_timestamp"].tolist() + df["inference_timestamp"].tolist()[::-1],
        y    = (df["rul_hours"] * 1.1).tolist() + (df["rul_hours"] * 0.9).tolist()[::-1],
        fill = "toself",
        fillcolor = "rgba(99,179,237,0.08)",
        line      = dict(color="rgba(0,0,0,0)"),
        name      = "Confidence band",
        showlegend= True,
    ))

    # RUL line
    fig.add_trace(go.Scatter(
        x    = df["inference_timestamp"],
        y    = df["rul_hours"],
        mode = "lines+markers",
        name = "Predicted RUL (h)",
        line = dict(color="#63B3ED", width=2),
        marker = dict(size=4),
    ))

    # 48h CRITICAL threshold
    fig.add_hline(
        y=48, line_dash="dot", line_color=RISK_COLOUR["CRITICAL"],
        annotation_text="48h CRITICAL threshold",
        annotation_position="top right",
    )

    # 168h WARNING threshold
    fig.add_hline(
        y=168, line_dash="dot", line_color=RISK_COLOUR["WARNING"],
        annotation_text="168h WARNING threshold",
        annotation_position="top right",
    )

    fig.update_layout(
        paper_bgcolor = "#0F0F1A",
        plot_bgcolor  = "#0F0F1A",
        font          = dict(color="#E0E0E0"),
        xaxis         = dict(gridcolor="#1E1E2E"),
        yaxis         = dict(gridcolor="#1E1E2E", title="RUL (hours)"),
        legend        = dict(bgcolor="rgba(0,0,0,0)"),
        margin        = dict(l=0, r=0, t=10, b=0),
        height        = 300,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Health score gauge ────────────────────────────────────────────────────
    latest        = df.iloc[-1]
    health_score  = float(latest.get("health_score_pct", 0))
    gauge_colour  = (RISK_COLOUR["CRITICAL"] if health_score < 30
                     else RISK_COLOUR["WARNING"]  if health_score < 60
                     else RISK_COLOUR["HEALTHY"])

    g_col, info_col = st.columns([1, 2])

    gauge_fig = go.Figure(go.Indicator(
        mode  = "gauge+number",
        value = health_score,
        title = {"text": "Health Score %", "font": {"color": "#E0E0E0"}},
        gauge = {
            "axis":  {"range": [0, 100], "tickcolor": "#9E9E9E"},
            "bar":   {"color": gauge_colour},
            "bgcolor": "#1E1E2E",
            "steps": [
                {"range": [0, 30],   "color": "rgba(255,75,75,.15)"},
                {"range": [30, 60],  "color": "rgba(255,165,0,.15)"},
                {"range": [60, 100], "color": "rgba(0,200,83,.10)"},
            ],
            "threshold": {
                "line":  {"color": "white", "width": 2},
                "thickness": 0.75,
                "value": health_score,
            },
        },
        number = {"font": {"color": gauge_colour, "size": 40}},
    ))
    gauge_fig.update_layout(
        paper_bgcolor = "#0F0F1A",
        height        = 220,
        margin        = dict(l=20, r=20, t=20, b=20),
    )
    g_col.plotly_chart(gauge_fig, use_container_width=True)

    # Device info table
    info_col.markdown("**Latest Prediction**")
    info_col.table(pd.DataFrame({
        "Field": [
            "Device ID", "Component", "RUL (hours)", "Risk Level",
            "Anomaly Score", "Confidence", "Top Feature", "Rationale"
        ],
        "Value": [
            latest.get("device_id", ""),
            latest.get("component_type", ""),
            f"{latest.get('rul_hours', -1.0):.1f}",
            latest.get("risk_level", ""),
            f"{latest.get('anomaly_score', 0.0):.4f}",
            f"{latest.get('confidence_pct', 0.0):.1f}%",
            latest.get("top_feature", "—"),
            (latest.get("rationale", "") or "—")[:80],
        ],
    }))

    # Job history for this device
    jobs = db.get_job_history(device_id=device_id)
    if jobs:
        st.markdown("**Job History**")
        st.dataframe(
            pd.DataFrame(jobs)[["job_type","status","description","created_at","notes"]],
            use_container_width=True, hide_index=True,
        )


# =============================================================================
# SECTION 5: MAINTENANCE JOBS TABLE
# =============================================================================

def render_maintenance_jobs(db) -> None:
    """
    Render the live maintenance jobs table with resolve buttons.
    """
    st.markdown('<div class="section-header">🗂️ Active Maintenance Jobs</div>',
                unsafe_allow_html=True)

    jobs = db.get_active_jobs()

    if not jobs:
        st.info("No active maintenance jobs.")
        return

    df = pd.DataFrame(jobs)

    # Colour-code status column
    def style_status(val: str) -> str:
        colours = {
            "PENDING":     "color:#FFA500",
            "IN_PROGRESS": "color:#63B3ED",
            "RESOLVED":    "color:#00C853",
            "CANCELLED":   "color:#9E9E9E",
        }
        return colours.get(val, "")

    display_cols = [
        "job_id","device_id","component_type","job_type",
        "status","priority","rul_hours_at_creation",
        "description","cmms_ticket_id","created_at",
    ]
    available_cols = [c for c in display_cols if c in df.columns]

    st.dataframe(
        df[available_cols].rename(columns={
            "job_id":               "Job ID",
            "device_id":            "Device",
            "component_type":       "Component",
            "job_type":             "Type",
            "status":               "Status",
            "priority":             "Priority",
            "rul_hours_at_creation":"RUL at Creation (h)",
            "description":          "Description",
            "cmms_ticket_id":       "CMMS Ticket",
            "created_at":           "Created",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # Resolve button for each pending job
    st.markdown("**Resolve a job:**")
    job_ids = [j["job_id"] for j in jobs if j.get("status") not in ("RESOLVED","CANCELLED")]
    if job_ids:
        sel_job = st.selectbox("Select job to resolve", job_ids)
        resolve_notes = st.text_input("Resolution notes", value="Maintenance completed")
        if st.button("✅ Mark Resolved", key="resolve_btn"):
            ok, resp = _api_post(f"/api/v1/jobs/{sel_job}/resolve",
                                  {"notes": resolve_notes})
            if not ok:
                # Direct fallback
                from orchestration.orchestrator import Orchestrator
                result = Orchestrator(db).resolve_job(sel_job, resolve_notes)
                ok, resp = result.success, result.to_dict()
            if ok:
                st.success("✅ Job marked as resolved!")
                st.rerun()
            else:
                st.error(f"Failed: {resp}")


# =============================================================================
# SECTION 6: EVENT THROUGHPUT CHART
# =============================================================================

def render_throughput_chart(db) -> None:
    """24-hour inference event throughput and anomaly rate chart."""
    st.markdown('<div class="section-header">📈 24-Hour Event Throughput</div>',
                unsafe_allow_html=True)

    data = db.get_throughput_history(hours=24)
    if not data:
        st.info("No throughput data available.")
        return

    df = pd.DataFrame(data)
    df["hour"] = pd.to_datetime(df["hour"], utc=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["hour"], y=df["event_count"],
        mode="lines", name="Inferences/hr",
        line=dict(color="#63B3ED", width=2),
        fill="tozeroy", fillcolor="rgba(99,179,237,0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=df["hour"], y=df["anomaly_count"],
        mode="lines+markers", name="Anomalies/hr",
        line=dict(color=RISK_COLOUR["CRITICAL"], width=1.5),
        yaxis="y2",
    ))
    fig.add_trace(go.Bar(
        x=df["hour"], y=df["critical_count"],
        name="CRITICAL events",
        marker_color=RISK_COLOUR["CRITICAL"],
        opacity=0.5, yaxis="y2",
    ))
    fig.update_layout(
        paper_bgcolor = "#0F0F1A",
        plot_bgcolor  = "#0F0F1A",
        font          = dict(color="#E0E0E0"),
        xaxis         = dict(gridcolor="#1E1E2E"),
        yaxis         = dict(gridcolor="#1E1E2E", title="Inferences / hr"),
        yaxis2        = dict(overlaying="y", side="right",
                             title="Anomalies / Critical events"),
        legend        = dict(bgcolor="rgba(0,0,0,0)"),
        margin        = dict(l=0, r=0, t=10, b=0),
        height        = 280,
        barmode       = "overlay",
    )
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# SECTION 7: AI MODEL ACCURACY PANEL
# =============================================================================

def render_model_accuracy() -> None:
    """Display the AI model accuracy summary panel (static KPIs from Stage 2)."""
    st.markdown('<div class="section-header">🧠 AI Model Accuracy</div>',
                unsafe_allow_html=True)

    # These values are the project targets / measured results from the report
    models = [
        ("LSTM (Temporal)",     87, "#63B3ED"),
        ("CNN-LSTM",            84, "#9F7AEA"),
        ("Gradient Boost",      83, "#F6AD55"),
        ("Survival Analysis",   79, "#68D391"),
    ]

    cols = st.columns(len(models))
    for col, (name, pct, colour) in zip(cols, models):
        fig = go.Figure(go.Indicator(
            mode  = "gauge+number",
            value = pct,
            title = {"text": name, "font": {"color": "#9E9E9E", "size": 12}},
            gauge = {
                "axis":    {"range": [0, 100], "tickcolor": "#3D3D3D"},
                "bar":     {"color": colour},
                "bgcolor": "#1E1E2E",
                "steps": [{"range": [0, 100], "color": "#0F0F1A"}],
            },
            number = {"font": {"color": colour, "size": 28}, "suffix": "%"},
        ))
        fig.update_layout(
            paper_bgcolor = "#0F0F1A",
            height        = 180,
            margin        = dict(l=10, r=10, t=10, b=10),
        )
        col.plotly_chart(fig, use_container_width=True)


# =============================================================================
# MAIN APP
# =============================================================================

def main() -> None:
    inject_css()

    # ── Init database ─────────────────────────────────────────────────────────
    if "db" not in st.session_state:
        st.session_state["db"] = get_db()

    db = st.session_state["db"]

    # ── Sidebar ───────────────────────────────────────────────────────────────
    selected_device, refresh_secs = render_sidebar(db)

    # ── Fetch all data once per rerun ─────────────────────────────────────────
    summary    = db.get_fleet_summary()
    inferences = db.get_latest_inferences()
    alerts     = db.get_active_alerts()

    # ── Render sections ───────────────────────────────────────────────────────
    render_kpi_strip(summary)
    render_global_overview(inferences)

    st.divider()

    # Two-column layout for alerts + deep-dive
    left_col, right_col = st.columns([1, 1])

    with left_col:
        render_active_alerts(alerts, db)

    with right_col:
        if selected_device:
            render_device_deepdive(selected_device, db)
        else:
            st.markdown(
                '<div class="section-header">🔬 Device Deep-Dive</div>',
                unsafe_allow_html=True,
            )
            st.info("← Select a device from the sidebar to view its RUL trend chart.")

    st.divider()

    # Bottom row: jobs + throughput + model accuracy
    j_col, t_col = st.columns([1, 1])
    with j_col:
        render_maintenance_jobs(db)
    with t_col:
        render_throughput_chart(db)
        render_model_accuracy()

    # ── Auto-refresh ──────────────────────────────────────────────────────────
    if refresh_secs > 0:
        time.sleep(refresh_secs)
        st.rerun()


if __name__ == "__main__":
    main()
