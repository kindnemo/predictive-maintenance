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
     CRITICAL : RUL < 48 hours   — immediate action required
     WARNING  : 48h ≤ RUL < 168h — schedule within the week
     HEALTHY  : RUL ≥ 168 hours  — no action needed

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
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Path resolution ───────────────────────────────────────────────────────────
_STAGE3 = str(Path(__file__).resolve().parents[1])
if _STAGE3 not in sys.path:
    sys.path.insert(0, _STAGE3)

from shared.database import MockDatabase, get_database

# ── Configuration ─────────────────────────────────────────────────────────────
API_BASE_URL    = os.environ.get("API_BASE_URL", "http://localhost:8001")
TELEMETRY_MAX_AGE_SECONDS = 120
APP_TITLE       = "PredictAI | Fleet Operations"
RISK_COLOUR = {
    "CRITICAL": "#E46B70",
    "WARNING": "#D6A24F",
    "HEALTHY": "#58A88B",
    "UNKNOWN": "#8290A3",
}

# ── Streamlit page config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title = APP_TITLE,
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
    h1 { letter-spacing: -.025em; font-weight: 650 !important; }
    [data-testid="stMetric"] { background: #202833; border: 1px solid #303B49;
        border-radius: 10px; padding: 12px 15px; }
    [data-testid="stMetricLabel"] { color: #AAB5C3; }

    /* ── KPI metric cards ── */
    .kpi-card {
        background: #202833;
        border-radius: 10px;
        padding: 17px 18px;
        text-align: center;
        border: 1px solid #303B49;
    }
    .kpi-value { font-size: 1.9rem; font-weight: 650; line-height: 1; }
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
    .asset-card {
        background: #202833; border: 1px solid #303B49; border-left: 4px solid;
        border-radius: 10px; padding: 14px 16px; margin: 0 0 12px 0;
        min-height: 122px;
    }
    .asset-card.CRITICAL { border-left-color: #E46B70; }
    .asset-card.WARNING { border-left-color: #D6A24F; }
    .asset-card.HEALTHY { border-left-color: #58A88B; }
    .asset-card.UNKNOWN { border-left-color: #8290A3; }
    .asset-card-title { font-size: .92rem; font-weight: 650; color: #E7ECF2; }
    .asset-card-meta { color: #AAB5C3; font-size: .78rem; margin-top: 5px; }
    .data-status {
        border-radius: 8px; padding: 10px 14px; margin: 4px 0 18px 0;
        font-size: .88rem; border: 1px solid #3B4756; background: #202833;
    }
    .data-status.live { border-color: #39745E; color: #9BCDB5; }
    .data-status.demo { border-color: #85652F; color: #DEC38D; }

    /* ── Alert card ── */
    .alert-card {
        background: #202833;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 10px;
        border: 1px solid #303B49;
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
        border-bottom: 1px solid #303B49;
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


def has_fresh_telemetry(rows: list[dict], now: datetime | None = None) -> bool:
    """Treat empty, unreadable, or older-than-two-minute data as unavailable."""
    if not rows:
        return False
    now = now or datetime.now(timezone.utc)
    timestamps = pd.to_datetime(
        [row.get("inference_timestamp", row.get("timestamp")) for row in rows],
        utc=True, errors="coerce",
    ).dropna()
    if timestamps.empty:
        return False
    age_seconds = (now - timestamps.max().to_pydatetime()).total_seconds()
    return -60 <= age_seconds <= TELEMETRY_MAX_AGE_SECONDS


def build_demo_inferences(now: datetime | None = None) -> list[dict]:
    """Stable, plausible demo fleet used when the live stream is unavailable."""
    now = now or datetime.now(timezone.utc)
    assets = [
        ("srv-lko-rack7-hdd-00", "HDD", 19.0, 24.0, .78, "Reallocated sectors increased over the last 24 hours", "reallocated_sectors_rate"),
        ("gpu-node-03-gpu-00", "GPU", 34.0, 31.0, .66, "GPU temperature is trending above its normal range", "gpu_core_temp_c"),
        ("srv-lko-rack7-ssd-01", "SSD", 92.0, 62.0, .42, "SSD wear is elevated; schedule a replacement review", "ssd_life_left_pct"),
        ("srv-lko-rack4-cpu-00", "CPU", 137.0, 71.0, .31, "CPU temperature has stayed above its weekly baseline", "cpu_temp_zscore"),
        ("srv-lko-rack4-ram-00", "RAM", 2840.0, 91.0, .08, "No memory errors detected", "ecc_uncorrectable_errors"),
        ("srv-lko-rack4-hdd-01", "HDD", 4160.0, 88.0, .11, "Drive counters remain within expected limits", "power_on_hours"),
        ("edge-node-11-cpu-00", "CPU", 6920.0, 95.0, .04, "Operating within normal temperature range", "cpu_temp_c"),
        ("srv-lko-rack4-ssd-02", "SSD", 5280.0, 93.0, .06, "Wear and latency are within expected limits", "ssd_life_left_pct"),
    ]
    rows = []
    for index, (device, component, rul, health, anomaly, rationale, feature) in enumerate(assets):
        risk = "CRITICAL" if rul < 48 else "WARNING" if rul < 168 else "HEALTHY"
        rows.append({
            "device_id": device,
            "component_type": component,
            "rul_hours": rul,
            "health_score_pct": health,
            "risk_level": risk,
            "anomaly_score": anomaly,
            "is_zero_day": False,
            "anomaly_category": "THERMAL_SPIKE" if component in ("CPU", "GPU") and risk != "HEALTHY" else "SMART_DEGRADATION" if component in ("HDD", "SSD") and risk != "HEALTHY" else "NONE",
            "trigger_vm_migration": risk == "CRITICAL" and component in ("CPU", "GPU"),
            "trigger_work_order": risk in ("CRITICAL", "WARNING"),
            "rationale": rationale,
            "top_feature": feature,
            "confidence_pct": 82.0 if risk == "CRITICAL" else 88.0,
            "inference_timestamp": now - timedelta(seconds=15 + index * 7),
            "processing_latency_ms": 126.0 + index * 8,
            "raw_outputs": {},
        })
    return rows


def summarize_inferences(rows: list[dict]) -> dict:
    """Calculate fleet KPIs from the rows currently shown on the dashboard."""
    risks = [row.get("risk_level", "UNKNOWN") for row in rows]
    return {
        "total": len(rows),
        "critical": risks.count("CRITICAL"),
        "warning": risks.count("WARNING"),
        "healthy": risks.count("HEALTHY"),
        "unknown": risks.count("UNKNOWN"),
        "avg_health_pct": sum(float(row.get("health_score_pct", 0)) for row in rows) / max(1, len(rows)),
        "avg_rul_hours": sum(max(0, float(row.get("rul_hours", 0))) for row in rows) / max(1, len(rows)),
        "zero_day_count": sum(bool(row.get("is_zero_day")) for row in rows),
    }


def build_demo_history(device_id: str, hours: int = 24, rows: list[dict] | None = None) -> list[dict]:
    """Generate a repeatable, gently declining RUL curve for a demo asset."""
    rows = rows or build_demo_inferences()
    asset = next((row for row in rows if row["device_id"] == device_id), rows[0])
    now = datetime.now(timezone.utc)
    count = max(12, min(hours * 4, 96))
    current_rul = float(asset["rul_hours"])
    history = []
    for index in range(count):
        fraction = index / max(1, count - 1)
        age_hours = hours * (1 - fraction)
        rul = max(0.5, current_rul + age_hours + math.sin(index * .8) * min(2.0, hours * .04))
        risk = "CRITICAL" if rul < 48 else "WARNING" if rul < 168 else "HEALTHY"
        history.append({
            **asset,
            "rul_hours": round(rul, 1),
            "risk_level": risk,
            "health_score_pct": round(max(8, min(99, float(asset["health_score_pct"]) + age_hours * .025)), 1),
            "inference_timestamp": now - timedelta(hours=age_hours),
        })
    return history


def build_demo_throughput(hours: int = 24) -> list[dict]:
    """Smooth, repeatable request volume for the no-telemetry dashboard state."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    result = []
    for offset in range(hours - 1, -1, -1):
        hour = now - timedelta(hours=offset)
        phase = (hour.hour - 8) / 24 * math.tau
        result.append({
            "hour": hour,
            "event_count": round(92 + 19 * math.sin(phase) + 7 * math.sin(phase * 2)),
            "critical_count": 1 if hour.hour in (3, 14) else 0,
            "anomaly_count": 3 + (1 if hour.hour in (9, 10, 14, 15) else 0),
        })
    return result


def build_demo_maintenance_outlook(days: int = 7) -> list[dict]:
    """Illustrative queue projection assuming planned work is completed."""
    now = datetime.now(timezone.utc).date()
    critical = [2, 2, 1, 1, 1, 0, 0]
    due_soon = [3, 3, 3, 2, 2, 1, 1]
    return [
        {"day": now + timedelta(days=index), "critical": critical[index], "due_soon": due_soon[index]}
        for index in range(min(days, len(critical)))
    ]


def build_demo_thermal_profile(hours: int = 24) -> list[dict]:
    """Deterministic CPU/GPU temperature profile for UI demonstrations."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    points = []
    for offset in range(hours - 1, -1, -1):
        timestamp = now - timedelta(hours=offset)
        phase = (timestamp.hour - 13) / 24 * math.tau
        points.append({
            "hour": timestamp,
            "cpu_c": round(58 + 7 * math.sin(phase) + 1.8 * math.sin(phase * 3), 1),
            "gpu_c": round(66 + 9 * math.sin(phase) + 2.2 * math.sin(phase * 2), 1),
        })
    return points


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

def render_sidebar(inferences: list[dict]) -> tuple[str, bool]:
    """Render controls and return the selected device and demo preview state."""
    with st.sidebar:
        st.markdown("## Fleet controls")
        st.divider()

        st.caption("Telemetry refreshes when you press the button.")
        if st.button("Refresh data", use_container_width=True):
            st.rerun()
        preview_demo = st.toggle(
            "Preview sample data", value=False,
            help="Show the illustrative eight-asset fleet even while live data is available.",
        )

        st.divider()

        # Device selector for deep-dive
        options = build_demo_inferences() if preview_demo or not inferences else inferences
        device_ids = ["— Select device —"] + [r["device_id"] for r in options]
        selected   = st.selectbox("Asset detail", device_ids)

        st.divider()

        # Risk filter for the overview grid
        st.markdown("**Filter by risk**")
        show_critical = st.checkbox("Critical", value=True)
        show_warning  = st.checkbox("Warning",  value=True)
        show_healthy  = st.checkbox("Healthy",  value=True)

        # Store filters in session state
        st.session_state["show_critical"] = show_critical
        st.session_state["show_warning"]  = show_warning
        st.session_state["show_healthy"]  = show_healthy

        st.divider()
        st.markdown(
            "<small style='color:#555'>Stage 1 → Telegraf + Python<br>"
            "Stage 2 → RUL + anomaly analysis<br>"
            "Stage 3 → Streamlit + FastAPI<br>"
            "BBD University — 2026</small>",
            unsafe_allow_html=True,
        )

        return (
            selected if selected != "— Select device —" else "",
            preview_demo,
        )


# =============================================================================
# SECTION 1: HEADER KPI STRIP
# =============================================================================

def render_kpi_strip(summary: dict) -> None:
    """Render the top-row fleet-wide KPI metric cards."""
    st.markdown(f"#  {APP_TITLE}")
    st.markdown(
        f"<small style='color:#888'>Last updated: "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}</small>",
        unsafe_allow_html=True,
    )
    st.divider()

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    def kpi(col, value, label, colour="#E0E0E0"):
        col.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-value" style="color:{colour}">{value}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    kpi(c1, summary["total"],   "Total Assets")
    kpi(c2, summary["critical"],"Critical",  RISK_COLOUR["CRITICAL"])
    kpi(c3, summary["warning"], "Warning",   RISK_COLOUR["WARNING"])
    kpi(c4, summary["healthy"], "Healthy",   RISK_COLOUR["HEALTHY"])
    kpi(c5, f"{summary['avg_health_pct']:.1f}%","Average health",
        RISK_COLOUR["HEALTHY"] if summary["avg_health_pct"] > 70 else RISK_COLOUR["WARNING"])
    avg_rul = summary["avg_rul_hours"]
    avg_rul_label = ">1 year" if avg_rul > 8760 else f"{avg_rul:.0f}h" if avg_rul >= 0 else "N/A"
    kpi(c6, avg_rul_label, "Average RUL",
        RISK_COLOUR["CRITICAL"] if 0 <= avg_rul < 48 else RISK_COLOUR["WARNING"] if avg_rul < 168 else RISK_COLOUR["HEALTHY"])

    st.markdown("<br>", unsafe_allow_html=True)


# =============================================================================
# SECTION 2: GLOBAL INFRASTRUCTURE OVERVIEW GRID
# =============================================================================

def render_global_overview(inferences: list[dict]) -> None:
    """Render readable asset cards and a small risk distribution chart."""
    st.markdown('<div class="section-header">Global infrastructure</div>', unsafe_allow_html=True)
    show = {
        "CRITICAL": st.session_state.get("show_critical", True),
        "WARNING": st.session_state.get("show_warning", True),
        "HEALTHY": st.session_state.get("show_healthy", True),
    }
    filtered = [row for row in inferences if row.get("risk_level") == "UNKNOWN" or show.get(row.get("risk_level"), True)]
    if not filtered:
        st.info("No assets match the current risk filters.")
        return

    cards_col, chart_col = st.columns([3, 1])
    with cards_col:
        columns = st.columns(3)
        for index, row in enumerate(filtered):
            risk = row.get("risk_level", "UNKNOWN")
            rul = float(row.get("rul_hours", -1))
            rul_text = ("> 1 year" if rul > 8760 else f"{rul:,.0f} h") if rul >= 0 else "Awaiting estimate"
            health = float(row.get("health_score_pct", 0))
            health_color = RISK_COLOUR.get(risk, RISK_COLOUR["UNKNOWN"])
            columns[index % len(columns)].markdown(
                f'<div class="asset-card {risk}">'
                f'<div class="asset-card-title">{row.get("device_id", "Unknown asset")}</div>'
                f'<div class="asset-card-meta">{row.get("component_type", "")} · {risk}</div>'
                f'<div class="asset-card-meta">Estimated remaining life: <b>{rul_text}</b></div>'
                f'<div class="asset-card-meta">Health score: <b style="color:{health_color}">{health:.0f}%</b></div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with chart_col:
        counts = {risk: sum(row.get("risk_level") == risk for row in filtered)
                  for risk in ("CRITICAL", "WARNING", "HEALTHY")}
        fig = go.Figure(go.Bar(
            x=list(counts.values()), y=list(counts.keys()), orientation="h",
            marker_color=[RISK_COLOUR[key] for key in counts],
            text=list(counts.values()), textposition="outside",
            hovertemplate="%{y}: %{x} assets<extra></extra>",
        ))
        fig.update_layout(
            title="Fleet risk mix", paper_bgcolor="#0F0F1A", plot_bgcolor="#0F0F1A",
            font=dict(color="#D8DEE9", size=11), showlegend=False,
            xaxis=dict(visible=False, range=[0, max(counts.values(), default=1) + 1]),
            yaxis=dict(autorange="reversed", gridcolor="#252A36"),
            margin=dict(l=0, r=18, t=42, b=8), height=210,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_operational_charts(inferences: list[dict]) -> None:
    """Show component condition plus clearly labeled simulated planning charts."""
    st.markdown('<div class="section-header">Operational outlook</div>', unsafe_allow_html=True)
    st.caption("The fleet outlook and thermal profile below are simulated planning examples, not live measurements.")
    health_col, outlook_col, thermal_col = st.columns(3)

    frame = pd.DataFrame(inferences)
    component_health = (frame.groupby("component_type", as_index=False)
                        .agg(avg_health=("health_score_pct", "mean"), assets=("device_id", "count"))
                        .sort_values("avg_health"))
    health_fig = go.Figure(go.Bar(
        x=component_health["avg_health"], y=component_health["component_type"],
        orientation="h", text=component_health["avg_health"].map(lambda value: f"{value:.0f}%"),
        textposition="outside",
        marker_color=[RISK_COLOUR["CRITICAL"] if value < 40 else RISK_COLOUR["WARNING"] if value < 70 else RISK_COLOUR["HEALTHY"] for value in component_health["avg_health"]],
        customdata=component_health[["assets"]],
        hovertemplate="%{y}: %{x:.1f}% average health (%{customdata[0]} assets)<extra></extra>",
    ))
    health_fig.update_layout(
        title="Average health by component", paper_bgcolor="#151B23", plot_bgcolor="#151B23",
        font=dict(color="#DCE3EA", size=10), xaxis=dict(range=[0, 108], title="Health score", gridcolor="#2B3542"),
        yaxis=dict(title="", gridcolor="#2B3542"), margin=dict(l=0, r=16, t=42, b=8), height=265,
    )
    health_col.plotly_chart(health_fig, use_container_width=True, config={"displayModeBar": False})

    outlook = pd.DataFrame(build_demo_maintenance_outlook())
    outlook_fig = go.Figure()
    outlook_fig.add_trace(go.Bar(
        x=outlook["day"], y=outlook["critical"], name="Critical",
        marker_color=RISK_COLOUR["CRITICAL"],
        hovertemplate="%{x|%a %d %b}: %{y} priority jobs<extra></extra>",
    ))
    outlook_fig.add_trace(go.Bar(
        x=outlook["day"], y=outlook["due_soon"], name="Due soon",
        marker_color=RISK_COLOUR["WARNING"],
        hovertemplate="%{x|%a %d %b}: %{y} jobs due soon<extra></extra>",
    ))
    outlook_fig.update_layout(
        title="7-day maintenance queue · simulated", barmode="stack",
        paper_bgcolor="#151B23", plot_bgcolor="#151B23", font=dict(color="#DCE3EA", size=10),
        xaxis=dict(title="", tickformat="%a", gridcolor="#2B3542"),
        yaxis=dict(title="Illustrative jobs", dtick=1, gridcolor="#2B3542"),
        legend=dict(orientation="h", y=-.22), margin=dict(l=0, r=0, t=42, b=20), height=265,
    )
    outlook_col.plotly_chart(outlook_fig, use_container_width=True, config={"displayModeBar": False})

    thermal = pd.DataFrame(build_demo_thermal_profile())
    thermal_fig = go.Figure()
    thermal_fig.add_trace(go.Scatter(
        x=thermal["hour"], y=thermal["cpu_c"], mode="lines", name="CPU",
        line=dict(color="#6F9FC8", width=2),
    ))
    thermal_fig.add_trace(go.Scatter(
        x=thermal["hour"], y=thermal["gpu_c"], mode="lines", name="GPU",
        line=dict(color="#B28B62", width=2),
    ))
    thermal_fig.add_hline(y=85, line_dash="dash", line_color=RISK_COLOUR["CRITICAL"],
                          annotation_text="85°C review threshold")
    thermal_fig.update_layout(
        title="24-hour thermal profile · simulated", paper_bgcolor="#151B23", plot_bgcolor="#151B23",
        font=dict(color="#DCE3EA", size=10), xaxis=dict(title="", tickformat="%H:%M", gridcolor="#2B3542"),
        yaxis=dict(title="Temperature (°C)", range=[35, 95], gridcolor="#2B3542"),
        legend=dict(orientation="h", y=-.22), margin=dict(l=0, r=0, t=42, b=20), height=265,
    )
    thermal_col.plotly_chart(thermal_fig, use_container_width=True, config={"displayModeBar": False})


def render_data_status(is_demo: bool, inference_count: int) -> None:
    if is_demo:
        label = "DEMO DATA · Live telemetry is missing or older than 2 minutes. Showing a stable sample fleet and illustrative charts."
        style = "demo"
    else:
        label = f"LIVE TELEMETRY · {inference_count} assets reporting within the last 2 minutes."
        style = "live"
    st.markdown(f'<div class="data-status {style}">{label}</div>', unsafe_allow_html=True)


# =============================================================================
# SECTION 3: ACTIVE ALERTS WITH ACTION BUTTONS
# =============================================================================

def render_active_alerts(alerts: list[dict], db, demo_mode: bool = False) -> None:
    """
    Render the Active Alerts panel.
    Each alert row provides the relevant maintenance actions.
    """
    st.markdown('<div class="section-header">Priority alerts</div>',
                unsafe_allow_html=True)

    if demo_mode:
        if not alerts:
            st.success("Sample fleet has no current alerts.")
            return
        st.caption("Illustrative alerts from the sample fleet. Actions are disabled for demo assets.")
        for row in alerts:
            st.warning(
                f"{row.get('device_id')} · {row.get('component_type')} · "
                f"{row.get('risk_level')} · {row.get('rul_hours', 0):.0f} h remaining — "
                f"{row.get('rationale', '')}"
            )
        return

    if not alerts:
        st.success("No active alerts. All reporting assets are operating normally.")
        return

    for row in alerts:
        risk    = row["risk_level"]
        colour  = RISK_COLOUR.get(risk, "#9E9E9E")
        rul_s   = f"{row['rul_hours']:.1f}h" if row["rul_hours"] >= 0 else "N/A"
        ts_raw  = row.get("inference_timestamp")
        ts_str  = (ts_raw.strftime("%H:%M:%S") if hasattr(ts_raw, "strftime")
                   else str(ts_raw)[:19])

        with st.container():
            st.markdown(
                f'<div class="alert-card">'
                f'<div class="alert-title" style="color:{colour}">'
                f'{risk} | {row["device_id"]} — {row["component_type"]}</div>'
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
            btn_cols = st.columns([1.5, 1.5, 1.0, 3.0])
            device_key = row["device_id"].replace("-", "_").replace(".", "_")

            # ── Migrate Now ──────────────────────────────────────────────────
            migrate_disabled = not row.get("trigger_vm_migration", False)
            if btn_cols[0].button(
                "Initiate migration",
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
                    st.success(f"VM migration initiated. {resp.get('message','')}")
                else:
                    st.error(f" Migration failed: {resp.get('error', resp.get('message',''))}")

            # ── Create Work Order ────────────────────────────────────────────
            wo_disabled = not row.get("trigger_work_order", False)
            if btn_cols[1].button(
                "Create work order",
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
                    st.success(f"Work order created. {resp.get('message','')}")
                else:
                    st.error(f" Work order failed: {resp.get('error', resp.get('message',''))}")

            # ── View Details ─────────────────────────────────────────────────
            if btn_cols[2].button(
                "View details",
                key  = f"details_{device_key}",
                help = "Show full AI prediction details",
            ):
                with st.expander(f"Details — {row['device_id']}", expanded=True):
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

def render_device_deepdive(device_id: str, db, demo_mode: bool = False,
                           inferences: list[dict] | None = None) -> None:
    """
    Render a detailed RUL time-series trend chart for a selected device,
    with model confidence band and risk threshold lines.
    """
    if not device_id:
        return

    st.markdown(
        f'<div class="section-header"> Device Deep-Dive — {device_id}</div>',
        unsafe_allow_html=True,
    )

    hours_options = {"Last 6h": 6, "Last 12h": 12, "Last 24h": 24}
    chosen_label  = st.radio("Time window", list(hours_options.keys()),
                              horizontal=True, key="deepdive_window")
    hours = hours_options[chosen_label]

    history = (build_demo_history(device_id, hours, inferences)
               if demo_mode else db.get_device_history(device_id=device_id, hours=hours))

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
        yaxis         = dict(gridcolor="#1E1E2E", title="RUL (hours; clipped at 1 year)", range=[0, 8760]),
        legend        = dict(bgcolor="rgba(0,0,0,0)"),
        margin        = dict(l=0, r=0, t=10, b=0),
        height        = 300,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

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
    st.markdown('<div class="section-header">Active maintenance jobs</div>',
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
        if st.button("Resolve selected job", key="resolve_btn"):
            ok, resp = _api_post(f"/api/v1/jobs/{sel_job}/resolve",
                                  {"notes": resolve_notes})
            if not ok:
                # Direct fallback
                from orchestration.orchestrator import Orchestrator
                result = Orchestrator(db).resolve_job(sel_job, resolve_notes)
                ok, resp = result.success, result.to_dict()
            if ok:
                st.success("Job marked as resolved.")
                st.rerun()
            else:
                st.error(f"Failed: {resp}")


# =============================================================================
# SECTION 6: EVENT THROUGHPUT CHART
# =============================================================================

def render_throughput_chart(db, demo_mode: bool = False) -> None:
    """24-hour inference event throughput and anomaly rate chart."""
    st.markdown('<div class="section-header">24-hour event throughput</div>',
                unsafe_allow_html=True)

    data = build_demo_throughput(24) if demo_mode else db.get_throughput_history(hours=24)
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
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# =============================================================================
# SECTION 7: MODEL STATUS
# =============================================================================

def render_model_accuracy() -> None:
    """Show deployed model mode without presenting report targets as accuracy."""
    st.markdown('<div class="section-header">Prediction mode</div>', unsafe_allow_html=True)
    st.info(
        "Heuristic fallback is active. Model checkpoints are not installed, "
        "so validated accuracy scores are unavailable."
    )
    cols = st.columns(3)
    cols[0].metric("RUL estimate", "Heuristic")
    cols[1].metric("Anomaly detection", "Rules + telemetry")
    cols[2].metric("Confidence", "Uncalibrated")

def main() -> None:
    inject_css()

    # ── Init database ─────────────────────────────────────────────────────────
    if "db" not in st.session_state:
        st.session_state["db"] = get_db()

    db = st.session_state["db"]

    # Fetch recent inferences and discard old rows before deciding on demo mode.
    inferences = [] if isinstance(db, MockDatabase) else [
        row for row in db.get_latest_inferences()
        if has_fresh_telemetry([row])
    ]
    demo_mode = not inferences
    if demo_mode:
        inferences = build_demo_inferences()
        summary = summarize_inferences(inferences)
        alerts = [row for row in inferences if row["risk_level"] in ("CRITICAL", "WARNING")]
    else:
        summary = summarize_inferences(inferences)
        alerts = [row for row in inferences if row.get("risk_level") in ("CRITICAL", "WARNING")]

    selected_device, preview_demo = render_sidebar(inferences)
    if preview_demo:
        demo_mode = True
        inferences = build_demo_inferences()
        summary = summarize_inferences(inferences)
        alerts = [row for row in inferences if row["risk_level"] in ("CRITICAL", "WARNING")]
    if not selected_device and inferences:
        selected_device = inferences[0]["device_id"]

    # ── Render sections ───────────────────────────────────────────────────────
    render_kpi_strip(summary)
    render_data_status(demo_mode, len(inferences))
    render_global_overview(inferences)
    render_operational_charts(inferences)

    st.divider()

    # Two-column layout for alerts + deep-dive
    left_col, right_col = st.columns([1, 1])

    with left_col:
        render_active_alerts(alerts, db, demo_mode=demo_mode)

    with right_col:
        if selected_device:
            render_device_deepdive(selected_device, db, demo_mode=demo_mode,
                                   inferences=inferences)
        else:
            st.markdown(
                '<div class="section-header"> Device Deep-Dive</div>',
                unsafe_allow_html=True,
            )
            st.info("← Select a device from the sidebar to view its RUL trend chart.")

    st.divider()

    # Bottom row: jobs + throughput + model accuracy
    j_col, t_col = st.columns([1, 1])
    with j_col:
        render_maintenance_jobs(db)
    with t_col:
        render_throughput_chart(db, demo_mode=demo_mode)
        render_model_accuracy()

    # Refresh is user-triggered to avoid a perpetual rerun indicator.


if __name__ == "__main__":
    main()
