"""
GoldTrace — Satellite Compliance Signal Dashboard for EU Gold Importers.

MVP web interface for CASSINI Hackathon 2026 (Challenge 3).
Reads pre-computed Sentinel-2 L2A analysis outputs from ./demo for 100% offline-safe live demos.

Contains modified Copernicus Sentinel data 2019–2026.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path

from fpdf import FPDF
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components

DEMO_DIR = Path("demo")
LIVE_DEMO_HTML = Path("GoldTrace-live-demo1.html")


@st.cache_data(show_spinner=False)
def load_live_demo_html() -> str | None:
    if not LIVE_DEMO_HTML.exists():
        return None
    return LIVE_DEMO_HTML.read_text(encoding="utf-8")

st.set_page_config(
    page_title="GoldTrace — EU Satellite Gold Origin Check",
    page_icon="🛰️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .risk-high {
        background-color: #7F1D1D;
        color: #FEE2E2;
        padding: 0.45rem 0.9rem;
        border-radius: 0.5rem;
        font-weight: 700;
        display: inline-block;
        letter-spacing: 0.04em;
    }
    .risk-medium {
        background-color: #78350F;
        color: #FEF3C7;
        padding: 0.45rem 0.9rem;
        border-radius: 0.5rem;
        font-weight: 700;
        display: inline-block;
    }
    .risk-low {
        background-color: #14532D;
        color: #DCFCE7;
        padding: 0.45rem 0.9rem;
        border-radius: 0.5rem;
        font-weight: 700;
        display: inline-block;
    }
    .attribution-note {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_series(hub: str, mode: str) -> pd.DataFrame | None:
    csv_path = DEMO_DIR / f"{hub}_area_{mode}.csv"
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)


def encode_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def render_before_after_slider(
    before_path: Path,
    after_path: Path,
    before_label: str = "Nov 2019",
    after_label: str = "Nov 2026",
) -> None:
    """Zero-dependency interactive Before/After swipe comparison slider."""
    b64_before = encode_image_b64(before_path)
    b64_after = encode_image_b64(after_path)

    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; user-select: none;">
      <div id="gt-compare" style="position: relative; width: 100%; max-width: 560px; aspect-ratio: 1 / 1; overflow: hidden; border-radius: 10px; border: 1px solid #334155; margin: 0 auto; cursor: ew-resize;">
        <img src="data:image/png;base64,{b64_after}" style="position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block;" draggable="false" />
        <div id="gt-before-wrap" style="position: absolute; inset: 0; width: 50%; overflow: hidden; border-right: 2px solid #FACC15;">
          <img src="data:image/png;base64,{b64_before}" style="position: absolute; inset: 0; width: 100%; height: 100%; max-width: none; object-fit: cover; display: block;" id="gt-before-img" draggable="false" />
        </div>
        <div style="position: absolute; top: 10px; left: 10px; background: rgba(15,23,42,0.82); color: #FACC15; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700;">
          {before_label}
        </div>
        <div style="position: absolute; top: 10px; right: 10px; background: rgba(15,23,42,0.82); color: #F87171; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700;">
          {after_label}
        </div>
        <div id="gt-handle" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); width: 34px; height: 34px; border-radius: 50%; background: #FACC15; color: #0F172A; display: flex; align-items: center; justify-content: center; font-weight: 900; font-size: 14px; box-shadow: 0 2px 10px rgba(0,0,0,0.45); pointer-events: none;">
          ↔
        </div>
      </div>
      <div style="max-width: 560px; margin: 8px auto 0 auto;">
        <input id="gt-range" type="range" min="0" max="100" value="50" style="width: 100%; accent-color: #FACC15;" />
      </div>
    </div>
    <script>
      const box = document.getElementById('gt-compare');
      const wrap = document.getElementById('gt-before-wrap');
      const beforeImg = document.getElementById('gt-before-img');
      const handle = document.getElementById('gt-handle');
      const slider = document.getElementById('gt-range');

      function syncWidth() {{
        beforeImg.style.width = box.clientWidth + 'px';
      }}
      function setPos(pct) {{
        const p = Math.max(0, Math.min(100, pct));
        wrap.style.width = p + '%';
        handle.style.left = p + '%';
        slider.value = p;
      }}
      syncWidth();
      window.addEventListener('resize', syncWidth);
      slider.addEventListener('input', (e) => setPos(e.target.value));

      let dragging = false;
      function updateFromClientX(x) {{
        const rect = box.getBoundingClientRect();
        setPos(((x - rect.left) / rect.width) * 100);
      }}
      box.addEventListener('pointerdown', (e) => {{ dragging = true; updateFromClientX(e.clientX); }});
      window.addEventListener('pointerup', () => {{ dragging = false; }});
      window.addEventListener('pointermove', (e) => {{ if (dragging) updateFromClientX(e.clientX); }});
    </script>
    """
    components.html(html, height=595)


def build_plotly_chart(df: pd.DataFrame, hub_title: str) -> go.Figure:
    fig = go.Figure()

    # Shaded threshold sensitivity band (±0.08)
    if "area_low_km2" in df.columns and "area_high_km2" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=list(df["year_float"]) + list(df["year_float"])[::-1],
                y=list(df["area_high_km2"]) + list(df["area_low_km2"])[::-1],
                fill="toself",
                fillcolor="rgba(147, 197, 253, 0.30)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Threshold Sensitivity Band (±0.08)",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=df["year_float"],
            y=df["area_km2"],
            mode="lines+markers",
            name="Measured Hub Area (Sentinel-2 L2A)",
            text=df["period"],
            hovertemplate="<b>%{text}</b><br>Area: %{y:.2f} km²<extra></extra>",
            line=dict(color="#2563EB", width=2.2),
            marker=dict(size=7),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["year_float"],
            y=df["rolling_3yr_km2"],
            mode="lines",
            name="3-Year Rolling Average",
            hovertemplate="3-yr avg: %{y:.2f} km²<extra></extra>",
            line=dict(color="#DC2626", width=3.2),
        )
    )

    war_x = 2023 + 3.5 / 12.0
    fig.add_vline(
        x=war_x,
        line_width=2,
        line_dash="dash",
        line_color="#B91C1C",
        annotation_text="April 2023 — Sudan war begins",
        annotation_position="top right",
        annotation_font_color="#B91C1C",
    )

    fig.update_layout(
        title=f"{hub_title} — Automatic Footprint Growth (2019–2026)",
        xaxis_title="Year",
        yaxis_title="Processing Hub Area (km²)",
        yaxis=dict(rangemode="tozero"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=65, b=40),
        height=440,
    )
    return fig


def build_compliance_report_md(
    hub_name: str,
    coords: str,
    df: pd.DataFrame,
    transit_route: str,
    shipment_kg: int,
    verdict: str,
) -> str:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    start_row = df.iloc[0]
    end_row = df.iloc[-1]
    growth_x = end_row["area_km2"] / max(start_row["area_km2"], 1e-6)
    roll_growth_x = end_row["rolling_3yr_km2"] / max(start_row["rolling_3yr_km2"], 1e-6)

    table_lines = [
        "| Period | Measured Area (km²) | 3-Year Rolling Avg (km²) | Growth vs Start |",
        "|---|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        table_lines.append(
            f"| {r['period']} | {r['area_km2']:.2f} | {r['rolling_3yr_km2']:.2f} | x{r['growth_vs_start_x']:.2f} |"
        )

    return f"""# GoldTrace — Pre-Audit Satellite Compliance Signal

- **Generated:** {now_iso}
- **Regulatory Scope:** Council Regulation (EU) 2026/1724 (Sudan gold ban, effective 15 July 2026) & Regulation (EU) 2017/821 (EU Conflict Minerals due diligence, >=100 kg/year threshold)
- **Monitored Processing Hub:** {hub_name} ({coords})
- **Declared / Assessed Transit Route:** {transit_route}
- **Assessed Importer Volume:** {shipment_kg} kg/year
- **Risk Signal:** **{verdict.upper()} RISK**

## Executive Summary
Satellite monitoring using free EU Copernicus Sentinel-2 L2A imagery shows that the gold-milling hub **{hub_name}** expanded from **{start_row['area_km2']:.2f} km²** ({start_row['period']}) to **{end_row['area_km2']:.2f} km²** ({end_row['period']}) — a **{growth_x:.2f}x** increase (3-year rolling average: **{start_row['rolling_3yr_km2']:.2f} -> {end_row['rolling_3yr_km2']:.2f} km²**, **{roll_growth_x:.2f}x**).

Activity continued expanding after the outbreak of war in Sudan (April 2023). Because this is a confirmed, large (>=1 km²), active processing hub inside a sanctioned jurisdiction, any gold supply chain linked to this region or its transit hubs requires **enhanced due diligence and independent third-party verification** before import into the EU.

## Measured Time Series (Automatic openEO Pipeline)
{chr(10).join(table_lines)}

## Methodology & Honest Limitations
- **Data Source:** Copernicus Sentinel-2 L2A cloud-masked median composites via CDSE openEO (10 m spatial resolution, bands B02/B03/B04/B08/B11/B12).
- **Attribution:** Contains modified Copernicus Sentinel data 2019–2026.
- **Limitation:** This report provides an **independent ground-level risk signal**, not forensic proof of origin for an individual gold bar. Sentinel-2 (10 m) monitors land surface footprints of processing hubs and does not track individuals or vehicles (GDPR-safe).
"""


def build_compliance_report_pdf(
    hub_name: str,
    coords: str,
    df: pd.DataFrame,
    transit_route: str,
    shipment_kg: int,
    verdict: str,
    overlay_path: Path | None,
    chart_path: Path | None,
) -> bytes:
    """Generate a clean 2-page EU Pre-Audit Compliance Signal PDF with embedded visuals."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    start_row = df.iloc[0]
    end_row = df.iloc[-1]
    growth_x = end_row["area_km2"] / max(start_row["area_km2"], 1e-6)
    roll_x = end_row["rolling_3yr_km2"] / max(start_row["rolling_3yr_km2"], 1e-6)

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header bar
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 28, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 7)
    pdf.cell(0, 8, "GoldTrace - EU Satellite Compliance Signal Report")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_xy(12, 16)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(0, 6, f"We check the ground, not the paperwork.  |  Generated: {now_iso}")

    # Risk Badge
    pdf.set_xy(155, 8)
    if verdict == "High":
        pdf.set_fill_color(185, 28, 28)
    elif verdict == "Medium":
        pdf.set_fill_color(180, 83, 9)
    else:
        pdf.set_fill_color(21, 128, 61)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(43, 10, f"{verdict.upper()} RISK", align="C", fill=True)

    # Metadata block
    pdf.set_xy(12, 34)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "1. Assessment Scope & Regulatory Context", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9.5)
    meta_rows = [
        ("Monitored Hub:", f"{hub_name} ({coords})"),
        ("EU Legal Basis:", "Council Regulation (EU) 2026/1724 (Sudan gold ban) & Regulation (EU) 2017/821"),
        ("Transit Corridor:", transit_route.replace("→", "->")),
        ("Importer Volume:", f"{shipment_kg} kg/year ({'Above' if shipment_kg >= 100 else 'Below'} 100 kg/yr Reg. 2017/821 threshold)"),
        ("Footprint Change:", f"{start_row['area_km2']:.2f} km2 ({start_row['period']}) -> {end_row['area_km2']:.2f} km2 ({end_row['period']}) | x{growth_x:.2f} (3-yr avg x{roll_x:.2f})"),
    ]
    for k, v in meta_rows:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(38, 6, k)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(0, 6, v, new_x="LMARGIN", new_y="NEXT")

    # Executive Summary
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "2. Executive Summary & Recommended Action", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(
        0,
        5.5,
        (
            f"Copernicus Sentinel-2 L2A monitoring confirms that {hub_name} expanded by {growth_x:.2f}x between "
            f"{start_row['period']} and {end_row['period']}, continuing to grow after the April 2023 outbreak of war in Sudan. "
            "Because this is a confirmed, active processing hub (>= 1.0 km2) inside a sanctioned jurisdiction, "
            "supply chains linked to this region or its transit hubs require enhanced OECD due diligence and "
            "independent third-party verification prior to EU import."
        ),
    )

    # Embedded Chart + Overlay
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "3. Satellite Evidence (Copernicus Sentinel-2 L2A, 10 m)", new_x="LMARGIN", new_y="NEXT")
    y_img = pdf.get_y() + 1
    if overlay_path and overlay_path.exists():
        pdf.image(str(overlay_path), x=14, y=y_img, w=86)
    if chart_path and chart_path.exists():
        pdf.image(str(chart_path), x=104, y=y_img + 12, w=94)

    # Page 2: Time series table + Limitations
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "4. Automatic Footprint Measurements (openEO Pipeline)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    # Table header
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font("Helvetica", "B", 9)
    headers = [("Period", 36), ("Measured Area (km2)", 46), ("3-Yr Rolling Avg (km2)", 50), ("Growth vs Start", 34), ("Risk", 20)]
    for title, w in headers:
        pdf.cell(w, 7, title, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.8)
    for _, r in df.iterrows():
        pdf.cell(36, 6, str(r["period"]), border=1, align="C")
        pdf.cell(46, 6, f"{r['area_km2']:.3f}", border=1, align="R")
        pdf.cell(50, 6, f"{r['rolling_3yr_km2']:.3f}", border=1, align="R")
        pdf.cell(34, 6, f"x{r['growth_vs_start_x']:.2f}", border=1, align="R")
        pdf.cell(20, 6, str(r["risk_level"]), border=1, align="C")
        pdf.ln()

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "5. Methodology, Attribution & Honest Limitations", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        5.5,
        (
            "- Space Data: Copernicus Sentinel-2 L2A (bands B02, B03, B04, B08, B11, B12, cloud-masked via SCL) "
            "processed through CDSE openEO. Contains modified Copernicus Sentinel data 2019-2026.\n"
            "- Privacy & Ethics: Land-surface footprint monitoring at 10 m resolution only. No individuals, vehicles, "
            "or personal data are collected (GDPR-safe).\n"
            "- Scope Disclaimer: This report provides an independent pre-audit risk signal, not forensic proof of origin "
            "for an individual gold bar."
        ),
    )

    return bytes(pdf.output())


def render_3d_transit_map() -> None:
    """Interactive 3D WebGL map (PyDeck) of Sudanese gold hubs and documented transit corridors to Europe."""
    nodes = pd.DataFrame(
        [
            {
                "name": "Souq Al-Abidiya (River Nile State, Sudan)",
                "role": "Monitored Processing Hub — HIGH RISK",
                "detail": "Footprint grew 2.62 -> 5.99 km² (x2.28, 2019-2026). Active mill market.",
                "lat": 18.270,
                "lon": 34.011,
                "color": [239, 68, 68, 235],
                "radius": 95000,
            },
            {
                "name": "Jebel Amer (North Darfur, Sudan)",
                "role": "Monitored Site — INCONCLUSIVE (Fading)",
                "detail": "Dispersed pits; surface signature fading on 10 m Sentinel-2. Does not prove mining stopped.",
                "lat": 13.998,
                "lon": 23.628,
                "color": [245, 158, 11, 225],
                "radius": 80000,
            },
            {
                "name": "Dubai (UAE)",
                "role": "Primary Transit Hub",
                "detail": "99% of Sudan official gold exports in 2024; 56% in 2025 (Bloomberg). 36% of UAE gold exports went to Switzerland in 2025 (SWISSAID).",
                "lat": 25.205,
                "lon": 55.271,
                "color": [251, 191, 36, 225],
                "radius": 90000,
            },
            {
                "name": "Cairo (Egypt)",
                "role": "Surging Transit Hub",
                "detail": "Sudan gold exports to Egypt jumped ~20x in 2025 as routes shifted faster than paperwork (Bloomberg).",
                "lat": 30.044,
                "lon": 31.236,
                "color": [251, 146, 60, 225],
                "radius": 80000,
            },
            {
                "name": "Zurich (Switzerland)",
                "role": "European Refining & Entry Hub",
                "detail": "Major refining destination for UAE gold exports before entering EU supply chains.",
                "lat": 47.377,
                "lon": 8.542,
                "color": [59, 130, 246, 225],
                "radius": 85000,
            },
            {
                "name": "Brussels (European Union)",
                "role": "Regulated EU Importers",
                "detail": "Reg. (EU) 2026/1724 Sudan gold ban (15 July 2026) & Reg. (EU) 2017/821 (>=100 kg/yr due diligence).",
                "lat": 50.850,
                "lon": 4.352,
                "color": [34, 197, 94, 225],
                "radius": 85000,
            },
        ]
    )

    arcs = pd.DataFrame(
        [
            {
                "name": "Sudan -> UAE (Primary corridor)",
                "role": "Transit Flow",
                "detail": "99% (2024) -> 56% (2025) of Sudan official gold exports (Bloomberg)",
                "src_lon": 34.011,
                "src_lat": 18.270,
                "dst_lon": 55.271,
                "dst_lat": 25.205,
                "src_color": [239, 68, 68, 220],
                "dst_color": [251, 191, 36, 220],
            },
            {
                "name": "Sudan -> Egypt (Fast-growing corridor)",
                "role": "Transit Flow",
                "detail": "~20x export growth in 2025 (Bloomberg)",
                "src_lon": 34.011,
                "src_lat": 18.270,
                "dst_lon": 31.236,
                "dst_lat": 30.044,
                "src_color": [239, 68, 68, 220],
                "dst_color": [251, 146, 60, 220],
            },
            {
                "name": "UAE -> Switzerland (Refining corridor)",
                "role": "Transit Flow",
                "detail": "36% of UAE gold exports went to Switzerland in 2025 (SWISSAID)",
                "src_lon": 55.271,
                "src_lat": 25.205,
                "dst_lon": 8.542,
                "dst_lat": 47.377,
                "src_color": [251, 191, 36, 210],
                "dst_color": [59, 130, 246, 210],
            },
            {
                "name": "Egypt -> Switzerland / Europe",
                "role": "Secondary Transit Flow",
                "detail": "Alternative northern transit path after 2025 route shift",
                "src_lon": 31.236,
                "src_lat": 30.044,
                "dst_lon": 8.542,
                "dst_lat": 47.377,
                "src_color": [251, 146, 60, 180],
                "dst_color": [59, 130, 246, 180],
            },
            {
                "name": "Switzerland -> EU Market",
                "role": "EU Import Stage",
                "detail": "EU importers carry sanctions, customs & reputational risk under Reg. (EU) 2026/1724",
                "src_lon": 8.542,
                "src_lat": 47.377,
                "dst_lon": 4.352,
                "dst_lat": 50.850,
                "src_color": [59, 130, 246, 220],
                "dst_color": [34, 197, 94, 220],
            },
        ]
    )

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=nodes,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius="radius",
        pickable=True,
        stroked=True,
        get_line_color=[255, 255, 255, 180],
        line_width_min_pixels=1.5,
    )

    arc_layer = pdk.Layer(
        "ArcLayer",
        data=arcs,
        get_source_position="[src_lon, src_lat]",
        get_target_position="[dst_lon, dst_lat]",
        get_source_color="src_color",
        get_target_color="dst_color",
        get_width=4,
        get_tilt=12,
        pickable=True,
    )

    view_state = pdk.ViewState(
        latitude=32.5,
        longitude=28.0,
        zoom=2.7,
        pitch=42,
        bearing=-8,
    )

    deck = pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        initial_view_state=view_state,
        layers=[arc_layer, scatter_layer],
        tooltip={
            "html": "<b>{name}</b><br/><i>{role}</i><br/>{detail}",
            "style": {
                "backgroundColor": "#0F172A",
                "color": "#F8FAFC",
                "fontSize": "12px",
                "maxWidth": "300px",
                "borderRadius": "6px",
            },
        },
    )
    st.pydeck_chart(deck, use_container_width=True)


# ---------------- Sidebar ----------------
st.sidebar.title("🛰️ GoldTrace")
st.sidebar.caption("We check the ground, not the paperwork.")

hub_choice = st.sidebar.selectbox(
    "Select Monitored Hub",
    [
        "Souq Al-Abidiya — River Nile State, Sudan",
        "Jebel Amer — North Darfur, Sudan (Limitation Case)",
    ],
)

mode_options = []
if (DEMO_DIR / "abidiya_area_yearly.csv").exists():
    mode_options.append("yearly")
if (DEMO_DIR / "abidiya_area_quarterly.csv").exists():
    mode_options.append("quarterly")
if not mode_options:
    mode_options = ["yearly"]

mode = st.sidebar.radio(
    "Measurement Cadence",
    mode_options,
    format_func=lambda m: "Yearly Dry-Season (Nov 2019–2026)" if m == "yearly" else "Quarterly Median Composites (32 pts)",
)

st.sidebar.divider()
st.sidebar.subheader("EU Importer Check (Reg. 2017/821)")
transit_route = st.sidebar.selectbox(
    "Supplier Transit Corridor",
    [
        "Sudan → UAE (Dubai) → Switzerland → EU",
        "Sudan → Egypt → EU",
        "Direct / Unverified East Africa Hub → EU",
    ],
)
shipment_kg = st.sidebar.number_input("Annual Gold Import Volume (kg)", min_value=10, max_value=50000, value=250, step=50)
if shipment_kg >= 100:
    st.sidebar.warning("Meets >=100 kg/yr EU Regulation 2017/821 mandatory OECD due diligence & third-party audit threshold.")
else:
    st.sidebar.info("Below 100 kg/yr mandatory threshold; voluntary sanctions screening (Reg. 2026/1724 still applies).")

# ---------------- Main Content ----------------
st.title("GoldTrace — Satellite Check of Gold Origin for EU Importers")
st.caption("CASSINI Hackathon 2026 · Challenge 3: Countering Transnational Crime & Terrorism with Space Data")

tab_hub, tab_map, tab_demo = st.tabs(
    ["🛰️ Hub Analysis & Compliance", "🌍 3D Sudan-to-EU Transit Map", "🎬 Interactive 4-Act Live Demo"]
)

with tab_demo:
    demo_html = load_live_demo_html()
    if demo_html is None:
        st.warning("`GoldTrace-live-demo1.html` not found in the repository root.")
    else:
        hc1, hc2 = st.columns([3, 1])
        hc1.caption(
            "Self-contained 4-act interactive walkthrough (Locate → Measure → Score → Report) "
            "powered by our openEO Sentinel-2 L2A measurements (2019–2026). Use **Space** / **P** / **S** / **C** inside the frame."
        )
        hc2.download_button(
            "⬇️ Download Standalone HTML",
            data=demo_html.encode("utf-8"),
            file_name="GoldTrace-live-demo.html",
            mime="text/html",
            use_container_width=True,
        )
        components.html(demo_html, height=820, scrolling=True)

with tab_map:
    st.subheader("Documented Sudan Gold Transit Corridors to Europe (3D Interactive)")
    st.caption(
        "Hover over any hub or arc for verified trade figures (Bloomberg, SWISSAID, Council Reg. (EU) 2026/1724). "
        "Drag to rotate, scroll to zoom."
    )
    render_3d_transit_map()
    m1, m2, m3 = st.columns(3)
    m1.info("**Sudan → UAE (Dubai):** 99% of official exports in 2024 → 56% in 2025 (Bloomberg)")
    m2.warning("**Sudan → Egypt:** Exports jumped **~20×** in 2025 as routes shifted faster than paperwork")
    m3.success("**UAE → Switzerland → EU:** 36% of UAE gold exports went to Switzerland in 2025 (SWISSAID)")

with tab_hub:
    if "Jebel Amer" in hub_choice:
        st.warning(
            "**Honest Limitation Case — Jebel Amer (North Darfur, 13.998° N, 23.628° E):** "
            "Unlike compact processing mill markets such as Souq Al-Abidiya, Jebel Amer consists of dispersed pits "
            "and underground shafts across rugged terrain. On 10 m Sentinel-2 imagery, the surface signature is fading — "
            "our automatic hub detector outputs **0.00 km² (No compact hub detected)**.\n\n"
            "Fading on optical imagery does **not** prove mining has stopped. GoldTrace therefore flags Jebel Amer as "
            "**INCONCLUSIVE — REQUIRES FIELD / CUSTOMS CHECK** rather than Low Risk."
        )
        ja_2019 = DEMO_DIR / "jebel_amer_swir_2019.png"
        ja_2026 = DEMO_DIR / "jebel_amer_swir_2026.png"
        if ja_2019.exists() and ja_2026.exists():
            jc1, jc2 = st.columns([1.15, 1.0], gap="large")
            with jc1:
                st.subheader("Jebel Amer — Real Sentinel-2 SWIR Comparison (2019 vs 2026)")
                render_before_after_slider(
                    ja_2019,
                    ja_2026,
                    before_label="Jebel Amer Nov 2019",
                    after_label="Jebel Amer Nov 2026",
                )
            with jc2:
                st.subheader("Why GoldTrace Watches Processing Hubs")
                st.markdown(
                    """
                    - **10 m optical limit:** Individual artisanal shafts (2–5 m wide) blend into natural hills and wadis.
                    - **No false "All Clear":** A fading optical signature never triggers a `Low Risk` green light in a sanctioned zone.
                    - **Actionable Pivot:** Miners transport ore from dispersed pits like Jebel Amer to large **processing hubs (mill markets)** like **Souq Al-Abidiya**, where Sentinel-2 reliably measures multi-year expansion.
                    """
                )
        st.stop()

    df = load_series("abidiya", mode)
    if df is None:
        st.error("No analysis CSV found in `./demo`. Run `uv run python analyze_hub.py --hub abidiya --mode yearly` first.")
        st.stop()

    start_row = df.iloc[0]
    end_row = df.iloc[-1]
    verdict = str(end_row["risk_level"])
    growth_x = end_row["area_km2"] / max(start_row["area_km2"], 1e-6)
    roll_start = start_row["rolling_3yr_km2"]
    roll_end = end_row["rolling_3yr_km2"]
    roll_x = roll_end / max(roll_start, 1e-6)

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        css = "risk-high" if verdict == "High" else ("risk-medium" if verdict == "Medium" else "risk-low")
        st.markdown("**Compliance Signal**")
        st.markdown(f"<span class='{css}'>{verdict.upper()} RISK</span>", unsafe_allow_html=True)
        st.caption("Sanctioned jurisdiction · Active hub >= 1 km²")
    with k2:
        st.metric(
            label=f"Hub Footprint ({end_row['period']})",
            value=f"{end_row['area_km2']:.2f} km²",
            delta=f"+{end_row['area_km2'] - start_row['area_km2']:.2f} km² since {start_row['period']}",
        )
    with k3:
        st.metric(
            label="Expansion Multiplier",
            value=f"×{growth_x:.2f}",
            delta=f"3-yr avg: ×{roll_x:.2f} ({roll_start:.2f} → {roll_end:.2f} km²)",
        )
    with k4:
        st.metric(
            label="Space Data Source",
            value="Sentinel-2 L2A",
            delta="10 m · Free EU Copernicus",
        )

    st.divider()

    # Visual Evidence + Chart
    col_img, col_chart = st.columns([1.05, 1.25], gap="large")

    overlay_path = DEMO_DIR / "abidiya_overlay_2019_vs_2026.png"
    if not overlay_path.exists():
        overlay_path = DEMO_DIR / "abidiya_overlay_2019_Q4_vs_2026_Q4.png"

    chart_path = DEMO_DIR / f"abidiya_area_chart_{mode}.png"
    if not chart_path.exists():
        chart_path = DEMO_DIR / "abidiya_area_chart_yearly.png"

    with col_img:
        st.subheader("Satellite Evidence (SWIR Composite: B12, B11, B04)")
        view_mode = st.radio(
            "Visual Layer",
            [
                "Interactive Before / After Slider",
                "2019 vs 2026 Contour Overlay",
                "Side-by-Side (2019 / 2022 / 2026)",
                "All Years QA Grid",
            ],
            horizontal=True,
        )

        p2019 = DEMO_DIR / "abidiya_swir_2019.png"
        p2026 = DEMO_DIR / "abidiya_swir_2026.png"

        if view_mode == "Interactive Before / After Slider" and p2019.exists() and p2026.exists():
            render_before_after_slider(p2019, p2026, before_label="Nov 2019 (2.62 km²)", after_label="Nov 2026 (5.99 km²)")
        elif view_mode == "2019 vs 2026 Contour Overlay" and overlay_path.exists():
            st.image(str(overlay_path), use_container_width=True)
        elif view_mode == "Side-by-Side (2019 / 2022 / 2026)":
            c1, c2, c3 = st.columns(3)
            for col, yr in zip([c1, c2, c3], ["2019", "2022", "2026"]):
                p = DEMO_DIR / f"abidiya_swir_{yr}.png"
                if p.exists():
                    col.image(str(p), caption=f"Nov {yr}", use_container_width=True)
        else:
            qa_path = DEMO_DIR / f"abidiya_validation_grid_{mode}.png"
            if not qa_path.exists():
                qa_path = DEMO_DIR / "abidiya_validation_grid_yearly.png"
            if qa_path.exists():
                st.image(str(qa_path), use_container_width=True)

    with col_chart:
        st.subheader("Footprint Expansion Over Time")
        st.plotly_chart(build_plotly_chart(df, "Souq Al-Abidiya (El-Obeidiya)"), use_container_width=True)
        with st.expander("View Raw Automatic Measurements (CSV)"):
            st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()

    # Report Export Section
    st.subheader("Export Pre-Audit Compliance Report")
    report_md = build_compliance_report_md(
        hub_name="Souq Al-Abidiya (El-Obeidiya)",
        coords="18.270° N, 34.011° E · River Nile State, Sudan",
        df=df,
        transit_route=transit_route,
        shipment_kg=int(shipment_kg),
        verdict=verdict,
    )
    report_pdf = build_compliance_report_pdf(
        hub_name="Souq Al-Abidiya (El-Obeidiya)",
        coords="18.270 N, 34.011 E - River Nile State, Sudan",
        df=df,
        transit_route=transit_route,
        shipment_kg=int(shipment_kg),
        verdict=verdict,
        overlay_path=overlay_path if overlay_path.exists() else None,
        chart_path=chart_path if chart_path.exists() else None,
    )
    report_json = json.dumps(
        {
            "hub": "Souq Al-Abidiya",
            "coordinates": {"lat": 18.270, "lon": 34.011},
            "jurisdiction": "Sudan (EU Regulation 2026/1724)",
            "risk_signal": verdict,
            "transit_route": transit_route,
            "declared_volume_kg": int(shipment_kg),
            "baseline_area_km2": float(start_row["area_km2"]),
            "latest_area_km2": float(end_row["area_km2"]),
            "expansion_multiplier": round(float(growth_x), 2),
            "data_source": "Copernicus Sentinel-2 L2A (CDSE openEO)",
        },
        indent=2,
    )

    b1, b2, b3, _ = st.columns([1.2, 1.1, 1.1, 0.8])
    b1.download_button(
        "📕 Download EU Compliance Report (.pdf)",
        data=report_pdf,
        file_name="GoldTrace_Compliance_Report_Souq_Al_Abidiya.pdf",
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
    b2.download_button(
        "📄 Download Brief (.md)",
        data=report_md,
        file_name="GoldTrace_Compliance_Report_Souq_Al_Abidiya.md",
        mime="text/markdown",
        use_container_width=True,
    )
    b3.download_button(
        "🧾 Download Signal (.json)",
        data=report_json,
        file_name="GoldTrace_Signal_Souq_Al_Abidiya.json",
        mime="application/json",
        use_container_width=True,
    )

st.markdown(
    "<div class='attribution-note'>Contains modified Copernicus Sentinel data 2019–2026. "
    "GoldTrace monitors land surfaces at 10 m resolution (no people, no vehicles, GDPR-safe). "
    "Output is an independent risk signal, not forensic proof of origin for a single gold bar.</div>",
    unsafe_allow_html=True,
)
