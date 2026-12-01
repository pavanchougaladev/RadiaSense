from __future__ import annotations

import base64
import html
import io
import json
import os
from datetime import datetime
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st
from PIL import Image

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

APP_NAME = "RadiaSense"
APP_VERSION = "0.1.0"
API_URL = os.getenv("RADIASENSE_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background:
        radial-gradient(900px 420px at 12% -8%, rgba(34, 197, 94, 0.10), transparent 60%),
        radial-gradient(800px 400px at 92% 0%, rgba(56, 189, 248, 0.07), transparent 55%),
        #0a0f15;
    color: #e6edf3;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"],
#MainMenu,
footer {
    display: none;
}

.block-container {
    max-width: 1380px;
    padding-top: 2.2rem;
    padding-bottom: 3.5rem;
}

h1, h2, h3, h4 {
    color: #f8fafc;
    letter-spacing: -0.025em;
}

p, li, span, label, div {
    color: #c9d5e1;
}

a {
    color: #4ade80;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0c1219;
    border-right: 1px solid #1b2734;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.35rem;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 0;
}

.brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.1rem 0.15rem 1.1rem;
}

.brand-mark {
    width: 2.45rem;
    height: 2.45rem;
    display: grid;
    place-items: center;
    border-radius: 12px;
    background: linear-gradient(145deg, #16a34a, #22c55e 55%, #4ade80);
    color: #04120a;
    font-weight: 800;
    font-size: 1.15rem;
    box-shadow: 0 8px 24px rgba(34, 197, 94, 0.25);
}

.brand-name {
    font-size: 1.12rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}

.brand-tag {
    font-size: 0.72rem;
    color: #7d8ea3;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 0.12rem;
}

.nav-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #64748b;
    margin: 0.6rem 0 0.55rem;
}

.status-card {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.8rem 0.9rem;
    border-radius: 12px;
    border: 1px solid #1f2a37;
    background: #101823;
}

.status-card.online {
    border-color: rgba(34, 197, 94, 0.35);
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.10), rgba(16, 24, 35, 0.9));
}

.status-card.offline {
    border-color: rgba(239, 68, 68, 0.35);
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.10), rgba(16, 24, 35, 0.9));
}

.status-dot {
    width: 0.62rem;
    height: 0.62rem;
    border-radius: 50%;
    flex: 0 0 auto;
}

.status-card.online .status-dot {
    background: #22c55e;
    box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.16), 0 0 14px rgba(34, 197, 94, 0.65);
    animation: pulse 2.4s ease-in-out infinite;
}

.status-card.offline .status-dot {
    background: #ef4444;
    box-shadow: 0 0 0 4px rgba(239, 68, 68, 0.14), 0 0 12px rgba(239, 68, 68, 0.5);
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.55; }
}

.status-title {
    font-size: 0.84rem;
    font-weight: 650;
    color: #f1f5f9;
}

.status-sub {
    font-size: 0.71rem;
    color: #7d8ea3;
    margin-top: 0.1rem;
}

.pipeline-item {
    display: flex;
    gap: 0.6rem;
    padding: 0.38rem 0;
}

.pipeline-index {
    width: 1.3rem;
    height: 1.3rem;
    border-radius: 6px;
    display: grid;
    place-items: center;
    flex: 0 0 auto;
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.22);
    color: #7dd3fc;
    font-size: 0.66rem;
    font-weight: 700;
    margin-top: 0.1rem;
}

.pipeline-name {
    font-size: 0.79rem;
    font-weight: 600;
    color: #dbe6f0;
    line-height: 1.35;
}

.pipeline-desc {
    font-size: 0.69rem;
    color: #6f8297;
    line-height: 1.35;
    margin-top: 0.05rem;
}

.sidebar-footer {
    font-size: 0.68rem;
    color: #56667a;
    line-height: 1.6;
    padding-top: 0.4rem;
}

/* Hero */
.hero {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1.5rem;
    padding: 1.7rem 1.9rem;
    border-radius: 18px;
    border: 1px solid #1d2a38;
    background:
        radial-gradient(600px 200px at 0% 0%, rgba(34, 197, 94, 0.12), transparent 65%),
        linear-gradient(140deg, #111a24, #0d141d 65%);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.28);
    margin-bottom: 1.25rem;
}

.eyebrow {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #4ade80;
    margin-bottom: 0.55rem;
}

.hero-title {
    font-size: 2.15rem;
    line-height: 1.08;
    margin: 0;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.035em;
}

.hero-title span {
    color: #4ade80;
}

.hero p {
    margin: 0.6rem 0 0;
    color: #93a5b9;
    font-size: 0.92rem;
    max-width: 640px;
    line-height: 1.55;
}

.hero-badge {
    flex: 0 0 auto;
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 0.8rem;
    border-radius: 999px;
    border: 1px solid #263547;
    background: rgba(15, 23, 32, 0.8);
    color: #9fb0c3;
    font-size: 0.74rem;
    font-weight: 600;
    white-space: nowrap;
}

.hero-badge .spark {
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 50%;
    background: #38bdf8;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.7);
}

/* Cards */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.4rem;
}

.stat-card {
    padding: 0.95rem 1.05rem;
    border-radius: 14px;
    border: 1px solid #1d2a38;
    background: linear-gradient(150deg, #111923, #0e151e);
    min-height: 5.2rem;
}

.stat-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #6f8297;
}

.stat-value {
    font-size: 1.28rem;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 0.35rem;
    line-height: 1.2;
}

.stat-hint {
    font-size: 0.71rem;
    color: #71849a;
    margin-top: 0.28rem;
}

.stat-card.green .stat-value { color: #4ade80; }
.stat-card.red .stat-value { color: #f87171; }
.stat-card.blue .stat-value { color: #7dd3fc; }

.section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin: 0.4rem 0 0.85rem;
}

.section-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #f1f5f9;
}

.section-sub {
    font-size: 0.78rem;
    color: #71849a;
    margin-top: 0.16rem;
}

.panel {
    border: 1px solid #1d2a38;
    border-radius: 16px;
    background: linear-gradient(160deg, #101822, #0d141d);
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
}

.panel-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #e2e8f0;
    letter-spacing: 0.02em;
    margin-bottom: 0.3rem;
}

.panel-text {
    font-size: 0.83rem;
    color: #94a6ba;
    line-height: 1.65;
}

.result-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.9rem 1.1rem;
    border-radius: 12px;
    border: 1px solid rgba(34, 197, 94, 0.28);
    background: rgba(34, 197, 94, 0.07);
    margin: 0.2rem 0 1rem;
}

.result-banner strong {
    color: #86efac;
    font-size: 0.88rem;
}

.result-banner span {
    color: #7d8ea3;
    font-size: 0.74rem;
}

.empty-panel {
    margin-top: 1.5rem;
    padding: 1.9rem 1.5rem;
    border: 1px dashed #2a3a4d;
    border-radius: 16px;
    background: linear-gradient(160deg, rgba(16, 24, 34, 0.65), rgba(13, 20, 29, 0.4));
    text-align: center;
}

.empty-mark {
    width: 2.6rem;
    height: 2.6rem;
    display: grid;
    place-items: center;
    margin: 0 auto 0.8rem;
    border-radius: 50%;
    border: 1px solid rgba(34, 197, 94, 0.35);
    background: rgba(34, 197, 94, 0.08);
    color: #4ade80;
    font-size: 1.15rem;
}

.empty-title {
    color: #e2e8f0;
    font-size: 1rem;
    font-weight: 700;
}

.empty-text {
    color: #7d8ea3;
    font-size: 0.82rem;
    line-height: 1.6;
    max-width: 580px;
    margin: 0.35rem auto 0;
}

.empty-tags {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.45rem;
    margin-top: 1rem;
}

.empty-tag {
    padding: 0.28rem 0.68rem;
    border-radius: 999px;
    border: 1px solid #263547;
    background: #0f1822;
    color: #9fb0c3;
    font-size: 0.7rem;
    font-weight: 500;
}

.footer {
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid #1a2532;
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    color: #5c6d81;
    font-size: 0.72rem;
}

/* Streamlit controls */
.stButton > button {
    width: 100%;
    border-radius: 10px;
    border: 1px solid #2a3a4d;
    background: #121b26;
    color: #e6edf3;
    font-weight: 600;
    padding: 0.58rem 1rem;
    transition: all 0.15s ease;
}

.stButton > button:hover {
    border-color: #3d556d;
    color: #ffffff;
    background: #16212e;
}

.stButton > button:disabled {
    opacity: 0.45;
}

div[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #16a34a, #22c55e);
    border: 1px solid #22c55e;
    color: #04120a;
    font-weight: 700;
    box-shadow: 0 8px 22px rgba(34, 197, 94, 0.22);
}

div[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #22c55e, #4ade80);
    border-color: #4ade80;
    color: #04120a;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: #0e1620;
    border: 1px dashed #2b3b4e;
    border-radius: 14px;
    padding: 1.2rem;
    transition: border-color 0.15s ease;
}

[data-testid="stFileUploader"] section:hover,
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #22c55e;
}

[data-testid="stFileUploader"] small {
    color: #71849a;
}

[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
    background: #0d151f;
    border: 1px solid #263547;
    border-radius: 9px;
    color: #dfe9f3;
}

[data-testid="stTextArea"] textarea:focus,
[data-testid="stTextInput"] input:focus {
    border-color: #22c55e;
    box-shadow: 0 0 0 2px rgba(34, 197, 94, 0.15);
}

[data-baseweb="select"] > div {
    background: #0d151f;
    border-color: #263547;
    border-radius: 9px;
    color: #dfe9f3;
}

[data-baseweb="popover"] [role="listbox"] {
    background: #111a24;
}

[data-testid="stExpander"] {
    background: #101822;
    border: 1px solid #1d2a38;
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    color: #dbe6f0;
    font-weight: 600;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    border-bottom: 1px solid #1d2a38;
    margin-bottom: 1rem;
}

.stTabs [data-baseweb="tab"] {
    height: 2.5rem;
    padding: 0 0.9rem;
    border-radius: 8px 8px 0 0;
    color: #7d8ea3;
    font-weight: 600;
    font-size: 0.85rem;
}

.stTabs [aria-selected="true"] {
    color: #4ade80;
    background: rgba(34, 197, 94, 0.06);
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #22c55e;
}

[data-testid="stJson"] {
    background: #0b1219;
    border: 1px solid #1d2a38;
    border-radius: 10px;
    padding: 0.4rem;
}

[data-testid="stAlert"] {
    background: #101822;
    border: 1px solid #263547;
    border-radius: 10px;
    color: #c9d5e1;
}

hr {
    border-color: #1a2532;
}

@media (max-width: 1000px) {
    .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero { flex-direction: column; align-items: flex-start; }
}

@media (max-width: 620px) {
    .stat-grid { grid-template-columns: 1fr; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=5, show_spinner=False)
def api_online(url: str) -> bool:
    try:
        response = requests.get(f"{url}/", timeout=2)
        return response.ok
    except requests.RequestException:
        return False


def esc(value: Any) -> str:
    return html.escape(str(value))


def stat_card(label: str, value: str, hint: str = "", tone: str = "") -> str:
    return (
        f'<div class="stat-card {tone}">'
        f'<div class="stat-label">{esc(label)}</div>'
        f'<div class="stat-value">{esc(value)}</div>'
        f'<div class="stat-hint">{esc(hint)}</div>'
        "</div>"
    )


def render_value(value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                st.json(item)
            else:
                st.markdown(f"- {item}")
    elif isinstance(value, dict):
        st.json(value)
    else:
        st.markdown(str(value))


def parse_model_response(response: Any) -> Any:
    if not isinstance(response, str):
        return response
    text = response.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except (ValueError, TypeError):
            return response
    return response


def result_agents(result: dict) -> dict[str, dict]:
    return {
        agent.get("agent", ""): agent
        for agent in result.get("agents", [])
        if isinstance(agent, dict)
    }


def render_enhancement_panel(info: dict, original_bytes: bytes | None = None) -> None:
    """Show the ResSIFT before/after pair and the operations that ran."""
    if not isinstance(info, dict) or not (info.get("enabled") or info.get("applied")):
        return

    st.markdown('<div class="panel-title">Image enhancement · ResSIFT</div>', unsafe_allow_html=True)
    if not info.get("applied"):
        note = info.get("note") or "Enhancement was not applied for this run."
        st.markdown(f'<div class="panel-text">{esc(note)}</div>', unsafe_allow_html=True)
        return

    before = info.get("quality_before", {}) or {}
    after = info.get("quality_after", {}) or before
    st.markdown(
        f'<div class="result-banner"><strong>ResSIFT enhancement applied</strong>'
        f'<span>Heuristic quality score {esc(before.get("score", "—"))} → '
        f'{esc(after.get("score", "—"))}</span></div>',
        unsafe_allow_html=True,
    )

    before_col, after_col = st.columns([1, 1], gap="large")
    with before_col:
        if original_bytes:
            st.image(
                io.BytesIO(original_bytes),
                caption=f"Original · {before.get('width', '?')} × {before.get('height', '?')} px",
                width="stretch",
            )
    with after_col:
        encoded = info.get("image", "")
        if encoded:
            st.image(
                io.BytesIO(base64.b64decode(encoded.split(",", 1)[-1])),
                caption=f"Enhanced · {after.get('width', '?')} × {after.get('height', '?')} px",
                width="stretch",
            )

    operations = info.get("operations", []) or []
    if operations:
        chips = "".join(f'<span class="empty-tag">{esc(operation)}</span>' for operation in operations)
        st.markdown(
            f'<div class="empty-tags" style="justify-content:flex-start">{chips}</div>',
            unsafe_allow_html=True,
        )
    st.caption(info.get("note", ""))


@st.cache_data(show_spinner=False, max_entries=6)
def cached_volume_preview(
    filename: str,
    payload: bytes,
    threshold: float,
    max_dim: int,
    high_percentile: float,
) -> dict:
    from radiasense.volume import analyze_volume

    return analyze_volume(filename, payload, threshold, max_dim, high_percentile)


def render_volume_workspace() -> None:
    from radiasense.volume import mesh_figure

    st.markdown(
        """
        <div class="hero">
            <div>
                <div class="eyebrow">Anatomy workspace</div>
                <div class="hero-title">3D <span>Anatomy</span></div>
                <p>Load a DICOM series or NIfTI volume, inspect orthogonal slices and
                extract an isosurface preview for orientation and teaching.</p>
            </div>
            <div class="hero-badge"><span class="spark"></span> Research workspace</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-head">
            <div>
                <div class="section-title">Volume preview</div>
                <div class="section-sub">DICOM series ZIP or NIfTI volume. Processing stays local.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    volume_file = st.file_uploader(
        "Upload a DICOM series ZIP or NIfTI volume",
        type=["zip", "nii", "gz"],
        label_visibility="collapsed",
        key="volume_uploader",
    )

    control_col, threshold_col, detail_col = st.columns(3, gap="large")
    threshold = control_col.slider(
        "Surface threshold", min_value=0.05, max_value=0.95, value=0.45, step=0.01,
        help="Fraction of the windowed intensity range used for the isosurface.",
    )
    max_dim = threshold_col.select_slider(
        "Mesh resolution", options=[64, 80, 96, 112], value=80,
        help="Maximum voxels per axis after downsampling. Higher is slower.",
    )
    high_percentile = detail_col.slider(
        "Window upper percentile", min_value=90, max_value=100, value=99, step=1,
        help="Intensity percentile mapped to white.",
    )

    if volume_file is None:
        st.markdown(
            '<div class="panel"><div class="panel-title">No volume loaded</div>'
            '<div class="panel-text">A DICOM series ZIP or a .nii / .nii.gz volume is required. '
            "The viewer extracts one isosurface; it does not segment organs or measure anatomy.</div></div>",
            unsafe_allow_html=True,
        )
        return

    payload = volume_file.getvalue()
    if len(payload) > 100 * 1024 * 1024:
        st.error("Volume exceeds the 100 MB limit.")
        return

    try:
        with st.spinner("Reconstructing volume and extracting surface…"):
            analysis = cached_volume_preview(
                volume_file.name, payload, float(threshold), int(max_dim), float(high_percentile)
            )
    except Exception as exc:  # noqa: BLE001 - shown to the user
        st.error(str(exc))
        return

    shape = analysis.get("shape", [])
    spacing = analysis.get("spacing_mm", [])
    mesh_stats = analysis.get("mesh", {}).get("stats", {})
    st.markdown(
        '<div class="stat-grid">'
        + stat_card("Modality", analysis.get("modality", "Unknown"), analysis.get("source", ""))
        + stat_card(
            "Volume",
            " × ".join(str(v) for v in shape) if shape else "Unknown",
            "slices × rows × columns",
        )
        + stat_card(
            "Voxel spacing",
            " × ".join(f"{v:g}" for v in spacing) + " mm" if spacing else "Unknown",
            "z × y × x",
        )
        + stat_card("Surface", f"{mesh_stats.get('faces', 0):,}", "triangles")
        + "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel-title">Orthogonal slices</div>', unsafe_allow_html=True)
    slice_cols = st.columns(3, gap="medium")
    for column, (key, label) in zip(
        slice_cols, [("axial", "Axial"), ("coronal", "Coronal"), ("sagittal", "Sagittal")]
    ):
        encoded = (analysis.get("mpr") or {}).get(key, "")
        if encoded:
            column.image(
                io.BytesIO(base64.b64decode(encoded.split(",", 1)[-1])),
                caption=label,
                width="stretch",
            )

    st.markdown('<div class="panel-title">3D surface</div>', unsafe_allow_html=True)
    try:
        st.plotly_chart(mesh_figure(analysis["mesh"]), width="stretch")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not render the 3D surface: {exc}")
    st.caption(analysis.get("note", ""))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
online = api_online(API_URL)
status_class = "online" if online else "offline"
status_text = "Project online" if online else "Project offline"
status_detail = "All systems operational" if online else "Analysis service unreachable"

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">R</div>
            <div>
                <div class="brand-name">RadiaSense</div>
                <div class="brand-tag">Imaging intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nav-label">Project status</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="status-card {status_class}">
            <span class="status-dot"></span>
            <div>
                <div class="status-title">{status_text}</div>
                <div class="status-sub">{status_detail}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Refresh status", width="stretch"):
        api_online.clear()
        st.rerun()

    st.divider()
    st.markdown('<div class="nav-label">Workspace</div>', unsafe_allow_html=True)
    workspace = st.radio(
        "Workspace",
        ["Image analysis", "3D anatomy"],
        label_visibility="collapsed",
    )

    if workspace == "Image analysis":
        st.divider()
        st.markdown('<div class="nav-label">Analysis setup</div>', unsafe_allow_html=True)
        modality = st.selectbox("Imaging modality", ["X-Ray", "MRI", "CT", "Other"])
        concepts = st.text_area(
            "Zero-shot concepts",
            "normal, suspicious opacity, mass-like region, artifact",
            help="Comma-separated visual concepts compared against the image.",
            height=92,
        )
        enhance_uploads = st.checkbox(
            "Enhance low-quality images",
            value=True,
            help=(
                "Apply the ResSIFT profile when resolution, focus, contrast or noise is poor. "
                "Enhancement does not add diagnostic information."
            ),
        )

        st.divider()
        st.markdown('<div class="nav-label">Pipeline</div>', unsafe_allow_html=True)
        agents = [
            ("Image QC", "Dimensions and quality checks"),
            ("ResSIFT", "Quality-gated enhancement"),
            ("Zero-shot", "CLIP concept similarity"),
            ("Visual review", "Gemini VLM observations"),
            ("Report", "Structured synthesis"),
            ("Safety gate", "Output guardrails"),
        ]
        st.markdown(
            "".join(
                f'<div class="pipeline-item"><div class="pipeline-index">{i}</div>'
                f'<div><div class="pipeline-name">{esc(name)}</div>'
                f'<div class="pipeline-desc">{esc(desc)}</div></div></div>'
                for i, (name, desc) in enumerate(agents, start=1)
            ),
            unsafe_allow_html=True,
        )
    st.divider()
    st.markdown(
        f'<div class="sidebar-footer">Version {APP_VERSION}<br>Multimodal imaging workspace</div>',
        unsafe_allow_html=True,
    )


if workspace == "3D anatomy":
    render_volume_workspace()
    st.stop()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
last_run = st.session_state.get("last_run", "No analysis yet")
last_run_hint = st.session_state.get("last_run_hint", "Awaiting first study")

st.markdown(
    """
    <div class="hero">
        <div>
            <div class="eyebrow">Multimodal imaging workspace</div>
            <div class="hero-title">Radia<span>Sense</span></div>
            <p>Bring image quality review, zero-shot visual concepts and structured
            observations into a single, focused analysis workflow.</p>
        </div>
        <div class="hero-badge"><span class="spark"></span> Research workspace</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="stat-grid">'
    + stat_card(
        "Service",
        "Online" if online else "Offline",
        "Analysis API reachable" if online else "Start the analysis API",
        "green" if online else "red",
    )
    + stat_card("Pipeline", "6 agents", "Sequential review workflow", "blue")
    + stat_card("Modality", modality, "Selected imaging study")
    + stat_card("Last analysis", last_run, last_run_hint)
    + "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="section-head">
        <div>
            <div class="section-title">New study</div>
            <div class="section-sub">Upload an image and run the multi-agent review.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

upload_col, action_col = st.columns([1.45, 1], gap="large")

with upload_col:
    img_file = st.file_uploader(
        "Drop a study image here",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
    )
    if img_file is not None:
        try:
            preview = Image.open(img_file)
            st.image(preview, caption=f"{img_file.name} · {preview.width} × {preview.height} px", width="stretch")
        except Exception:
            st.error("The selected file could not be read as an image.")

with action_col:
    st.markdown(
        """
        <div class="panel">
            <div class="panel-title">Run configuration</div>
            <div class="panel-text">
                The image is checked for quality, compared against your concepts,
                reviewed by the visual model and compiled into a structured report.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    can_run = online and img_file is not None
    run_clicked = st.button("Run analysis", type="primary", width="stretch", disabled=not can_run)
    if not online:
        st.caption("Connect the analysis service to enable a run.")
    elif img_file is None:
        st.caption("Upload an image to enable a run.")

analysis_complete = False
if run_clicked and img_file is not None:
    concept_list = [concept.strip() for concept in concepts.split(",") if concept.strip()]
    with st.status("Running RadiaSense agents", expanded=True) as run_status:
        try:
            st.write("Uploading image and starting the pipeline…")
            response = requests.post(
                f"{API_URL}/analyze",
                files={"image": (img_file.name, img_file.getvalue(), img_file.type)},
                data={"modality": modality, "concepts": ",".join(concept_list),
                      "enhance": "true" if enhance_uploads else "false"},
                timeout=180,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            run_status.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"Request failed: {exc}")
        except ValueError as exc:
            run_status.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"Invalid response from the analysis service: {exc}")
        else:
            st.session_state["result"] = result
            st.session_state.pop("brain_result", None)
            st.session_state["result_meta"] = {
                "filename": img_file.name,
                "modality": modality,
                "completed_at": datetime.now().strftime("%d %b %Y · %H:%M"),
            }
            st.session_state["last_run"] = datetime.now().strftime("%H:%M")
            st.session_state["last_run_hint"] = f"{modality} study completed"
            run_status.update(label="Analysis complete", state="complete", expanded=False)
            analysis_complete = True

if analysis_complete:
    st.rerun()

if not st.session_state.get("result"):
    st.markdown(
        """
        <div class="empty-panel">
            <div class="empty-mark">◎</div>
            <div class="empty-title">Ready for a new study</div>
            <div class="empty-text">Upload an image to start the review. Concept similarities,
            visual observations and the structured report will appear here.</div>
            <div class="empty-tags">
                <span class="empty-tag">Quality review</span>
                <span class="empty-tag">Concept similarity</span>
                <span class="empty-tag">Structured report</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
result = st.session_state.get("result")
meta = st.session_state.get("result_meta", {})
if result and (img_file is None or meta.get("filename") == img_file.name):
    agents_by_name = result_agents(result)
    qc = agents_by_name.get("ImageQualityAgent", {})
    zero_shot = agents_by_name.get("ZeroShotConceptAgent", {})
    vlm = agents_by_name.get("GeminiVLMAgent", {})
    enhancement = agents_by_name.get("ImageEnhancementAgent", {})
    highlight = agents_by_name.get("FindingHighlightAgent", {})
    report = result.get("final_report", {}) or {}
    safety = report.get("safety_review", {}) or {}
    ranking = zero_shot.get("ranking", []) or []
    size = qc.get("image_size", [])

    st.markdown(
        f"""
        <div class="result-banner">
            <strong>Analysis complete · {esc(meta.get("filename", "study image"))}</strong>
            <span>{esc(meta.get("modality", ""))} · {esc(meta.get("completed_at", ""))}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="stat-grid">'
        + stat_card(
            "Image",
            f"{size[0]} × {size[1]}" if len(size) == 2 else "Unknown",
            "Dimensions detected",
        )
        + stat_card(
            "Quality check",
            "Completed" if qc.get("status") == "completed" else "Unavailable",
            "Image quality agent",
            "green" if qc.get("status") == "completed" else "",
        )
        + stat_card(
            "Concepts scored",
            str(len(ranking)) if ranking else "Unavailable",
            "Zero-shot similarities",
            "blue" if ranking else "",
        )
        + stat_card(
            "Visual review",
            "Ready" if vlm.get("available") else ("Not configured" if vlm.get("configured") is False else "Unavailable"),
            "Add GEMINI_API_KEY" if vlm.get("configured") is False else vlm.get("model", "Gemini VLM"),
            "green" if vlm.get("available") else "",
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    original_upload = None
    if img_file is not None:
        try:
            original_upload = img_file.getvalue()
        except Exception:  # noqa: BLE001 - upload can be cleared mid-session
            original_upload = None
    render_enhancement_panel(enhancement, original_upload)

    st.markdown('<div class="panel-title">Finding highlight</div>', unsafe_allow_html=True)
    highlighted = highlight.get("image") if isinstance(highlight, dict) else None
    if highlighted:
        if original_upload is not None:
            original_col, highlight_col = st.columns([1, 1], gap="large")
            with original_col:
                st.image(io.BytesIO(original_upload), caption="Uploaded study", width="stretch")
            with highlight_col:
                st.image(
                    io.BytesIO(base64.b64decode(highlighted.split(",", 1)[-1])),
                    caption="Model-suggested review regions",
                    width="stretch",
                )
        else:
            st.image(
                io.BytesIO(base64.b64decode(highlighted.split(",", 1)[-1])),
                caption="Model-suggested review regions",
                width="stretch",
            )

        regions = highlight.get("regions", []) or []
        if regions:
            chips = "".join(
                f'<span class="empty-tag">{index} · {esc(region.get("label", "Review region"))}</span>'
                for index, region in enumerate(regions, start=1)
            )
            st.markdown(f'<div class="empty-tags">{chips}</div>', unsafe_allow_html=True)
            for index, region in enumerate(regions, start=1):
                region_note = (region.get("note") or "").strip()
                if region_note:
                    st.markdown(
                        f"**{index} · {esc(region.get('label', 'Review region'))}** — {esc(region_note)}"
                    )
        st.caption(highlight.get("note", ""))
    else:
        note = (
            highlight.get("note")
            if isinstance(highlight, dict)
            else "Region highlighting was not returned for this run."
        )
        st.markdown(f'<div class="panel-text">{esc(note)}</div>', unsafe_allow_html=True)

    overview_tab = st.container()

    with overview_tab:
        chart_col, model_col = st.columns([1.05, 1], gap="large")

        with chart_col:
            st.markdown('<div class="panel-title">Concept similarity</div>', unsafe_allow_html=True)
            if ranking:
                frame = pd.DataFrame(ranking)
                frame["similarity_distribution"] = pd.to_numeric(
                    frame["similarity_distribution"], errors="coerce"
                ).fillna(0)
                chart = (
                    alt.Chart(frame)
                    .mark_bar(cornerRadius=4, color="#22c55e")
                    .encode(
                        y=alt.Y("concept:N", sort="-x", title=None, axis=alt.Axis(labelColor="#9fb0c3", labelLimit=240)),
                        x=alt.X(
                            "similarity_distribution:Q",
                            title="Similarity distribution",
                            axis=alt.Axis(labelColor="#71849a", gridColor="#1b2734", format=".0%"),
                        ),
                        tooltip=[
                            alt.Tooltip("concept:N", title="Concept"),
                            alt.Tooltip("similarity_distribution:Q", title="Score", format=".3f"),
                        ],
                    )
                    .properties(height=max(180, 34 * len(frame)))
                    .configure_view(strokeOpacity=0)
                    .configure(background="transparent")
                )
                st.altair_chart(chart, width="stretch")
                st.caption("Similarity distribution, not a calibrated clinical probability.")
            else:
                st.markdown(
                    '<div class="panel-text">Concept scores are unavailable for this run. '
                    "Install the optional CLIP dependencies and retry.</div>",
                    unsafe_allow_html=True,
                )

        with model_col:
            st.markdown('<div class="panel-title">Visual observations</div>', unsafe_allow_html=True)
            if vlm.get("available"):
                payload = parse_model_response(vlm.get("response", ""))
                if isinstance(payload, dict):
                    for key, value in payload.items():
                        if key == "review_regions":
                            continue
                        st.markdown(f"**{key.replace('_', ' ').title()}**")
                        render_value(value)
                    if "review_regions" in payload:
                        st.caption("Review regions are drawn in the Finding highlight panel above.")
                else:
                    st.markdown(str(payload))
            else:
                note = vlm.get("note") or "Visual review is unavailable for this run."
                st.markdown(f'<div class="panel-text">{esc(note)}</div>', unsafe_allow_html=True)
                if vlm.get("configured") is False:
                    st.caption(
                        "Set GEMINI_API_KEY in .env or the API environment, then restart the API "
                        "to enable Gemini observations."
                    )
                elif vlm.get("error"):
                    st.caption("The visual model returned an error. Check the API logs for details.")

        st.divider()
        report_col, safety_col = st.columns([1.35, 1], gap="large")

        with report_col:
            st.markdown('<div class="panel-title">Structured report</div>', unsafe_allow_html=True)
            sections = report.get("structured_sections", {}) or {}
            if sections:
                for key, value in sections.items():
                    st.markdown(f"**{key.replace('_', ' ').title()}**")
                    render_value(value)
            else:
                st.markdown('<div class="panel-text">No structured report was returned.</div>', unsafe_allow_html=True)

            quality_notes = report.get("image_quality", []) or []
            if quality_notes:
                st.markdown("**Image quality notes**")
                render_value(quality_notes)

        with safety_col:
            st.markdown('<div class="panel-title">Safety gate</div>', unsafe_allow_html=True)
            if safety:
                passed = safety.get("passed", False)
                st.markdown(
                    f'<div class="panel-text">Status: '
                    f'<strong style="color:{"#4ade80" if passed else "#f87171"}">'
                    f'{"Passed" if passed else "Review required"}</strong></div>',
                    unsafe_allow_html=True,
                )
                checks = safety.get("checks", []) or []
                if checks:
                    render_value(checks)
            else:
                st.markdown('<div class="panel-text">Safety review was not returned.</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown('<div class="panel-title">Brain MRI classification</div>', unsafe_allow_html=True)
        if "mri" not in (meta.get("modality") or "").lower():
            st.markdown(
                '<div class="panel-text">Choose <strong>MRI</strong> as the imaging modality to enable the brain classifier.</div>',
                unsafe_allow_html=True,
            )
        elif img_file is None:
            st.markdown(
                '<div class="panel-text">Re-upload the study image to run the classifier.</div>',
                unsafe_allow_html=True,
            )
        else:
            run_col, info_col = st.columns([1, 2], gap="large")
            with run_col:
                st.caption("Task")
                st.markdown("**Brain tumour type**")
                run_brain = st.button("Run classifier", use_container_width=True, key="run_brain")
            with info_col:
                st.caption("Classes")
                st.markdown("Glioma · Meningioma · No tumour · Pituitary")

            if run_brain:
                with st.spinner("Scoring MRI and building Grad-CAM…"):
                    try:
                        brain_response = requests.post(
                            f"{API_URL}/classify/brain-mri",
                            files={"image": (img_file.name, img_file.getvalue(), img_file.type)},
                            data={"task": "tumor", "enhance": "true" if enhance_uploads else "false"},
                            timeout=120,
                        )
                        brain_response.raise_for_status()
                        brain_result = brain_response.json()
                        brain_result["filename"] = img_file.name
                        st.session_state["brain_result"] = brain_result
                    except requests.RequestException as exc:
                        st.error(f"Classifier request failed: {exc}")

            brain = st.session_state.get("brain_result")
            if brain and brain.get("filename") == img_file.name:
                if not brain.get("available"):
                    st.info(brain.get("note", "Classifier unavailable."))
                else:
                    frame = pd.DataFrame(brain.get("probabilities", []))
                    if not frame.empty:
                        chart = (
                            alt.Chart(frame)
                            .mark_bar(cornerRadius=4, color="#38bdf8")
                            .encode(
                                y=alt.Y(
                                    "label:N",
                                    sort="-x",
                                    title=None,
                                    axis=alt.Axis(labelColor="#9fb0c3", labelLimit=200),
                                ),
                                x=alt.X(
                                    "probability:Q",
                                    title="Probability",
                                    scale=alt.Scale(domain=[0, 1]),
                                    axis=alt.Axis(
                                        labelColor="#71849a",
                                        gridColor="#1b2734",
                                        format=".0%",
                                    ),
                                ),
                                tooltip=[
                                    alt.Tooltip("label:N", title="Class"),
                                    alt.Tooltip("probability:Q", title="Probability", format=".1%"),
                                ],
                            )
                            .properties(height=150)
                            .configure_view(strokeOpacity=0)
                            .configure(background="transparent")
                        )
                        st.altair_chart(chart, width="stretch")

                    heat_col, score_col = st.columns([1, 1], gap="large")
                    with heat_col:
                        encoded = brain.get("gradcam", "").split(",", 1)[-1]
                        if encoded:
                            st.image(
                                io.BytesIO(base64.b64decode(encoded)),
                                caption="Grad-CAM overlay (model attention, not a lesion boundary)",
                                width="stretch",
                            )
                    with score_col:
                        st.metric("Prediction", brain.get("predicted_label", "Unknown"))
                        st.metric("Confidence", f"{brain.get('confidence', 0) * 100:.1f}%")
                        st.caption(brain.get("caveat", ""))

st.markdown(
    f"""
    <div class="footer">
        <span>RadiaSense · Multimodal imaging workspace</span>
        <span>Version {APP_VERSION}</span>
    </div>
    """,
    unsafe_allow_html=True,
)
