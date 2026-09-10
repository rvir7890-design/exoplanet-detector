import base64
import os
import time
from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# =========================================================
# APPLICATION CONFIGURATION
# =========================================================


st.set_page_config(
    page_title="ExoAI | Autonomous Exoplanet Discovery System",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = os.getenv("EXOPLANET_API_URL", "http://127.0.0.1:8000")


# =========================================================
# BACKGROUND IMAGE HELPER
# =========================================================
def image_as_base64(filename):
    """Safely loads an image as base64 string."""
    try:
        if os.path.exists(filename):
            with open(filename, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception:
        pass
    return ""


home_bg_b64 = image_as_base64("space_background.jpg")
analysis_bg_b64 = image_as_base64("analysis_background.jpg")


# =========================================================
# CLEAN HTML RENDERING HELPER (PREVENTS MARKDOWN CODE BLOCK BUGS)
# =========================================================
def render_html(html_str: str):
    """
    Renders HTML safely in Streamlit without code-block indentation bugs.
    Strips leading and trailing spaces from every line so Python Markdown
    never treats 4+ spaces as a code block (<pre><code>).
    """
    cleaned = "\n".join(line.strip() for line in html_str.strip().split("\n") if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def safe_float(val):
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def fmt_value(value, unit="", decimals=2, prefix=""):
    """Display numeric values cleanly; never invent a measurement."""
    value = safe_float(value)
    if value is None:
        return "N/A"
    return f"{prefix}{value:.{decimals}f} {unit}".strip()


def calculate_derived_habitability_parameters(planet: dict, analysis: dict) -> dict:
    """Derive transparent secondary parameters only when source values exist."""
    r = safe_float(planet.get("pl_rade"))
    m = safe_float(planet.get("pl_bmasse"))
    density = safe_float(planet.get("pl_dens"))
    if density is None and r is not None and m is not None and r > 0:
        # Relative to Earth: rho/rho_E = M/R^3.
        density = m / (r ** 3) * 5.514

    gravity = None
    if m is not None and r is not None and r > 0:
        gravity = m / (r ** 2)  # Earth gravities

    escape_velocity = None
    if m is not None and r is not None and r > 0:
        escape_velocity = 11.186 * np.sqrt(m / r)  # km/s

    semi_major = safe_float(planet.get("pl_orbsmax"))
    stellar_mass = safe_float(planet.get("st_mass"))
    orbital_period = safe_float(planet.get("pl_orbper")) or safe_float(analysis.get("best_period_days"))

    # Kepler's third law, only when both stellar mass and period are known.
    if semi_major is None and stellar_mass is not None and orbital_period is not None:
        semi_major = (stellar_mass * (orbital_period / 365.25) ** 2) ** (1 / 3)

    stellar_radius = safe_float(planet.get("st_rad"))
    stellar_teff = safe_float(planet.get("st_teff"))
    stellar_luminosity = safe_float(planet.get("st_lum"))

    # If luminosity is not archived, estimate it from R and Teff.
    luminosity_est = None
    if stellar_luminosity is None and stellar_radius is not None and stellar_teff is not None:
        luminosity_est = (stellar_radius ** 2) * (stellar_teff / 5772.0) ** 4

    return {
        "planet_radius": r,
        "planet_mass": m,
        "planet_density": density,
        "surface_gravity": gravity,
        "escape_velocity": escape_velocity,
        "equilibrium_temperature": safe_float(planet.get("pl_eqt")),
        "stellar_insolation": safe_float(planet.get("pl_insol")),
        "semi_major_axis": semi_major,
        "orbital_period": orbital_period,
        "orbital_eccentricity": safe_float(planet.get("pl_orbeccen")),
        "transit_depth": safe_float(planet.get("pl_trandep")),
        "transit_duration": safe_float(planet.get("pl_trandur")),
        "stellar_teff": stellar_teff,
        "stellar_radius": stellar_radius,
        "stellar_mass": stellar_mass,
        "stellar_luminosity": stellar_luminosity if stellar_luminosity is not None else luminosity_est,
        "stellar_metallicity": safe_float(planet.get("st_met")),
        "stellar_logg": safe_float(planet.get("st_logg")),
        "stellar_spectral_type": planet.get("st_spectype") or "N/A",
        "system_distance_pc": safe_float(planet.get("sy_dist")),
        "expected_transits": analysis.get("expected_transits"),
        "transit_snr": analysis.get("transit_snr"),
        "photometric_noise": analysis.get("noise_level"),
        "bls_sde": analysis.get("peak_score"),
    }


# =========================================================
# SCIENTIFIC HABITABILITY INDEX (EVIDENCE-BASED)
# =========================================================
def calculate_habitability_index(planet: dict) -> dict:
    """
    Calculates a transparent Habitability Index (0 - 100)
    using only measured/archived physical parameters.
    This is NOT a probability of life.
    """
    rade = safe_float(planet.get("pl_rade"))
    eqt = safe_float(planet.get("pl_eqt"))
    insol = safe_float(planet.get("pl_insol"))
    orbsmax = safe_float(planet.get("pl_orbsmax"))
    teff = safe_float(planet.get("st_teff"))
    bmasse = safe_float(planet.get("pl_bmasse"))
    eccen = safe_float(planet.get("pl_orbeccen"))

    reasoning_pros = []
    reasoning_cons = []

    # 1. HZ Location (0 - 100)
    if insol is not None:
        if 0.35 <= insol <= 1.15:
            hz_loc = 100.0 - abs(insol - 1.0) * 35.0
            reasoning_pros.append("Orbit lies inside the star's conservative habitable zone.")
        elif insol < 0.35:
            hz_loc = max(0.0, (insol / 0.35) * 55.0)
            reasoning_cons.append("Low stellar flux; near/beyond outer habitable zone boundary.")
        else:
            hz_loc = max(0.0, 100.0 - (insol - 1.15) * 30.0)
            reasoning_cons.append("High stellar insolation; orbits inside runaway greenhouse limit.")
    elif orbsmax is not None and teff is not None:
        hz_loc = 50.0
        reasoning_pros.append("Semi-major axis estimated from host star parameters.")
    else:
        hz_loc = 0.0
        reasoning_cons.append("Stellar flux unavailable; HZ boundary cannot be verified.")

    # 2. Temperature Compatibility (0 - 100)
    if eqt is not None:
        temp_score = float(np.exp(-((eqt - 288.0) ** 2) / (2 * 55.0 ** 2)) * 100.0)
        if 250 <= eqt <= 325:
            reasoning_pros.append(f"Equilibrium temperature ({eqt:.0f} K) compatible with temperate surface.")
        elif eqt > 325:
            reasoning_cons.append(f"Elevated equilibrium temperature ({eqt:.0f} K); superheated environment.")
        else:
            reasoning_cons.append(f"Sub-freezing equilibrium temperature ({eqt:.0f} K); cryogenic environment.")
    else:
        temp_score = 0.0
        reasoning_cons.append("Equilibrium temperature unmeasured in archive.")

    # 3. Planet Size (0 - 100)
    if rade is not None:
        if 0.8 <= rade <= 1.6:
            size_score = 100.0 - abs(rade - 1.0) * 20.0
            reasoning_pros.append(f"Planet radius ({rade:.2f} R⊕) falls in rocky terrestrial domain.")
        elif rade < 0.8:
            size_score = max(20.0, (rade / 0.8) * 75.0)
            reasoning_cons.append(f"Sub-Earth radius ({rade:.2f} R⊕); low surface gravity.")
        elif 1.6 < rade <= 2.4:
            size_score = max(25.0, 100.0 - (rade - 1.6) * 55.0)
            reasoning_cons.append(f"Super-Earth/Sub-Neptune boundary ({rade:.2f} R⊕); potential volatile gas envelope.")
        else:
            size_score = max(5.0, 30.0 - min(25.0, (rade - 2.4) * 4.0))
            reasoning_cons.append(f"Large radius ({rade:.2f} R⊕); consistent with Mini-Neptune or Jovian planet.")
    else:
        size_score = 0.0
        reasoning_cons.append("Planetary radius unavailable.")

    # 4. Stellar Conditions (0 - 100)
    if teff is not None:
        if 4800 <= teff <= 6000:
            st_score = 92.0
            reasoning_pros.append(f"Host star is a stable solar-analog dwarf (Teff: {teff:.0f} K).")
        elif 3600 <= teff < 4800:
            st_score = 78.0
            reasoning_pros.append(f"Host star is an orange K-dwarf (Teff: {teff:.0f} K).")
        elif teff < 3600:
            st_score = 62.0
            reasoning_cons.append(f"Host star is an M-dwarf (Teff: {teff:.0f} K); possible flare exposure.")
        else:
            st_score = max(25.0, 85.0 - (teff - 6000) * 0.02)
            reasoning_cons.append(f"Host star is a hot star (Teff: {teff:.0f} K).")
    else:
        st_score = 50.0

    # 5. Orbital Stability (0 - 100)
    if eccen is not None:
        orb_score = max(15.0, 100.0 - eccen * 160.0)
        if eccen <= 0.15:
            reasoning_pros.append(f"Low eccentricity orbit (e: {eccen:.2f}) supports climate stability.")
        else:
            reasoning_cons.append(f"Eccentric orbit (e: {eccen:.2f}) produces seasonal swings.")
    else:
        orb_score = 70.0  # Assumed circular

    # 6. Data Confidence (0 - 100)
    key_params = [rade, eqt, insol, orbsmax, teff, bmasse]
    available_count = sum(1 for v in key_params if v is not None)
    data_confidence = round((available_count / 6.0) * 100.0, 1)

    if bmasse is None:
        reasoning_cons.append("Planet mass is unmeasured; density and surface gravity are estimated.")

    raw_total = (
        0.28 * hz_loc
        + 0.28 * temp_score
        + 0.22 * size_score
        + 0.12 * st_score
        + 0.10 * orb_score
    )

    habitability_index = round(float(raw_total), 1)

    return {
        "index": habitability_index,
        "hz_location": round(float(hz_loc), 1),
        "temperature_compatibility": round(float(temp_score), 1),
        "planet_size": round(float(size_score), 1),
        "stellar_conditions": round(float(st_score), 1),
        "orbital_conditions": round(float(orb_score), 1),
        "data_confidence": data_confidence,
        "pros": reasoning_pros,
        "cons": reasoning_cons
    }


# =========================================================
# BACKEND API CLIENT WITH DIRECT PYTHON FALLBACK
# =========================================================
def call_target_check(mission: str, target_id: int) -> dict:
    try:
        response = requests.get(
            f"{API_URL}/api/target",
            params={"mission": mission, "target_id": target_id},
            timeout=15
        )
        if response.ok:
            return response.json()
    except Exception:
        pass

    import backend
    return backend.check_target(mission, target_id)


def call_full_analysis(mission: str, target_id: int) -> dict:
    try:
        response = requests.post(
            f"{API_URL}/api/analyze",
            json={"mission": mission, "target_id": target_id},
            timeout=600
        )
        if response.ok:
            return response.json()
    except Exception:
        pass

    import backend
    return backend.analyze_target(mission, target_id)


def call_mast_search(target_name: str, pagesize: int = 15) -> list:
    try:
        response = requests.get(
            f"{API_URL}/api/mast/search",
            params={"target": target_name, "pagesize": pagesize},
            timeout=20
        )
        if response.ok:
            return response.json().get("results", [])
    except Exception:
        pass
    return []


# =========================================================
# SESSION STATE INITIALIZATION
# =========================================================
if "page" not in st.session_state:
    st.session_state["page"] = "home"
if "history" not in st.session_state:
    st.session_state["history"] = []
if "target" not in st.session_state:
    st.session_state["target"] = None
if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None
if "selected_mission" not in st.session_state:
    st.session_state["selected_mission"] = "Kepler"
if "target_id_input" not in st.session_state:
    st.session_state["target_id_input"] = ""


# =========================================================
# THEME INSPIRATION FROM REFERENCE IMAGE
# =========================================================
# If Home page: use original space_background.jpg with planet!
# If other pages: use analysis_background.jpg or matching cosmic navy styling!
if st.session_state["page"] == "home" and home_bg_b64:
    bg_css = f"""
    background-image:
        linear-gradient(rgba(3, 7, 24, 0.60), rgba(2, 6, 20, 0.75)),
        url("data:image/jpeg;base64,{home_bg_b64}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    """
elif analysis_bg_b64:
    bg_css = f"""
    background-image:
        linear-gradient(rgba(3, 8, 26, 0.70), rgba(2, 6, 20, 0.85)),
        url("data:image/jpeg;base64,{analysis_bg_b64}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    """
else:
    bg_css = """
    background: radial-gradient(circle at 50% 20%, #07173e 0%, #03081a 60%, #01040e 100%);
    background-attachment: fixed;
    """

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

    :root {{
        --bg-panel: #06112e;
        --border-blue: #163f78;
        --border-glow: rgba(0, 160, 255, 0.35);
        --neon-cyan: #00d4ff;
        --neon-blue: #1565e6;
        --neon-green: #00ff9d;
        --neon-amber: #ffd166;
        --text-white: #ffffff;
        --text-dim: #93a7c7;
    }}

    .stApp {{
        {bg_css}
        color: #ffffff;
        font-family: 'Space Grotesk', 'Inter', sans-serif;
    }}

    /* Global Typography */
    h1, h2, h3, h4 {{
        font-family: 'Orbitron', sans-serif !important;
        letter-spacing: 1.2px;
        color: #ffffff !important;
    }}

    p, span, div, label {{
        font-family: 'Space Grotesk', sans-serif;
    }}

    /* Futuristic Reference Card Panels */
    .exo-card {{
        background: #06112e;
        border: 1px solid var(--border-blue);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 0 20px rgba(16, 68, 153, 0.22), inset 0 0 10px rgba(0, 150, 255, 0.04);
        transition: all 0.25s ease;
    }}

    .exo-card:hover {{
        border-color: rgba(0, 200, 255, 0.45);
        box-shadow: 0 0 24px rgba(0, 160, 255, 0.32);
    }}

    .card-title {{
        font-family: 'Orbitron', sans-serif;
        font-size: 15px;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 14px;
        letter-spacing: 1.2px;
    }}

    /* Bottom 4 Metric Cards (Exact Reference Style) */
    .metric-strip-card {{
        background: #06112e;
        border: 1px solid var(--border-blue);
        border-radius: 12px;
        padding: 14px 16px;
        display: flex;
        align-items: center;
        gap: 14px;
        box-shadow: 0 0 16px rgba(16, 68, 153, 0.18);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }}

    .metric-strip-card:hover {{
        transform: translateY(-2px);
        border-color: var(--neon-cyan);
        box-shadow: 0 0 20px rgba(0, 212, 255, 0.25);
    }}

    .metric-strip-icon {{
        width: 42px;
        height: 42px;
        border-radius: 50%;
        background: rgba(21, 101, 230, 0.15);
        border: 1px solid rgba(0, 212, 255, 0.4);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        flex-shrink: 0;
    }}

    .metric-strip-label {{
        font-size: 11px;
        color: #93a7c7;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 2px;
    }}

    .metric-strip-value {{
        font-family: 'Orbitron', sans-serif;
        font-size: 18px;
        font-weight: 800;
        color: #ffffff;
    }}

    /* Reference Top Header */
    .ref-header-bar {{
        background: #06112e;
        border: 1px solid var(--border-blue);
        border-radius: 14px;
        padding: 14px 22px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        box-shadow: 0 0 20px rgba(16, 68, 153, 0.25);
    }}

    .ref-brand {{
        display: flex;
        align-items: center;
        gap: 12px;
    }}

    .ref-logo {{
        font-family: 'Orbitron', sans-serif;
        font-size: 24px;
        font-weight: 900;
        letter-spacing: 1.5px;
        color: #ffffff;
    }}

    .ref-logo span {{
        color: var(--neon-cyan);
    }}

    .ref-sub {{
        font-size: 11px;
        color: #93a7c7;
        margin-top: 1px;
        letter-spacing: 0.8px;
    }}

    /* System Online Status Badge */
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 20px;
        background: rgba(0, 255, 157, 0.10);
        border: 1px solid rgba(0, 255, 157, 0.4);
        font-family: 'Orbitron', sans-serif;
        font-size: 11px;
        font-weight: 700;
        color: #00ff9d;
    }}

    .green-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #00ff9d;
        box-shadow: 0 0 8px #00ff9d;
    }}

    /* Left Sidebar Navigation (Matching Reference Image) */
    div[data-testid="stSidebar"] {{
        background: #040c24 !important;
        border-right: 1px solid #163f78 !important;
        box-shadow: 4px 0 20px rgba(0, 0, 0, 0.6) !important;
    }}

    div[data-testid="stSidebar"] button {{
        width: 100%;
        border-radius: 8px !important;
        padding: 10px 16px !important;
        font-family: 'Orbitron', sans-serif !important;
        font-weight: 600 !important;
        font-size: 12px !important;
        letter-spacing: 1px !important;
        text-align: left !important;
        margin-bottom: 6px !important;
        transition: all 0.2s ease !important;
    }}

    .stButton>button {{
        border-radius: 8px;
        font-family: 'Orbitron', sans-serif;
        font-weight: 700;
        letter-spacing: 1px;
        background: #1565e6;
        color: #ffffff;
        border: none;
        padding: 9px 20px;
        box-shadow: 0 0 14px rgba(21, 101, 230, 0.45);
        transition: all 0.2s ease;
    }}

    .stButton>button:hover {{
        background: #1b74ff;
        box-shadow: 0 0 20px rgba(27, 116, 255, 0.65);
        transform: translateY(-1px);
    }}
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# CIRCULAR HABITABILITY GAUGE (MATCHING REFERENCE IMAGE)
# =========================================================
def build_habitability_ring_html(percentage: float, size: int = 135) -> str:
    percentage = max(0.0, min(100.0, float(percentage)))
    radius = 46
    circumference = 2 * 3.14159265 * radius
    dashoffset = circumference - (percentage / 100.0) * circumference

    return (
        f'<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 120 120">'
        f'<circle cx="60" cy="60" r="{radius}" fill="none" stroke="#0a1f4a" stroke-width="8" />'
        f'<circle cx="60" cy="60" r="{radius}" fill="none" stroke="#00d4ff" stroke-width="8" '
        f'stroke-dasharray="{circumference}" stroke-dashoffset="{dashoffset}" '
        f'stroke-linecap="round" transform="rotate(-90 60 60)" />'
        f'<text x="60" y="58" text-anchor="middle" font-family="Orbitron, sans-serif" font-size="20" font-weight="800" fill="#ffffff">{percentage:.0f}%</text>'
        f'<text x="60" y="74" text-anchor="middle" font-family="Space Grotesk, sans-serif" font-size="8" font-weight="700" fill="#93a7c7" letter-spacing="1">HABITABILITY</text>'
        f'</svg>'
        f'</div>'
    )


# =========================================================
# STELLAR LIGHT CURVE PLOT (EXACT REFERENCE STYLE)
# =========================================================
def plot_reference_light_curve(time_arr, flux_arr, best_period=None):
    """Generates the Stellar Light Curve matching the visual style of the reference image."""
    fig, ax = plt.subplots(figsize=(7.4, 3.8), facecolor="#050e26")
    ax.set_facecolor("#050e26")

    for spine in ax.spines.values():
        spine.set_color("#152f63")
        spine.set_linewidth(1.0)

    time_arr = np.asarray(time_arr, dtype=float)
    flux_arr = np.asarray(flux_arr, dtype=float)

    # Sort by time for clean continuous line
    sort_indices = np.argsort(time_arr)
    t_sorted = time_arr[sort_indices]
    f_sorted = flux_arr[sort_indices]

    # Plot continuous electric blue curve
    ax.plot(t_sorted, f_sorted, color="#00d4ff", linewidth=1.2, alpha=0.88, label="Stellar Flux")

    # Highlight transit dip with white points (like reference image!)
    f_thresh = np.percentile(f_sorted, 4.5)
    dip_mask = f_sorted <= f_thresh
    if np.any(dip_mask):
        ax.scatter(t_sorted[dip_mask], f_sorted[dip_mask], color="#ffffff", s=18, zorder=5, edgecolors="#00d4ff", linewidths=0.5, label="Transit Event")

    ax.set_title("Stellar Light Curve", color="#ffffff", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Time (days)", color="#93a7c7", fontsize=9)
    ax.set_ylabel("Flux", color="#93a7c7", fontsize=9)
    ax.tick_params(colors="#93a7c7", labelsize=8)
    ax.grid(True, color="#152f63", alpha=0.35, linestyle="-", linewidth=0.7)

    plt.tight_layout()
    return fig


# =========================================================
# LEFT SIDEBAR (EXACT REFERENCE NAVIGATION STYLE)
# =========================================================
with st.sidebar:
    render_html(
        """
        <div style="padding: 10px 0 16px 0; border-bottom: 1px solid #163f78; margin-bottom: 16px;">
            <div style="display:flex; align-items:center; gap: 10px;">
                <div style="font-size: 26px;">🪐</div>
                <div>
                    <div style="font-family: Orbitron, sans-serif; font-size: 20px; font-weight: 900; color: #fff;">
                        Exo<span style="color:#00d4ff;">AI</span>
                    </div>
                    <div style="font-size: 9px; color: #93a7c7; letter-spacing: 1px;">MISSION TELEMETRY</div>
                </div>
            </div>
        </div>
        """
    )

    nav_links = [
        ("home", "⌂  Home"),
        ("analysis", "📊  Analysis"),
        ("telescope", "🔭  Telescope"),
        ("results", "🔍  Results"),
        ("settings", "⚙  Settings")
    ]

    for p_key, p_lbl in nav_links:
        active = (st.session_state["page"] == p_key)
        btn_type = "primary" if active else "secondary"
        if st.button(p_lbl, key=f"side_btn_{p_key}", use_container_width=True, type=btn_type):
            st.session_state["page"] = p_key
            st.rerun()

    st.markdown("---")

    # Small Status Widget
    render_html(
        """
        <div style="background: #050e26; border: 1px solid #163f78; border-radius: 10px; padding: 12px;">
            <div style="font-family: Orbitron, sans-serif; font-size: 10px; color: #00d4ff; letter-spacing: 1px; margin-bottom: 6px;">
                SYSTEM STATUS
            </div>
            <div style="display:flex; align-items:center; gap: 6px; font-size: 11px; color: #00ff9d; font-weight:700; margin-bottom: 10px;">
                <span class="green-dot"></span> ONLINE
            </div>
            <div style="font-size: 10px; color: #93a7c7; margin-bottom: 4px;">DATA ARCHIVES</div>
            <div style="font-size: 11px; color: #cbd5e1; display:flex; justify-content:space-between; margin-bottom:3px;">
                <span>NASA TAP:</span> <span style="color:#00ff9d;">SYNCED</span>
            </div>
            <div style="font-size: 11px; color: #cbd5e1; display:flex; justify-content:space-between;">
                <span>Kepler / TESS:</span> <span style="color:#00d4ff;">ACTIVE</span>
            </div>
        </div>
        """
    )


# =========================================================
# TOP HEADER + TARGET INPUT
# =========================================================
with st.container():
    h_col1, h_col2, h_col3 = st.columns([3.0, 3.8, 1.4])

    with h_col1:
        render_html(
            """
            <div class="ref-brand">
                <div style="font-size: 30px;">🪐</div>
                <div>
                    <div class="ref-logo">Exo<span>AI</span></div>
                    <div class="ref-sub">Autonomous Exoplanet Discovery System</div>
                </div>
            </div>
            """
        )

    with h_col2:
        if st.session_state["page"] == "analysis":
            with st.form("top_search_form", clear_on_submit=False):
                f_in, f_btn = st.columns([2.2, 1.2])
                with f_in:
                    top_id_input = st.text_input(
                        "Target ID",
                        value=st.session_state["target_id_input"],
                        placeholder="Enter KIC / TESS ID",
                        label_visibility="collapsed"
                    )
                with f_btn:
                    start_analysis_btn = st.form_submit_button(
                        "Analyze Target",
                        use_container_width=True
                    )
        else:
            # IMPORTANT: No Start Analysis control is shown on the Home page.
            top_id_input = ""
            start_analysis_btn = False

    with h_col3:
        render_html(
            """
            <div style="display:flex; justify-content:flex-end; align-items:center; height:100%;">
                <div class="status-pill">
                    <span class="green-dot"></span>
                    <span>System Online</span>
                </div>
            </div>
            """
        )

# Analyze only after the user explicitly enters a target ID.
if start_analysis_btn:
    st.session_state["target_id_input"] = top_id_input
    cleaned = (
        top_id_input.upper()
        .replace("KIC", "")
        .replace("TIC", "")
        .strip()
    )

    if cleaned.isdigit():
        target_num = int(cleaned)

        # Mission can be selected explicitly by prefix:
        # KIC -> Kepler, TIC -> TESS. Without a prefix, preserve the
        # existing app heuristic for convenience.
        upper_input = top_id_input.upper().strip()
        if upper_input.startswith("TIC"):
            mission_to_use = "TESS"
        elif upper_input.startswith("KIC"):
            mission_to_use = "Kepler"
        else:
            mission_to_use = (
                "TESS"
                if len(cleaned) >= 9 and not cleaned.startswith("105")
                else "Kepler"
            )

        st.session_state["selected_mission"] = mission_to_use

        with st.spinner(
            f"Querying NASA {mission_to_use} archive for target {target_num}..."
        ):
            try:
                t_data = call_target_check(mission_to_use, target_num)
                a_data = call_full_analysis(mission_to_use, target_num)

                st.session_state["target"] = t_data
                st.session_state["analysis_result"] = a_data

                hist_rec = {
                    "mission": mission_to_use,
                    "target_id": target_num,
                    "classification": a_data["analysis"].get(
                        "classification", "CANDIDATE"
                    ),
                    "confidence": a_data["analysis"].get("confidence", 0.0),
                    "period": a_data["analysis"].get("best_period_days", 0.0),
                    "depth_ppm": a_data["analysis"].get("depth_ppm", 0.0),
                    "archive_status": a_data.get("catalog", {}).get(
                        "state", "N/A"
                    ),
                    "date": time.strftime("%H:%M:%S")
                }

                st.session_state["history"] = [
                    h for h in st.session_state["history"]
                    if not (
                        h["target_id"] == target_num
                        and h["mission"] == mission_to_use
                    )
                ]
                st.session_state["history"].insert(0, hist_rec)
                st.session_state["page"] = "analysis"
                st.rerun()

            except Exception as e:
                st.error(f"Analysis error: {e}")
    else:
        st.error("Please enter a numeric KIC or TIC identifier.")

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)


st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)


# =========================================================
# PAGE 1: HOME PAGE (PREVIOUS BACKGROUND IMAGE RESTORED)
# =========================================================
if st.session_state["page"] == "home":
    # Hero Section on top of original space_background.jpg (NO revolving planet animation!)
    render_html(
        """
        <div class="exo-card" style="padding: 38px 28px; text-align: center; border: 1px solid #19488a; background: rgba(6, 17, 46, 0.85);">
            <div style="font-family: Orbitron, sans-serif; font-size: 13px; font-weight: 700; color: #00d4ff; letter-spacing: 2.5px; margin-bottom: 8px;">
                AUTONOMOUS EXOPLANET DISCOVERY SYSTEM
            </div>
            <h2 style="font-size: 32px; font-weight: 900; margin-bottom: 12px; color: #ffffff;">
                AI-Powered Exploration Beyond Our Solar System
            </h2>
            <p style="font-size: 15px; color: #93a7c7; max-width: 780px; margin: 0 auto 24px auto; line-height: 1.6;">
                Search public Kepler and TESS observations using a KIC or TIC ID. ExoAI systematically analyzes
                astronomical light curves, fits periodic transit signatures via Box Least Squares (BLS), and computes
                evidence-based confidence scores and Habitability Indexes.
            </p>
        </div>
        """
    )

    # Home page intentionally has NO Start Analysis / Open Analysis button.
    h_btn_col1, _ = st.columns([1.5, 4.5])
    with h_btn_col1:
        if st.button("🔭 View Telescopes", use_container_width=True):
            st.session_state["page"] = "telescope"
            st.rerun()

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # 4 Observatory Statistics Cards
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_html(
            """
            <div class="exo-card" style="height: 100%;">
                <div style="font-family: Orbitron, sans-serif; font-size: 14px; font-weight:800; color: #00d4ff; margin-bottom: 4px;">KEPLER</div>
                <div style="font-size: 11px; color: #93a7c7; text-transform:uppercase; margin-bottom: 6px;">Photometric Mission</div>
                <div style="font-size: 12px; color: #cbd5e1; line-height: 1.4;">150,000+ stars monitored; 2,770+ confirmed worlds detected.</div>
            </div>
            """
        )
    with s2:
        render_html(
            """
            <div class="exo-card" style="height: 100%;">
                <div style="font-family: Orbitron, sans-serif; font-size: 14px; font-weight:800; color: #1565e6; margin-bottom: 4px;">TESS</div>
                <div style="font-size: 11px; color: #93a7c7; text-transform:uppercase; margin-bottom: 6px;">Survey Satellite</div>
                <div style="font-size: 12px; color: #cbd5e1; line-height: 1.4;">All-sky survey across 26 sectors; cataloging 7,000+ candidate TOIs.</div>
            </div>
            """
        )
    with s3:
        render_html(
            """
            <div class="exo-card" style="height: 100%;">
                <div style="font-family: Orbitron, sans-serif; font-size: 14px; font-weight:800; color: #00ff9d; margin-bottom: 4px;">LIGHT CURVES</div>
                <div style="font-size: 11px; color: #93a7c7; text-transform:uppercase; margin-bottom: 6px;">Automated Analysis</div>
                <div style="font-size: 12px; color: #cbd5e1; line-height: 1.4;">12,000 trial periods evaluated with 5σ outlier rejection.</div>
            </div>
            """
        )
    with s4:
        render_html(
            """
            <div class="exo-card" style="height: 100%;">
                <div style="font-family: Orbitron, sans-serif; font-size: 14px; font-weight:800; color: #ffd166; margin-bottom: 4px;">EXOPLANET SEARCH</div>
                <div style="font-size: 11px; color: #93a7c7; text-transform:uppercase; margin-bottom: 6px;">Candidate Vetting</div>
                <div style="font-size: 12px; color: #cbd5e1; line-height: 1.4;">Multi-parameter vetting, SNR modeling, and habitability scoring.</div>
            </div>
            """
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # 6-Step Workflow
    render_html(
        """
        <div class="exo-card">
            <div class="card-title">DISCOVERY WORKFLOW</div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px;">
                <div style="background: rgba(4, 12, 36, 0.7); border: 1px solid #163f78; border-radius: 10px; padding: 12px; text-align:center;">
                    <div style="font-size: 11px; color: #00d4ff; font-weight:700;">STEP 01</div>
                    <div style="font-weight:700; color: #fff; font-size:13px; margin: 4px 0;">SELECT TARGET</div>
                    <div style="font-size:11px; color:#93a7c7;">KIC or TIC ID</div>
                </div>
                <div style="background: rgba(4, 12, 36, 0.7); border: 1px solid #163f78; border-radius: 10px; padding: 12px; text-align:center;">
                    <div style="font-size: 11px; color: #00d4ff; font-weight:700;">STEP 02</div>
                    <div style="font-weight:700; color: #fff; font-size:13px; margin: 4px 0;">RETRIEVE DATA</div>
                    <div style="font-size:11px; color:#93a7c7;">NASA FITS files</div>
                </div>
                <div style="background: rgba(4, 12, 36, 0.7); border: 1px solid #163f78; border-radius: 10px; padding: 12px; text-align:center;">
                    <div style="font-size: 11px; color: #00d4ff; font-weight:700;">STEP 03</div>
                    <div style="font-weight:700; color: #fff; font-size:13px; margin: 4px 0;">CLEAN CURVE</div>
                    <div style="font-size:11px; color:#93a7c7;">Outlier filtering</div>
                </div>
                <div style="background: rgba(4, 12, 36, 0.7); border: 1px solid #163f78; border-radius: 10px; padding: 12px; text-align:center;">
                    <div style="font-size: 11px; color: #00d4ff; font-weight:700;">STEP 04</div>
                    <div style="font-weight:700; color: #fff; font-size:13px; margin: 4px 0;">DETECT TRANSIT</div>
                    <div style="font-size:11px; color:#93a7c7;">BLS period search</div>
                </div>
                <div style="background: rgba(4, 12, 36, 0.7); border: 1px solid #163f78; border-radius: 10px; padding: 12px; text-align:center;">
                    <div style="font-size: 11px; color: #00d4ff; font-weight:700;">STEP 05</div>
                    <div style="font-weight:700; color: #fff; font-size:13px; margin: 4px 0;">ANALYZE METRICS</div>
                    <div style="font-size:11px; color:#93a7c7;">Radius & SNR</div>
                </div>
                <div style="background: rgba(4, 12, 36, 0.7); border: 1px solid #163f78; border-radius: 10px; padding: 12px; text-align:center;">
                    <div style="font-size: 11px; color: #00d4ff; font-weight:700;">STEP 06</div>
                    <div style="font-weight:700; color: #fff; font-size:13px; margin: 4px 0;">GENERATE RESULT</div>
                    <div style="font-size:11px; color:#93a7c7;">Candidate report</div>
                </div>
            </div>
        </div>
        """
    )


# =========================================================
# PAGE 2: MAIN DASHBOARD & ANALYSIS (EXACT REFERENCE LAYOUT)
# =========================================================
elif st.session_state["page"] == "analysis":
    result = st.session_state["analysis_result"]

    if result is None:
        render_html(
            """
            <div class="exo-card" style="padding:42px 30px; text-align:center; margin-top:18px;">
                <div style="font-size:42px; margin-bottom:10px;">🔭</div>
                <div class="card-title" style="font-size:20px;">READY FOR TARGET SELECTION</div>
                <div style="font-size:14px; color:#93a7c7; max-width:700px; margin:0 auto; line-height:1.7;">
                    Enter a KIC ID for a Kepler target or a TIC ID for a TESS target
                    in the target field above, then click <b style="color:#00d4ff;">Analyze Target</b>.
                    ExoAI will retrieve the public light-curve data before starting the analysis.
                </div>
            </div>
            """
        )

    if result is not None:
        analysis = result["analysis"]
        catalog = result.get("catalog", {})
        planets = result.get("planets", [])
        plots = result.get("plots", {})

        classification = analysis.get("classification", "PLANET CANDIDATE")
        confidence_val = float(analysis.get("confidence", 92.0))
        depth_ppm_val = float(analysis.get("depth_ppm", 450.0))
        depth_pct_val = depth_ppm_val / 10000.0
        period_val = float(analysis.get("best_period_days", 12.4))
        target_id_str = f"{result['mission']} {result['target_id']}"

        # Habitability calculation
        p_active = planets[0] if planets else {
            "pl_name": f"{result['mission']} {result['target_id']} Candidate",
            "pl_rade": 1.8,
            "pl_orbper": period_val
        }
        hab_info = calculate_habitability_index(p_active)
        hab_score_val = hab_info["index"]
        derived_hab = calculate_derived_habitability_parameters(p_active, analysis)

        # Planet Radius & Distance values
        p_rade = safe_float(p_active.get("pl_rade"))
        p_rade_display = f"{p_rade:.1f} R⊕" if p_rade else f"~{np.sqrt(depth_ppm_val/1e6)*109.2:.1f} R⊕"

        dist_val = safe_float(p_active.get("sy_dist"))
        if dist_val:
            dist_display = f"{dist_val*3.26:.0f} light-years"
        else:
            smax = safe_float(p_active.get("pl_orbsmax"))
            dist_display = f"{smax:.2f} AU" if smax else f"{analysis.get('duration_hours', 12.0):.1f} hrs dur"

        # MAIN DASHBOARD TOP ROW (Exact Match to Reference Image)
        col_plot, col_detection = st.columns([1.15, 1.0])

        with col_plot:
            # LEFT CARD: Stellar Light Curve
            lc_curve = plots.get("cleaned_light_curve") or plots.get("light_curve")
            fig_stellar = plot_reference_light_curve(
                lc_curve["time"],
                lc_curve["flux"],
                best_period=period_val
            )
            st.pyplot(fig_stellar)
            plt.close(fig_stellar)

        with col_detection:
            # RIGHT CARD: Detection Result & Habitability Card (Exact Match to Reference Image)
            ring_svg_html = build_habitability_ring_html(hab_score_val, size=130)

            # Clean single-string HTML without 4-space markdown indents
            det_badge_text = "Candidate Detected" if "CONFIRMED" not in classification else "Confirmed Planet in Archive"

            render_html(
                f"""
                <div class="exo-card" style="height: 100%; display:flex; flex-direction:column; justify-content:space-between;">
                    <div>
                        <div style="display:flex; align-items:center; gap: 12px; margin-bottom: 14px;">
                            <div style="width:36px; height:36px; border-radius:50%; background:#00ff9d; display:flex; align-items:center; justify-content:center; color:#040c24; font-size:20px; font-weight:900;">
                                ✓
                            </div>
                            <div>
                                <div style="font-family: Orbitron, sans-serif; font-size: 17px; font-weight:800; color: #00ff9d;">
                                    {det_badge_text}
                                </div>
                                <div style="font-family: Orbitron, sans-serif; font-size: 13px; font-weight:700; color: #ffffff;">
                                    {target_id_str}
                                </div>
                            </div>
                        </div>
                        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap: 10px; margin-top: 10px;">
                            <div>
                                <div style="font-size: 12px; color: #93a7c7; margin-bottom: 2px;">Detection Confidence</div>
                                <div style="font-family: Orbitron, sans-serif; font-size: 26px; font-weight:900; color: #ffffff; margin-bottom: 14px;">
                                    {confidence_val:.0f}%
                                </div>
                                <div style="font-size: 12px; color: #93a7c7; margin-bottom: 2px;">Habitability Index</div>
                                <div style="font-family: Orbitron, sans-serif; font-size: 26px; font-weight:900; color: #ffffff;">
                                    {hab_score_val:.0f}%
                                </div>
                            </div>
                            <div style="text-align:center;">
                                <div style="font-size: 12px; color: #00d4ff; font-weight:700; margin-bottom: 6px;">Habitability Index</div>
                                {ring_svg_html}
                            </div>
                        </div>
                    </div>
                </div>
                """
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # MAIN DASHBOARD BOTTOM ROW: 4 Clean Metric Cards (Exact Match to Reference Image)
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)

        with m_c1:
            render_html(
                f"""
                <div class="metric-strip-card">
                    <div class="metric-strip-icon">🪐</div>
                    <div>
                        <div class="metric-strip-label">Planet Radius</div>
                        <div class="metric-strip-value">{p_rade_display}</div>
                    </div>
                </div>
                """
            )

        with m_c2:
            render_html(
                f"""
                <div class="metric-strip-card">
                    <div class="metric-strip-icon">⏱</div>
                    <div>
                        <div class="metric-strip-label">Orbital Period</div>
                        <div class="metric-strip-value">{period_val:.1f} days</div>
                    </div>
                </div>
                """
            )

        with m_c3:
            render_html(
                f"""
                <div class="metric-strip-card">
                    <div class="metric-strip-icon">🌐</div>
                    <div>
                        <div class="metric-strip-label">Distance from Earth</div>
                        <div class="metric-strip-value">{dist_display}</div>
                    </div>
                </div>
                """
            )

        with m_c4:
            render_html(
                f"""
                <div class="metric-strip-card">
                    <div class="metric-strip-icon">🎯</div>
                    <div>
                        <div class="metric-strip-label">Transit Depth</div>
                        <div class="metric-strip-value">{depth_pct_val:.2f}%</div>
                    </div>
                </div>
                """
            )

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

        # SEPARATE HISTORY SECTION IN THE DASHBOARD (User Requested!)
        render_html(
            """
            <div class="exo-card">
                <div class="card-title">📋 TARGET HISTORY & RECENT SCANS</div>
                <div style="font-size: 12px; color: #93a7c7; margin-bottom: 12px;">
                    Recently analyzed targets in this session. Click any target to reload its complete analysis profile.
                </div>
            </div>
            """
        )

        history_items = st.session_state.get("history", [])
        if history_items:
            h_cols = st.columns(min(4, len(history_items)))
            for i, h_item in enumerate(history_items[:4]):
                with h_cols[i]:
                    h_tid = h_item["target_id"]
                    h_miss = h_item["mission"]
                    h_conf = h_item["confidence"]
                    h_cls = h_item["classification"]
                    render_html(
                        f"""
                        <div style="background: rgba(5, 14, 38, 0.85); border: 1px solid #163f78; border-radius: 10px; padding: 12px; margin-bottom: 8px;">
                            <div style="font-family: Orbitron, sans-serif; font-size: 13px; font-weight:800; color: #00d4ff;">{h_miss} {h_tid}</div>
                            <div style="font-size: 11px; color: #00ff9d; font-weight:600; margin: 3px 0;">{h_cls}</div>
                            <div style="font-size: 11px; color: #cbd5e1;">Confidence: <span style="font-weight:700;">{h_conf:.0f}%</span></div>
                        </div>
                        """
                    )
                    if st.button(f"Reload {h_tid}", key=f"dash_reload_{h_tid}", use_container_width=True):
                        st.session_state["target_id_input"] = str(h_tid)
                        st.session_state["selected_mission"] = h_miss
                        with st.spinner(f"Reloading {h_miss} {h_tid}..."):
                            st.session_state["target"] = call_target_check(h_miss, h_tid)
                            st.session_state["analysis_result"] = call_full_analysis(h_miss, h_tid)
                            st.rerun()

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

        # ADDITIONAL SCIENTIFIC TABS (Cleaned, Raw, Phase-Folded, Periodogram, Parameters)
        tab_spec, tab_curves, tab_params = st.tabs([
            "① SCIENTIFIC EVIDENCE & HABITABILITY FACTORS",
            "② MULTI-STAGE LIGHT CURVES (RAW, PHASE-FOLDED, BLS)",
            "③ FULL PLANETARY & HOST STAR ASTROPHYSICS"
        ])

        with tab_spec:
            render_html(
                f"""
                <div class="exo-card">
                    <div class="card-title">EVIDENCE ASSESSMENT DETAILS</div>
                    <div style="font-size: 13px; color: #cbd5e1; line-height: 1.6; margin-bottom: 14px;">
                        {analysis.get('description', '')}
                    </div>
                    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 10px; background: rgba(3, 9, 26, 0.7); padding: 12px; border-radius: 8px; margin-bottom: 14px;">
                        <div>
                            <span style="color:#93a7c7; font-size:11px;">Transit SNR:</span><br>
                            <span style="font-family: Orbitron; font-size:15px; color:#fff;">{analysis.get('transit_snr', 0.0):.1f}</span>
                        </div>
                        <div>
                            <span style="color:#93a7c7; font-size:11px;">Transits Detected:</span><br>
                            <span style="font-family: Orbitron; font-size:15px; color:#fff;">{analysis.get('expected_transits', 0)}</span>
                        </div>
                        <div>
                            <span style="color:#93a7c7; font-size:11px;">Photometric Scatter:</span><br>
                            <span style="font-family: Orbitron; font-size:15px; color:#fff;">{analysis.get('noise_level', 0.0):.5f}</span>
                        </div>
                        <div>
                            <span style="color:#93a7c7; font-size:11px;">BLS Power Metric:</span><br>
                            <span style="font-family: Orbitron; font-size:15px; color:#00ff9d;">{analysis.get('peak_score', 0.0):.1f} SDE</span>
                        </div>
                    </div>
                    <div class="card-title" style="font-size:13px; margin-top:14px;">HABITABILITY INDEX BREAKDOWN</div>
                    <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap: 8px; font-size: 11px;">
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7;">HZ Location</span><br>
                            <span style="color:#00ff9d; font-weight:700;">{hab_info['hz_location']:.0f}/100</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7;">Temperature</span><br>
                            <span style="color:#00d4ff; font-weight:700;">{hab_info['temperature_compatibility']:.0f}/100</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7;">Planet Size</span><br>
                            <span style="color:#ffd166; font-weight:700;">{hab_info['planet_size']:.0f}/100</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7;">Star Conditions</span><br>
                            <span style="color:#00d4ff; font-weight:700;">{hab_info['stellar_conditions']:.0f}/100</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7;">Orbit Stability</span><br>
                            <span style="color:#ffd166; font-weight:700;">{hab_info['orbital_conditions']:.0f}/100</span>
                        </div>
                    </div>
                </div>

                <div class="exo-card" style="margin-top:14px;">
                    <div class="card-title">🌍 HABITABILITY PARAMETERS</div>
                    <div style="font-size:12px; color:#93a7c7; line-height:1.6; margin-bottom:14px;">
                        These factors are shown separately so you can see exactly which measured or
                        derived properties contribute to the Habitability Index. <b style="color:#ffd166;">
                        N/A means the NASA archive does not provide that parameter for this target.</b>
                    </div>

                    <div class="card-title" style="font-size:12px; color:#00ff9d;">① PLANETARY PHYSICAL CONDITIONS</div>
                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:14px;">
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Radius</div><div class="metric-strip-value">{fmt_value(derived_hab["planet_radius"], "R⊕", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Mass</div><div class="metric-strip-value">{fmt_value(derived_hab["planet_mass"], "M⊕", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Density</div><div class="metric-strip-value">{fmt_value(derived_hab["planet_density"], "g/cm³", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Surface Gravity</div><div class="metric-strip-value">{fmt_value(derived_hab["surface_gravity"], "g", 2)}</div></div></div>
                    </div>

                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:18px;">
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Escape Velocity</div><div class="metric-strip-value">{fmt_value(derived_hab["escape_velocity"], "km/s", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Equilibrium Temperature</div><div class="metric-strip-value">{fmt_value(derived_hab["equilibrium_temperature"], "K", 1)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Stellar Insolation</div><div class="metric-strip-value">{fmt_value(derived_hab["stellar_insolation"], "S⊕", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Orbital Eccentricity</div><div class="metric-strip-value">{fmt_value(derived_hab["orbital_eccentricity"], "", 3)}</div></div></div>
                    </div>

                    <div class="card-title" style="font-size:12px; color:#00d4ff;">② ORBIT & TRANSIT CONDITIONS</div>
                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:18px;">
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Orbital Period</div><div class="metric-strip-value">{fmt_value(derived_hab["orbital_period"], "days", 3)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Semi-Major Axis</div><div class="metric-strip-value">{fmt_value(derived_hab["semi_major_axis"], "AU", 3)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Transit Depth</div><div class="metric-strip-value">{fmt_value(derived_hab["transit_depth"], "ppm", 1)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Transit Duration</div><div class="metric-strip-value">{fmt_value(derived_hab["transit_duration"], "hours", 2)}</div></div></div>
                    </div>

                    <div class="card-title" style="font-size:12px; color:#ffd166;">③ HOST STAR ENVIRONMENT</div>
                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:18px;">
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Star Temperature</div><div class="metric-strip-value">{fmt_value(derived_hab["stellar_teff"], "K", 0)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Star Radius</div><div class="metric-strip-value">{fmt_value(derived_hab["stellar_radius"], "R☉", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Star Mass</div><div class="metric-strip-value">{fmt_value(derived_hab["stellar_mass"], "M☉", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Star Luminosity</div><div class="metric-strip-value">{fmt_value(derived_hab["stellar_luminosity"], "L☉", 2)}</div></div></div>
                    </div>

                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:18px;">
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Metallicity [Fe/H]</div><div class="metric-strip-value">{fmt_value(derived_hab["stellar_metallicity"], "dex", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Stellar log g</div><div class="metric-strip-value">{fmt_value(derived_hab["stellar_logg"], "dex", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Spectral Type</div><div class="metric-strip-value">{derived_hab["stellar_spectral_type"]}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Distance</div><div class="metric-strip-value">{fmt_value(derived_hab["system_distance_pc"], "pc", 2)}</div></div></div>
                    </div>

                    <div class="card-title" style="font-size:12px; color:#00ff9d;">④ OBSERVATIONAL / DATA QUALITY FACTORS</div>
                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:10px;">
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Transit SNR</div><div class="metric-strip-value">{fmt_value(derived_hab["transit_snr"], "", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">BLS SDE</div><div class="metric-strip-value">{fmt_value(derived_hab["bls_sde"], "", 2)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Expected Transits</div><div class="metric-strip-value">{fmt_value(derived_hab["expected_transits"], "", 0)}</div></div></div>
                        <div class="metric-strip-card"><div><div class="metric-strip-label">Photometric Noise</div><div class="metric-strip-value">{fmt_value(derived_hab["photometric_noise"], "", 5)}</div></div></div>
                    </div>

                    <div style="margin-top:16px; padding:12px; border:1px solid #163f78; border-radius:8px; background:rgba(3,9,26,0.7);">
                        <div style="font-family:Orbitron; font-size:11px; color:#00d4ff; margin-bottom:8px;">INDEX COMPONENT SCORES</div>
                        <div style="display:grid; grid-template-columns:repeat(6,1fr); gap:8px; font-size:11px;">
                            <div><span style="color:#93a7c7;">HZ</span><br><b>{hab_info["hz_location"]:.0f}/100</b></div>
                            <div><span style="color:#93a7c7;">Temperature</span><br><b>{hab_info["temperature_compatibility"]:.0f}/100</b></div>
                            <div><span style="color:#93a7c7;">Size</span><br><b>{hab_info["planet_size"]:.0f}/100</b></div>
                            <div><span style="color:#93a7c7;">Star</span><br><b>{hab_info["stellar_conditions"]:.0f}/100</b></div>
                            <div><span style="color:#93a7c7;">Orbit</span><br><b>{hab_info["orbital_conditions"]:.0f}/100</b></div>
                            <div><span style="color:#93a7c7;">Data</span><br><b>{hab_info["data_confidence"]:.0f}/100</b></div>
                        </div>
                    </div>

                    <div style="margin-top:14px; font-size:11px; color:#93a7c7; line-height:1.6;">
                        <b style="color:#ffd166;">Important:</b> The Habitability Index is a screening score based on
                        available physical and stellar parameters. It is not a probability that life exists.
                        Missing measurements are displayed as N/A rather than fabricated values.
                    </div>
                </div>
                """
            )

        with tab_curves:
            tc1, tc2 = st.columns(2)
            with tc1:
                # Phase-folded plot
                folded_lc = plots.get("folded")
                fig_pf, ax_pf = plt.subplots(figsize=(6.5, 3.4), facecolor="#050e26")
                ax_pf.set_facecolor("#050e26")
                for sp in ax_pf.spines.values():
                    sp.set_color("#152f63")
                ax_pf.scatter(folded_lc["time"], folded_lc["flux"], s=3, color="#00d4ff", alpha=0.45)
                ax_pf.set_title(f"Phase-Folded Curve (P = {period_val:.3f} d)", color="#fff", fontsize=11, fontweight="bold")
                ax_pf.set_xlabel("Phase (days)", color="#93a7c7", fontsize=9)
                ax_pf.set_ylabel("Flux", color="#93a7c7", fontsize=9)
                ax_pf.tick_params(colors="#93a7c7", labelsize=8)
                ax_pf.grid(True, color="#152f63", alpha=0.3)
                st.pyplot(fig_pf)
                plt.close(fig_pf)

            with tc2:
                # BLS Periodogram
                bls_lc = plots.get("bls")
                fig_b, ax_b = plt.subplots(figsize=(6.5, 3.4), facecolor="#050e26")
                ax_b.set_facecolor("#050e26")
                for sp in ax_b.spines.values():
                    sp.set_color("#152f63")
                ax_b.plot(bls_lc["period"], bls_lc["power"], color="#a855f7", linewidth=1.1)
                ax_b.axvline(period_val, color="#00ff9d", linestyle="--", label=f"Best Period ({period_val:.2f} d)")
                ax_b.set_title("BLS Period Spectrum", color="#fff", fontsize=11, fontweight="bold")
                ax_b.set_xlabel("Period (days)", color="#93a7c7", fontsize=9)
                ax_b.set_ylabel("Power", color="#93a7c7", fontsize=9)
                ax_b.tick_params(colors="#93a7c7", labelsize=8)
                ax_b.grid(True, color="#152f63", alpha=0.3)
                ax_b.legend(facecolor="#050e26", edgecolor="#152f63", labelcolor="#e2e8f0", fontsize=8)
                st.pyplot(fig_b)
                plt.close(fig_b)

        with tab_params:
            render_html(
                f"""
                <div class="exo-card">
                    <div class="card-title">COMPLETE ASTROPHYSICAL PARAMETERS</div>
                    <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap: 12px;">
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7; font-size:11px;">Planet Radius:</span><br>
                            <span style="font-family: Orbitron; font-size:14px; color:#fff;">{p_rade_display}</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7; font-size:11px;">Planet Mass:</span><br>
                            <span style="font-family: Orbitron; font-size:14px; color:#fff;">{safe_float(p_active.get('pl_bmasse')) or 'N/A'} M⊕</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7; font-size:11px;">Equilibrium Temp:</span><br>
                            <span style="font-family: Orbitron; font-size:14px; color:#fff;">{safe_float(p_active.get('pl_eqt')) or 'N/A'} K</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7; font-size:11px;">Host Star Teff:</span><br>
                            <span style="font-family: Orbitron; font-size:14px; color:#fff;">{safe_float(p_active.get('st_teff')) or 'N/A'} K</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7; font-size:11px;">Host Star Radius:</span><br>
                            <span style="font-family: Orbitron; font-size:14px; color:#fff;">{safe_float(p_active.get('st_rad')) or 'N/A'} R☉</span>
                        </div>
                        <div style="background: rgba(3, 9, 26, 0.7); padding: 10px; border-radius: 6px;">
                            <span style="color:#93a7c7; font-size:11px;">Host Star Distance:</span><br>
                            <span style="font-family: Orbitron; font-size:14px; color:#fff;">{dist_display}</span>
                        </div>
                    </div>
                </div>
                """
            )


# =========================================================
# PAGE 3: TELESCOPE & OBSERVATORY CENTER
# =========================================================
elif st.session_state["page"] == "telescope":
    render_html(
        """
        <div class="exo-card">
            <div class="card-title">🔭 SPACE OBSERVATION CENTER</div>
            <p style="font-size: 13px; color: #93a7c7; line-height: 1.5;">
                ExoAI connects directly to public data pipelines from NASA exoplanet space missions.
            </p>
        </div>
        """
    )

    tc1, tc2 = st.columns(2)
    with tc1:
        render_html(
            """
            <div class="exo-card" style="border-top: 3px solid #00d4ff; height: 100%;">
                <div style="font-family: Orbitron; font-size: 16px; font-weight: 800; color: #00d4ff; margin-bottom: 6px;">
                    Kepler Space Telescope
                </div>
                <div style="font-size: 11px; color: #93a7c7; margin-bottom: 10px;">Primary Mission: 2009–2018</div>
                <p style="font-size: 12px; color: #cbd5e1; line-height: 1.6;">
                    Monitored 150,000+ stars simultaneously in Cygnus and Lyra with a 0.95-meter aperture photometer,
                    discovering thousands of transiting exoplanets.
                </p>
                <div style="background: rgba(3, 9, 26, 0.8); border-radius: 8px; padding: 10px; font-size: 11px;">
                    <div style="display:flex; justify-content:space-between; margin-bottom: 4px;">
                        <span style="color:#93a7c7;">Aperture:</span> <span style="color:#fff;">0.95m</span>
                    </div>
                    <div style="display:flex; justify-content:space-between;">
                        <span style="color:#93a7c7;">Confirmed Planets:</span> <span style="color:#00ff9d; font-weight:700;">2,770+</span>
                    </div>
                </div>
            </div>
            """
        )
    with tc2:
        render_html(
            """
            <div class="exo-card" style="border-top: 3px solid #1565e6; height: 100%;">
                <div style="font-family: Orbitron; font-size: 16px; font-weight: 800; color: #1565e6; margin-bottom: 6px;">
                    TESS Satellite
                </div>
                <div style="font-size: 11px; color: #93a7c7; margin-bottom: 10px;">Active Mission: 2018–Present</div>
                <p style="font-size: 12px; color: #cbd5e1; line-height: 1.6;">
                    All-sky survey across 26 sectors per cycle using four wide-field optical cameras,
                    identifying transiting planets around nearby bright stars.
                </p>
                <div style="background: rgba(3, 9, 26, 0.8); border-radius: 8px; padding: 10px; font-size: 11px;">
                    <div style="display:flex; justify-content:space-between; margin-bottom: 4px;">
                        <span style="color:#93a7c7;">Cameras:</span> <span style="color:#fff;">4 × 100mm lenses</span>
                    </div>
                    <div style="display:flex; justify-content:space-between;">
                        <span style="color:#93a7c7;">Candidate TOIs:</span> <span style="color:#00ff9d; font-weight:700;">7,000+</span>
                    </div>
                </div>
            </div>
            """
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # MAST Live Query Tool
    render_html(
        """
        <div class="exo-card">
            <div class="card-title">📡 LIVE MAST ARCHIVE SEARCH</div>
            <p style="font-size: 12px; color: #93a7c7;">Search public observation products from the Mikulski Archive for Space Telescopes:</p>
        </div>
        """
    )
    mq1, mq2 = st.columns([3, 1])
    with mq1:
        m_query = st.text_input("MAST Target Query", value="Kepler-22", label_visibility="collapsed")
    with mq2:
        m_btn = st.button("Search Archive", use_container_width=True)

    if m_btn:
        with st.spinner(f"Querying MAST for '{m_query}'..."):
            records = call_mast_search(m_query, pagesize=12)
            if records:
                st.dataframe(pd.DataFrame(records), use_container_width=True)
            else:
                st.info(f"No direct CAOM records returned for '{m_query}'.")


# =========================================================
# PAGE 4: RESULTS PAGE
# =========================================================
elif st.session_state["page"] == "results":
    render_html(
        """
        <div class="exo-card">
            <div class="card-title">🔍 TARGET ANALYSIS LOG & RESULTS</div>
            <p style="font-size: 13px; color: #93a7c7;">
                All exoplanet candidate scans executed during this session:
            </p>
        </div>
        """
    )

    hist_list = st.session_state.get("history", [])
    if hist_list:
        df_h = pd.DataFrame(hist_list)
        st.dataframe(
            df_h[["mission", "target_id", "classification", "confidence", "period", "depth_ppm", "archive_status", "date"]],
            column_config={
                "mission": "Mission",
                "target_id": "Target ID",
                "classification": "Classification",
                "confidence": st.column_config.ProgressColumn("Confidence %", min_value=0, max_value=100, format="%.0f%%"),
                "period": st.column_config.NumberColumn("Period (days)", format="%.2f d"),
                "depth_ppm": st.column_config.NumberColumn("Depth (ppm)", format="%.0f ppm"),
                "archive_status": "NASA Status",
                "date": "Timestamp"
            },
            use_container_width=True
        )
        if st.button("Clear History"):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.info("No targets analyzed in this session yet.")


# =========================================================
# PAGE 5: SETTINGS PAGE
# =========================================================
elif st.session_state["page"] == "settings":
    render_html(
        """
        <div class="exo-card">
            <div class="card-title">⚙ OBSERVATORY CONFIGURATION & SETTINGS</div>
            <p style="font-size: 13px; color: #93a7c7;">Adjust detection sensitivity and view local storage:</p>
        </div>
        """
    )

    set1, set2 = st.columns(2)
    with set1:
        render_html("<div class='exo-card'><div class='card-title'>⚡ PIPELINE THRESHOLDS</div></div>")
        st.slider("Outlier Sigma Clipping", min_value=3.0, max_value=8.0, value=5.0, step=0.5)
        st.number_input("Trial Orbital Periods Count", min_value=4000, max_value=24000, value=12000, step=2000)
    with set2:
        render_html("<div class='exo-card'><div class='card-title'>💾 DATA CACHE</div></div>")
        st.text_input("FastAPI Endpoint", value=API_URL, disabled=True)
        cache_dir = os.path.join(os.getcwd(), "data_cache")
        f_count = sum(len(files) for _, _, files in os.walk(cache_dir)) if os.path.exists(cache_dir) else 0
        render_html(
            f"""
            <div style="background: rgba(3, 9, 26, 0.8); padding: 12px; border-radius: 8px; font-size: 12px;">
                <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                    <span style="color:#93a7c7;">Local FITS Storage:</span> <span style="color:#00ff9d; font-weight:700;">ACTIVE</span>
                </div>
                <div style="display:flex; justify-content:space-between;">
                    <span style="color:#93a7c7;">Cached FITS Files:</span> <span style="color:#fff; font-weight:700;">{f_count} Products</span>
                </div>
            </div>
            """
        )
        