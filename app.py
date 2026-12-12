from datetime import datetime
import streamlit as st
import pandas as pd
from database import (
    NEQS_LIMITS,
    TREATMENT_STAGES,
    INDUSTRY_PRESETS,
    ADSORBENT_MEDIA,
    save_audit,
    fetch_audits,
    clear_audits,
    clamp_ph,
    clamp_non_negative,
)
from engine import (
    run_treatment_simulation,
    run_validation_benchmarks,
    compute_validation_metrics,
    optimize_treatment_plan,
    run_sorbent_sensitivity,
)
from visuals import (
    render_3d_treatment_plant,
    render_stage_profile_chart,
    render_ph_selectivity_curves,
    render_langmuir_curves,
    render_sensitivity_chart,
    render_farm_to_food_sankey,
    render_validation_comparison_chart,
)

st.set_page_config(
    page_title="CleanFlow Pakistan — Heavy Metal Effluent Design Simulator",
    page_icon="💧",
    layout="wide",
)

DISCLAIMER_TEXT = "Model-based estimate using literature parameters. Not yet lab-verified."
NEQS_RULE_TEXT = (
    "NEQS Decision Rule: COMPLIANT (Green) if all metals ≤ 90% of NEQS limit (>10% safety margin); "
    "MARGINAL (Yellow) if the worst metal is within 10% of its limit (90%–100%); "
    "NON-COMPLIANT (Red) if any metal > 100% of its limit."
)

# High-contrast executive KPI cards compatible with both Dark & Light Streamlit themes
st.markdown(
    """
    <style>
    .kpi-card {
        background: linear-gradient(145deg, #0f172a, #1e293b);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.18);
    }
    .kpi-title {
        color: #94a3b8;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        margin-bottom: 4px;
    }
    .kpi-value {
        color: #f8fafc;
        font-size: 22px;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 5px;
    }
    .kpi-sub {
        color: #34d399;
        font-size: 12.5px;
        font-weight: 500;
    }
    .kpi-sub-warn {
        color: #fbbf24;
        font-size: 12.5px;
        font-weight: 500;
    }
    .kpi-sub-red {
        color: #f87171;
        font-size: 12.5px;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_defaults() -> None:
    """Initialize sidebar st.session_state keys safely on first load."""
    default_sector = list(INDUSTRY_PRESETS.keys())[0]
    default_preset = INDUSTRY_PRESETS[default_sector]

    defaults = {
        "sidebar_sector": default_sector,
        "sidebar_flow": float(default_preset["flow_m3_day"]),
        "sidebar_raw_ph": float(default_preset["pH"]),
        "sidebar_use_precip": True,
        "sidebar_use_ads": True,
        "sidebar_use_mem": False,
        "sidebar_adsorbent": ADSORBENT_MEDIA["Material"].tolist()[0],
        "sidebar_target_ph": 8.6,
        "sidebar_dose": 2.5,
        "optimizer_applied_msg": "",
    }
    for m in NEQS_LIMITS.keys():
        defaults[f"sidebar_metal_{m}"] = float(default_preset[m])

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def on_sector_change() -> None:
    """Sync flow, raw pH, and inlet heavy metal concentrations when switching industrial presets."""
    sec = st.session_state.get("sidebar_sector", list(INDUSTRY_PRESETS.keys())[0])
    preset_data = INDUSTRY_PRESETS.get(sec, INDUSTRY_PRESETS[list(INDUSTRY_PRESETS.keys())[0]])
    st.session_state["sidebar_flow"] = float(preset_data["flow_m3_day"])
    st.session_state["sidebar_raw_ph"] = float(preset_data["pH"])
    for m in NEQS_LIMITS.keys():
        st.session_state[f"sidebar_metal_{m}"] = float(preset_data[m])
    st.session_state["optimizer_applied_msg"] = ""


def apply_optimizer_to_sidebar(opt_plan: dict) -> None:
    """Callback to apply recommended optimizer settings directly to sidebar st.session_state controls."""
    st.session_state["sidebar_use_precip"] = bool(opt_plan.get("use_precipitation", True))
    st.session_state["sidebar_use_ads"] = bool(opt_plan.get("use_adsorption", True))
    st.session_state["sidebar_use_mem"] = bool(opt_plan.get("use_membrane", False))
    st.session_state["sidebar_adsorbent"] = str(opt_plan.get("adsorbent", ADSORBENT_MEDIA["Material"].tolist()[0]))
    st.session_state["sidebar_target_ph"] = clamp_ph(opt_plan.get("target_ph", 8.8), default=8.8)
    st.session_state["sidebar_dose"] = max(0.5, min(10.0, float(opt_plan.get("dose_g_l", 2.5))))
    mem_state = "ON" if opt_plan.get("use_membrane") else "OFF"
    st.session_state["optimizer_applied_msg"] = (
        f"Applied to sidebar: Operating pH {opt_plan['target_ph']:.1f} | "
        f"{opt_plan['adsorbent']} @ {opt_plan['dose_g_l']:.1f} g/L | Membrane {mem_state}"
    )


def render_kpi_card(
    title: str, value: str, subtitle: str, tone: str = "green", tooltip: str = ""
) -> None:
    sub_class = "kpi-sub" if tone == "green" else ("kpi-sub-warn" if tone == "warn" else "kpi-sub-red")
    safe_tip = tooltip.replace('"', "&quot;")
    st.markdown(
        f"""
        <div class="kpi-card" title="{safe_tip}">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="{sub_class}">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tab_disclaimer() -> None:
    """Display consistent model-estimate disclaimer at the bottom of every tab."""
    st.markdown("---")
    st.caption(f"⚠️ *{DISCLAIMER_TEXT}*")
 
# --- START OF PART 2 ---

def build_html_report(
    industry: str,
    flow_m3_day: float,
    raw_ph: float,
    target_ph: float,
    adsorbent_name: str,
    dose_g_l: float,
    use_precip: bool,
    use_ads: bool,
    use_mem: bool,
    sim: dict,
) -> str:
    """Generate a printable, regulator-ready HTML Design Simulator & NEQS compliance report."""
    report_date = datetime.now().strftime("%Y-%m-%d %H:%M")
    active_stages = [TREATMENT_STAGES[0]]
    if use_precip:
        active_stages.append(f"{TREATMENT_STAGES[1]} (Operating pH {target_ph:.1f})")
    if use_ads:
        active_stages.append(f"{TREATMENT_STAGES[2]} ({adsorbent_name} @ {dose_g_l:.1f} g/L)")
    if use_mem:
        active_stages.append(f"{TREATMENT_STAGES[3]} (NF/RO)")
    train_summary = " → ".join(active_stages)

    table_html = sim["compliance_df"].to_html(index=False, border=1)
    tank_mat = sim["tank_material_rec"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CleanFlow Pakistan — Design Simulator Compliance Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 28px; color: #111827; line-height: 1.45; }}
  h1 {{ color: #065f46; border-bottom: 2px solid #10b981; padding-bottom: 6px; margin-bottom: 6px; }}
  h2 {{ color: #1f2937; margin-top: 20px; font-size: 16px; }}
  .meta {{ background: #f3f4f6; padding: 10px 14px; border-radius: 6px; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12.5px; }}
  th {{ background: #065f46; color: #ffffff; padding: 7px; text-align: left; }}
  td {{ padding: 6px 7px; border: 1px solid #d1d5db; }}
  ul {{ font-size: 13px; }}
  .disclaimer {{ margin-top: 22px; background: #fef3c7; border-left: 4px solid #d97706; padding: 10px 12px; font-size: 12px; color: #78350f; }}
</style>
</head>
<body>
  <h1>CleanFlow Pakistan — Industrial Effluent Design Simulator Report</h1>
  <div class="meta">
    <strong>Report Date:</strong> {report_date} | <strong>Selected Industrial Preset:</strong> {industry}<br>
    <strong>Wastewater Flow Rate:</strong> {flow_m3_day:.1f} m³/day |
    <strong>Raw pH:</strong> {raw_ph:.1f} → <strong>Operating pH:</strong> {target_ph:.1f}<br>
    <strong>4-Stage Treatment Train:</strong> {train_summary}<br>
    <strong>Recommended Corrosion-Safe Tank Lining:</strong> {tank_mat['material']} ({tank_mat['hazard']} — {tank_mat['reason']})
  </div>

  <h2>1. Pakistan EPA NEQS Compliance Summary (S.R.O. 549(I)/2000)</h2>
  <p>
    <strong>Overall Status:</strong> {sim['overall_status']} |
    <strong>Total Heavy Metal Removal:</strong> {sim['overall_removal']}% |
    <strong>Critical Parameter:</strong> {sim['worst_metal']} ({sim['worst_ratio']}× NEQS Limit)<br>
    <em>{NEQS_RULE_TEXT}</em>
  </p>
  {table_html}

  <h2>2. Preliminary CAPEX, OPEX, Circular Metal Recovery &amp; Sludge Stabilization</h2>
  <ul>
    <li><strong>Estimated Equipment &amp; Civil CAPEX:</strong> PKR {sim['capex_pkr']:,.0f} (PKR {sim['capex_million_pkr']} Million, scaled by flow rate &amp; tank lining)</li>
    <li><strong>Gross Daily / Monthly OPEX (26 working days/mo):</strong> PKR {sim['total_opex_pkr']:,.0f}/day (PKR {sim['cost_per_m3_pkr']}/m³) | PKR {sim['gross_monthly_opex_pkr']:,.0f}/month</li>
    <li><strong>Estimated Circular Hydrometallurgical Metal Recovery Offset:</strong> PKR {sim['monthly_metal_recovery_pkr']:,.0f}/month</li>
    <li><strong>Net Monthly Operating Cost (after recovery offset):</strong> PKR {sim['net_monthly_opex_pkr']:,.0f}/month</li>
    <li><strong>Hazardous Sludge Cement-Solidification (S/S) Note:</strong> {sim['sludge_kg_day']} kg/day raw metal hydroxide sludge is encapsulated with Portland cement (+30% mass) into {sim['stabilized_sludge_kg_day']} kg/day leach-resistant solid blocks prior to secure disposal.</li>
    <li><strong>Indicative Soil &amp; Crop Screening Index:</strong> {sim['soil_accum_mg_kg']} mg/kg projected soil load ({sim['agro_risk']})</li>
  </ul>

  <div class="disclaimer">
    <strong>Engineering Disclaimer:</strong> {DISCLAIMER_TEXT}
    Generated by CleanFlow Pakistan Design Simulator (IMME, University of the Punjab).
  </div>
</body>
</html>"""


init_session_defaults()

# --- SIDEBAR CONTROLS ---

st.sidebar.markdown("### 🏭 FACTORY & EFFLUENT INPUTS")
selected_sector = st.sidebar.selectbox(
    "Industrial Sector Preset",
    list(INDUSTRY_PRESETS.keys()),
    key="sidebar_sector",
    on_change=on_sector_change,
)
preset = INDUSTRY_PRESETS[selected_sector]

flow_m3_day = st.sidebar.slider(
    "Wastewater Flow Rate (m³/day)",
    min_value=20.0,
    max_value=5000.0,
    step=10.0,
    key="sidebar_flow",
)
raw_ph = st.sidebar.slider(
    "Raw Effluent pH",
    min_value=1.0,
    max_value=14.0,
    step=0.1,
    key="sidebar_raw_ph",
)

st.sidebar.markdown("*Inlet Heavy Metals (mg/L)*")
inlet_metals = {}
for metal_name, neqs_lim in NEQS_LIMITS.items():
    short_label = f"{metal_name} (NEQS: {neqs_lim})"
    val = st.sidebar.number_input(
        short_label,
        min_value=0.0,
        max_value=500.0,
        step=0.05,
        format="%.2f",
        key=f"sidebar_metal_{metal_name}",
    )
    inlet_metals[metal_name] = clamp_non_negative(val, upper=500.0)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🧪 4-STAGE TREATMENT TRAIN")
st.sidebar.caption(f"Stage 1: {TREATMENT_STAGES[0]} (Active)")
use_precip = st.sidebar.checkbox(f"Stage 2: {TREATMENT_STAGES[1]}", key="sidebar_use_precip")
use_ads = st.sidebar.checkbox(f"Stage 3: {TREATMENT_STAGES[2]}", key="sidebar_use_ads")
use_mem = st.sidebar.checkbox(f"Stage 4: {TREATMENT_STAGES[3]}", key="sidebar_use_mem")

adsorbent_choice = st.sidebar.selectbox(
    "Adsorbent Material",
    ADSORBENT_MEDIA["Material"].tolist(),
    key="sidebar_adsorbent",
)
adsorbent_row = ADSORBENT_MEDIA[ADSORBENT_MEDIA["Material"] == adsorbent_choice].iloc[0].to_dict()

target_ph = st.sidebar.slider(
    "Operating / Adjusted pH",
    min_value=1.0,
    max_value=14.0,
    step=0.1,
    key="sidebar_target_ph",
    help="Cr & Cu precipitate best around pH 8.3–8.8; Ni & Cd require pH 9.5–10.5.",
)
adsorbent_dose_g_l = st.sidebar.slider(
    "Adsorbent Dose (g/L)",
    min_value=0.5,
    max_value=10.0,
    step=0.1,
    key="sidebar_dose",
)

# Run crash-proof core simulation
try:
    sim = run_treatment_simulation(
        inlet_metals=inlet_metals,
        flow_m3_day=flow_m3_day,
        raw_ph=raw_ph,
        target_ph=target_ph,
        adsorbent_row=adsorbent_row,
        adsorbent_dose_g_l=adsorbent_dose_g_l,
        use_precipitation=use_precip,
        use_adsorption=use_ads,
        use_membrane=use_mem,
    )
except Exception as exc:
    st.error(f"Simulation input warning ({exc}). Reverting to safe baseline parameters.")
    sim = run_treatment_simulation(
        inlet_metals=INDUSTRY_PRESETS[selected_sector],
        flow_m3_day=180.0,
        raw_ph=7.0,
        target_ph=8.8,
        adsorbent_row=adsorbent_row,
        adsorbent_dose_g_l=2.5,
        use_precipitation=True,
        use_adsorption=True,
        use_membrane=False,
    )

# Optional future paywall toggle (OFF by default -> 100% free access at launch)
try:
    paywall_enabled = bool(st.secrets.get("ENABLE_PAYWALL", False))
    client_secret = str(st.secrets["CLIENT_SECRET"]) if "CLIENT_SECRET" in st.secrets else None
    admin_secret = str(st.secrets["ADMIN_SECRET"]) if "ADMIN_SECRET" in st.secrets else None
except Exception:
    paywall_enabled = False
    client_secret = None
    admin_secret = None
    
st.sidebar.markdown("---")
if paywall_enabled:
    st.sidebar.markdown("### 🔐 CLIENT LICENSE ACCESS")
    access_pin = st.sidebar.text_input("Client License PIN", type="password", placeholder="Enter PIN")
    is_paid_client = (access_pin == client_secret) or (access_pin == admin_secret)
else:
    is_paid_client = True

if is_paid_client:
    if st.sidebar.button("💾 Save Inspection to SQLite", width="stretch"):
        saved_ok = save_audit(
            industry=selected_sector,
            flow_m3_day=flow_m3_day,
            target_ph=target_ph,
            adsorbent=adsorbent_choice,
            membrane_enabled=use_mem,
            inlet_cr=inlet_metals["Chromium (Cr)"],
            outlet_cr=sim["stages"][TREATMENT_STAGES[3]]["Chromium (Cr)"],
            overall_removal_pct=sim["overall_removal"],
            daily_opex_pkr=sim["total_opex_pkr"],
            capex_pkr=sim["capex_pkr"],
            neqs_status=sim["overall_status"],
        )
        if saved_ok:
            st.sidebar.success("Inspection saved to cleanflow_pakistan.db")

    report_html = build_html_report(
        industry=selected_sector,
        flow_m3_day=flow_m3_day,
        raw_ph=raw_ph,
        target_ph=target_ph,
        adsorbent_name=adsorbent_choice,
        dose_g_l=adsorbent_dose_g_l,
        use_precip=use_precip,
        use_ads=use_ads,
        use_mem=use_mem,
        sim=sim,
    )
    st.sidebar.download_button(
        label="📄 Download Design Simulator Report",
        data=report_html,
        file_name="CleanFlow_Pakistan_Design_Simulator_Report.html",
        mime="text/html",
        width="stretch",
    )
else:
    st.sidebar.warning("🔒 Enter Client License PIN to unlock SQLite Saving & Report Download.")

st.sidebar.markdown("---")
st.sidebar.caption(f"ℹ️ {DISCLAIMER_TEXT}")
# --- HEADER & SECTOR CONTEXT ---
st.title("💧 CleanFlow Pakistan — Heavy Metal Effluent Design Simulator")
st.info(f"*Sector Context ({selected_sector}):* {preset['notes']}")

# --- 6 WIDE HIGH-CONTRAST KPI CARDS (2 CLEAN ROWS OF 3) ---
status_tone = "green" if sim["worst_ratio"] <= 0.90 else ("warn" if sim["worst_ratio"] <= 1.00 else "red")
risk_tone = "green" if sim["food_hazard_index"] < 0.75 else ("warn" if sim["food_hazard_index"] <= 1.10 else "red")

row1_c1, row1_c2, row1_c3 = st.columns(3)
with row1_c1:
    render_kpi_card(
        "Pakistan EPA NEQS Verdict ⓘ",
        sim["overall_status"],
        f"Peak: {sim['worst_metal']} ({sim['worst_ratio']}× NEQS Limit)",
        tone=status_tone,
        tooltip=NEQS_RULE_TEXT,
    )
with row1_c2:
    render_kpi_card(
        "Total Heavy Metal Removal",
        f"{sim['overall_removal']} %",
        f"Outlet Cr: {sim['stages'][TREATMENT_STAGES[3]]['Chromium (Cr)']:.3f} mg/L (NEQS: 1.0)",
        tone="green",
        tooltip="Combined multi-stage removal efficiency across all 5 tracked heavy metals.",
    )
with row1_c3:
    render_kpi_card(
        "Circular Metal Recovery (Est.)",
        f"PKR {sim['monthly_metal_recovery_pkr']:,.0f} / mo",
        f"Net Monthly OPEX (26 d): PKR {sim['net_monthly_opex_pkr']:,.0f}",
        tone="green",
        tooltip="Estimated hydrometallurgical recovery value from captured Cu, Ni, Cr, and Pb.",
    )

row2_c1, row2_c2, row2_c3 = st.columns(3)
with row2_c1:
    render_kpi_card(
        "Preliminary Plant CAPEX (Est.)",
        f"PKR {sim['capex_million_pkr']} Million",
        f"Total Equipment & Lining: PKR {sim['capex_pkr']:,.0f}",
        tone="green",
        tooltip="Scaled by wastewater flow rate, active stages, and corrosion-safe tank lining.",
    )
with row2_c2:
    render_kpi_card(
        "Daily OPEX & Sludge Stabilization",
        f"PKR {sim['total_opex_pkr']:,.0f} / day",
        f"PKR {sim['cost_per_m3_pkr']}/m³ | Stabilized Sludge: {sim['stabilized_sludge_kg_day']} kg/d",
        tone="warn",
        tooltip="Includes pH chemicals, adsorbent media, membrane energy, and cement S/S disposal.",
    )
with row2_c3:
    render_kpi_card(
        "Risk Screening (Indicative)",
        sim["agro_risk"].split(" (")[0],
        f"Screening Index: {sim['food_hazard_index']} | Soil Load: {sim['soil_accum_mg_kg']} mg/kg",
        tone=risk_tone,
        tooltip="Indicative screening only; actual uptake depends on soil pH, organic matter, and crop type.",
    )

# --- 5 NAVIGATION TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏭 3D Design Simulator & NEQS Check",
    "🧱 Adsorbent, CAPEX/OPEX & Sensitivity",
    "🌾 Risk Screening (Indicative)",
    "📋 Inspection Log, Equations & Sources",
    "✅ Validation Benchmarks",
])

# === TAB 1: 3D DESIGN SIMULATOR & NEQS COMPLIANCE ===
with tab1:
    step_map = {stage_label: idx + 1 for idx, stage_label in enumerate(TREATMENT_STAGES)}
    ctrl_col1, ctrl_col2 = st.columns([2.2, 1.0])
    with ctrl_col1:
        selected_step_label = st.select_slider(
            "Interactive 4-Stage Clarity Control (Step water tank-by-tank):",
            options=TREATMENT_STAGES,
            value=TREATMENT_STAGES[3],
        )
    active_step_num = step_map[selected_step_label]
    with ctrl_col2:
        st.metric(
            f"Total Metals @ {selected_step_label.split('. ')[1]}",
            f"{sim['stage_totals'][selected_step_label]:.3f} mg/L",
            f"Operating pH: {target_ph:.1f}",
        )

    c_left, c_right = st.columns([1.05, 1.0])
    with c_left:
        st.caption("3D 4-STAGE DESIGN SIMULATOR (ROTATABLE TANK TRAIN)")
        fig_3d = render_3d_treatment_plant(
            overall_removal=sim["overall_removal"],
            use_precip=use_precip,
            use_ads=use_ads,
            use_mem=use_mem,
            active_step=active_step_num,
        )
        st.plotly_chart(fig_3d, width="stretch", theme=None)
            

    with c_right:
        st.caption("4-STAGE PH-SELECTIVE REMOVAL PROFILE")
        fig_drop = render_stage_profile_chart(sim["stages"])
        st.plotly_chart(fig_drop, width="stretch", theme=None)
        

    st.subheader("Pakistan EPA NEQS Discharge Limit Checker (Red / Yellow / Green)")
    st.caption(f"ℹ️ {NEQS_RULE_TEXT}")
    st.dataframe(sim["compliance_df"], width="stretch", hide_index=True)

    if sim["worst_ratio"] > 0.90:
        st.error(
            f"*Action Needed ({sim['worst_metal']} is {sim['worst_ratio']}× NEQS Limit):* "
            f"Use the One-Click Engineering Auto-Optimizer below and click *Apply Recommended Settings to Sidebar*."
        )

    with st.expander(
        "✨ One-Click Engineering Auto-Optimizer (Find Cheapest Green NEQS Setup)",
        expanded=True,
    ):
        opt = optimize_treatment_plan(inlet_metals, flow_m3_day, raw_ph)
        mem_txt = "ON (Stage 4 Enabled)" if opt["use_membrane"] else "OFF (Stages 1–3 Only)"
        opt_col1, opt_col2 = st.columns([2.2, 1.0])
        with opt_col1:
            st.success(
                f"*Lowest-Cost Compliant Setup:* Set *Operating pH = {opt['target_ph']:.1f}*, "
                f"*{opt['adsorbent']}* at *{opt['dose_g_l']:.1f} g/L, and **Membrane Polishing = {mem_txt}* → "
                f"Achieves *{opt['overall_removal']}% removal* (*{opt['overall_status']}*, peak {opt['worst_ratio']}× NEQS) "
                f"at *PKR {opt['daily_opex_pkr']:,.0f}/day*."
            )
        with opt_col2:
            st.button(
                "✅ Apply Recommended Settings to Sidebar",
                on_click=apply_optimizer_to_sidebar,
                args=(opt,),
                width="stretch",
                type="primary",
            )
        if st.session_state.get("optimizer_applied_msg"):
            st.info(st.session_state["optimizer_applied_msg"])

    st.markdown("---")
    bot_left, bot_right = st.columns([1.15, 1.0])
    with bot_left:
        st.subheader("Hydroxide Precipitation Window (pH 3–11)")
        st.plotly_chart(render_ph_selectivity_curves(target_ph), width="stretch", theme=None)
        

    with bot_right:
        st.subheader("Corrosion-Safe Reactor Lining & Metal Recovery")
        t_mat = sim["tank_material_rec"]
        st.info(
            f"*Recommended Tank Lining:* {t_mat['material']}\n\n"
            f"* *Corrosion Risk:* {t_mat['hazard']}\n"
            f"* *Metallurgical Basis:* {t_mat['reason']}\n"
            f"* *Estimated Service Life:* {t_mat['service_life']}"
        )
        st.markdown("*Estimated Circular Metal Recovery from Sludge (26 Days/Mo)*")
        st.dataframe(sim["recoverable_metals_df"], width="stretch", hide_index=True)

    render_tab_disclaimer()

# === TAB 2: ADSORBENT, CAPEX/OPEX & SENSITIVITY ===
with tab2:
    st.subheader("Preliminary Plant CAPEX, Circular Recovery & Net Monthly OPEX")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Preliminary Plant CAPEX", f"PKR {sim['capex_million_pkr']}M", f"PKR {sim['capex_pkr']:,.0f} total")
    e2.metric("Gross Monthly OPEX (26 d)", f"PKR {sim['gross_monthly_opex_pkr']:,.0f}", f"PKR {sim['total_opex_pkr']:,.0f}/day")
    e3.metric("Circular Metal Recovery", f"PKR {sim['monthly_metal_recovery_pkr']:,.0f}/mo", "Est. Cu/Ni/Cr/Pb offset")
    e4.metric("Net Monthly Operating Cost", f"PKR {sim['net_monthly_opex_pkr']:,.0f}/mo", "Gross OPEX − Recovery")

    st.markdown("---")
    m_left, m_right = st.columns([1.15, 1.0])
    with m_left:
        st.subheader("Langmuir Adsorption Isotherm Comparison")
        st.plotly_chart(render_langmuir_curves(ADSORBENT_MEDIA), width="stretch", theme=None)
                  
    with m_right:
        st.subheader("Daily OPEX Cost Breakdown (PKR/day)")
        econ_df = pd.DataFrame({
            "Cost Component": [
                "Chemical pH Conditioning (Lime/Caustic)",
                f"Adsorbent Media ({adsorbent_choice})",
                "Membrane Polishing (NF/RO Energy & Cleaning)",
                "Hazardous Sludge Cement Stabilization (S/S)",
            ],
            "Daily Cost (PKR/day)": [
                sim["chemical_cost_pkr"],
                sim["adsorbent_cost_pkr"],
                sim["membrane_cost_pkr"],
                sim["sludge_stabilization_pkr"],
            ],
        })
        st.dataframe(econ_df, width="stretch", hide_index=True)
        st.caption(
            f"Raw Metal Sludge: *{sim['sludge_kg_day']} kg/day* → "
            f"Cement-Stabilized Solid Waste (+30%): *{sim['stabilized_sludge_kg_day']} kg/day*."
        )

    st.markdown("---")
    st.subheader("±20% Sorbent Capacity (q_max) Uncertainty Analysis")
    sens_df = run_sorbent_sensitivity(
        inlet_metals=inlet_metals,
        flow_m3_day=flow_m3_day,
        raw_ph=raw_ph,
        target_ph=target_ph,
        adsorbent_row=adsorbent_row,
        adsorbent_dose_g_l=adsorbent_dose_g_l,
        use_precipitation=use_precip,
        use_adsorption=use_ads,
        use_membrane=use_mem,
    )
    s_left, s_right = st.columns([1.05, 1.15])
    with s_left:
        st.plotly_chart(render_sensitivity_chart(sens_df), width="stretch", theme=None)
        
    with s_right:
        st.dataframe(sens_df, width="stretch", hide_index=True)
        st.caption(
            "Shows removal efficiency at fixed sorbent dose alongside dose-compensated daily OPEX when "
            "literature sorbent capacity (q_max) varies by ±20%."
        )

    st.markdown("*Candidate Adsorbent Media Database (Literature-Derived Estimates)*")
    st.dataframe(ADSORBENT_MEDIA, width="stretch", hide_index=True)
    render_tab_disclaimer()

# === TAB 3: RISK SCREENING (INDICATIVE) ===
with tab3:
    st.subheader("Risk Screening (Indicative): Drain → Soil → Crop Pathway")
    st.warning(
        "*Indicative Screening Note:* Soil accumulation and crop uptake values below are preliminary screening indicators. "
        "Actual heavy metal accumulation in agricultural soil and transfer into crops depend strongly on *soil pH*, "
        "*organic matter content, **cation exchange capacity (CEC), **irrigation frequency, and **crop species/cultivar*."
    )
    f1, f2, f3 = st.columns(3)
    f1.metric("Indicative Soil Metal Load", f"{sim['soil_accum_mg_kg']} mg/kg", "Screening index only")
    f2.metric("Indicative Crop Uptake Index", f"{sim['crop_uptake_mg_kg']} mg/kg", "Varies by soil pH & crop type")
    f3.metric("Indicative Screening Verdict", sim["agro_risk"].split(" (")[0], sim["agro_risk"])

    total_in_sum = sum(sim["stages"][TREATMENT_STAGES[0]].values())
    total_out_sum = sum(sim["stages"][TREATMENT_STAGES[3]].values())
    st.plotly_chart(
        render_farm_to_food_sankey(
            total_in=total_in_sum,
            total_out=total_out_sum,
            soil_mg_kg=sim["soil_accum_mg_kg"],
            crop_mg_kg=sim["crop_uptake_mg_kg"],
        ),
        width="stretch",
        theme=None,
    )
    render_tab_disclaimer()

# === TAB 4: INSPECTION LOG, EQUATIONS & SOURCES ===
with tab4:
    st.subheader("Saved Factory Compliance Audits (SQLite Database)")
    audits_df = fetch_audits(limit=25)
    if audits_df.empty:
        st.info("Click *Save Inspection to SQLite* in the sidebar to record factory evaluations.")
    else:
        st.dataframe(audits_df, width="stretch", hide_index=True)
        with st.expander("🔒 Team Admin Controls"):
            admin_pin_input = st.text_input("Team Admin PIN", type="password", key="admin_clear_pin")
            if admin_pin_input == admin_secret:
                if st.button("🗑️ Clear Audit History"):
                    clear_audits()
                    st.rerun()

    st.subheader("Governing Engineering & Materials Equations")
    st.latex(r"1.\;\text{Langmuir Adsorption Isotherm: } q_{e,i} = \frac{q_{\max,i} K_{L,i} C_{e,i}}{1 + K_{L,i} C_{e,i}} \quad (\text{mg/g})")
    st.latex(r"2.\;\text{pH-Selective Precipitation: } \eta_{\text{precip},i}(\text{pH}) = \eta_{\max,i}\exp\!\left(-\frac{1}{2}\left(\frac{\text{pH} - \text{pH}_{\text{opt},i}}{\sigma_i}\right)^2\right)")
    st.latex(r"3.\;\text{Daily Adsorbent and Stabilized Sludge Mass: } M_{\text{ads}} = Q \times D, \quad M_{\text{stab}} = 1.30\,M_{\text{sludge}}")
    st.latex(r"4.\;\text{Preliminary CAPEX and Net Monthly OPEX: } \text{CAPEX} = \text{CAPEX}_{\text{ref}}\left(\frac{Q}{Q_{\text{ref}}}\right)^{0.65}, \quad \text{OPEX}_{\text{net}} = 26\,\text{OPEX}_{\text{daily}} - R_{\text{metal}}")
        

    with st.expander("📚 Assumptions & Sources", expanded=True):
        st.markdown(
            """
            * *Regulatory Discharge Limits (Verified Standard):* Pakistan Environmental Protection Agency (Pak-EPA) National Environmental Quality Standards (NEQS) for municipal and liquid industrial effluents (*S.R.O. 549(I)/2000*): $\\text{Cr} \\le 1.0\\text{ mg/L}$, $\\text{Pb} \\le 0.5\\text{ mg/L}$, $\\text{Cu} \\le 1.0\\text{ mg/L}$, $\\text{Ni} \\le 1.0\\text{ mg/L}$, $\\text{Cd} \\le 0.1\\text{ mg/L}$.
            * *Sorbent Adsorption Parameters (*Literature-Informed Estimates):** Langmuir maximum capacity ($q_{\\max}$), affinity constant ($K_L$), and optimum pH ranges for rice husk biochar, activated carbon, bentonite clay, chitosan-zeolite, and bagasse ash are parameterized from published batch-adsorption studies and require bench-scale column verification.
            * *2026 PKR Unit Costs & CAPEX Scaling (*Engineering Estimates):* Chemical conditioning (PKR 26/m³ baseline), sorbent unit prices (PKR 18–320/kg), membrane energy/cleaning (PKR 68/m³), cement stabilization (PKR 26/kg stabilized sludge), and six-tenths rule CAPEX scaling ($Q^{0.65}$) are **2026 preliminary engineering estimates* for Punjab industrial estates.
            * *Sludge & Circular Metal Recovery (*Engineering Estimates):* Cement solidification/stabilization (S/S) assumes a **1.30× mass encapsulation factor; monthly circular recovery assumes **26 operating days/month, **72% hydrometallurgical acid-leach recovery*, and estimated 2026 scrap/salt recovery rates (Cu: PKR 1,850/kg, Ni: PKR 3,400/kg, Cr: PKR 620/kg, Pb: PKR 410/kg).
            """
        )

    render_tab_disclaimer()

# === TAB 5: VALIDATION BENCHMARKS ===
with tab5:
    st.subheader("Validation Benchmarks: Published Studies & Illustrative Cluster Cases")
    st.markdown(
        "Compares *CleanFlow Pakistan Design Simulator* predictions against published Kasur tannery precipitation data "
        "(Abbas et al., 2011, PJSIR) and clearly labeled *Illustrative Benchmarks* for multi-metal industrial clusters."
    )
    val_df = run_validation_benchmarks(ADSORBENT_MEDIA)
    metrics = compute_validation_metrics(val_df)

    st.plotly_chart(render_validation_comparison_chart(val_df), width="stretch", theme=None)

    display_cols = [
        "Case ID",
        "Authors",
        "Year",
        "Location",
        "Source Type",
        "Target Metal",
        "Inlet (mg/L)",
        "Reported Outlet (mg/L)",
        "Predicted Outlet (mg/L)",
        "Reported Removal (%)",
        "CleanFlow Predicted (%)",
        "Absolute Error (%)",
    ]
    st.dataframe(val_df[display_cols], width="stretch", hide_index=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Overall Coefficient of Determination (R²)", f"{metrics['r2']:.4f}", "Parity fit across benchmark cases")
    m2.metric("Mean Absolute Error (MAE)", f"{metrics['mae']:.2f} %", "Mean |Reported − Predicted| removal")
    m3.metric("Published vs. Illustrative Cases", "2 Published + 2 Illustrative", "No fabricated literature citations")

    st.caption(
        "*Citations & Notes:* VAL-01 & VAL-02 cite *Abbas et al. (2011), Pakistan Journal of Scientific and Industrial Research "
        "Ser. A: Phys. Sci., 54(1), 52–56* (Kasur tannery wastewater chromium removal). VAL-03 & VAL-04 are labeled *Illustrative Benchmarks* "
        "representing multi-metal industrial scenarios."
    )
    render_tab_disclaimer()
