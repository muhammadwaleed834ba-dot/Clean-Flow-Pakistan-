import numpy as np
import pandas as pd
from database import (
    NEQS_LIMITS,
    TREATMENT_STAGES,
    PUBLISHED_CASES,
    ADSORBENT_MEDIA,
    clamp_ph,
    clamp_non_negative,
)

# Metal-specific hydroxide precipitation parameters (derived from K_sp & amphoteric solubility windows)
PRECIPITATION_PARAMS = {
    "Chromium (Cr)": {"opt_ph": 8.3, "sigma": 1.15, "max_eff": 0.95, "amphoteric": True},
    "Copper (Cu)":   {"opt_ph": 8.8, "sigma": 1.35, "max_eff": 0.89, "amphoteric": False},
    "Lead (Pb)":     {"opt_ph": 9.2, "sigma": 1.25, "max_eff": 0.90, "amphoteric": True},
    "Nickel (Ni)":   {"opt_ph": 10.1, "sigma": 1.20, "max_eff": 0.87, "amphoteric": False},
    "Cadmium (Cd)":  {"opt_ph": 10.5, "sigma": 1.15, "max_eff": 0.86, "amphoteric": False},
}

# Competitive Langmuir adsorption selectivity multipliers (based on hydrated radius & electronegativity)
ADSORPTION_SELECTIVITY = {
    "Lead (Pb)":     {"q_mult": 1.22, "kl_mult": 1.30},
    "Copper (Cu)":   {"q_mult": 1.10, "kl_mult": 1.15},
    "Chromium (Cr)": {"q_mult": 1.00, "kl_mult": 1.00},
    "Nickel (Ni)":   {"q_mult": 0.84, "kl_mult": 0.82},
    "Cadmium (Cd)":  {"q_mult": 0.78, "kl_mult": 0.75},
}

# Membrane rejection selectivity (Nanofiltration / Low-Pressure RO)
MEMBRANE_REJECTION = {
    "Chromium (Cr)": 0.93,
    "Lead (Pb)":     0.94,
    "Copper (Cu)":   0.92,
    "Nickel (Ni)":   0.90,
    "Cadmium (Cd)":  0.89,
}

# Estimated circular hydrometallurgical recovery rates (2026 PKR/kg of recoverable metal salt/concentrate)
METAL_RECOVERY_RATES_PKR_KG = {
    "Copper (Cu)":   1850.0,
    "Nickel (Ni)":   3400.0,
    "Chromium (Cr)": 620.0,
    "Lead (Pb)":     410.0,
}

WORKING_DAYS_PER_MONTH = 26


def langmuir_isotherm(c_eq: np.ndarray, q_max: float, k_l: float) -> np.ndarray:
    """Calculate equilibrium adsorption capacity q_e (mg/g) via Langmuir model."""
    c_safe = np.maximum(0.0, np.asarray(c_eq, dtype=float))
    q_safe = max(0.0, float(q_max))
    k_safe = max(0.0, float(k_l))
    return (q_safe * k_safe * c_safe) / (1.0 + k_safe * c_safe)


def calc_precipitation_efficiency(metal: str, target_ph: float) -> float:
    """Calculate pH-dependent metal hydroxide precipitation efficiency across pH 1–14."""
    params = PRECIPITATION_PARAMS.get(
        metal, {"opt_ph": 8.5, "sigma": 1.2, "max_eff": 0.88, "amphoteric": False}
    )
    ph_safe = clamp_ph(target_ph, default=8.5)
    opt_ph = params["opt_ph"]
    sigma = params["sigma"]
    max_eff = params["max_eff"]

    if ph_safe < 4.5:
        return 0.03  # Fully soluble M^n+ ions in acidic medium

    diff = ph_safe - opt_ph
    # Amphoteric hydroxides (Cr(OH)3, Pb(OH)2) redissolve faster above opt_ph as hydroxo-complexes
    effective_sigma = sigma * 0.72 if (params["amphoteric"] and diff > 0) else sigma
    eff = max_eff * np.exp(-0.5 * (diff / effective_sigma) ** 2)
    return float(np.clip(eff, 0.03, max_eff))


def calc_adsorption_efficiency(
    metal: str,
    c_in_stage: float,
    target_ph: float,
    adsorbent_row: dict,
    dose_g_l: float,
    q_max_multiplier: float = 1.0,
) -> float:
    """Calculate metal-selective Langmuir adsorption removal in Stage 3."""
    c_safe = clamp_non_negative(c_in_stage, upper=10_000.0)
    if c_safe <= 1e-6:
        return 0.0

    ph_safe = clamp_ph(target_ph, default=8.5)
    dose_safe = max(0.05, clamp_non_negative(dose_g_l, upper=100.0, default=2.5))
    mult_safe = max(0.1, float(q_max_multiplier))

    sel = ADSORPTION_SELECTIVITY.get(metal, {"q_mult": 1.0, "kl_mult": 1.0})
    q_max_m = max(1.0, float(adsorbent_row.get("Max Capacity q_max (mg/g)", 48.0))) * sel["q_mult"] * mult_safe
    k_l_m = max(0.001, float(adsorbent_row.get("Langmuir KL (L/mg)", 0.14))) * sel["kl_mult"]
    ph_opt = clamp_ph(adsorbent_row.get("Optimum pH", 6.5), default=6.5)

    if ph_safe < ph_opt:
        ph_factor = np.exp(-0.28 * (ph_opt - ph_safe))
    else:
        ph_factor = np.exp(-0.14 * (ph_safe - ph_opt))

    q_eff = langmuir_isotherm(np.array([c_safe]), q_max_m, k_l_m)[0] * ph_factor
    potential_uptake_mg_l = q_eff * dose_safe * 0.78
    fractional_rem = potential_uptake_mg_l / (c_safe + 0.35 * potential_uptake_mg_l)
    return float(np.clip(fractional_rem, 0.02, 0.93))


def select_reactor_material(raw_ph: float, inlet_cr: float) -> dict:
    """Select corrosion-resistant tank & piping lining and return CAPEX material multiplier."""
    ph_safe = clamp_ph(raw_ph, default=7.0)
    cr_safe = clamp_non_negative(inlet_cr, upper=10_000.0)

    if ph_safe < 4.5 or (ph_safe < 5.5 and cr_safe > 5.0):
        return {
            "material": "HDPE / Fiberglass-Reinforced Plastic (FRP) Lined Tanks",
            "hazard": "High Acid & Pitting Corrosion Risk",
            "reason": f"Acidic inlet (pH {ph_safe:.1f}) with oxidizing Cr ({cr_safe:.1f} mg/L) rapidly pits carbon steel.",
            "service_life": "15–20 Years (Zero Rust Contamination)",
            "capex_multiplier": 1.18,
        }
    elif ph_safe > 9.5:
        return {
            "material": "316L Austenitic Stainless Steel / Alkaline-Grade Polypropylene",
            "hazard": "Moderate Caustic & Stress-Corrosion Risk",
            "reason": f"Alkaline effluent (pH {ph_safe:.1f}) requires Mo-bearing 316L or polymer lining.",
            "service_life": "18–25 Years",
            "capex_multiplier": 1.32,
        }
    else:
        return {
            "material": "Coal-Tar Epoxy Coated Mild Steel (ASTM A36)",
            "hazard": "Low General Corrosion Risk",
            "reason": f"Near-neutral effluent (pH {ph_safe:.1f}) allows cost-effective coated structural steel.",
            "service_life": "12–15 Years with periodic coating inspection",
            "capex_multiplier": 1.00,
        }
    # --- START OF PART 2 ---

def run_treatment_simulation(
    inlet_metals: dict,
    flow_m3_day: float,
    raw_ph: float,
    target_ph: float,
    adsorbent_row: dict,
    adsorbent_dose_g_l: float,
    use_precipitation: bool,
    use_adsorption: bool,
    use_membrane: bool,
    q_max_multiplier: float = 1.0,
) -> dict:
    """Simulate 4-stage heavy metal removal, CAPEX/OPEX economics, circular recovery, and crop risk."""
    flow = max(1.0, clamp_non_negative(flow_m3_day, upper=50_000.0, default=180.0))
    raw_ph_safe = clamp_ph(raw_ph, default=7.0)
    target_ph_safe = clamp_ph(target_ph, default=8.5)
    dose = max(0.1, clamp_non_negative(adsorbent_dose_g_l, upper=50.0, default=2.5))
    cost_per_kg = clamp_non_negative(adsorbent_row.get("Cost (PKR/kg)", 35.0), upper=10_000.0, default=35.0)

    s1_name, s2_name, s3_name, s4_name = TREATMENT_STAGES

    # Stage 1: Raw Effluent Inlet (mg/L)
    stage_1 = {
        m: round(clamp_non_negative(inlet_metals.get(m, 0.0), upper=10_000.0), 4)
        for m in NEQS_LIMITS.keys()
    }

    # Stage 2: Chemical Precipitation
    stage_2 = {}
    for m, c1 in stage_1.items():
        rem = calc_precipitation_efficiency(m, target_ph_safe) if use_precipitation else 0.04
        stage_2[m] = round(c1 * (1.0 - rem), 4)

    # Stage 3: Biochar / Sorbent Adsorption
    stage_3 = {}
    for m, c2 in stage_2.items():
        rem = (
            calc_adsorption_efficiency(
                m, c2, target_ph_safe, adsorbent_row, dose, q_max_multiplier=q_max_multiplier
            )
            if use_adsorption
            else 0.0
        )
        stage_3[m] = round(c2 * (1.0 - rem), 4)

    # Stage 4: Membrane Polishing & Outlet
    stage_4 = {}
    for m, c3 in stage_3.items():
        rem = MEMBRANE_REJECTION[m] if use_membrane else 0.0
        stage_4[m] = round(c3 * (1.0 - rem), 4)

    # Pakistan EPA NEQS Verdict Rule:
    # COMPLIANT (Green): <= 90% of NEQS limit (>10% safety margin)
    # MARGINAL (Yellow): > 90% and <= 100% of NEQS limit
    # NON-COMPLIANT (Red): > 100% of NEQS limit
    compliance_rows = []
    worst_ratio = 0.0
    worst_metal = "Chromium (Cr)"
    for m, limit in NEQS_LIMITS.items():
        c_in = stage_1[m]
        c_out = stage_4[m]
        ratio = c_out / limit if limit > 0 else 0.0
        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_metal = m

        if c_out <= limit * 0.90:
            status = "PASS (Green)"
        elif c_out <= limit:
            status = "MARGINAL (Yellow)"
        else:
            status = "EXCEEDS NEQS (Red)"

        rem_pct = round(((c_in - c_out) / c_in * 100.0), 1) if c_in > 0 else 100.0
        compliance_rows.append({
            "Heavy Metal": m,
            "1. Raw Inlet (mg/L)": round(c_in, 3),
            "2. After Precip. (mg/L)": round(stage_2[m], 3),
            "3. After Adsorption (mg/L)": round(stage_3[m], 3),
            "4. Final Outlet (mg/L)": round(c_out, 3),
            "NEQS Limit (mg/L)": limit,
            "Removal (%)": rem_pct,
            "NEQS Status": status,
        })

    compliance_df = pd.DataFrame(compliance_rows)
    total_in = sum(stage_1.values())
    total_out = sum(stage_4.values())
    overall_removal = round(((total_in - total_out) / total_in * 100.0), 1) if total_in > 0 else 100.0

    if worst_ratio <= 0.90:
        overall_status = "COMPLIANT (Green)"
    elif worst_ratio <= 1.00:
        overall_status = "MARGINAL (Yellow)"
    else:
        overall_status = "NON-COMPLIANT (Red)"

    # Reactor Corrosion & Material Selection (influences CAPEX lining multiplier)
    tank_material_rec = select_reactor_material(raw_ph_safe, stage_1["Chromium (Cr)"])
    lining_mult = tank_material_rec["capex_multiplier"]

    # Preliminary Equipment CAPEX (PKR) scaled by flow rate, active stages, and tank lining
    scale_factor = (flow / 100.0) ** 0.65
    base_civil_pkr = 1_450_000.0 * scale_factor * lining_mult
    precip_capex_pkr = (1_150_000.0 * scale_factor * lining_mult) if use_precipitation else 0.0
    adsorp_capex_pkr = (980_000.0 * scale_factor * lining_mult) if use_adsorption else 0.0
    membrane_capex_pkr = (2_650_000.0 * scale_factor) if use_membrane else 0.0
    capex_pkr = round(base_civil_pkr + precip_capex_pkr + adsorp_capex_pkr + membrane_capex_pkr, 0)
    capex_million_pkr = round(capex_pkr / 1_000_000.0, 2)

    # Gross Daily OPEX & Hazardous Sludge Stabilization (2026 PKR estimates)
    adsorbent_kg_day = (flow * dose) if use_adsorption else 0.0
    chemical_cost_pkr = (
        round(flow * 26.0 * (1.0 + 0.14 * abs(target_ph_safe - raw_ph_safe)), 0)
        if use_precipitation
        else round(flow * 4.0, 0)
    )
    adsorbent_cost_pkr = round(adsorbent_kg_day * cost_per_kg, 0)
    membrane_cost_pkr = round(flow * 68.0, 0) if use_membrane else 0.0

    removed_metal_kg_day = max(0.0, (total_in - total_out) * flow / 1000.0)
    sludge_kg_day = round(removed_metal_kg_day * 3.4 + (flow * 0.16 if use_precipitation else 0.0), 1)
    stabilized_sludge_kg_day = round(sludge_kg_day * 1.30, 1)
    sludge_stabilization_pkr = round(stabilized_sludge_kg_day * 26.0, 0)

    total_opex_pkr = round(
        chemical_cost_pkr + adsorbent_cost_pkr + membrane_cost_pkr + sludge_stabilization_pkr, 0
    )
    cost_per_m3_pkr = round(total_opex_pkr / flow, 1)

    # Circular Hydrometallurgical Recovery & Net Monthly OPEX (26 working days/month)
    rec_rows = []
    monthly_metal_recovery_pkr = 0.0
    for m, rate in METAL_RECOVERY_RATES_PKR_KG.items():
        captured_mg_l = max(0.0, stage_1[m] - stage_4[m])
        recoverable_kg_month = round((captured_mg_l * flow / 1000.0) * WORKING_DAYS_PER_MONTH * 0.72, 2)
        val_pkr = round(recoverable_kg_month * rate, 0)
        monthly_metal_recovery_pkr += val_pkr
        rec_rows.append({
            "Recoverable Metal": m,
            "Captured Mass (kg/month)": recoverable_kg_month,
            "Est. Rate (PKR/kg)": rate,
            "Potential Offset (PKR/month)": val_pkr,
        })
    recoverable_metals_df = pd.DataFrame(rec_rows)
    gross_monthly_opex_pkr = round(total_opex_pkr * WORKING_DAYS_PER_MONTH, 0)
    net_monthly_opex_pkr = max(0.0, round(gross_monthly_opex_pkr - monthly_metal_recovery_pkr, 0))

    # Indicative Soil & Crop Screening Index
    soil_accum_mg_kg = round(total_out * 1.45, 3)
    crop_uptake_mg_kg = round(soil_accum_mg_kg * 0.24, 3)
    food_hazard_index = round(worst_ratio * 1.15, 2)
    if food_hazard_index < 0.75:
        agro_risk = "Low Indicative Risk (Within Screening Threshold)"
    elif food_hazard_index <= 1.10:
        agro_risk = "Moderate Indicative Risk (Monitor Soil Accumulation)"
    else:
        agro_risk = "High Indicative Risk (Exceeds Screening Threshold)"

    stage_totals = {
        s1_name: round(sum(stage_1.values()), 3),
        s2_name: round(sum(stage_2.values()), 3),
        s3_name: round(sum(stage_3.values()), 3),
        s4_name: round(sum(stage_4.values()), 3),
    }

    return {
        "stages": {
            s1_name: stage_1,
            s2_name: stage_2,
            s3_name: stage_3,
            s4_name: stage_4,
        },
        "stage_totals": stage_totals,
        "compliance_df": compliance_df,
        "overall_removal": overall_removal,
        "overall_status": overall_status,
        "worst_metal": worst_metal,
        "worst_ratio": round(worst_ratio, 2),
        "chemical_cost_pkr": chemical_cost_pkr,
        "adsorbent_cost_pkr": adsorbent_cost_pkr,
        "membrane_cost_pkr": membrane_cost_pkr,
        "sludge_stabilization_pkr": sludge_stabilization_pkr,
        "total_opex_pkr": total_opex_pkr,
        "cost_per_m3_pkr": cost_per_m3_pkr,
        "gross_monthly_opex_pkr": gross_monthly_opex_pkr,
        "monthly_metal_recovery_pkr": round(monthly_metal_recovery_pkr, 0),
        "net_monthly_opex_pkr": net_monthly_opex_pkr,
        "capex_pkr": capex_pkr,
        "capex_million_pkr": capex_million_pkr,
        "adsorbent_kg_day": round(adsorbent_kg_day, 1),
        "sludge_kg_day": sludge_kg_day,
        "stabilized_sludge_kg_day": stabilized_sludge_kg_day,
        "recoverable_metals_df": recoverable_metals_df,
        "tank_material_rec": tank_material_rec,
        "soil_accum_mg_kg": soil_accum_mg_kg,
        "crop_uptake_mg_kg": crop_uptake_mg_kg,
        "food_hazard_index": food_hazard_index,
        "agro_risk": agro_risk,
    }


def optimize_treatment_plan(inlet_metals: dict, flow_m3_day: float, raw_ph: float) -> dict:
    """Find the lowest-OPEX combination of pH, sorbent, dose, and membrane achieving Green NEQS (<= 90% limit)."""
    best_plan = None
    best_opex = float("inf")

    for _, row in ADSORBENT_MEDIA.iterrows():
        ads_row = row.to_dict()
        for ph_val in [8.2, 8.5, 8.8, 9.2, 9.6, 10.0, 10.3]:
            for dose_val in [1.5, 2.5, 3.5, 5.0, 6.5]:
                for mem_flag in [False, True]:
                    res = run_treatment_simulation(
                        inlet_metals=inlet_metals,
                        flow_m3_day=flow_m3_day,
                        raw_ph=raw_ph,
                        target_ph=ph_val,
                        adsorbent_row=ads_row,
                        adsorbent_dose_g_l=dose_val,
                        use_precipitation=True,
                        use_adsorption=True,
                        use_membrane=mem_flag,
                    )
                    if res["worst_ratio"] <= 0.90 and res["total_opex_pkr"] < best_opex:
                        best_opex = res["total_opex_pkr"]
                        best_plan = {
                            "adsorbent": ads_row["Material"],
                            "target_ph": float(ph_val),
                            "dose_g_l": float(dose_val),
                            "use_precipitation": True,
                            "use_adsorption": True,
                            "use_membrane": bool(mem_flag),
                            "daily_opex_pkr": res["total_opex_pkr"],
                            "overall_removal": res["overall_removal"],
                            "worst_ratio": res["worst_ratio"],
                            "overall_status": res["overall_status"],
                        }

    if best_plan is None:
        fallback_row = ADSORBENT_MEDIA.iloc[1].to_dict()
        res = run_treatment_simulation(
            inlet_metals, flow_m3_day, raw_ph, 9.8, fallback_row, 6.5, True, True, True
        )
        best_plan = {
            "adsorbent": fallback_row["Material"],
            "target_ph": 9.8,
            "dose_g_l": 6.5,
            "use_precipitation": True,
            "use_adsorption": True,
            "use_membrane": True,
            "daily_opex_pkr": res["total_opex_pkr"],
            "overall_removal": res["overall_removal"],
            "worst_ratio": res["worst_ratio"],
            "overall_status": res["overall_status"],
        }
    return best_plan


def run_sorbent_sensitivity(
    inlet_metals: dict,
    flow_m3_day: float,
    raw_ph: float,
    target_ph: float,
    adsorbent_row: dict,
    adsorbent_dose_g_l: float,
    use_precipitation: bool,
    use_adsorption: bool,
    use_membrane: bool,
) -> pd.DataFrame:
    """Evaluate ±20% sorbent capacity (q_max) uncertainty on overall removal % and daily OPEX."""
    base_qmax = float(adsorbent_row.get("Max Capacity q_max (mg/g)", 48.0))
    scenarios = [
        ("-20% Capacity (Lower Bound)", 0.80),
        ("Baseline (0% Literature Value)", 1.00),
        ("+20% Capacity (Upper Bound)", 1.20),
    ]
    rows = []
    for label, mult in scenarios:
        sim_fixed = run_treatment_simulation(
            inlet_metals=inlet_metals,
            flow_m3_day=flow_m3_day,
            raw_ph=raw_ph,
            target_ph=target_ph,
            adsorbent_row=adsorbent_row,
            adsorbent_dose_g_l=adsorbent_dose_g_l,
            use_precipitation=use_precipitation,
            use_adsorption=use_adsorption,
            use_membrane=use_membrane,
            q_max_multiplier=mult,
        )
        comp_dose = min(50.0, adsorbent_dose_g_l / mult)
        sim_comp = run_treatment_simulation(
            inlet_metals=inlet_metals,
            flow_m3_day=flow_m3_day,
            raw_ph=raw_ph,
            target_ph=target_ph,
            adsorbent_row=adsorbent_row,
            adsorbent_dose_g_l=comp_dose,
            use_precipitation=use_precipitation,
            use_adsorption=use_adsorption,
            use_membrane=use_membrane,
            q_max_multiplier=mult,
        )
        rows.append({
            "Sensitivity Scenario": label,
            "Effective q_max (mg/g)": round(base_qmax * mult, 1),
            "Overall Metal Removal (%)": sim_fixed["overall_removal"],
            "Peak NEQS Ratio (× Limit)": sim_fixed["worst_ratio"],
            "NEQS Status (Fixed Dose)": sim_fixed["overall_status"],
            "Fixed-Dose OPEX (PKR/day)": sim_fixed["total_opex_pkr"],
            "Dose-Compensated OPEX (PKR/day)": sim_comp["total_opex_pkr"],
        })
    return pd.DataFrame(rows)


def run_validation_benchmarks(adsorbent_df: pd.DataFrame) -> pd.DataFrame:
    """Compare CleanFlow predictions against published Pakistani studies and illustrative benchmarks."""
    s4_name = TREATMENT_STAGES[3]
    rows = []
    for case in PUBLISHED_CASES:
        ads_match = adsorbent_df[adsorbent_df["Material"] == case["adsorbent"]]
        ads_row = ads_match.iloc[0].to_dict() if not ads_match.empty else adsorbent_df.iloc[0].to_dict()

        sim = run_treatment_simulation(
            inlet_metals=case["inlet_metals"],
            flow_m3_day=case["flow_m3_day"],
            raw_ph=case["raw_ph"],
            target_ph=case["target_ph"],
            adsorbent_row=ads_row,
            adsorbent_dose_g_l=case["dose_g_l"],
            use_precipitation=case["use_precip"],
            use_adsorption=case["use_ads"],
            use_membrane=case["use_mem"],
        )

        target_m = case["target_metal"]
        inlet_val = float(case["inlet_metals"][target_m])
        pred_out = float(sim["stages"][s4_name][target_m])
        rep_out = float(case["reported_outlet_mg_l"])
        pred_rem = round(((inlet_val - pred_out) / inlet_val) * 100.0, 1) if inlet_val > 0 else 100.0
        rep_rem = float(case["reported_removal_pct"])
        abs_err = round(abs(pred_rem - rep_rem), 2)

        rows.append({
            "Case ID": case["case_id"],
            "Authors": case["authors"],
            "Year": case["year"],
            "Location": case["location"],
            "Source Type": case["source_type"],
            "Target Metal": target_m,
            "Inlet (mg/L)": round(inlet_val, 2),
            "Reported Outlet (mg/L)": round(rep_out, 3),
            "Predicted Outlet (mg/L)": round(pred_out, 3),
            "Reported Removal (%)": rep_rem,
            "CleanFlow Predicted (%)": pred_rem,
            "Absolute Error (%)": abs_err,
            "Reference": case["reference"],
        })

    return pd.DataFrame(rows)


def compute_validation_metrics(val_df: pd.DataFrame) -> dict:
    """Compute overall R² and Mean Absolute Error (MAE %) across validation cases."""
    if val_df.empty or len(val_df) < 2:
        return {"r2": 1.0, "mae": 0.0}

    y_true = val_df["Reported Removal (%)"].to_numpy(dtype=float)
    y_pred = val_df["CleanFlow Predicted (%)"].to_numpy(dtype=float)

    mae = round(float(np.mean(np.abs(y_true - y_pred))), 2)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = round(1.0 - (ss_res / ss_tot), 4) if ss_tot > 1e-9 else 1.0
    return {"r2": r2, "mae": mae}