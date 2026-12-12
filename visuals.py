import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from database import TREATMENT_STAGES
from engine import langmuir_isotherm, calc_precipitation_efficiency, PRECIPITATION_PARAMS
def apply_dark_theme(fig):
    fig.update_layout(
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font=dict(color="#F8FAFC", family="Inter, sans-serif", size=11),
        title=None,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=10, color="#F8FAFC"),
            bgcolor="rgba(15, 23, 42, 0.0)",
        ),
        margin=dict(l=48, r=24, t=72, b=92),
    )
    fig.update_xaxes(
        color="#E2E8F0",
        tickfont=dict(color="#E2E8F0"),
        title_font=dict(color="#FFFFFF"),
        gridcolor="rgba(255,255,255,0.15)",
        linecolor="rgba(255,255,255,0.35)",
        automargin=True,
    )
    fig.update_yaxes(
        color="#E2E8F0",
        tickfont=dict(color="#E2E8F0"),
        title_font=dict(color="#FFFFFF"),
        gridcolor="rgba(255,255,255,0.15)",
        linecolor="rgba(255,255,255,0.35)",
        automargin=True,
    )
    return fig
    
    
    

def render_3d_treatment_plant(
    overall_removal: float,
    use_precip: bool,
    use_ads: bool,
    use_mem: bool,
    active_step: int = 4,
) -> go.Figure:
    """Render an interactive 3D 4-stage treatment train with non-overlapping stage labels."""
    fig = go.Figure()

    c_raw = "rgba(113, 63, 18, 0.90)"
    c_p1 = "rgba(180, 110, 15, 0.84)" if use_precip else "rgba(120, 68, 22, 0.86)"
    c_p2 = "rgba(14, 165, 233, 0.72)" if use_ads else c_p1
    c_p3 = "rgba(56, 189, 248, 0.45)" if (use_mem and overall_removal >= 75) else c_p2
    c_empty = "rgba(30, 41, 59, 0.22)"

    tanks = [
        {"step": 1, "name": TREATMENT_STAGES[0], "x0": 0.0,  "x1": 2.4,  "color": c_raw, "bed": None, "tz": 2.45},
        {"step": 2, "name": TREATMENT_STAGES[1], "x0": 4.8,  "x1": 7.2,  "color": c_p1,  "bed": "#94a3b8" if use_precip else None, "tz": 3.05},
        {"step": 3, "name": TREATMENT_STAGES[2], "x0": 9.6,  "x1": 12.0, "color": c_p2,  "bed": "#10b981" if use_ads else None,    "tz": 2.45},
        {"step": 4, "name": TREATMENT_STAGES[3], "x0": 14.4, "x1": 16.8, "color": c_p3,  "bed": "#a855f7" if use_mem else None,    "tz": 3.05},
    ]

    for t in tanks:
        x0, x1 = t["x0"], t["x1"]
        is_reached = t["step"] <= active_step
        is_current = t["step"] == active_step

        water_col = t["color"] if is_reached else c_empty
        water_height = 1.8 if is_reached else 0.45
        border_col = "#10b981" if is_current else ("#94a3b8" if is_reached else "#334155")
        border_w = 5 if is_current else 3

        vx = [x0, x1, x1, x0, x0, x1, x1, x0]
        vy = [0, 0, 2.2, 2.2, 0, 0, 2.2, 2.2]
        vz = [0, 0, 0, 0, water_height, water_height, water_height, water_height]
        fig.add_trace(
            go.Mesh3d(
                x=vx, y=vy, z=vz,
                i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
                j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
                k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
                color=water_col,
                opacity=0.88 if is_reached else 0.30,
                name=t["name"],
                hoverinfo="name",
            )
        )

        edges_x = [x0, x1, x1, x0, x0, None, x0, x1, x1, x0, x0, None, x0, x0, None, x1, x1, None, x1, x1, None, x0, x0]
        edges_y = [0, 0, 2.2, 2.2, 0, None, 0, 0, 2.2, 2.2, 0, None, 0, 0, None, 0, 0, None, 2.2, 2.2, None, 2.2, 2.2]
        edges_z = [0, 0, 0, 0, 0, None, 2.1, 2.1, 2.1, 2.1, 2.1, None, 0, 2.1, None, 0, 2.1, None, 0, 2.1, None, 0, 2.1]
        fig.add_trace(
            go.Scatter3d(
                x=edges_x, y=edges_y, z=edges_z,
                mode="lines",
                line=dict(color=border_col, width=border_w),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        if t["bed"] is not None:
            bx = np.linspace(x0 + 0.35, x1 - 0.35, 6)
            by = np.linspace(0.3, 1.9, 5)
            BX, BY = np.meshgrid(bx, by)
            fig.add_trace(
                go.Scatter3d(
                    x=BX.ravel(), y=BY.ravel(), z=np.full(BX.size, 0.55),
                    mode="markers",
                    marker=dict(size=4.5, color=t["bed"], symbol="diamond", opacity=1.0 if is_reached else 0.35),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter3d(
                x=[(x0 + x1) / 2.0], y=[1.1], z=[t["tz"]],
                mode="text",
                text=[t["name"]],
                textfont=dict(size=10, color="#f8fafc" if is_reached else "#64748b"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    pipes = [
        (2, 2.4,  4.8,  "#d97706"),
        (3, 7.2,  9.6,  "#0284c7"),
        (4, 12.0, 14.4, "#38bdf8"),
    ]
    for target_step, px_start, px_end, p_col in pipes:
        active_pipe = target_step <= active_step
        fig.add_trace(
            go.Scatter3d(
                x=[px_start, px_end], y=[1.1, 1.1], z=[1.35, 1.35],
                mode="lines+markers",
                line=dict(color=p_col if active_pipe else "#334155", width=8),
                marker=dict(size=5, color="#facc15" if active_pipe else "#475569"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        height=410,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
        scene=dict(
            xaxis=dict(visible=False, range=[-0.6, 17.4]),
            yaxis=dict(visible=False, range=[-0.6, 2.8]),
            zaxis=dict(visible=False, range=[-0.2, 3.5]),
            aspectmode="manual",
            aspectratio=dict(x=2.9, y=0.75, z=0.82),
            camera=dict(eye=dict(x=0.0, y=-2.65, z=1.12)),
        ),
    )
    return fig


def render_stage_profile_chart(stages_dict: dict) -> go.Figure:
    """Plot heavy metal concentration drop across the 4 treatment stages."""
    stage_names = list(stages_dict.keys())
    metals = list(stages_dict[stage_names[0]].keys())
    colors = ["#f43f5e", "#f59e0b", "#38bdf8", "#a855f7", "#10b981"]

    fig = go.Figure()
    for idx, m in enumerate(metals):
        y_vals = [stages_dict[st][m] for st in stage_names]
        fig.add_trace(
            go.Scatter(
                x=stage_names,
                y=y_vals,
                mode="lines+markers",
                name=m,
                line=dict(width=3, color=colors[idx % len(colors)]),
                marker=dict(size=8),
            )
        )

    fig.update_layout(
        title=None,)
        xaxis_title="Treatment Stage",
        yaxis_title="Concentration (mg/L)",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0b0f19",
        height=440,
        margin=dict(l=55, r=20, t=96, b=95),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(color="#F8FAFC", size=10)),) x=0.0, font=dict(color="#F8FAFC", size=11)),
        
    )
    fig = apply_dark_theme(fig)
    return fig
    
    
# --- START OF PART 2 ---

def render_ph_selectivity_curves(target_ph: float) -> go.Figure:
    """Plot metal hydroxide precipitation selectivity across pH 3–11 with operating pH marker."""
    ph_grid = np.linspace(3.0, 11.0, 81)
    colors = ["#f43f5e", "#38bdf8", "#f59e0b", "#a855f7", "#10b981"]
    fig = go.Figure()

    for idx, metal in enumerate(PRECIPITATION_PARAMS.keys()):
        eff_vals = [calc_precipitation_efficiency(metal, p) * 100.0 for p in ph_grid]
        fig.add_trace(
            go.Scatter(
                x=ph_grid,
                y=eff_vals,
                mode="lines",
                name=metal,
                line=dict(width=2.8, color=colors[idx % len(colors)]),
            )
        )

    fig.add_vline(
        x=target_ph,
        line_width=2.5,
        line_dash="dash",
        line_color="#facc15",
        annotation_text=f"Selected pH ({target_ph:.1f})",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Hydrometallurgical Hydroxide Precipitation Window (pH 3–11)",
        xaxis_title="Operating Reactor pH",
        yaxis_title="Hydroxide Precipitation Efficiency (%)",
        yaxis=dict(range=[0, 102]),
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0b0f19",
        height=370,
        legend=dict(orientation="h", y=-0.25),
    )    
    fig = apply_dark_theme(fig)
    
    
    return fig


def render_langmuir_curves(adsorbent_df: pd.DataFrame) -> go.Figure:
    """Plot Langmuir adsorption isotherms comparing candidate materials."""
    c_grid = np.linspace(0.0, 15.0, 80)
    fig = go.Figure()
    for _, row in adsorbent_df.iterrows():
        q_vals = langmuir_isotherm(
            c_grid, float(row["Max Capacity q_max (mg/g)"]), float(row["Langmuir KL (L/mg)"])
        )
        fig.add_trace(
            go.Scatter(
                x=c_grid,
                y=q_vals,
                mode="lines",
                name=row["Material"],
                line=dict(width=2.8),
            )
        )

    fig.update_layout(
        title="Langmuir Adsorption Isotherm Comparison (q_e vs. C_e)",
        xaxis_title="Equilibrium Metal Concentration C_e (mg/L)",
        yaxis_title="Adsorption Capacity q_e (mg/g)",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0b0f19",
        height=390,
        legend=dict(orientation="h", y=-0.25),
    )
    fig = apply_dark_theme(fig)
    return fig


def render_sensitivity_chart(sens_df: pd.DataFrame) -> go.Figure:
    """Plot ±20% sorbent capacity (q_max) sensitivity on removal efficiency and daily OPEX."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    scenarios = sens_df["Sensitivity Scenario"].tolist()
    removal_vals = sens_df["Overall Metal Removal (%)"].tolist()
    opex_vals = sens_df["Dose-Compensated OPEX (PKR/day)"].tolist()

    fig.add_trace(
        go.Bar(
            x=scenarios,
            y=opex_vals,
            name="Dose-Compensated OPEX (PKR/day)",
            marker_color="#38bdf8",
            opacity=0.85,
            text=[f"PKR {v:,.0f}" for v in opex_vals],
            textposition="outside",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=scenarios,
            y=removal_vals,
            name="Fixed-Dose Removal (%)",
            mode="lines+markers+text",
            line=dict(color="#10b981", width=3),
            marker=dict(size=10, color="#10b981"),
            text=[f"{v:.1f}%" for v in removal_vals],
            textposition="top center",
        ),
        secondary_y=True,
    )

    max_opex = max(opex_vals) if opex_vals else 50000
    fig.update_layout(
        title="±20% Sorbent Capacity (q_max) Uncertainty Impact",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0b0f19",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", y=-0.25),
    )
    fig.update_yaxes(title_text="Daily OPEX (PKR/day)", range=[0, max_opex * 1.28], secondary_y=False)
    fig.update_yaxes(title_text="Overall Removal (%)", range=[0, 112], secondary_y=True)
    
    fig = apply_dark_theme(fig)
    return fig
    

def render_farm_to_food_sankey(
    total_in: float, total_out: float, soil_mg_kg: float, crop_mg_kg: float
) -> go.Figure:
    """Render an indicative Sankey screening pathway from Drain -> Soil -> Crops -> Food Chain."""
    captured = max(0.01, total_in - total_out)
    discharged = max(0.01, total_out)
    soil_retained = max(0.005, discharged * 0.65)
    crop_absorbed = max(0.002, discharged * 0.25)
    human_intake = max(0.001, discharged * 0.10)

    fig = go.Figure(
        data=[
            go.Sankey(
                            arrangement="snap",
            textfont=dict(color="#F8FAFC", size=12, family="Arial"),
            node=dict(
                pad=28,
                
                    thickness=20,
                    line=dict(color="#1e293b", width=1),
                    label=[
                        f"1. Raw Effluent Inlet ({total_in:.2f} mg/L)",
                        f"Captured in Stabilized Sludge ({captured:.2f} mg/L)",
                        f"4. Final Outlet Discharge ({discharged:.2f} mg/L)",
                        f"Indicative Soil Load ({soil_mg_kg:.2f} mg/kg)",
                        f"Indicative Crop Uptake ({crop_mg_kg:.2f} mg/kg)",
                        "Indicative Food Chain Exposure",
                    ],
                    color=["#ef4444", "#10b981", "#f59e0b", "#d97706", "#eab308", "#dc2626"],
                ),
                link=dict(
                    source=[0, 0, 2, 3, 4],
                    target=[1, 2, 3, 4, 5],
                    value=[captured, discharged, soil_retained, crop_absorbed, human_intake],
                    color=[
                        "rgba(16, 185, 129, 0.35)",
                        "rgba(245, 158, 11, 0.45)",
                        "rgba(217, 119, 6, 0.45)",
                        "rgba(234, 179, 8, 0.45)",
                        "rgba(220, 38, 38, 0.50)",
                    ],
                ),
            )
        ]
    )
        fig.update_layout(
        title=dict(
            text="Indicative Drain -> Soil -> Crop -> Food Screening Pathway",
            font=dict(color="#FFFFFF", size=14),
        ),
        font=dict(color="#F8FAFC", size=12),
        template="plotly_dark",
        paper_bgcolor="#111827",
        height=430,
        margin=dict(l=15, r=15, t=55, b=25),
        )

    return fig


def render_validation_comparison_chart(val_df: pd.DataFrame) -> go.Figure:
    """Plot parity bar chart comparing Reported vs CleanFlow Predicted Removal (%)."""
    fig = go.Figure()
    labels = val_df["Case ID"] + " — " + val_df["Authors"]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=val_df["Reported Removal (%)"],
            name="Reported Removal (%)",
            marker_color="#38bdf8",
            text=val_df["Reported Removal (%)"].astype(str) + "%",
            textposition="outside",
            textfont=dict(color="#FFFFFF", size=11),
        )
    
    fig.add_trace(
        go.Bar(
            x=labels,
            y=val_df["CleanFlow Predicted (%)"],
            name="CleanFlow Predicted (%)",
            marker_color="#10b981",
            text=val_df["CleanFlow Predicted (%)"].astype(str) + "%",
            textposition="outside",            textfont=dict(color="#FFFFFF", size=11),
            
        )
    )

    fig.update_layout(
        title="Validation Benchmarks vs. CleanFlow Design Simulator Predictions",
        xaxis_title="Benchmark Case",
        yaxis_title="Heavy Metal Removal Efficiency (%)",
        yaxis=dict(range=[0, 114]),
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0b0f19",
        height=430,
        margin=dict(l=55, r=20, t=85, b=95),
        legend=dict(orientation="h", y=1.15, x=0.0, font=dict(color="#F8FAFC", size=11)),
        
    )
        fig = apply_dark_theme(fig)
        return fig 
