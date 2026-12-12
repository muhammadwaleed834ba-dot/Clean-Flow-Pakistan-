import sqlite3
from datetime import datetime
from pathlib import Path
import pandas as pd

# Pakistan EPA NEQS (National Environmental Quality Standards, S.R.O. 549(I)/2000)
# Maximum permissible discharge limits for industrial liquid effluents (mg/L)
NEQS_LIMITS = {
    "Chromium (Cr)": 1.0,
    "Lead (Pb)": 0.5,
    "Copper (Cu)": 1.0,
    "Nickel (Ni)": 1.0,
    "Cadmium (Cd)": 0.1,
}

# Consistent 4-stage treatment train labels used across 3D view, charts, tables, and HTML reports
TREATMENT_STAGES = [
    "1. Raw Effluent Inlet",
    "2. Chemical Precipitation",
    "3. Biochar / Sorbent Adsorption",
    "4. Membrane Polishing & Outlet",
]

# Typical untreated industrial effluent profiles in Punjab industrial clusters (literature-informed estimates)
INDUSTRY_PRESETS = {
    "Electroplating & Metal Finishing (Gujranwala / Lahore)": {
        "flow_m3_day": 180.0,
        "pH": 3.2,
        "Chromium (Cr)": 8.50,
        "Lead (Pb)": 2.80,
        "Copper (Cu)": 6.40,
        "Nickel (Ni)": 5.20,
        "Cadmium (Cd)": 0.65,
        "notes": "Acidic rinse baths containing concentrated Cr, Ni, Cu, Pb, and Cd.",
    },
    "Tannery (Kasur / Sheikhupura Cluster)": {
        "flow_m3_day": 450.0,
        "pH": 8.4,
        "Chromium (Cr)": 10.70,
        "Lead (Pb)": 0.65,
        "Copper (Cu)": 0.85,
        "Nickel (Ni)": 0.45,
        "Cadmium (Cd)": 0.08,
        "notes": "High trivalent/hexavalent chromium load from chrome tanning liquors.",
    },
    "Textile Dyeing & Finishing (Lahore / Faisalabad)": {
        "flow_m3_day": 2400.0,
        "pH": 9.2,
        "Chromium (Cr)": 2.40,
        "Lead (Pb)": 0.90,
        "Copper (Cu)": 3.60,
        "Nickel (Ni)": 1.40,
        "Cadmium (Cd)": 0.18,
        "notes": "High volumetric flow with reactive metal-complex dyes (Cu, Cr, Ni).",
    },
    "Sugar & Distillery Effluent (Central Punjab)": {
        "flow_m3_day": 1500.0,
        "pH": 5.4,
        "Chromium (Cr)": 0.75,
        "Lead (Pb)": 0.55,
        "Copper (Cu)": 1.45,
        "Nickel (Ni)": 0.80,
        "Cadmium (Cd)": 0.12,
        "notes": "High organic load with moderate trace metals from equipment wear and molasses.",
    },
}

# Literature-derived adsorbent & polishing media parameters (with 2026 estimated PKR unit costs)
ADSORBENT_MEDIA = pd.DataFrame([
    {
        "Material": "Rice Husk Biochar (Pyrolyzed 500°C)",
        "Type": "Agro-Waste Biochar",
        "Max Capacity q_max (mg/g)": 48.0,
        "Langmuir KL (L/mg)": 0.14,
        "Optimum pH": 6.2,
        "Cost (PKR/kg)": 35.0,
        "Local Availability": "Very High (Punjab Rice Belt)",
        "Surface Area (m²/g)": 285,
        "Regeneration Cycles": 4,
    },
    {
        "Material": "Coconut-Shell Granular Activated Carbon",
        "Type": "Commercial Carbon",
        "Max Capacity q_max (mg/g)": 92.0,
        "Langmuir KL (L/mg)": 0.28,
        "Optimum pH": 6.5,
        "Cost (PKR/kg)": 320.0,
        "Local Availability": "Moderate (Imported / Karachi)",
        "Surface Area (m²/g)": 1050,
        "Regeneration Cycles": 8,
    },
    {
        "Material": "Acid-Activated Bentonite Clay",
        "Type": "Aluminosilicate Mineral",
        "Max Capacity q_max (mg/g)": 38.0,
        "Langmuir KL (L/mg)": 0.11,
        "Optimum pH": 6.8,
        "Cost (PKR/kg)": 24.0,
        "Local Availability": "Very High (Salt Range / KP)",
        "Surface Area (m²/g)": 160,
        "Regeneration Cycles": 3,
    },
    {
        "Material": "Chitosan-Coated Natural Zeolite",
        "Type": "Bio-Composite Sorbent",
        "Max Capacity q_max (mg/g)": 76.0,
        "Langmuir KL (L/mg)": 0.22,
        "Optimum pH": 6.4,
        "Cost (PKR/kg)": 165.0,
        "Local Availability": "Moderate (Lab / Pilot Scale)",
        "Surface Area (m²/g)": 410,
        "Regeneration Cycles": 6,
    },
    {
        "Material": "Sugarcane Bagasse Ash Sorbent",
        "Type": "Industrial Agro-Residue",
        "Max Capacity q_max (mg/g)": 31.0,
        "Langmuir KL (L/mg)": 0.09,
        "Optimum pH": 6.8,
        "Cost (PKR/kg)": 18.0,
        "Local Availability": "Very High (Sugar Mills)",
        "Surface Area (m²/g)": 135,
        "Regeneration Cycles": 2,
    },
])

# Validation cases: real published Pakistani studies + clearly labeled multi-metal Illustrative Benchmarks
PUBLISHED_CASES = [
    {
        "case_id": "VAL-01",
        "authors": "Abbas et al. (Ca(OH)2 Precip.)",
        "year": 2011,
        "location": "Kasur Tannery Cluster, Punjab",
        "source_type": "Published Study",
        "reference": "Abbas et al. (2011), Pak. J. Sci. Ind. Res. Ser. A: Phys. Sci., 54(1), 52–56",
        "flow_m3_day": 450.0,
        "raw_ph": 8.2,
        "target_ph": 8.3,
        "adsorbent": "Rice Husk Biochar (Pyrolyzed 500°C)",
        "dose_g_l": 2.0,
        "use_precip": True,
        "use_ads": False,
        "use_mem": False,
        "target_metal": "Chromium (Cr)",
        "inlet_metals": {
            "Chromium (Cr)": 25.01,
            "Lead (Pb)": 0.0,
            "Copper (Cu)": 0.0,
            "Nickel (Ni)": 0.0,
            "Cadmium (Cd)": 0.0,
        },
        "reported_outlet_mg_l": 1.00,
        "reported_removal_pct": 96.0,
    },
    {
        "case_id": "VAL-02",
        "authors": "Abbas et al. (Alum Precip.)",
        "year": 2011,
        "location": "Kasur Tannery Cluster, Punjab",
        "source_type": "Published Study",
        "reference": "Abbas et al. (2011), Pak. J. Sci. Ind. Res. Ser. A: Phys. Sci., 54(1), 52–56",
        "flow_m3_day": 450.0,
        "raw_ph": 8.2,
        "target_ph": 8.1,
        "adsorbent": "Rice Husk Biochar (Pyrolyzed 500°C)",
        "dose_g_l": 2.0,
        "use_precip": True,
        "use_ads": False,
        "use_mem": False,
        "target_metal": "Chromium (Cr)",
        "inlet_metals": {
            "Chromium (Cr)": 25.01,
            "Lead (Pb)": 0.0,
            "Copper (Cu)": 0.0,
            "Nickel (Ni)": 0.0,
            "Cadmium (Cd)": 0.0,
        },
        "reported_outlet_mg_l": 0.986,
        "reported_removal_pct": 94.0,
    },
    {
        "case_id": "VAL-03",
        "authors": "Illustrative Benchmark",
        "year": 2026,
        "location": "Faisalabad Textile Basin (Illustrative Benchmark)",
        "source_type": "Illustrative Benchmark",
        "reference": "Illustrative Benchmark — Single-stage Cu hydroxide precipitation scenario (multi-metal cluster)",
        "flow_m3_day": 2200.0,
        "raw_ph": 9.3,
        "target_ph": 8.0,
        "adsorbent": "Acid-Activated Bentonite Clay",
        "dose_g_l": 2.5,
        "use_precip": True,
        "use_ads": False,
        "use_mem": False,
        "target_metal": "Copper (Cu)",
        "inlet_metals": {
            "Chromium (Cr)": 2.35,
            "Lead (Pb)": 0.88,
            "Copper (Cu)": 3.85,
            "Nickel (Ni)": 1.35,
            "Cadmium (Cd)": 0.16,
        },
        "reported_outlet_mg_l": 0.924,
        "reported_removal_pct": 76.0,
    },
    {
        "case_id": "VAL-04",
        "authors": "Illustrative Benchmark",
        "year": 2026,
        "location": "Gujranwala / Lahore Electroplating (Illustrative Benchmark)",
        "source_type": "Illustrative Benchmark",
        "reference": "Illustrative Benchmark — Full 4-stage multi-metal electroplating rinse train scenario",
        "flow_m3_day": 180.0,
        "raw_ph": 3.1,
        "target_ph": 9.6,
        "adsorbent": "Chitosan-Coated Natural Zeolite",
        "dose_g_l": 2.8,
        "use_precip": True,
        "use_ads": True,
        "use_mem": True,
        "target_metal": "Nickel (Ni)",
        "inlet_metals": {
            "Chromium (Cr)": 8.20,
            "Lead (Pb)": 2.65,
            "Copper (Cu)": 6.10,
            "Nickel (Ni)": 5.40,
            "Cadmium (Cd)": 0.62,
        },
        "reported_outlet_mg_l": 0.06,
        "reported_removal_pct": 98.9,
    },
]

DB_FILE = Path("cleanflow_pakistan.db")


def clamp_ph(value: float, default: float = 7.0) -> float:
    """Safely clamp pH values within physical bounds [1.0, 14.0]."""
    try:
        val = float(value)
        if val != val:  # NaN check
            return default
        return max(1.0, min(14.0, val))
    except (TypeError, ValueError):
        return default


def clamp_non_negative(value: float, upper: float = 1_000_000_000.0, default: float = 0.0) -> float:
    """Safely clamp flow rates, concentrations, and costs to non-negative bounds."""
    try:
        val = float(value)
        if val != val:  # NaN check
            return default
        return max(0.0, min(upper, val))
    except (TypeError, ValueError):
        return default


def seed_default_audits(conn: sqlite3.Connection) -> None:
    """Pre-seed 2 realistic factory audit records on first launch when plant_audits is empty."""
    cursor = conn.execute("SELECT COUNT(*) FROM plant_audits")
    row_count = cursor.fetchone()[0]
    if row_count == 0:
        seed_rows = [
            (
                "2026-12-01 10:15:00",
                "Tannery (Kasur / Sheikhupura Cluster)",
                450.0,
                8.4,
                "Rice Husk Biochar (Pyrolyzed 500°C)",
                0,
                10.70,
                0.241,
                97.4,
                21480.0,
                9512000.0,
                "COMPLIANT (Green)",
            ),
            (
                "2026-12-05 14:30:00",
                "Electroplating & Metal Finishing (Gujranwala / Lahore)",
                180.0,
                9.6,
                "Chitosan-Coated Natural Zeolite",
                1,
                8.50,
                0.032,
                99.3,
                42850.0,
                9125000.0,
                "COMPLIANT (Green)",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO plant_audits
            (timestamp, industry, flow_m3_day, target_ph, adsorbent, membrane_enabled,
             inlet_cr, outlet_cr, overall_removal_pct, daily_opex_pkr, capex_pkr, neqs_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_rows,
        )
        conn.commit()


def init_db() -> None:
    """Auto-create SQLite database, migrate missing columns, and pre-seed initial records safely."""
    try:
        with sqlite3.connect(DB_FILE) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS plant_audits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    industry TEXT NOT NULL,
                    flow_m3_day REAL NOT NULL,
                    target_ph REAL DEFAULT 8.5,
                    adsorbent TEXT NOT NULL,
                    membrane_enabled INTEGER NOT NULL,
                    inlet_cr REAL NOT NULL,
                    outlet_cr REAL NOT NULL,
                    overall_removal_pct REAL NOT NULL,
                    daily_opex_pkr REAL NOT NULL,
                    capex_pkr REAL DEFAULT 0.0,
                    neqs_status TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(plant_audits)").fetchall()
            }
            if "target_ph" not in existing_cols:
                conn.execute("ALTER TABLE plant_audits ADD COLUMN target_ph REAL DEFAULT 8.5")
            if "capex_pkr" not in existing_cols:
                conn.execute("ALTER TABLE plant_audits ADD COLUMN capex_pkr REAL DEFAULT 0.0")
            conn.commit()
            seed_default_audits(conn)
    except sqlite3.Error:
        pass


def save_audit(
    industry: str,
    flow_m3_day: float,
    target_ph: float,
    adsorbent: str,
    membrane_enabled: bool,
    inlet_cr: float,
    outlet_cr: float,
    overall_removal_pct: float,
    daily_opex_pkr: float,
    capex_pkr: float,
    neqs_status: str,
) -> bool:
    """Safely insert a validated factory audit row into SQLite."""
    try:
        init_db()
        with sqlite3.connect(DB_FILE) as conn:
            conn.execute(
                """
                INSERT INTO plant_audits
                (timestamp, industry, flow_m3_day, target_ph, adsorbent, membrane_enabled,
                 inlet_cr, outlet_cr, overall_removal_pct, daily_opex_pkr, capex_pkr, neqs_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    str(industry or "Custom Sector"),
                    clamp_non_negative(flow_m3_day, upper=100_000.0, default=100.0),
                    clamp_ph(target_ph, default=8.5),
                    str(adsorbent or "Rice Husk Biochar (Pyrolyzed 500°C)"),
                    1 if membrane_enabled else 0,
                    clamp_non_negative(inlet_cr, upper=10_000.0),
                    clamp_non_negative(outlet_cr, upper=10_000.0),
                    max(0.0, min(100.0, clamp_non_negative(overall_removal_pct, upper=100.0))),
                    clamp_non_negative(daily_opex_pkr, upper=100_000_000.0),
                    clamp_non_negative(capex_pkr, upper=10_000_000_000.0),
                    str(neqs_status or "UNKNOWN"),
                ),
            )
            conn.commit()
        return True
    except sqlite3.Error:
        return False


def fetch_audits(limit: int = 25) -> pd.DataFrame:
    """Safely retrieve recent factory audit records from SQLite."""
    try:
        init_db()
        safe_limit = max(1, min(200, int(limit)))
        with sqlite3.connect(DB_FILE) as conn:
            return pd.read_sql_query(
                "SELECT * FROM plant_audits ORDER BY id DESC LIMIT ?",
                conn,
                params=(safe_limit,),
            )
    except (sqlite3.Error, ValueError, TypeError):
        return pd.DataFrame()


def clear_audits() -> bool:
    """Safely delete all rows from plant_audits."""
    try:
        init_db()
        with sqlite3.connect(DB_FILE) as conn:
            conn.execute("DELETE FROM plant_audits")
            conn.commit()
        return True
    except sqlite3.Error:
        return False


init_db()