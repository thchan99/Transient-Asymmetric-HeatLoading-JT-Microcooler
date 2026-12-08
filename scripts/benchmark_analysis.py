"""
Benchmark Analysis: 3D Ansys Fluent CHT vs. 1D LTspice RC Thermal Network
Isotropically Etched Borosilicate Glass JT Microcooler Pillar Array (Pattern b)
Operating Conditions: 8.0 MPa N2, Re = 150, 1.0 mW Asymmetric Step Load (300 K & 97 K)

Inputs in cases/:
    - 97k-transient-top.out
    - 97k-transient-bot.out
    - 300k-transient-top.out
    - 300k-transient-bot.out

Outputs written to benchmark_results/:
    - fluent_summary.csv
    - ltspice_vs_fluent_benchmark.csv
    - fig_fluent_vs_ltspice_transients.png
    - fig_benchmark_bars.png
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad, solve_ivp
import matplotlib.pyplot as plt

# =============================================================================
# 1. CONFIGURATION & OPERATING PARAMETERS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "cases"
OUT_DIR = BASE_DIR / "benchmark_results"

Q_IN_W = 1.0e-3  # 1.0 mW step heat load on the 0.0961 mm^2 unit-cell footprint

# Unit-cell geometry (Cao et al., 2019, Pattern b)
GEOM = {
    "L_cell": 0.31e-3,   # Axial pitch [m]
    "W_cell": 0.31e-3,   # Transverse pitch [m]
    "H": 40e-6,          # Channel / pillar height [m]
    "delta_w": 105e-6,   # Glass wafer thickness [m]
    "W_chan": 9.5e-3,    # Total channel width [m]
    "r_top": 0.10e-3,    # Pillar top radius [m]
    "r_bot": 0.14e-3,    # Pillar bottom radius [m]
    "Re": 150.0,         # Operating Reynolds number [-]
    "mdot_tot": 15.0e-6, # Total cooler mass flow rate [kg/s] (15 mg/s)
}

PROPS = {
    "97K": {
        "T_in": 97.0,
        "rho_f": 730.0,
        "cp_f": 2000.0,
        "k_f": 0.115,
        "Pr": 1.68,
        "rho_g": 2230.0,
        "cp_g": 240.0,
        "k_g": 0.568,
        "mdot_fluent": 8.416e-7,  # kg/s (Re = 150, 0.155 mm half-width symmetry domain)
        "dp_cao": 533.11,         # Pa (Cao et al., 2019 Eq. 24 over 620 um)
    },
    "300K": {
        "T_in": 300.0,
        "rho_f": 89.5,
        "cp_f": 1140.0,
        "k_f": 0.030,
        "Pr": 0.76,
        "rho_g": 2230.0,
        "cp_g": 750.0,
        "k_g": 1.14,
        "mdot_fluent": 1.742415e-7,  # kg/s (Re = 150, 0.155 mm half-width symmetry domain)
        "dp_cao": 186.39,            # Pa (Cao et al., 2019 Eq. 24 over 620 um)
    },
}

CASES = {
    "97K_top": {
        "candidates": ["97k-transient-top.out"],
        "regime": "97K",
        "heated": "top",
    },
    "97K_bot": {
        "candidates": ["97k-transient-bot.out"],
        "regime": "97K",
        "heated": "bot",
    },
    "300K_top": {
        "candidates": ["300k-transient-top.out"],
        "regime": "300K",
        "heated": "top",
    },
    "300K_bot": {
        "candidates": ["300k-transient-bot.out"],
        "regime": "300K",
        "heated": "bot",
    },
}

# Published Table 1 values from 1D LTspice RC network simulations
LTSPICE_TABLE1 = {
    "300K_top": {
        "dT_max_K": 4.45,
        "dT_top_bot_K": 0.35,
        "wall_to_fl_K": 2.66,
        "grad_ratio_pct": 13.0,
        "dT_fl_K": 1.79,
        "tau90_ms": 450.0,
    },
    "300K_bot": {
        "dT_max_K": 4.67,
        "dT_top_bot_K": 0.57,
        "wall_to_fl_K": 2.88,
        "grad_ratio_pct": 20.0,
        "dT_fl_K": 1.79,
        "tau90_ms": 450.0,
    },
    "97K_top": {
        "dT_max_K": 1.71,
        "dT_top_bot_K": 0.45,
        "wall_to_fl_K": 0.70,
        "grad_ratio_pct": 64.0,
        "dT_fl_K": 1.02,
        "tau90_ms": 55.0,
    },
    "97K_bot": {
        "dT_max_K": 2.01,
        "dT_top_bot_K": 0.75,
        "wall_to_fl_K": 1.00,
        "grad_ratio_pct": 75.0,
        "dT_fl_K": 1.02,
        "tau90_ms": 55.0,
    },
}


# =============================================================================
# 2. 1D LUMPED-PARAMETER RC NETWORK SOLVER (MIRRORS LTSPICE)
# =============================================================================
def compute_unit_cell_geometry() -> dict:
    """Exact integral geometry for isotropically etched Pattern b pillar."""
    H = GEOM["H"]
    r_top = GEOM["r_top"]
    r_bot = GEOM["r_bot"]
    A_cell = GEOM["L_cell"] * GEOM["W_cell"]
    V_tot = A_cell * H

    r_iso = lambda z: r_bot - np.sqrt(H**2 - z**2)
    V_pil, _ = quad(lambda z: np.pi * r_iso(z)**2, 0.0, H)
    V_fl = V_tot - V_pil
    eps = V_fl / V_tot

    A_top_open = A_cell - np.pi * r_top**2
    A_bot_open = A_cell - np.pi * r_bot**2
    A_pil_side, _ = quad(
        lambda z: 2.0 * np.pi * r_iso(z) * H / np.sqrt(H**2 - z**2), 0.0, H
    )
    A_wetted = A_top_open + A_bot_open + A_pil_side
    D_h = 4.0 * V_fl / A_wetted

    return {
        "A_cell": A_cell,
        "V_pil": V_pil,
        "V_fl": V_fl,
        "eps": eps,
        "A_top_open": A_top_open,
        "A_bot_open": A_bot_open,
        "A_pil_side": A_pil_side,
        "D_h": D_h,
        "r_iso": r_iso,
    }


def solve_1d_rc_transient(regime: str, heated: str, t_eval: np.ndarray) -> dict:
    """
    Integrates the exact 4-node RC ODE system (T_top, T_pil, T_bot, T_fl)
    corresponding to the LTspice thermal network for direct waveform overlay.
    """
    g = compute_unit_cell_geometry()
    p = PROPS[regime]
    H = GEOM["H"]
    Re = GEOM["Re"]

    # Cao et al. (2019) Pattern b Nusselt correlations (Eqs. 16 & 17)
    Nu_top = 0.489 * (Re**0.535) * (p["Pr"]**0.319)
    Nu_bot = 0.238 * (Re**0.637) * (p["Pr"]**0.397)
    h_top = (p["k_f"] * Nu_top) / g["D_h"]
    h_bot = (p["k_f"] * Nu_bot) / g["D_h"]
    h_pil = 0.5 * (h_top + h_bot)

    R_conv_top = 1.0 / (h_top * g["A_top_open"])
    R_conv_pil = 1.0 / (h_pil * g["A_pil_side"])
    R_conv_bot = 1.0 / (h_bot * g["A_bot_open"])

    r_iso = g["r_iso"]
    R_pil_top, _ = quad(lambda z: 1.0 / (p["k_g"] * np.pi * r_iso(z)**2), 0.0, H / 2.0)
    R_pil_bot, _ = quad(lambda z: 1.0 / (p["k_g"] * np.pi * r_iso(z)**2), H / 2.0, H)

    C_top = p["rho_g"] * p["cp_g"] * (g["A_cell"] * GEOM["delta_w"])
    C_bot = p["rho_g"] * p["cp_g"] * (g["A_cell"] * GEOM["delta_w"])
    C_pil = p["rho_g"] * p["cp_g"] * g["V_pil"]
    C_fl = p["rho_f"] * p["cp_f"] * g["V_fl"]

    mdot_cell = GEOM["mdot_tot"] * (GEOM["W_cell"] / GEOM["W_chan"])
    mdot_cp = mdot_cell * p["cp_f"]

    Q_top = Q_IN_W if heated == "top" else 0.0
    Q_bot = Q_IN_W if heated == "bot" else 0.0

    def rhs(_t, y):
        dT_top, dT_pil, dT_bot, dT_fl = y
        dt_top = (Q_top - (dT_top - dT_pil) / R_pil_top - (dT_top - dT_fl) / R_conv_top) / C_top
        dt_pil = ((dT_top - dT_pil) / R_pil_top - (dT_pil - dT_bot) / R_pil_bot - (dT_pil - dT_fl) / R_conv_pil) / C_pil
        dt_bot = (Q_bot + (dT_pil - dT_bot) / R_pil_bot - (dT_bot - dT_fl) / R_conv_bot) / C_bot
        dt_fl = ((dT_top - dT_fl) / R_conv_top + (dT_pil - dT_fl) / R_conv_pil + (dT_bot - dT_fl) / R_conv_bot - mdot_cp * dT_fl) / C_fl
        return [dt_top, dt_pil, dt_bot, dt_fl]

    sol = solve_ivp(rhs, [t_eval[0], t_eval[-1]], [0.0, 0.0, 0.0, 0.0], method="Radau", t_eval=t_eval)
    return {
        "t_s": sol.t,
        "dT_top": sol.y[0],
        "dT_pil": sol.y[1],
        "dT_bot": sol.y[2],
        "dT_fl": sol.y[3],
    }


# =============================================================================
# 3. ROBUST FLUENT .OUT FILE PARSER
# =============================================================================
def resolve_case_file(candidates: list[str]) -> Path | None:
    for fn in candidates:
        p = DATA_DIR / fn
        if p.exists():
            return p
    return None


def load_fluent_out(filepath: Path) -> pd.DataFrame:
    """
    Parses an Ansys Fluent Report File (.out).
    - Automatically maps columns from the parenthesized header line.
    - Handles differing column orders and resumed/appended files cleanly.
    """
    columns = None
    rows = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue

            if stripped.startswith("(") and stripped.endswith(")"):
                if columns is None:
                    columns = re.findall(r'"([^"]+)"', stripped)
                continue

            parts = stripped.split()
            try:
                vals = [float(x) for x in parts]
                if columns is not None and len(vals) == len(columns):
                    rows.append(vals)
            except ValueError:
                continue

    if not columns or not rows:
        raise ValueError(f"Could not parse valid data from {filepath}")

    df = pd.DataFrame(rows, columns=columns)
    df = df.sort_values("flow-time").drop_duplicates(subset=["flow-time"], keep="last")
    return df.reset_index(drop=True)


# =============================================================================
# 4. METRIC EXTRACTION
# =============================================================================
def calc_tau90_ms(time_s: np.ndarray, signal: np.ndarray) -> float:
    """Linearly interpolates the 90% rise time (ms) relative to final value."""
    y0, y_end = signal[0], signal[-1]
    if np.isclose(y_end, y0):
        return np.nan
    target = y0 + 0.90 * (y_end - y0)
    idx = np.where(signal >= target)[0]
    if len(idx) == 0 or idx[0] == 0:
        return np.nan
    i = idx[0]
    t_interp = np.interp(target, [signal[i - 1], signal[i]], [time_s[i - 1], time_s[i]])
    return float(t_interp * 1e3)


def calc_crossover_ms(time_s: np.ndarray, t_unheated: np.ndarray, t_fl: np.ndarray) -> float:
    """Finds the time (ms) when the unheated wafer overtakes the fluid temperature."""
    diff = t_unheated - t_fl
    for i in range(2, len(diff)):
        if diff[i - 1] < 0.0 and diff[i] >= 0.0:
            t_cross = np.interp(0.0, [diff[i - 1], diff[i]], [time_s[i - 1], time_s[i]])
            return float(t_cross * 1e3)
    return np.nan


def analyze_case(name: str, cfg: dict, filepath: Path) -> tuple[dict, pd.DataFrame]:
    df = load_fluent_out(filepath)
    p = PROPS[cfg["regime"]]
    T_in = p["T_in"]
    last = df.iloc[-1]

    heated_col = "t_top" if cfg["heated"] == "top" else "t_bot"
    unheated_col = "t_bot" if cfg["heated"] == "top" else "t_top"

    t_s = df["flow-time"].to_numpy()
    t_heated_arr = df[heated_col].to_numpy()
    t_unheated_arr = df[unheated_col].to_numpy()
    t_fl_arr = df["t_fl"].to_numpy()

    # Temperature rises at final time step
    dT_max = last["delta_t_max"] - T_in
    dT_heated = last[heated_col] - T_in
    dT_unheated = last[unheated_col] - T_in
    dT_pil1 = last["t_pil1"] - T_in
    dT_pil2 = last["t_pil2"] - T_in
    dT_pil_avg = 0.5 * (dT_pil1 + dT_pil2)
    dT_pil_wake = dT_pil2 - dT_pil1
    dT_fl = last["t_fl"] - T_in
    dT_out = last["t_out"] - T_in

    # Gradients & ratios
    dT_vol_grad = abs(last["t_top"] - last["t_bot"])
    dT_surf_grad = abs(last["delta_t_top-bot"])
    wall_to_fl = last[heated_col] - last["t_fl"]
    grad_ratio_pct = (dT_vol_grad / wall_to_fl) * 100.0 if wall_to_fl > 0 else np.nan

    # First Law energy balance
    Q_out_mW = p["mdot_fluent"] * p["cp_f"] * dT_out * 1e3
    energy_bal_pct = (Q_out_mW / (Q_IN_W * 1e3)) * 100.0

    # Hydrodynamic validation vs. Cao et al. (2019)
    dp_pa = last["delta_p"]
    dp_err_pct = ((dp_pa - p["dp_cao"]) / p["dp_cao"]) * 100.0

    # Transient timing
    tau90_heated = calc_tau90_ms(t_s, t_heated_arr)
    tau90_unheated = calc_tau90_ms(t_s, t_unheated_arr)
    t_cross_ms = calc_crossover_ms(t_s, t_unheated_arr, t_fl_arr)

    summary = {
        "Case": name,
        "File": filepath.name,
        "t_end (ms)": last["flow-time"] * 1e3,
        "dP (Pa)": dp_pa,
        "dP vs Cao (%)": dp_err_pct,
        "Q_out (mW)": Q_out_mW,
        "Energy Bal (%)": energy_bal_pct,
        "dT_max (K)": dT_max,
        "dT_heated_vol (K)": dT_heated,
        "dT_pil1 (K)": dT_pil1,
        "dT_pil2 (K)": dT_pil2,
        "dT_pil_avg (K)": dT_pil_avg,
        "Pillar Wake dT (K)": dT_pil_wake,
        "dT_unheated_vol (K)": dT_unheated,
        "dT_fl (K)": dT_fl,
        "dT_out (K)": dT_out,
        "dT_top-bot_vol (K)": dT_vol_grad,
        "dT_top-bot_surf (K)": dT_surf_grad,
        "Wall-to-Fl (K)": wall_to_fl,
        "Grad/Wall-Fl (%)": grad_ratio_pct,
        "tau90_heated (ms)": tau90_heated,
        "tau90_unheated (ms)": tau90_unheated,
        "t_crossover (ms)": t_cross_ms,
    }
    return summary, df


# =============================================================================
# 5. BENCHMARK COMPARISON TABLE & PLOTS
# =============================================================================
def build_benchmark_table(fluent_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in fluent_df.iterrows():
        case = r["Case"]
        ref = LTSPICE_TABLE1[case]
        rows.append({
            "Case": case,
            "LTspice dT_max (K)": ref["dT_max_K"],
            "Fluent dT_max (K)": r["dT_max (K)"],
            "dT_max Ratio (3D/1D)": r["dT_max (K)"] / ref["dT_max_K"],
            "LTspice dT_top-bot (K)": ref["dT_top_bot_K"],
            "Fluent dT_top-bot_vol (K)": r["dT_top-bot_vol (K)"],
            "Fluent dT_top-bot_surf (K)": r["dT_top-bot_surf (K)"],
            "LTspice Grad/WF (%)": ref["grad_ratio_pct"],
            "Fluent Grad/WF (%)": r["Grad/Wall-Fl (%)"],
            "LTspice tau90 (ms)": ref["tau90_ms"],
            "Fluent tau90_h (ms)": r["tau90_heated (ms)"],
            "Fluent tau90_u (ms)": r["tau90_unheated (ms)"],
            "Crossover (ms)": r["t_crossover (ms)"],
            "Energy Bal (%)": r["Energy Bal (%)"],
        })
    return pd.DataFrame(rows)


def plot_transients(dfs: dict[str, pd.DataFrame]):
    """2x2 transient comparison overlaying 3D Fluent CHT and 1D LTspice RC curves."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
    order = ["300K_top", "300K_bot", "97K_top", "97K_bot"]
    titles = {
        "300K_top": "300 K — Top-Wall Heating (1.0 mW)",
        "300K_bot": "300 K — Bottom-Wall Heating (1.0 mW)",
        "97K_top": "97 K — Top-Wall Heating (1.0 mW)",
        "97K_bot": "97 K — Bottom-Wall Heating (1.0 mW)",
    }

    for ax, case in zip(axes.flat, order):
        if case not in dfs:
            ax.set_visible(False)
            continue
        df = dfs[case]
        cfg = CASES[case]
        T_in = PROPS[cfg["regime"]]["T_in"]
        t_s = df["flow-time"].to_numpy()
        t_ms = t_s * 1e3

        # Solve 1D RC model on the same time span for direct overlay
        rc = solve_1d_rc_transient(cfg["regime"], cfg["heated"], t_s)

        # 3D Fluent curves (solid)
        ax.plot(t_ms, df["delta_t_max"] - T_in, "k-", lw=1.6, label=r"3D Peak Outer Wall ($\Delta T_{\max}$)")
        ax.plot(t_ms, df["t_top"] - T_in, "#d62728", lw=1.8, label="3D Top Wafer (vol-avg)")
        ax.plot(t_ms, df["t_bot"] - T_in, "#1f77b4", lw=1.8, label="3D Bottom Wafer (vol-avg)")
        ax.plot(t_ms, 0.5 * (df["t_pil1"] + df["t_pil2"]) - T_in, "#2ca02c", lw=1.4, label="3D Pillars (avg)")
        ax.plot(t_ms, df["t_fl"] - T_in, "#17becf", lw=1.6, label=r"3D Fluid $N_2$ (vol-avg)")

        # 1D LTspice RC curves (dashed)
        ax.plot(t_ms, rc["dT_top"], "#d62728", ls="--", lw=1.2, alpha=0.8, label="1D RC Top Wafer")
        ax.plot(t_ms, rc["dT_bot"], "#1f77b4", ls="--", lw=1.2, alpha=0.8, label="1D RC Bottom Wafer")
        ax.plot(t_ms, rc["dT_fl"], "#17becf", ls="--", lw=1.2, alpha=0.8, label="1D RC Fluid")

        ax.set_title(titles[case], fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel(r"Temperature Rise, $\Delta T$ (K)")
        ax.grid(True, alpha=0.3)
        if case == "300K_top":
            ax.legend(fontsize=7.5, ncol=2, loc="lower right")

    fig.suptitle(
        "3D Ansys Fluent CHT (Solid) vs. 1D LTspice RC Network (Dashed)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUT_DIR / "fig_fluent_vs_ltspice_transients.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_benchmark_bars(bench_df: pd.DataFrame):
    """Side-by-side bar charts of Peak Rise, Wafer Gradient, and Internal Ratio."""
    cases = bench_df["Case"].tolist()
    x = np.arange(len(cases))
    w = 0.28

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=150)

    # Panel 1: Peak Wall Temp Rise
    axes[0].bar(x - w / 2, bench_df["LTspice dT_max (K)"], w, label="1D LTspice", color="#4c72b0")
    axes[0].bar(x + w / 2, bench_df["Fluent dT_max (K)"], w, label="3D Fluent CHT", color="#dd8452")
    axes[0].set_title(r"Peak Wall Rise ($\Delta T_{\max}$)", fontweight="bold")
    axes[0].set_ylabel(r"$\Delta T_{\max}$ (K)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cases, rotation=20)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Top-to-Bottom Wafer Gradient
    axes[1].bar(x - w, bench_df["LTspice dT_top-bot (K)"], w, label="1D LTspice", color="#4c72b0")
    axes[1].bar(x, bench_df["Fluent dT_top-bot_vol (K)"], w, label="3D Vol-Avg", color="#dd8452")
    axes[1].bar(x + w, bench_df["Fluent dT_top-bot_surf (K)"], w, label="3D Outer Faces", color="#c44e52")
    axes[1].set_title(r"Wafer-to-Wafer Gradient ($\Delta T_{\mathrm{top-bot}}$)", fontweight="bold")
    axes[1].set_ylabel(r"$\Delta T_{\mathrm{top-bot}}$ (K)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cases, rotation=20)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Internal Solid Gradient / Wall-to-Fluid Ratio
    axes[2].bar(x - w / 2, bench_df["LTspice Grad/WF (%)"], w, label="1D LTspice", color="#4c72b0")
    axes[2].bar(x + w / 2, bench_df["Fluent Grad/WF (%)"], w, label="3D Fluent CHT", color="#dd8452")
    axes[2].set_title("Internal Solid / Wall-to-Fluid Ratio", fontweight="bold")
    axes[2].set_ylabel("Ratio (%)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cases, rotation=20)
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    out_path = OUT_DIR / "fig_benchmark_bars.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# =============================================================================
# 6. MAIN EXECUTION
# =============================================================================
def main():
    summaries = []
    dfs = {}

    for name, cfg in CASES.items():
        fp = resolve_case_file(cfg["candidates"])
        if fp is None:
            print(f"[SKIP] No file found for {name} (checked {cfg['candidates']})")
            continue
        summary, df = analyze_case(name, cfg, fp)
        summaries.append(summary)
        dfs[name] = df

    if not summaries:
        print("No .out files found in DATA_DIR.")
        return

    fluent_df = pd.DataFrame(summaries)
    bench_df = build_benchmark_table(fluent_df)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", "{:.2f}".format)

    print("\n=== 3D FLUENT CHT SUMMARY ===")
    print(fluent_df.to_string(index=False))

    print("\n=== 1D LTSPICE vs. 3D FLUENT BENCHMARK ===")
    print(bench_df.to_string(index=False))

    fluent_df.to_csv(OUT_DIR / "fluent_summary.csv", index=False)
    bench_df.to_csv(OUT_DIR / "ltspice_vs_fluent_benchmark.csv", index=False)
    print(f"\nSaved CSV tables to: {OUT_DIR}/")

    plot_transients(dfs)
    plot_benchmark_bars(bench_df)


if __name__ == "__main__":
    main()
