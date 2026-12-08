import numpy as np
from scipy.integrate import quad

# =============================================================================
# 1. GEOMETRY: High-Pressure Channel, Pattern b (Cao et al., 2019, Figs. 3a & 4)
# =============================================================================
L_cell  = 0.31e-3    # Unit-cell axial pitch [m]
W_cell  = 0.31e-3    # Unit-cell transverse pitch [m]
H       = 40e-6      # Channel / pillar height [m]
delta_w = 105e-6     # Glass wafer / separating wall thickness [m]
W_chan  = 9.5e-3     # Total channel width [m] (use 8.1e-3 if matching 2017 etched width)

d_top   = 0.20e-3    # Pillar top diameter [m]
d_bot   = 0.28e-3    # Pillar bottom diameter [m]
r_top   = d_top / 2
r_bot   = d_bot / 2

# Isotropic wet-etch radial profile from z = 0 (top) to z = H (bottom)
# Since r_bot - r_top = H, the etch arc is an exact quarter-circle of radius H
def r_iso(z):
    return r_bot - np.sqrt(H**2 - z**2)

# Volumes and Porosity (Eq. 7)
A_cell = L_cell * W_cell
V_tot  = A_cell * H
V_pil, _ = quad(lambda z: np.pi * r_iso(z)**2, 0, H)
V_fl   = V_tot - V_pil
eps    = V_fl / V_tot

# Wetted Surface Areas
A_top_open = A_cell - np.pi * r_top**2
A_bot_open = A_cell - np.pi * r_bot**2
# Surface of revolution: dA = 2*pi*r(z)*sqrt(1 + (dr/dz)^2) dz = 2*pi*r(z)*(H/sqrt(H^2-z^2)) dz
A_pil_side, _ = quad(lambda z: 2 * np.pi * r_iso(z) * H / np.sqrt(H**2 - z**2), 0, H)
A_wetted   = A_top_open + A_bot_open + A_pil_side

# Hydraulic Diameter (Eq. 7: D_h = 4 * eps * V_tot / A_wetted)
D_h = 4.0 * V_fl / A_wetted

# =============================================================================
# 2. FLUID & SOLID PROPERTIES (N2 at 8.0 MPa, 300 K; Borosilicate Glass)
# =============================================================================
# rho_f = 89.5         # N2 density [kg/m^3]
# cp_f  = 1140.0       # N2 specific heat [J/(kg*K)]
# k_f   = 0.030        # N2 thermal conductivity [W/(m*K)]
# Pr    = 0.76         # N2 Prandtl number [-]

# rho_g = 2230.0       # Borosilicate glass density [kg/m^3]
# cp_g  = 750.0        # Borosilicate glass specific heat [J/(kg*K)]
# k_g   = 1.14         # Borosilicate glass thermal conductivity [W/(m*K)]

# =============================================================================
# 2b. FLUID & SOLID PROPERTIES (N2 at 8.0 MPa, 97 K; Borosilicate Glass)
# =============================================================================
rho_f = 730.0        # N2 density at 97 K, 8.0 MPa [kg/m^3]
cp_f  = 2000.0       # N2 specific heat [J/(kg*K)]
k_f   = 0.115        # N2 thermal conductivity [W/(m*K)]
Pr    = 1.68         # N2 Prandtl number (Cao et al., 2019, Fig. 6a)

rho_g = 2230.0       # Borosilicate glass density [kg/m^3]
cp_g  = 240.0        # Borosilicate glass specific heat at 97 K [J/(kg*K)]
k_g   = 0.568        # Borosilicate glass conductivity at 97 K [W/(m*K)]

Re       = 150.0     # Operating Reynolds number [-]
mdot_tot = 15.0e-6   # Total cooler mass flow rate [kg/s] (15 mg/s, Table 1)

# =============================================================================
# 3. CONVECTION RESISTANCES (Cao et al., 2019, Eqs. 2, 16 & 17)
# =============================================================================
# Pattern b correlations (50 <= Re < 300):
Nu_top = 0.489 * (Re**0.535) * (Pr**0.319)   # Eq. (16): Isothermal top wall
Nu_bot = 0.238 * (Re**0.637) * (Pr**0.397)   # Eq. (17): Isothermal bottom wall

h_top = (k_f * Nu_top) / D_h
h_bot = (k_f * Nu_bot) / D_h
h_pil = 0.5 * (h_top + h_bot)                # Mean h on pillar sidewall

R_conv_top = 1.0 / (h_top * A_top_open)
R_conv_pil = 1.0 / (h_pil * A_pil_side)
R_conv_bot = 1.0 / (h_bot * A_bot_open)

# =============================================================================
# 4. CONDUCTION RESISTANCES THROUGH PILLAR (1D Integral)
# =============================================================================
# R = integral dz / (k_g * pi * r(z)^2), split at mid-plane z = H/2
R_pil_top, _ = quad(lambda z: 1.0 / (k_g * np.pi * r_iso(z)**2), 0, H / 2)
R_pil_bot, _ = quad(lambda z: 1.0 / (k_g * np.pi * r_iso(z)**2), H / 2, H)

# =============================================================================
# 5. THERMAL CAPACITANCES & ADVECTION COEFFICIENT
# =============================================================================
C_top = rho_g * cp_g * (A_cell * delta_w)
C_bot = rho_g * cp_g * (A_cell * delta_w)
C_pil = rho_g * cp_g * V_pil
C_fl  = rho_f * cp_f * V_fl

mdot_cell = mdot_tot * (W_cell / W_chan)
mdot_cp   = mdot_cell * cp_f

# =============================================================================
# 6. OUTPUT SUMMARY FOR LTSPICE
# =============================================================================
print(f"--- Geometry Check ---")
print(f"Porosity (eps)  = {eps:.4f}  (Cao et al. 2019: 0.612)")
print(f"Hydraulic D_h   = {D_h*1e6:.2f} um")
print(f"Nu_top / Nu_bot = {Nu_top:.3f} / {Nu_bot:.3f}\n")

print(f"--- LTspice Resistors [Ohm = K/W] ---")
print(f"R_pil_top  = {R_pil_top:.1f}")
print(f"R_pil_bot  = {R_pil_bot:.1f}")
print(f"R_conv_top = {R_conv_top:.1f}")
print(f"R_conv_pil = {R_conv_pil:.1f}")
print(f"R_conv_bot = {R_conv_bot:.1f}\n")

print(f"--- LTspice Capacitors [uF = uJ/K] ---")
print(f"C_top = {C_top*1e6:.2f}u")
print(f"C_bot = {C_bot*1e6:.2f}u")
print(f"C_pil = {C_pil*1e6:.2f}u")
print(f"C_fl  = {C_fl*1e6:.2f}u\n")

print(f"--- Advection Coefficient [W/K] ---")
print(f"mdot_cell = {mdot_cell*1e6:.3f} mg/s")
print(f"mdot_cp   = {mdot_cp:.3e}")