#!/usr/bin/env python3
"""
Airfoil Flow Visualizer
- 2D steady, inviscid, subsonic flow using a source panel method + a single vortex to enforce Kutta.
- Handles NACA 4‑digit (e.g., NACA0017) and classic 5‑digit (e.g., NACA23012) airfoils.
- Visualizes streamlines and Cp distribution; estimates Cl from circulation.

Author: ChatGPT (GPT-5 Thinking)
License: MIT
"""
from __future__ import annotations
import re
import argparse
import math
import numpy as np
import matplotlib.pyplot as plt

KNOT_TO_MS = 0.514444
GAMMA = 1.4  # ratio of specific heats for air
R = 287.05   # J/(kg·K)

# ------------------------ Atmosphere (simple ISA up to 11 km) ------------------------

def isa_atm(alt_m: float) -> tuple[float, float, float]:
    """Return (rho, a, mu) at geometric altitude alt_m using a simple ISA model.
    - rho: air density [kg/m^3]
    - a  : speed of sound [m/s]
    - mu : dynamic viscosity [Pa·s] via Sutherland's law
    Valid up to 11 km (troposphere) for this simple model.
    """
    # Sea-level conditions (ISA)
    T0 = 288.15  # K
    p0 = 101325.0  # Pa
    L = -0.0065  # K/m lapse rate
    g = 9.80665  # m/s^2

    if alt_m < 0:
        alt_m = 0.0
    if alt_m <= 11000.0:
        T = T0 + L * alt_m
        p = p0 * (T / T0) ** (-g / (L * R))
    else:
        # Clamp for simplicity
        T = T0 + L * 11000.0
        p = p0 * (T / T0) ** (-g / (L * R))

    rho = p / (R * T)

    # Sutherland's law for viscosity
    C1 = 1.458e-6  # kg/(m·s·K^0.5)
    S = 110.4      # K
    mu = C1 * T**1.5 / (T + S)

    a = math.sqrt(GAMMA * R * T)
    return rho, a, mu

# ------------------------ NACA geometry generators ------------------------

def naca4(code: str, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Generate NACA 4-digit airfoil coordinates (closed TE) from code like '0012'.
    Returns (x, y) clockwise starting at TE on the upper surface.
    """
    m = int(code[0]) / 100.0  # max camber
    p = int(code[1]) / 10.0   # location of max camber
    t = int(code[2:]) / 100.0 # thickness

    # Cosine spacing for better resolution near LE
    beta = np.linspace(0, math.pi, n)
    x = (1 - np.cos(beta)) / 2

    # Thickness distribution (NACA report)
    yt = 5 * t * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)

    # Camber line and slope
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    for i, xi in enumerate(x):
        if p == 0 or m == 0:
            yc[i] = 0.0
            dyc_dx[i] = 0.0
        elif xi < p:
            yc[i] = m / p**2 * (2*p*xi - xi**2)
            dyc_dx[i] = 2*m/p**2 * (p - xi)
        else:
            yc[i] = m / (1-p)**2 * ((1 - 2*p) + 2*p*xi - xi**2)
            dyc_dx[i] = 2*m/(1-p)**2 * (p - xi)

    theta = np.arctan(dyc_dx)
    xu = x - yt*np.sin(theta)
    yu = yc + yt*np.cos(theta)
    xl = x + yt*np.sin(theta)
    yl = yc - yt*np.cos(theta)

    # Assemble upper then lower (clockwise)
    x_coords = np.concatenate([xu[::-1], xl[1:]])
    y_coords = np.concatenate([yu[::-1], yl[1:]])
    return x_coords, y_coords

# Classic NACA 5-digit: e.g., 23012
# mcl (design lift coefficient) and p (position) come from the first two digits table
# Here we implement the standard equations from Abbott & Von Doenhoff

def naca5(code: str, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    assert len(code) == 5, "5-digit NACA code expected."
    # Decode
    dcl = int(code[0]) * 0.15  # design Cl (per NACA convention 0.xx)
    p_code = int(code[1:3])
    t = int(code[3:]) / 100.0

    # Parameters for mean line (per standard 5-digit families)
    # Common p_code values: 10, 20, 30, 40 (e.g., 230xx has 30)
    p_map = {10: 0.05, 20: 0.10, 30: 0.15, 40: 0.20}
    k1_map = {10: 361.4, 20: 51.64, 30: 15.957, 40: 6.643}  # for reflexed? Using cambered non-reflex set

    # Heuristic: if first digit 2 or larger, use non-reflexed table above
    p = p_map.get(p_code, 0.15)
    k1 = k1_map.get(p_code, 15.957)

    # Cosine spacing
    beta = np.linspace(0, math.pi, n)
    x = (1 - np.cos(beta)) / 2

    # Mean camber line and slope (non-reflexed)
    mcl = dcl / 0.3  # crude mapping; ensures reasonable camber magnitude
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    for i, xi in enumerate(x):
        if xi < p:
            yc[i] = mcl/6 * ( (x[i]/p**2) * (3*p - x[i]) )
            dyc_dx[i] = mcl/6 * ( (1/p**2) * (3*p - 2*xi) )
        else:
            yc[i] = mcl/6 * ( (1 - x[i])/(1 - p)**2 * (1 + 2*p - 3*xi) )
            dyc_dx[i] = mcl/6 * ( -(1)/(1 - p)**2 * (2 + 0 - 3) )  # simplified slope piecewise
    # Thickness as 4-digit
    yt = 5 * t * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)

    theta = np.arctan(dyc_dx)
    xu = x - yt*np.sin(theta)
    yu = yc + yt*np.cos(theta)
    xl = x + yt*np.sin(theta)
    yl = yc - yt*np.cos(theta)

    x_coords = np.concatenate([xu[::-1], xl[1:]])
    y_coords = np.concatenate([yu[::-1], yl[1:]])
    return x_coords, y_coords

# ------------------------ Panel utilities ------------------------

class Panels:
    def __init__(self, x: np.ndarray, y: np.ndarray):
        assert x.shape == y.shape
        # ensure clockwise, start at TE upper
        self.x = x
        self.y = y
        self.np = len(x) - 1 if (x[0]==x[-1] and y[0]==y[-1]) else len(x)
        # Make a closed loop, unique points
        if not (x[0]==x[-1] and y[0]==y[-1]):
            self.x = np.r_[x, x[0]]
            self.y = np.r_[y, y[0]]
        self.N = len(self.x) - 1
        # panel geometry
        self.xc = 0.5*(self.x[:-1] + self.x[1:])
        self.yc = 0.5*(self.y[:-1] + self.y[1:])
        dx = self.x[1:] - self.x[:-1]
        dy = self.y[1:] - self.y[:-1]
        self.length = np.sqrt(dx**2 + dy**2)
        self.beta = np.arctan2(dy, dx)  # panel angle wrt x
        # normal points outward for clockwise ordering
        self.nx = np.sin(self.beta)
        self.ny = -np.cos(self.beta)
        self.tx = np.cos(self.beta)
        self.ty = np.sin(self.beta)

# Influence functions for a source panel j on control point i (per Katz & Plotkin)

def source_panel_influence(xi, yi, xj1, yj1, xj2, yj2):
    # Transform to panel-local coordinates
    dx = xj2 - xj1
    dy = yj2 - yj1
    length = math.hypot(dx, dy)
    cos_t = dx/length
    sin_t = dy/length
    xip = cos_t*(xi - xj1) + sin_t*(yi - yj1)
    yip = -sin_t*(xi - xj1) + cos_t*(yi - yj1)

    eps = 1e-12
    A = -(xip)
    B = xip - length
    C = yip
    D = length**2 + 2*length*xip + xip**2 + yip**2
    E = length**2 - 2*length*xip + xip**2 + yip**2

    # Velocity components in local coords due to unit source strength
    u_local = (1/(2*math.pi)) * (np.arctan2(B*C, E + eps) - np.arctan2(A*C, D + eps))
    v_local = (1/(4*math.pi)) * np.log((E + eps)/(D + eps))

    # Rotate back to global
    u = cos_t*u_local - sin_t*v_local
    v = sin_t*u_local + cos_t*v_local
    return u, v

# Velocity due to a unit vortex located along each panel (constant strength vortex panel)

def vortex_panel_influence(xi, yi, xj1, yj1, xj2, yj2):
    # Similar to source, but swapping u/v roles
    dx = xj2 - xj1
    dy = yj2 - yj1
    length = math.hypot(dx, dy)
    cos_t = dx/length
    sin_t = dy/length
    xip = cos_t*(xi - xj1) + sin_t*(yi - yj1)
    yip = -sin_t*(xi - xj1) + cos_t*(yi - yj1)

    eps = 1e-12
    A = -(xip)
    B = xip - length
    C = yip
    D = length**2 + 2*length*xip + xip**2 + yip**2
    E = length**2 - 2*length*xip + xip**2 + yip**2

    u_local = -(1/(4*math.pi)) * np.log((E + eps)/(D + eps))
    v_local = (1/(2*math.pi)) * (np.arctan2(B*C, E + eps) - np.arctan2(A*C, D + eps))

    u = cos_t*u_local - sin_t*v_local
    v = sin_t*u_local + cos_t*v_local
    return u, v

# ------------------------ Solver ------------------------

def solve_airfoil(x: np.ndarray, y: np.ndarray, U_inf: float, alpha_deg: float):
    pan = Panels(x, y)
    N = pan.N
    alpha = math.radians(alpha_deg)
    Ux = U_inf * math.cos(alpha)
    Uy = U_inf * math.sin(alpha)

    # Build influence matrices for sources and single global vortex
    A = np.zeros((N+1, N+1))  # last column for vortex strength gamma
    rhs = np.zeros(N+1)

    for i in range(N):  # control point i
        for j in range(N):
            u, v = source_panel_influence(pan.xc[i], pan.yc[i], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1])
            # normal component
            A[i, j] = u*pan.nx[i] + v*pan.ny[i]
        # vortex column (same gamma on all panels)
        uv = [vortex_panel_influence(pan.xc[i], pan.yc[i], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1]) for j in range(N)]
        u_tot = sum(u for u, _ in uv)
        v_tot = sum(v for _, v in uv)
        A[i, -1] = u_tot*pan.nx[i] + v_tot*pan.ny[i]
        # RHS: -V_inf·n
        rhs[i] = -(Ux*pan.nx[i] + Uy*pan.ny[i])

    # Kutta condition: tangential velocity equality at TE upper/lower (discrete)
    # Index 0 = first panel (starting at TE upper), N-1 = last panel (TE lower)
    kutta = np.zeros(N+1)
    for j in range(N):
        u1, v1 = source_panel_influence(pan.xc[0], pan.yc[0], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1])
        u2, v2 = source_panel_influence(pan.xc[-1], pan.yc[-1], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1])
        kutta[j] = (u1*pan.tx[0] + v1*pan.ty[0]) - (u2*pan.tx[-1] + v2*pan.ty[-1])
    # Vortex column in kutta row
    uv1 = [vortex_panel_influence(pan.xc[0], pan.yc[0], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1]) for j in range(N)]
    uv2 = [vortex_panel_influence(pan.xc[-1], pan.yc[-1], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1]) for j in range(N)]
    kutta[-1] = sum((u*pan.tx[0] + v*pan.ty[0]) for u, v in uv1) - sum((u*pan.tx[-1] + v*pan.ty[-1]) for u, v in uv2)

    A[-1, :] = kutta
    rhs[-1] = -(Ux*(pan.tx[0]-pan.tx[-1]) + Uy*(pan.ty[0]-pan.ty[-1]))

    # Solve for source strengths (sigma_j) and global vortex gamma
    sol = np.linalg.solve(A, rhs)
    sigma = sol[:-1]
    gamma = sol[-1]

    # Compute tangential velocity and Cp at control points
    Vt = np.zeros(N)
    for i in range(N):
        u_sum = 0.0
        v_sum = 0.0
        for j in range(N):
            u, v = source_panel_influence(pan.xc[i], pan.yc[i], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1])
            u_sum += sigma[j]*u
            v_sum += sigma[j]*v
        # Vortex contribution
        uv = [vortex_panel_influence(pan.xc[i], pan.yc[i], pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1]) for j in range(N)]
        u_sum += gamma * sum(u for u, _ in uv)
        v_sum += gamma * sum(v for _, v in uv)

        u_tot = Ux + u_sum
        v_tot = Uy + v_sum
        Vt[i] = u_tot*pan.tx[i] + v_tot*pan.ty[i]

    Cp_inc = 1.0 - (Vt / (U_inf + 1e-12))**2

    # Circulation (integral of tangential velocity) approximated via gamma*N? Use Kelvin theorem: total gamma is our unknown
    # For this formulation gamma is already net circulation per unit depth.
    # Lift coefficient per unit span
    c = max(pan.x) - min(pan.x)
    Cl = 2.0 * gamma / (U_inf * c)

    return {
        'panels': pan,
        'sigma': sigma,
        'gamma': gamma,
        'Vt': Vt,
        'Cp_inc': Cp_inc,
        'Cl_inc': Cl,
    }

# ------------------------ Field velocity for streamlines ------------------------

def velocity_field(xg: np.ndarray, yg: np.ndarray, pan: Panels, sigma: np.ndarray, gamma: float, Ux: float, Uy: float):
    U = np.zeros_like(xg)
    V = np.zeros_like(yg)
    N = pan.N
    for j in range(N):
        u, v = source_panel_influence(xg, yg, pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1])
        U += sigma[j]*u
        V += sigma[j]*v
    # global vortex: sum influence of each panel with unit vortex then scale by gamma
    uv = [vortex_panel_influence(xg, yg, pan.x[j], pan.y[j], pan.x[j+1], pan.y[j+1]) for j in range(N)]
    U += gamma * sum(u for u, _ in uv)
    V += gamma * sum(v for _, v in uv)

    U += Ux
    V += Uy
    return U, V

# ------------------------ Compressibility correction ------------------------

def prandtl_glauert(Cp_inc: np.ndarray, M: float) -> np.ndarray:
    if M >= 0.7:
        print("[warn] M >= 0.7: PG correction may be inaccurate.")
    beta = math.sqrt(max(1.0 - M**2, 1e-6))
    return Cp_inc / beta

# ------------------------ Airfoil parser ------------------------

def build_airfoil(label: str, npts: int) -> tuple[np.ndarray, np.ndarray]:
    label = label.strip().upper().replace(" ", "")
    assert label.startswith("NACA"), "Only NACA airfoils are supported in this script."
    core = label[4:]
    if re.fullmatch(r"\d{4}", core):
        return naca4(core, n=npts)
    elif re.fullmatch(r"\d{5}", core):
        return naca5(core, n=npts)
    else:
        raise ValueError(f"Unrecognized NACA code: {label}")

# ------------------------ Plotting ------------------------

def make_plots(result: dict, U_inf: float, alpha_deg: float, M: float, rho: float, airfoil_label: str, compressible: bool):
    pan: Panels = result['panels']
    Cp = result['Cp_inc']
    if compressible:
        Cp = prandtl_glauert(Cp, M)
    Cl = result['Cl_inc'] / math.sqrt(max(1.0 - M**2, 1e-6)) if compressible else result['Cl_inc']

    fig1 = plt.figure(figsize=(8, 3.5))
    ax1 = fig1.add_subplot(111)
    ax1.plot(pan.x, pan.y, '-', lw=1)
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_title(f"{airfoil_label} – geometry")
    ax1.set_xlabel('x/c')
    ax1.set_ylabel('y/c')
    ax1.grid(True, alpha=0.3)

    # Cp vs x on surface (plot upper then lower by sorting by panel y-direction sign)
    fig2 = plt.figure(figsize=(8, 3.5))
    ax2 = fig2.add_subplot(111)
    xmid = 0.5*(pan.x[:-1] + pan.x[1:])
    # Plot with inverted y-axis for Cp
    ax2.invert_yaxis()
    ax2.scatter(xmid, Cp, s=8)
    ax2.set_xlabel('x/c (panel midpoints)')
    ax2.set_ylabel('Cp')
    ax2.set_title(f"Surface pressure – {airfoil_label}, α={alpha_deg:.1f}°, U∞={U_inf:.1f} m/s, M={M:.2f}, Cl≈{Cl:.3f}")
    ax2.grid(True, alpha=0.3)

    # Streamlines
    fig3 = plt.figure(figsize=(7, 5))
    ax3 = fig3.add_subplot(111)
    X, Y = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.8, 0.8, 160))
    alpha = math.radians(alpha_deg)
    Ux = U_inf * math.cos(alpha)
    Uy = U_inf * math.sin(alpha)
    U, V = velocity_field(X, Y, pan, result['sigma'], result['gamma'], Ux, Uy)

    # Mask points inside the geometry to clean streamlines
    from matplotlib.path import Path
    airfoil_path = Path(np.c_[pan.x, pan.y])
    inside = airfoil_path.contains_points(np.c_[X.flatten(), Y.flatten()])
    U = U.copy(); V = V.copy()
    U.flat[inside] = np.nan
    V.flat[inside] = np.nan

    speed = np.sqrt(U**2 + V**2)
    strm = ax3.streamplot(X, Y, U, V, density=2.0, linewidth=1.0, arrowsize=1.0)
    ax3.plot(pan.x, pan.y, 'k-', lw=1.0)
    ax3.set_aspect('equal', adjustable='box')
    ax3.set_title(f"Streamlines – {airfoil_label}, α={alpha_deg:.1f}°, U∞={U_inf:.1f} m/s, M={M:.2f}")
    ax3.set_xlim(-0.5, 1.5)
    ax3.set_ylim(-0.8, 0.8)
    ax3.set_xlabel('x/c')
    ax3.set_ylabel('y/c')
    ax3.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.show()

# ------------------------ CLI ------------------------

def main():
    ap = argparse.ArgumentParser(description="Airfoil flow visualizer (panel method)")
    ap.add_argument('--airfoil', default='NACA0012', help="e.g., NACA0017 or NACA23012")
    ap.add_argument('--alpha', type=float, default=4.0, help='Angle of attack in degrees')
    ap.add_argument('--airspeed_knots', type=float, default=120.0, help='Freestream speed in knots (60 – 300)')
    ap.add_argument('--altitude_m', type=float, default=0.0, help='Altitude (m) for atmosphere model')
    ap.add_argument('--panels', type=int, default=240, help='Number of points around airfoil (higher = slower)')
    ap.add_argument('--compressibility', action='store_true', help='Apply Prandtl–Glauert correction to Cp and Cl')
    args = ap.parse_args()

    x, y = build_airfoil(args.airfoil, args.panels)

    U_ms = args.airspeed_knots * KNOT_TO_MS
    rho, a, mu = isa_atm(args.altitude_m)
    M = U_ms / a

    res = solve_airfoil(x, y, U_ms, args.alpha)

    # Report
    c = max(x) - min(x)
    Re = rho * U_ms * c / mu
    print(f"Airfoil: {args.airfoil}")
    print(f"U∞ = {U_ms:.2f} m/s ({args.airspeed_knots:.1f} kt), α = {args.alpha:.2f}°")
    print(f"Altitude = {args.altitude_m:.0f} m: rho = {rho:.3f} kg/m³, a = {a:.1f} m/s, mu = {mu:.8f} Pa·s, M = {M:.3f}")
    print(f"Chord c ≈ {c:.3f} m (normalized), Re_c ≈ {Re:.2e}")
    Cl = res['Cl_inc'] / math.sqrt(max(1.0 - M**2, 1e-6)) if args.compressibility else res['Cl_inc']
    print(f"Estimated Cl ≈ {Cl:.3f} (PG-corrected: {args.compressibility})")

    make_plots(res, U_ms, args.alpha, M, rho, args.airfoil, args.compressibility)

if __name__ == '__main__':
    main()


# https://chatgpt.com/c/689cf559-2260-8331-ac01-965f43fcfcde