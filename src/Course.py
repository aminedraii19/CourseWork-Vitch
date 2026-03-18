import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad, solve_ivp
from scipy.optimize import fsolve

# ==========================================
# 1. CALCULATE CONSTANTS FOR VARIANT 7C
# ==========================================

# Solve for C1, C2, C3
A_matrix = np.array([[46, 42, 24], [42, 49, 18], [24, 18, 16]])
B_matrix = np.array([282, 229, 178])
C_vals = np.linalg.solve(A_matrix, B_matrix)
C1, C2, C3 = C_vals

# Calculate K (Stiffness)
def k_integrand(x):
    return np.sqrt((1 - 0.25 * x**2) / (1 - x**2))
K_integral, _ = quad(k_integrand, 0, 0.5)
K = 1235.802 * K_integral

# Calculate M (Mass)
def mass_eq(x):
    return 2**x - 2*x**2 - 1
x_star = fsolve(mass_eq, 0.4)[0] # Finding smallest non-zero root
M = 25.04499 * x_star

# Simulation Parameters
r0_list = [80, 160, 240]
c_list = [C1, C2, C3]
t_max = 4
t_eval = np.linspace(0, t_max, 1000)

# ==========================================
# 2. PRINT ORGANIZED TABLE FOR REPORT
# ==========================================
print("-" * 50)
print(f"{'ПАРАМЕТР':<25} | {'ЗНАЧЕНИЕ':<15}")
print("-" * 50)
print(f"{'Коэффициент C1':<25} | {C1:<15.4f}")
print(f"{'Коэффициент C2':<25} | {C2:<15.4f}")
print(f"{'Коэффициент C3':<25} | {C3:<15.4f}")
print(f"{'Корень x*':<25} | {x_star:<15.4f}")
print(f"{'Масса автомобиля (M)':<25} | {M:<15.4f}")
print(f"{'Жесткость пружины (K)':<25} | {K:<15.4f}")
print("-" * 50)

# ==========================================
# 3. DEFINE THE PHYSICS MODEL
# ==========================================
def x0(t): return 2 * (1 - np.cos(7 * t))
def dx0_dt(t): return 14 * np.sin(7 * t)

def model(t, y, r0, c):
    x, v = y
    rel_v = v - dx0_dt(t)
    r = r0 * (1 + c * abs(rel_v))
    dxdt = v
    dvdt = (-K * (x - x0(t)) - r * rel_v) / M
    return [dxdt, dvdt]

# ==========================================
# 4. SOLVE AND PLOT
# ==========================================
sols = []
for i in range(3):
    sol = solve_ivp(model, [0, t_max], [0, 0], args=(r0_list[i], c_list[i]), t_eval=t_eval)
    sols.append(sol)

# --- GRAPH 1: COMPARISON OF ALL DAMPERS ---
plt.figure(figsize=(12, 6))
plt.plot(t_eval, x0(t_eval), 'k--', alpha=0.3, label='Road Profile $x_0(t)$')
for i in range(3):
    plt.plot(sols[i].t, sols[i].y[0], label=f'Damper {i+1} ($r_0$={r0_list[i]}, c={c_list[i]:.0f})')
plt.title("Figure 1: Comparison of Displacement for all Dampers")
plt.xlabel("Time (s)"); plt.ylabel("Displacement (m)"); plt.legend(); plt.grid(True)

# --- GRAPH 2: PHASE PORTRAIT ---
plt.figure(figsize=(10, 6))
for i in range(3):
    plt.plot(sols[i].y[0], sols[i].y[1], label=f'Damper {i+1}')
plt.title("Figure 2: Phase Portrait (Velocity vs Displacement)")
plt.xlabel("Displacement (x)"); plt.ylabel("Velocity (v)"); plt.legend(); plt.grid(True)

# --- GRAPH 3, 4, 5: INDIVIDUAL DYNAMICS ---
# --- INDIVIDUAL DYNAMICS: 3 SEPARATE FIGURES ---

for i in range(3):
    plt.figure(figsize=(10, 5))  # Create a clean, wide figure for each

    # Plot Displacement in Blue
    plt.plot(sols[i].t, sols[i].y[0], 'b-', linewidth=2, label='Смещение (x) [м]')

    # Plot Velocity in Red
    plt.plot(sols[i].t, sols[i].y[1], 'r-', linewidth=1.5, label='Скорость (v) [м/с]')

    # Formatting
    plt.title(f"График {i + 3}: Динамика Демпфера №{i + 1} ($r_0$={r0_list[i]}, c={c_list[i]:.0f})", fontsize=12)
    plt.xlabel("Время (t), с", fontsize=10)
    plt.ylabel("Амплитуда", fontsize=10)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    # If you want to save them automatically, uncomment the line below:
    # plt.savefig(f"damper_{i+1}_dynamics.png", dpi=300)

plt.show()
