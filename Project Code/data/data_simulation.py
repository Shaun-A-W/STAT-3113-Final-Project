import numpy as np
import pandas as pd
import time
from numba import njit, prange
import matplotlib.pyplot as plt
import seaborn as sns



# object archetypes
__OBJECTS__ = {

    # dense, smooth sphere
    "A": {
        "k_drag": 0.005,
        "mass": 5
        },

    # light, hollow sphere
    "B": {
        "k_drag": 0.0005,
        "mass": 0.05
        },

    # long, flat object
    "C": {
        "k_drag": 0.05,
        "mass": 0.5
        }

}

## CONSTANTS
__G__ = 9.81
__LABELS__ = list(__OBJECTS__.keys())
__K_DRAGS__ = np.array([obj["k_drag"] for obj in __OBJECTS__.values()], dtype=np.float64)
__MASSES__ = np.array([obj["mass"] for obj in __OBJECTS__.values()], dtype=np.float64)
__N_OBJECTS__ = len(__OBJECTS__)
__N_PER__ = 10_000
__NOISE__ = 0.2


# single trial numerical integration for air drag
@njit
def drag_time(k_drag:float, mass:float, vel:float, theta_deg:float, step_size:float=0.005, x_0:float=0.0, y_0:float=0.0):

    if (vel <= 0) or (theta_deg <= 0) or (mass <=0):
        raise ValueError("Velocity, Theta, and Mass must be >= 0")
    if (k_drag <= 0):
        raise ValueError("Drag Coefficient must be > 0 to produce realistic force")
    
    # context setup
    theta = np.radians(theta_deg)
    x = x_0
    y = y_0
    v_x = vel * np.cos(theta)
    v_y = vel * np.sin(theta)
    t = 0.0
    beta = k_drag / mass

    # perform path calculation
    while y >= 0.0 or t == 0.0:
        prev_x, prev_y, prev_t = x, y, t
        speed = np.hypot(v_x, v_y)

        a_x = -beta * speed * v_x
        a_y = -__G__ - beta * speed * v_y

        v_x += step_size * a_x
        v_y += step_size * a_y
        x += step_size * v_x
        y += step_size * v_y
        t += step_size

        # print(x,y)

    # interpolate landing time and range
    if y < 0.0 and prev_y > 0.0:
        frac = prev_y / (prev_y - y)
        t = prev_t + frac * step_size
        x = prev_x + frac * (x - prev_x)

    return t

# single trial exact in vacuum
@njit
def vacuum_time(vel:float, theta_deg:float):
    if (vel <= 0) or (theta_deg <= 0):
        raise ValueError("Velocity and Theta must be >= 0")
    theta = np.radians(theta_deg)
    t = (2 * vel * np.sin(theta)) / __G__
    return t


# time_drag / time_vacuum ratios
@njit
def simulate(k_drag:float, mass:float, vel:float, theta_deg:float, step_size:float=0.005, x_0:float=0.0, y_0:float=0.0):
    t_ratio = drag_time(k_drag, mass, vel, theta_deg) / vacuum_time(vel, theta_deg)
    return t_ratio


# get random, slightly noisy data
@njit(parallel=True)
def random_data(n_objects: int, n_per:int, k_drags:np.ndarray, masses: np.ndarray, noise:float):
    rows = np.empty((n_objects*n_per, 4), dtype=np.float64)

    for i in prange(n_objects*n_per):
        obj = i // n_per    
        k_drag = k_drags[obj]
        mass = masses[obj]
        
        k_drag_noise = np.random.uniform(k_drag * (1-noise), k_drag * (1+noise))
        mass_noise = np.random.uniform(mass * (1-noise), mass * (1+noise))
        vel = np.random.uniform(10.0,80.0)
        theta = np.random.uniform(15.0,75.0)

        t_ratio = simulate(k_drag_noise, mass_noise, vel, theta)
        vy_0 = vel * np.sin(np.radians(theta))

        rows[i, 0] = t_ratio
        rows[i, 1] = vy_0
        rows[i, 2] = vel
        rows[i, 3] = obj

    return rows

# for noise in [0.0, 0.05, 0.10, 0.20]:
for noise in [0.10]:

    print("Running Data Simulation...")
    st = time.time()
    df = pd.DataFrame(random_data(__N_OBJECTS__, __N_PER__, __K_DRAGS__, __MASSES__, noise), columns=["T_ratio", "Vy_0", "V_0", "Object_ID"])
    print(f"Simulation Complete ({time.time()-st}s).\n")
    df["Object_ID"] = np.array(__LABELS__)[df["Object_ID"].to_numpy(dtype=np.int64)]
    print(df)


    df.to_csv(f"data/used_data_wide(noise_{noise}).csv", index=False)


    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    # Panel 1: Tau vs. Vertical Launch Velocity
    sns.scatterplot(
        data=df,
        x="Vy_0",
        y="T_ratio",
        hue="Object_ID",
        alpha=0.5,
        s=18,
        edgecolor=None,
        ax=axes[0],
    )
    axes[0].set_title("Normalized Flight Time vs. Vertical Speed")
    axes[0].set_xlabel(r"Initial Vertical Velocity $v_{y0}$ (m/s)")
    axes[0].set_ylabel(r"Normalized Flight Time $\tau = T_{\mathrm{sim}} / T_{\mathrm{vac}}$")
    axes[0].grid(True, alpha=0.25)

    # Panel 2: Tau vs. Total Launch Velocity
    sns.scatterplot(
        data=df,
        x="V_0",
        y="T_ratio",
        hue="Object_ID",
        alpha=0.5,
        s=18,
        edgecolor=None,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Normalized Flight Time vs. Total Speed")
    axes[1].set_xlabel(r"Total Launch Speed $v_0$ (m/s)")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(f"data/graph_wide(noise_{noise}).png")
    plt.show()