import numpy as np
import matplotlib.pyplot as plt
from source.splines_utils import Bernstein0
from time import perf_counter
depth = 30  # global depth
grain = 5000
def spline_gen_0(x, y, trotter):
    if len(x) == 1:
        middle_points = [(float(x[0]), float(y[0]))]
    else:
        middle_points = [(x[i], y[i]) for i in range(len(x))]

    control_points = [[(0, 0)] + middle_points + [(1, 1)]]
    s = Bernstein0(control_points)

    times = np.linspace(s.grid[0], s.grid[-1], grain)

    t_eval_start = perf_counter()
    evaluated = s.evaluate(times).T
    evaluation_time = perf_counter() - t_eval_start

    print(f"Spline evaluation time: {evaluation_time:.6f} seconds")

    original_points = evaluated[0, :]
    corresponding_values = evaluated[1, :]
    
    target_points = np.linspace(0, 1, depth)
    
    selected_points = []
    selected_values = []
    last_selected_index = -1

    for target in target_points:
        distances = np.abs(original_points - target)
        closest_indices = np.argsort(distances)[:30]
        closest_indices = sorted(closest_indices)
        
        closest_to_last_selected = None
        min_index_diff = float('inf')
        
        for idx in closest_indices:
            if idx > last_selected_index:
                index_diff = abs(idx - last_selected_index)
                if index_diff < min_index_diff:
                    closest_to_last_selected = idx
                    min_index_diff = index_diff
        
        if closest_to_last_selected is not None:
            selected_points.append(original_points[closest_to_last_selected])
            selected_values.append(corresponding_values[closest_to_last_selected])
            last_selected_index = closest_to_last_selected
    
    selected_points = np.array(selected_points)
    selected_values = np.array(selected_values)
    
    gamma = selected_values * trotter
    beta = (1 - selected_values) * trotter

    if len(selected_points) > 1:
        actual_x_distances = np.diff(selected_points)
        expected_interval = 1.0 / (depth - 1)
        distance_error = actual_x_distances - expected_interval
        abs_distance_error = np.abs(distance_error)

        print("\n--- Spacing analysis ---")
        print(f"Depth: {depth}")
        print(f"Expected interval from linspace(0,1,{depth}): {expected_interval:.8f}")
        print(f"Number of selected points: {len(selected_points)}")
        print("Actual distances between consecutive selected x-points:")
        print(actual_x_distances)
        print("Difference from expected interval:")
        print(distance_error)
        print("Absolute difference from expected interval:")
        print(abs_distance_error)
        print(f"Mean absolute error: {np.mean(abs_distance_error):.8e}")
        print(f"Max absolute error:  {np.max(abs_distance_error):.8e}")
    else:
        actual_x_distances = np.array([])
        expected_interval = None
        distance_error = np.array([])

    return (
        gamma,
        beta,
        selected_values,
        selected_points,
        actual_x_distances,
        expected_interval,
        distance_error
    )


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    ax.tick_params(axis='both', labelsize=10)


# --- New palette ---
curve_color = "#1D3557"       # deep navy
control_color = "#6C7A89"     # muted slate blue-gray
selected_color = "#B85C38"    # terracotta / rust

# ---- Example run ----
trotter = 0.25
x = np.array([0.7655946105815541, 0.8248645689387468, 0.10780920819694939, 0.8421590677138455])
y = np.array([0.3431623207855402, 0.18557625119771737, 0.0629239217824118, 0.059518994745586196])

(
    gamma,
    beta,
    selected_values,
    selected_points,
    actual_x_distances,
    expected_interval,
    distance_error
) = spline_gen_0(x, y, trotter)

middle_points = [(x[i], y[i]) for i in range(len(x))]
control_points = [[(0.0, 0.0)] + middle_points + [(1.0, 1.0)]]
cp = np.array(control_points[0], dtype=float)

s = Bernstein0(control_points)
times = np.linspace(s.grid[0], s.grid[-1], grain)
curve = s.evaluate(times).T
original_points = curve[0, :]
corresponding_values = curve[1, :]

# ----------------------------------------------------------
# Extra Plot: Bézier curve without selected points
# ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(
    original_points,
    corresponding_values,
    linestyle='-',
    linewidth=2.0,
    color=curve_color,
    label="Bézier curve"
)

ax.plot(
    cp[:, 0],
    cp[:, 1],
    marker='o',
    linestyle='--',
    linewidth=1.2,
    markersize=5,
    color=control_color,
    label="Control points"
)

style_axes(ax)
ax.legend(frameon=False)

plt.savefig("bezier_curve_only.png", dpi=300, bbox_inches="tight")
plt.close()


# ----------------------------------------------------------
# Plot 1
# ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(
    original_points,
    corresponding_values,
    linestyle='-',
    linewidth=2.0,
    color=curve_color,
    label="Bézier curve"
)

ax.plot(
    cp[:, 0],
    cp[:, 1],
    marker='o',
    linestyle='--',
    linewidth=1.2,
    markersize=5,
    color=control_color,
    label="Control points"
)

ax.plot(
    selected_points,
    selected_values,
    marker='x',
    linestyle='None',
    color=selected_color,
    markersize=7,
    markeredgewidth=1.8,
    label="Selected points"
)

for i, (point, value) in enumerate(zip(selected_points, selected_values)):
    ax.text(point, value, str(i), fontsize=8, color='black', ha='left', va='bottom')

for selected_point in selected_points:
    ax.axvline(
        x=selected_point,
        color=selected_color,
        linestyle='--',
        linewidth=0.7,
        alpha=0.45
    )

style_axes(ax)
ax.legend(frameon=False)

plt.savefig("bezier_selected_points_with_vertical_lines.png", dpi=300, bbox_inches="tight")
plt.close()

# ----------------------------------------------------------
# Plot 2
# ----------------------------------------------------------
sort_idx = np.argsort(selected_points)
sp_sorted = selected_points[sort_idx]
sv_sorted = selected_values[sort_idx]

sp_unique, unique_idx = np.unique(sp_sorted, return_index=True)
sv_unique = sv_sorted[unique_idx]

if len(sp_unique) >= 2:
    x_interp = np.linspace(sp_unique[0], sp_unique[-1], 1000)
    y_interp = np.interp(x_interp, sp_unique, sv_unique)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(
        x_interp,
        y_interp,
        linestyle='-',
        linewidth=2.0,
        color=curve_color,
        label="Interpolation"
    )

    ax.plot(
        sp_unique,
        sv_unique,
        marker='x',
        linestyle='None',
        color=selected_color,
        markersize=7,
        markeredgewidth=1.8,
        label="Selected points"
    )

    for i, (px, py) in enumerate(zip(sp_unique, sv_unique)):
        ax.text(px, py, str(i), fontsize=8, color='black', ha='left', va='bottom')

    style_axes(ax)
    ax.legend(frameon=False)

    plt.savefig("selected_points_interpolation.png", dpi=300, bbox_inches="tight")
    plt.close()
else:
    print("Not enough unique selected points to build an interpolation plot.")