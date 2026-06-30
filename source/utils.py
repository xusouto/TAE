# Imports
# -------------------------------------------------------------------------------------------------------
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
# -------------------------------------------------------------------------------------------------------

# Functions
# -------------------------------------------------------------------------------------------------------
def load_results(results_path):
    
    if results_path.exists() and results_path.stat().st_size > 0:
        with open(results_path, "r") as f:
            return json.load(f)  
    return {}
# -------------------------------------------------------------------------------------------------------
def update_results1(results, instc, best_x, best_y, best_expval, best_prob, sol, prob, x_opt, E_mc):
   
    results[str(instc)] = {
        "best_control_point": {
            "x": best_x,
            "y": best_y
        },
        "approx_ratio": best_expval,
        "prob_opt": best_prob,
        "sol": sol,
        "prob": prob,
        "ideal_solution": {
            "x_opt": x_opt.tolist(), 
            "E_mc": E_mc
        }
    }
    
    return results
# -------------------------------------------------------------------------------------------------------
def update_results2(results, x_opt, E_mc):
   
    results[str(0)] = {
        "ideal_solution": {
            "x_opt": x_opt.tolist(),
            "E_mc": E_mc
        }
    }
    
    return results
# -------------------------------------------------------------------------------------------------------
def save_results_to_file(results, results_dir, dp, sd, n):

    results_dir = Path(results_dir)
    results_dir.mkdir(exist_ok=True)

    filename = results_dir / f"results_d{dp}_s{sd}_n{n}.json"

    # Save results to the file
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Results successfully added to {filename}", flush=True)
# -------------------------------------------------------------------------------------------------------
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)
# -------------------------------------------------------------------------------------------------------
def compare_probs(x_opt, probs):
    bitstr_opt = ''.join(str(b) for b in x_opt[::-1])  
    prob_opt = probs.get(bitstr_opt, 0.0)
    #print(f"Optimal bitstring: {bitstr_opt}, Probability: {prob_opt:.4f}", flush=True)
    return prob_opt
# -------------------------------------------------------------------------------------------------------
def load_cached_result(path):
    if path.exists():
        with path.open("r") as f:
            return json.load(f)
    return None
# -------------------------------------------------------------------------------------------------------
def save_cached_result(path, payload):
    with path.open("w") as f:
        json.dump(payload, f, indent=2)
# -------------------------------------------------------------------------------------------------------
def decode_classical_result(problem_name, model, x_opt, obj_opt, n , sd):
    """
    Build a problem-aware dictionary for storage/printing.
    """
    out = {
        "problem": problem_name,
        "seed": sd,
        "n": n,
        "x_opt": x_opt.tolist(),
        "objective": float(obj_opt),
    }

    pname = problem_name.upper()

    if pname == "MAXCUT":
        if hasattr(model, "cut_value"):
            out["cut_value"] = float(model.cut_value(x_opt))

    elif pname == "MVC":
        if hasattr(model, "is_vertex_cover"):
            out["feasible"] = bool(model.is_vertex_cover(x_opt))
        if hasattr(model, "cover_size"):
            out["cover_size"] = float(model.cover_size(x_opt))
        if hasattr(model, "cover_weight"):
            out["cover_weight"] = float(model.cover_weight(x_opt))

    elif pname == "SET_PACKING":
        if hasattr(model, "is_feasible"):
            out["feasible"] = bool(model.is_feasible(x_opt))
        if hasattr(model, "packing_value"):
            out["packing_value"] = float(model.packing_value(x_opt))
        if hasattr(model, "row_occupancies"):
            out["row_occupancies"] = np.asarray(model.row_occupancies(x_opt)).tolist()

    elif pname in {"QKP", "QUADRATIC_KNAPSACK"}:
        if hasattr(model, "split_solution"):
            x_items, x_slack = model.split_solution(x_opt)
            out["x_items"] = np.asarray(x_items).tolist()
            out["x_slack"] = np.asarray(x_slack).tolist()
        if hasattr(model, "is_feasible"):
            out["feasible"] = bool(model.is_feasible(x_opt))
        if hasattr(model, "budget_usage"):
            out["budget_usage"] = float(model.budget_usage(x_opt))
        if hasattr(model, "packing_value"):
            out["packing_value"] = float(model.packing_value(x_opt))
        if hasattr(model, "slack_value"):
            out["slack_value"] = float(model.slack_value(x_opt))

    elif pname == "PORTFOLIO":
        if hasattr(model, "evaluate_qubo"):
            out["portfolio_value"] = float(model.evaluate_qubo(x_opt))

    return out

#########################################################################################################
# Result-processing helpers
#########################################################################################################

def safe_call(obj, method_name, *args, **kwargs):
    fn = getattr(obj, method_name, None)
    if fn is None:
        return None
    try:
        return fn(*args, **kwargs)
    except Exception:
        return None


def bitstring_to_array(bitstring):
    # Keep the same qubit/bitstring convention you already use
    return np.array([int(b) for b in bitstring[::-1]], dtype=int)


def unique_variants(problem_name, x):
    """
    Return symmetry-equivalent optima when relevant.
    For MAXCUT and NUMBER_PARTITIONING, x and 1-x represent the same solution quality.
    """
    x = np.asarray(x, dtype=int).reshape(-1)
    variants = [x]

    if problem_name in {"MAXCUT", "NUMBER_PARTITIONING", "NUMPART"}:
        variants.append(1 - x)

    out = []
    seen = set()
    for v in variants:
        key = tuple(v.tolist())
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def probability_of_variants(dist, variants):
    return float(sum(compare_probs(v, dist) for v in variants))


def better_objective(new_val, old_val, sense):
    if old_val is None:
        return True
    if sense == "maximize":
        return new_val > old_val
    return new_val < old_val


def count_entries(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        total = 0
        for v in obj.values():
            if hasattr(v, "__len__"):
                total += len(v)
            else:
                total += 1
        return total
    if hasattr(obj, "__len__"):
        return len(obj)
    return None


def short_repr(obj, max_items=8):
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()

    if isinstance(obj, tuple):
        obj = list(obj)

    if isinstance(obj, list):
        if len(obj) <= max_items:
            return obj
        return obj[:max_items] + ["..."]

    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out[k] = short_repr(v, max_items=max_items)
        return out

    return obj


def evaluate_solution(problem_name, model, x):
    """
    Evaluate one candidate solution and extract relevant problem-specific diagnostics.
    """
    x = np.asarray(x, dtype=int).reshape(-1)

    obj = safe_call(model, "objective_value", x)
    if obj is None:
        obj = safe_call(model, "evaluate_qubo", x)

    feasible = safe_call(model, "is_feasible", x)
    if feasible is None:
        feasible = safe_call(model, "is_vertex_cover", x)

    info = {
        "x": x,
        "objective": None if obj is None else float(obj),
        "feasible": None if feasible is None else bool(feasible),
    }

    # Common optional diagnostics
    for method_name in [
        "cut_value",
        "cover_size",
        "packing_value",
        "budget_usage",
        "slack_value",
        "expected_return",
        "risk_value",
        "portfolio_size",
        "qap_value",
        "penalty_value",
        "violation_count",
    ]:
        val = safe_call(model, method_name, x)
        if val is not None:
            info[method_name] = val

    # Structured / problem-specific extras
    split = safe_call(model, "split_solution", x)
    if split is not None:
        items, slack = split
        info["items"] = np.asarray(items, dtype=int).tolist()
        info["slack_bits"] = np.asarray(slack, dtype=int).tolist()

    val = safe_call(model, "selected_assets", x)
    if val is not None:
        info["selected_assets"] = val

    val = safe_call(model, "subset_sums", x)
    if val is not None:
        info["subset_sums"] = tuple(float(v) for v in val)

    val = safe_call(model, "partition_difference", x)
    if val is not None:
        info["partition_difference"] = float(val)

    val = safe_call(model, "is_perfect_partition", x)
    if val is not None:
        info["perfect_partition"] = bool(val)

    val = safe_call(model, "row_occupancies", x)
    if val is not None:
        info["row_occupancies"] = np.asarray(val).tolist()

    val = safe_call(model, "constraint_violations", x)
    if val is not None:
        info["constraint_violations"] = val
        info["num_constraint_violations"] = count_entries(val)

    val = safe_call(model, "assignment_violations", x)
    if val is not None:
        info["assignment_violations"] = val
        info["num_assignment_violations"] = count_entries(val)

    val = safe_call(model, "edge_conflicts", x)
    if val is not None:
        info["edge_conflicts"] = val
        info["num_edge_conflicts"] = count_entries(val)

    # Decode only when feasible, otherwise some methods may raise
    if info["feasible"] is True:
        val = safe_call(model, "decode_coloring", x)
        if val is not None:
            info["coloring"] = val

        val = safe_call(model, "decode_assignment", x)
        if val is not None:
            info["assignment"] = val

    return info


def print_solution_report(title, info, probability=None):
    print(title, flush=True)
    print(f"  x                : {info['x'].tolist()}", flush=True)

    if "items" in info:
        print(f"  item bits        : {info['items']}", flush=True)
    if "slack_bits" in info:
        print(f"  slack bits       : {info['slack_bits']}", flush=True)

    if probability is not None:
        print(f"  Probability      : {probability}", flush=True)

    if info.get("objective") is not None:
        print(f"  Objective        : {info['objective']}", flush=True)

    if info.get("feasible") is not None:
        print(f"  Feasible         : {info['feasible']}", flush=True)

    # Generic optional fields
    field_map = [
        ("cut_value", "Cut value"),
        ("cover_size", "Cover size"),
        ("packing_value", "Packing value"),
        ("budget_usage", "Budget usage"),
        ("slack_value", "Slack value"),
        ("expected_return", "Expected return"),
        ("risk_value", "Risk"),
        ("portfolio_size", "Portfolio size"),
        ("selected_assets", "Selected assets"),
        ("subset_sums", "Subset sums"),
        ("partition_difference", "Partition difference"),
        ("perfect_partition", "Perfect partition"),
        ("row_occupancies", "Row occupancies"),
        ("num_constraint_violations", "# constraint violations"),
        ("num_assignment_violations", "# assignment violations"),
        ("num_edge_conflicts", "# edge conflicts"),
        ("violation_count", "Violation count"),
        ("qap_value", "QAP value"),
        ("penalty_value", "Penalty value"),
        ("coloring", "Coloring"),
        ("assignment", "Assignment"),
    ]

    for key, label in field_map:
        if key in info:
            print(f"  {label:<16}: {short_repr(info[key])}", flush=True)


def summarize_distribution(problem_name, model, dist):
    """
    Compute:
      - feasible probability mass
      - best feasible sampled state by objective
      - most likely feasible sampled state
    """
    sense = getattr(model, "sense", "minimize").lower()

    feasible_mass = 0.0
    best_feasible = None
    most_likely_feasible = None

    for bitstring, prob in dist.items():
        x = bitstring_to_array(bitstring)
        info = evaluate_solution(problem_name, model, x)

        if info.get("feasible") is True:
            feasible_mass += prob

            if most_likely_feasible is None or prob > most_likely_feasible["probability"]:
                most_likely_feasible = {
                    "probability": prob,
                    "info": info,
                    "bitstring": bitstring,
                }

            if info.get("objective") is not None:
                if (
                    best_feasible is None
                    or better_objective(
                        info["objective"],
                        best_feasible["info"]["objective"],
                        sense,
                    )
                ):
                    best_feasible = {
                        "probability": prob,
                        "info": info,
                        "bitstring": bitstring,
                    }

    return feasible_mass, best_feasible, most_likely_feasible

def custom_info(x=None, n=None):
    if x is None:
        x = np.zeros(n, dtype=int)
    else:
        x = np.asarray(x, dtype=int)

    return {
        "x": x,
        "objective": 0,
        "feasible": None,
    }
    
def save_portfolio_frontier_png(
    model,
    dist,
    x_opt,
    x_mostlikely,
    best_feasible_sample,
    most_likely_feasible_sample,
    dp,
    sd,
    n,
    instc,
    method,
    tae_type,
    use_std=False,
):
    """
    Save portfolio efficient frontier plot as PNG.

    Blue/line: classical continuous efficient frontier.
    Points: feasible sampled binary portfolios, equal-weight normalized.
    Markers: classical optimum, most likely feasible, best feasible sampled.
    """
    if not hasattr(model, "efficient_frontier"):
        print("[portfolio plot] model has no efficient_frontier() method. Skipping.", flush=True)
        return

    if model.mu is None or model.sigma is None:
        print("[portfolio plot] model.mu/model.sigma not available. Skipping.", flush=True)
        return

    out_dir = Path("results/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / (
        f"portfolio_frontier_{tae_type}_{method}_d{dp}_s{sd}_n{n}_i{instc}.png"
    )

    frontier = model.efficient_frontier(
        n_points=100,
        use_std=use_std,
    )

    sampled_risk = []
    sampled_return = []
    sampled_prob = []

    for bitstring, prob in dist.items():
        x = bitstring_to_array(bitstring)

        if np.sum(x) == 0:
            continue

        if hasattr(model, "is_feasible") and not model.is_feasible(x):
            continue

        # Equal-weight normalization to compare binary portfolios
        # with the continuous Markowitz frontier.
        w = x / np.sum(x)

        variance = float(w @ model.sigma @ w)
        risk = float(np.sqrt(max(variance, 0.0))) if use_std else variance
        ret = float(model.mu @ w)

        sampled_risk.append(risk)
        sampled_return.append(ret)
        sampled_prob.append(float(prob))

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        frontier["risk"],
        frontier["return"],
        linewidth=2,
        label="Efficient frontier",
    )

    if sampled_risk:
        sampled_prob = np.asarray(sampled_prob, dtype=float)
        max_prob = float(np.max(sampled_prob))

        if max_prob > 0:
            sizes = 20.0 + 350.0 * sampled_prob / max_prob
        else:
            sizes = 25.0

        ax.scatter(
            sampled_risk,
            sampled_return,
            s=sizes,
            alpha=0.45,
            label="Feasible sampled states",
        )
        
    def add_binary_marker(x, label, marker, size):
        if x is None:
            return

        x = np.asarray(x, dtype=int)

        if np.sum(x) == 0:
            return

        w = x / np.sum(x)

        variance = float(w @ model.sigma @ w)
        risk = float(np.sqrt(max(variance, 0.0))) if use_std else variance
        ret = float(model.mu @ w)

        ax.scatter(
            [risk],
            [ret],
            marker=marker,
            s=size,
            label=label,
        )

    add_binary_marker(x_opt, "Classical optimum", marker="*", size=180)
    add_binary_marker(x_mostlikely, "Most likely sampled", marker="x", size=100)

    if most_likely_feasible_sample is not None:
        add_binary_marker(
            most_likely_feasible_sample["info"]["x"],
            "Most likely feasible",
            marker="D",
            size=90,
        )

    if best_feasible_sample is not None:
        add_binary_marker(
            best_feasible_sample["info"]["x"],
            "Best feasible sampled",
            marker="P",
            size=110,
        )

    xlabel = r"Portfolio standard deviation, $\sigma_p$" if use_std else r"Portfolio variance, $\sigma_p^2$"

    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Expected return, $R_p$")
    ax.set_title("Portfolio efficient frontier")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[portfolio plot] Saved PNG: {out_path}", flush=True)

def save_portfolio_top10_plot_data_json(
    model,
    dist,
    x_opt,
    dp,
    sd,
    n,
    instc,
    method,
    tae_type,
    shots,
    q,
    lam,
    B,
    expected_objective,
    feasible_mass,
    prob_opt,
    use_std=False,
    top_k=10,
):
    """
    Save portfolio plotting data to JSON.

    Stored:
    - Markowitz efficient frontier curve
    - top-k most likely sampled states as risk-return points
    - classical optimum as a reference point

    The plotted risk/return points use equal-weight normalization:

        w = x / sum(x)

    so binary portfolios can be compared with the continuous frontier.
    """
    if not hasattr(model, "efficient_frontier"):
        print("[portfolio plot-data] model has no efficient_frontier() method. Skipping.", flush=True)
        return

    if model.mu is None or model.sigma is None:
        print("[portfolio plot-data] model.mu/model.sigma not available. Skipping.", flush=True)
        return

    out_dir = Path("results/portfolio_plot_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / (
        f"portfolio_top10_frontier_{tae_type}_{method}_d{dp}_s{sd}_n{n}_i{instc}.json"
    )

    frontier = model.efficient_frontier(
        n_points=150,
        use_std=use_std,
    )

    def make_point(x, probability=None, rank=None, label=None, bitstring=None):
        x = np.asarray(x, dtype=int)

        if x.shape != (model.n,):
            raise ValueError(f"x must have shape ({model.n},), got {x.shape}")

        portfolio_size = int(np.sum(x))
        selected_assets = np.flatnonzero(x).tolist()

        if portfolio_size > 0:
            w = x / portfolio_size
            variance = float(w @ model.sigma @ w)
            risk = float(np.sqrt(max(variance, 0.0))) if use_std else variance
            expected_return = float(model.mu @ w)
        else:
            w = np.zeros_like(x, dtype=float)
            variance = None
            risk = None
            expected_return = None

        point = {
            "rank": rank,
            "label": label,
            "bitstring": bitstring if bitstring is not None else "".join(str(int(b)) for b in x),
            "x": x.astype(int).tolist(),
            "selected_assets": selected_assets,
            "portfolio_size": portfolio_size,
            "weights": w.astype(float).tolist(),
            "probability": None if probability is None else float(probability),

            # Values to plot
            "plot_risk": risk,
            "plot_return": expected_return,
            "plot_variance": variance,

            # Raw binary quantities used by your QUBO class
            "raw_binary_risk": float(model.risk_value(x)),
            "raw_binary_return": float(model.expected_return(x)),
            "objective": float(model.objective_value(x)),
            "original_objective": (
                float(model.original_objective_value(x))
                if hasattr(model, "original_objective_value")
                else None
            ),
            "feasible": bool(model.is_feasible(x)) if hasattr(model, "is_feasible") else None,
        }

        return point

    top_items = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

    top_states = []

    for rank, (bitstring, prob) in enumerate(top_items, start=1):
        x = bitstring_to_array(bitstring)

        top_states.append(
            make_point(
                x=x,
                probability=prob,
                rank=rank,
                label="top_sampled_state",
                bitstring=bitstring,
            )
        )

    classical_optimum = make_point(
        x=x_opt,
        probability=prob_opt,
        rank=None,
        label="classical_optimum",
    )

    payload = {
        "metadata": {
            "problem": "PORTFOLIO",
            "type": tae_type,
            "method": method,
            "depth": int(dp),
            "seed": int(sd),
            "n": int(n),
            "instance": int(instc),
            "shots": int(shots),
            "B": int(B),
            "q": float(q),
            "lam": float(lam),
            "use_std": bool(use_std),
            "top_k": int(top_k),
            "expected_objective": float(expected_objective),
            "feasible_mass": float(feasible_mass),
            "prob_optimum": float(prob_opt),
        },
        "portfolio_data": {
            "mu": np.asarray(model.mu, dtype=float).tolist(),
            "sigma": np.asarray(model.sigma, dtype=float).tolist(),
        },
        "markowitz_curve": {
            "risk": np.asarray(frontier["risk"], dtype=float).tolist(),
            "return": np.asarray(frontier["return"], dtype=float).tolist(),
            "target_returns": np.asarray(frontier["target_returns"], dtype=float).tolist(),
            "use_std": bool(frontier["use_std"]),
        },
        "classical_optimum": classical_optimum,
        "top_sampled_states": top_states,
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[portfolio plot-data] Saved JSON: {out_path}", flush=True)
    
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def parse_solution(solution, nodes):
    if solution is None:
        return None

    bits = [int(x) for x in solution]
    nodes = list(nodes)

    if len(bits) != len(nodes):
        raise ValueError(
            f"Solution length is {len(bits)}, but graph has {len(nodes)} nodes."
        )

    return {node: bits[i] for i, node in enumerate(nodes)}


def _format_weight_label(w):
    try:
        wf = float(w)
        if wf.is_integer():
            return str(int(wf))
        return str(wf)
    except (TypeError, ValueError):
        return str(w)


import matplotlib.pyplot as plt
import networkx as nx


def parse_solution(solution, nodes):
    if solution is None:
        return None

    bits = [int(x) for x in solution]
    nodes = list(nodes)

    if len(bits) != len(nodes):
        raise ValueError(
            f"Solution length is {len(bits)}, but graph has {len(nodes)} nodes."
        )

    return {node: bits[i] for i, node in enumerate(nodes)}


def plot_maxcut_graph(
    instance_tae,
    sd,
    output="maxcut_graph.png",
    solution=None,
    palette="Set2",
):
    model, G = instance_tae.gen_problem(
        problem="MAXCUT",
        seed=sd,
        min_w=1,
        max_w=10,
        prob_edge=1,
    )

    pos = nx.spring_layout(G, seed=sd)
    partition = parse_solution(solution, G.nodes())

    cmap = plt.get_cmap(palette)

    if hasattr(cmap, "colors") and len(cmap.colors) >= 2:
        color0 = cmap.colors[0]
        color1 = cmap.colors[1]
    else:
        color0 = cmap(0.2)
        color1 = cmap(0.8)

    if partition is None:
        node_colors = [color0 for _ in G.nodes()]
    else:
        node_colors = [
            color0 if partition[node] == 0 else color1
            for node in G.nodes()
        ]

    # Edge widths scaled mildly with weight
    weights = [float(data.get("weight", 1.0)) for _, _, data in G.edges(data=True)]
    w_min = min(weights)
    w_max = max(weights)

    if w_max == w_min:
        edge_widths = [0.9 for _ in weights]
    else:
        min_width = 0.4
        max_width = 1.6
        edge_widths = [
            min_width + (w - w_min) * (max_width - min_width) / (w_max - w_min)
            for w in weights
        ]

    plt.figure(figsize=(7, 6))

    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=500,
        linewidths=0,
    )

    nx.draw_networkx_edges(
        G,
        pos,
        width=edge_widths,
        alpha=0.8,
    )

    nx.draw_networkx_labels(
        G,
        pos,
        font_size=10,
        font_weight="bold",
        font_color="black",
    )

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight", format="png")
    plt.close()

    print(f"Wrote {output}")