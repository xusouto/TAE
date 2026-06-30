# Imports
#########################################################################################################
import numpy as np  
import argparse
import json

from source.tae_utils_v2 import TAE
from source.ws_utils import WarmStartTAE
from source.bias_utils import BiasFTAE
from source.utils import *
from source.ham_utils import RAND_HAM
from pathlib import Path


#########################################################################################################

# Parser
#########################################################################################################
# TAE type and method
parser = argparse.ArgumentParser(description="TAE methods")
parser.add_argument("--type", type=str, default="TAE", choices=["TAE", "WS", "BIAS", "QPE"], help="Which TAE type to run")
parser.add_argument("--method", type=str, default="differential", choices=["differential", "sinusoidal", "linear", "alpha_spline", "singular", "pool", "randomized"], help="Which solve_problem method to run")
parser.add_argument("--problem", type=str, default="MAXCUT", choices=["MAXCUT", "PORTFOLIO","MVC","SET_PACKING", "QKP", "QUADRATIC_KNAPSACK", "NUMBER_PARTITIONING", "GRAPH_COLORING", "QAP", "CUSTOM", "RANDOM", "TRIVIAL"], help="Which problem to solve")

# Execution parameters
parser.add_argument("--shots", type=int, default=10000, help="Number of shots")
parser.add_argument("--threads", type=int, default=60, help="Number of worker threads/cpus for DE")
parser.add_argument("--aer_threads", type=int, default=1, help="Number of worker threads/cpus for Aer")
parser.add_argument("--cd", type=str, choices=["true", "false"], default="false",help="Use CD term: true or false (default: false). Forced true for alpha_spline.")
parser.add_argument("--gpu", type=str, choices=["true", "false"], default="false",help="Use GPU: true or false (default: false).")
parser.add_argument("--flag", type=str, default="STANDARD", help="Additional flag for method variations (e.g., STANDARD or CUNQA)")
parser.add_argument("--num_qpus", type=int, default=4, help =" Stablish number of qpus to distribute workload")
parser.add_argument("--noise", type=str, choices=["true", "false"], default="false", help="Use noise model: true or false (default: false). Only applicable if --gpu is false.")

# Problem and circuit 
parser.add_argument("--seed", type=int, required=True, help="Seed for random number generator")
parser.add_argument("--depth", type=int, required=True, help="Depth for TAE")
parser.add_argument("--n", type=int, required=True, help="Number of qubits")
parser.add_argument("--instance", type=int, required=True, help="Number of instance")

# Splines and pool
parser.add_argument("--trotter", type=float, default=None, help="Fixed trotter step (trotter_given)")
parser.add_argument("--x", type=float, nargs=4, default=None, help="4 spline x control points")
parser.add_argument("--y", type=float, nargs=4, default=None, help="4 spline y control points")
parser.add_argument("--pool_json", type=str, default=None, help="Path to JSON file containing pool dict {key:{x:[...],y:[...]},...}")

# Randomized method
parser.add_argument("--iterations", type=int, default=100, help="Number of iterations for randomized method")
parser.add_argument("--epochs", type=int, default=5, help="Number of epochs for randomized method")
parser.add_argument("--mutation", type=int, default=5, help="Number of mutations per epoch for randomized method")

# Bias method
parser.add_argument("--bias_runs", type=int, default=5, help="Number of runs for bias method")

args = parser.parse_args()
sd = args.seed
dp = args.depth
n = args.n
instc = args.instance
problem = args.problem
flag = args.flag
print(f"Running with seed={sd}, depth={dp}, n={n}, instance={instc}, problem={problem}, flag={flag}", flush=True)
num_qpus = args.num_qpus
noise = args.noise == "true"
cd_flag = (args.cd == "true")
gpu_flag = (args.gpu == "true")
print("GPU:", gpu_flag, flush = True)
bias_runs = args.bias_runs
#########################################################################################################


# Instantiate class
########################################################################################################
type = args.type
if type == "WS":    
    instance_tae = WarmStartTAE(n, dp,  type = "WS", cd = cd_flag, GPU = gpu_flag, pre_sol=None, eps = 0.45, flag = args.flag)
elif type == "BIAS":
    instance_tae = BiasFTAE(n, dp, type = "BIAS", cd = cd_flag, GPU = gpu_flag, bias_iter = bias_runs, flag = args.flag)
elif type == "QPE":
    from source.qpe_xy_def import QPE_TAE
    instance_tae = QPE_TAE(n, dp, type = "QPE", cd = cd_flag, GPU = gpu_flag, pre_sol=None, eps = 0.4, flag = args.flag)
else: 
    instance_tae = TAE(n, dp, cd = cd_flag, GPU = gpu_flag, flag = args.flag)

instance_tae.noise = noise
if type == "QPE" and problem.upper() in {"RANDOM", "RANDOM_MOLECULAR", "CUSTOM"}:
    instance_tae.hf_bitstring = "1010" # 553_1
    print("Input hf string:", instance_tae.hf_bitstring, flush = True)
    instance_tae.mixer = "xy_spin"
    instance_tae.mixer_pairs = [(0, 1), (2, 3)]
    
'''if type == "QPE" and problem.upper() in {"RANDOM", "RANDOM_MOLECULAR", "CUSTOM"}:
    instance_tae.qpe_input_bitstring = "0101"'''
########################################################################################################

# Generate problem
########################################################################################################
problem = problem.upper()
if problem == "MAXCUT":
    model, G = instance_tae.gen_problem(problem="MAXCUT", seed=sd, min_w=1, max_w=10, prob_edge=1)

elif problem == "PORTFOLIO":
    B = max(1, int(0.3 * n))   
    q = 2.0               
    lam = 0.01
    print("Penalty", lam, flush=True)
    model = instance_tae.gen_problem(problem="PORTFOLIO", seed=sd, B=B, q=q, lam=lam)
    
elif problem == "MVC":
    model, G = instance_tae.gen_problem(problem="MVC", seed=sd, min_w=1, max_w=10, prob_edge=0.3, penalty=12, weighted_vertices=True)

elif problem == "SET_PACKING":
    density = 0.20
    m = int(1.0 * n)                 
    penalty = 12   

    model, _ = instance_tae.gen_problem(
        problem="SET_PACKING",
        seed=sd,
        m=m,
        density=density,
        min_w=1,
        max_w=10,
        penalty=penalty
    )

elif problem in {"QKP", "QUADRATIC_KNAPSACK"}:

    min_v = 1
    penalty = 10.0 * n
    max_v = 10
    capacity_ratio = 0.5

    model, _ = instance_tae.gen_problem(
        problem="QKP",
        seed=sd,
        min_a=1,
        max_a=10,
        min_v=min_v,
        max_v=max_v,
        capacity_ratio=capacity_ratio,
        penalty=penalty,
        diagonal_terms=False
    )

elif problem == "TRIVIAL":
    model, _ = instance_tae.gen_problem(type="TRIVIAL", seed=sd)

elif problem in {"NUMBER_PARTITIONING", "NUMPART"}:
    model, _ = instance_tae.gen_problem(
        problem="NUMBER_PARTITIONING",
        seed=sd,
        min_s=1,
        max_s=50
    )

elif problem in {"GRAPH_COLORING", "COLORING"}:
    k = 3
    penalty = 4.0
    model, G = instance_tae.gen_problem(
        problem="GRAPH_COLORING",
        seed=sd,
        k=k,
        prob_edge=0.5,
        penalty=penalty
    )

elif problem in {"QAP", "QUADRATIC_ASSIGNMENT"}:
    penalty = 10.0 * n
    model, _ = instance_tae.gen_problem(
        problem="QAP",
        seed=sd,
        min_flow=0,
        max_flow=10,
        min_dist=0,
        max_dist=10,
        penalty=penalty,
        symmetric=True,
        zero_diag=True
    )
    
elif problem == "CUSTOM":
    json_path = Path("scripts/custom_hamiltonian_6.json")
    with open(json_path, "r") as f:
        data = json.load(f)
    custom_energy = data["energy"]
    weights = np.asarray(data["weights"], dtype=float)
    terms = list(data["terms"])
    
elif problem in {"RANDOM", "RANDOM_MOLECULAR"}:
    with open("scripts/hamiltonians/lih_active_2e2o_sto3g_jw.json", "r", encoding="utf-8") as f:
            data = json.load(f)

    custom_energy = data["energy"]
    weights = np.asarray(data["weights"], dtype=float)
    terms = list(data["terms"])
    n = len(terms[0])
    
    '''random_ham = RAND_HAM(
        n=n,
        seed=sd,
        weight_low=-1.0,
        weight_high=1.0,
        nearest_neighbour=True,
    )

    if problem == "RANDOM":
        #data = random_ham.generate()

    #elif problem == "RANDOM_MOLECULAR":
        data = random_ham.generate_molecular(
            symbols=["H", "H"],
            geometry=[
                [0.0, 0.0, -0.37],
                [0.0, 0.0, 0.37],
            ],
            charge=0,
            multiplicity=1,
            basis="sto3g",
            mapping="jordan_wigner",
            active_electrons=None,
            active_orbitals=None,
        )

        n = random_ham.n'''

    '''custom_energy = data["energy"]
    weights = np.asarray(data["weights"], dtype=float)
    terms = list(data["terms"])'''
        
else:
    raise ValueError(f"Unsupported problem type: {problem}")

shots = args.shots
threads = args.threads
aer_threads= args.aer_threads
print("Number of threads:", threads, flush=True)
print("Number of aer_threads:", aer_threads, flush=True)
method = args.method

trotter_given = args.trotter
x_given = args.x
y_given = args.y

pool = None

if args.pool_json is not None:
    pool = load_json(args.pool_json)
########################################################################################################

# Calculate classical solution or obtain from cache
######################################################################################################## ----> in case there is not a precalculated classical solution
problem_name = problem.upper()
results_path = Path(f"classical/results/{problem_name.lower()}_results_s{sd}_n{n}.json")
results_path.parent.mkdir(parents=True, exist_ok=True)

cached = load_cached_result(results_path)

if problem_name == "CUSTOM" or problem_name == "RANDOM":
    x_opt = [0] * n
    x_opt_inv = x_opt = [1] * n
    E_mc = custom_energy
    instance_tae.pre_sol = [0] * n

    print(
        f"[classical] Skipping cached/classical solution for CUSTOM problem. "
        f"Reference energy={E_mc}",
        flush=True,
    )

elif cached is not None:
    x_opt = np.array(cached["x_opt"], dtype=int)
    E_mc = float(cached["objective"])
    if problem_name in {"MAXCUT", "NUMBER_PARTITIONING", "NUMPART"}:
        x_opt_inv = 1 - x_opt
    else:
        x_opt_inv = None
    instance_tae.pre_sol = x_opt

    print(
        f"[classical] Loaded cached solution: "
        f"problem={problem_name}, seed={sd}, n={n}, objective={E_mc}",
        flush=True,
    )

else:
    #model = instance_tae.problem
    if model is None:
        raise ValueError("No active problem instance found in instance_tae.problem")

    if type == "WS":
        # Get the top-k results
        topk_results = model.solve_classically_full_topk(k=10, require_feasible=hasattr(model, "is_feasible"))
        
        best_solution = topk_results[0]  
        x_opt = best_solution["x"]
        E_mc = best_solution["objective"]
        classical_info = best_solution
        
        best_solution = topk_results[2]
        x_ws = best_solution["x"]
        E_ws = best_solution["objective"]
        print(f"2nd best solution {x_ws} with objective {E_ws}")  
        instance_tae.pre_sol = np.array(x_opt, dtype=int)            # HERE SELECT SOLUTION TO WARM START FROM 
        print("using ws 1", flush=True)
    else:    
        x_opt, E_mc, classical_info = model.solve_classically_full(require_feasible=hasattr(model, "is_feasible")) # add second solution --> spectral gap (consider feasibility)
        instance_tae.pre_sol = np.array(x_opt, dtype=int)

    x_opt = np.array(x_opt, dtype=int)
    E_mc = float(E_mc)

    if problem_name in {"MAXCUT", "NUMBER_PARTITIONING", "NUMPART"}:
        x_opt_inv = 1 - x_opt
    else:
        x_opt_inv = None
    
    payload = decode_classical_result(problem_name, model, x_opt, E_mc, n, sd)
    #save_cached_result(results_path, payload)

    print(
        f"[classical] Computed and cached solution: "
        f"problem={problem_name}, seed={sd}, n={n}, objective={E_mc}",
        flush=True,
    )

    # Optional problem-specific prints
    if problem_name == "MAXCUT" and "cut_value" in payload:
        print(f"Optimal solution: {x_opt}, Cut value: {payload['cut_value']}", flush=True)

    elif problem_name == "MVC":
        print(
            f"MVC solution: {x_opt}, objective={E_mc}, "
            f"cover_size={payload.get('cover_size')}, feasible={payload.get('feasible')}",
            flush=True,
        )

    elif problem_name == "SET_PACKING":
        print(
            f"Set Packing solution: {x_opt}, objective={E_mc}, "
            f"packing_value={payload.get('packing_value')}, feasible={payload.get('feasible')}",
            flush=True,
        )

    elif problem_name in {"QKP", "QUADRATIC_KNAPSACK"}:
        print(
            f"QKP solution: {x_opt}, objective={E_mc}, "
            f"packing_value={payload.get('packing_value')}, "
            f"budget_usage={payload.get('budget_usage')}, feasible={payload.get('feasible')}",
            flush=True,
        )

    elif problem_name == "PORTFOLIO":
        print(f"Portfolio solution: {x_opt}, objective={E_mc}", flush=True)

    elif problem_name in {"NUMBER_PARTITIONING", "NUMPART"}:
        print(
            f"Number Partitioning solution: {x_opt}, objective={E_mc}, "
            f"subset_sums={payload.get('subset_sums')}, "
            f"difference={payload.get('partition_difference')}, "
            f"perfect={payload.get('perfect_partition')}",
            flush=True,
        )

    elif problem_name in {"GRAPH_COLORING", "COLORING"}:
        print(
            f"Graph Coloring solution: {x_opt}, objective={E_mc}, "
            f"feasible={payload.get('feasible')}, "
            f"coloring={payload.get('coloring')}, "
            f"violations={payload.get('violation_count')}",
            flush=True,
        )

    elif problem_name in {"QAP", "QUADRATIC_ASSIGNMENT"}:
        print(
            f"QAP solution: {x_opt}, objective={E_mc}, "
            f"qap_value={payload.get('qap_value')}, "
            f"assignment={payload.get('assignment')}, "
            f"feasible={payload.get('feasible')}",
            flush=True,
        )
    
    elif problem_name == "CUSTOM" or problem_name == "RANDOM":
        print(f"Custom Hamiltonian solution: {E_mc}")
        
    elif problem_name == "TRIVIAL":
        print(f"Trivial solution: {x_opt}, objective={E_mc}", flush=True)
######################################################################################################## ----> not compatible with WS (solution needed for instance generation)


# Solve problem according to method
#########################################################################################################
if method == "differential":
    if flag == "CUNQA":
        instance_tae.solve_problem(shots, threads, method="differential", aer_threads = aer_threads, num_qpus = num_qpus)
    else:
        instance_tae.solve_problem(shots, threads, method="differential", aer_threads = aer_threads)
      
    if type == "BIAS":
        prob_list = instance_tae.postprocess_bias(shots, threads, schedule="spline")
    else:
        instance_tae.instance_prob(shots, threads, method="spline")

elif method == "sinusoidal":
    if trotter_given is None:
        instance_tae.solve_problem(shots, threads, method="sinusoidal", aer_threads = aer_threads, num_qpus = num_qpus)
    else:
        instance_tae.solve_problem(shots, threads, method="sinusoidal", trotter_given=trotter_given, num_qpus = num_qpus)
    
    if type == "BIAS":
        prob_list = instance_tae.postprocess_bias(shots, threads, schedule="sinusoidal")
    else:
        instance_tae.instance_prob(shots, threads, method="sinusoidal")
    
elif method == "linear":
    if trotter_given is None:
        instance_tae.solve_problem(shots, threads, method="linear", aer_threads = aer_threads, num_qpus = num_qpus)
    else:
        instance_tae.solve_problem(shots, threads, method="linear", trotter_given=trotter_given, num_qpus = num_qpus)
    
    if type == "BIAS":
        prob_list = instance_tae.postprocess_bias(shots, threads, schedule="linear")
    else:
        instance_tae.instance_prob(shots, threads, method = "linear")

elif method == "alpha_spline":
    instance_tae.solve_problem(
        shots, threads, method="alpha_spline",
        trotter_given=trotter_given, x_given=x_given, y_given=y_given, aer_threads = aer_threads)
    if type == "BIAS":
        prob_list = instance_tae.postprocess_bias(shots, threads, schedule="spline")
    else:
        instance_tae.instance_prob(shots, threads, method="spline")

elif method == "singular":
    kwargs = {}
    if trotter_given is not None: kwargs["trotter_given"] = trotter_given
    if x_given is not None:       kwargs["x_given"] = x_given
    if y_given is not None:       kwargs["y_given"] = y_given
    kwargs["aer_threads"] = aer_threads
    kwargs["num_qpus"] = num_qpus
    kwargs["custom_problem"] = problem_name == "CUSTOM" or problem_name == "RANDOM"
    if problem_name == "CUSTOM" or problem_name == "RANDOM":
        kwargs["custom_weights"] = weights
        kwargs["custom_terms"] = terms
    _, S = instance_tae.solve_problem(shots, threads, method="singular", **kwargs)
    if flag == "CUNQA":
        if type != "QPE":
            print("hola", aer_threads, num_qpus, flush=True)
            print(trotter_given, x_given, y_given, flush=True)
            instance_tae.instance_prob(shots, aer_threads, method="spline")  # prob w/o cunqa, exp val w/ cunqa
    elif flag != "CUNQA":
        print("Running singular method without CUNQA...", flush=True)
        if type == "BIAS":
            prob_list = instance_tae.postprocess_bias(shots, threads, schedule="spline")
        elif type != "QPE":
            print("hola", aer_threads, num_qpus, flush=True)
            print(trotter_given, x_given, y_given, flush=True)
            instance_tae.instance_prob(shots, aer_threads, method="spline")

elif method == "pool":
    if pool is None:
        raise ValueError("pool method requires --pool_json or --xy_json containing a pool dict.")
    kwargs = {"pool": pool}
    if trotter_given is not None:
        kwargs["trotter_given"] = trotter_given
        kwargs["aer_threads"] = aer_threads
    instance_tae.solve_problem(shots, threads, method="pool", **kwargs)
    if type == "BIAS":
        prob_list = instance_tae.postprocess_bias(shots, threads, schedule="spline")
    else:
        instance_tae.instance_prob(shots, threads, method="spline")

elif method == "randomized":
    kwargs = {}
    kwargs["trotter_given"] = trotter_given
    kwargs["iterations"] = args.iterations
    kwargs["epochs"] = args.epochs
    kwargs["mutation"] = args.mutation
    kwargs["aer_threads"] = aer_threads
    instance_tae.solve_problem(shots, threads, method="randomized", **kwargs)
    if type == "BIAS":
        prob_list = instance_tae.postprocess_bias(shots, threads, schedule="spline")
    else:
        instance_tae.instance_prob(shots, threads, method="spline")
#########################################################################################################

#########################################################################################################
# Outputs and results
#########################################################################################################


sense = "minimize" if problem_name == "CUSTOM" or problem_name == "RANDOM" else getattr(model, "sense", "minimize").lower()

# Classical optimum info
if problem_name == "CUSTOM" or problem_name == "RANDOM":
    x_opt = np.zeros(n, dtype=int)
    opt_variants = []
    prob_opt = 0.0
    info_opt = custom_info(x_opt, n)
else:
    opt_variants = unique_variants(problem_name, x_opt)
    prob_opt = probability_of_variants(instance_tae.dist, opt_variants)
    info_opt = evaluate_solution(problem_name, model, x_opt)

# Most likely sampled state
x_mostlikely = np.array([int(b) for b in instance_tae.x_prob[::-1]], dtype=int)
prob_mostlikely = compare_probs(x_mostlikely, instance_tae.dist)

if problem_name == "CUSTOM" or problem_name == "RANDOM":
    info_mostlikely = custom_info(x_mostlikely, n)
else:
    info_mostlikely = evaluate_solution(problem_name, model, x_mostlikely)


# Distribution-level feasibility diagnostics
if problem_name == "CUSTOM" or problem_name == "RANDOM":
    feasible_mass = 0.0
    best_feasible_sample = None
    most_likely_feasible_sample = None
else:
    feasible_mass, best_feasible_sample, most_likely_feasible_sample = summarize_distribution(
        problem_name, model, instance_tae.dist
    )

# Expectation value from the quantum run
if sense == "maximize":
    expected_objective = -float(instance_tae.energy)
else:
    expected_objective = float(instance_tae.energy)
# A normalized score is only safe/meaningful for maximize problems with nonzero optimum.
normalized_score = None
if sense == "maximize" and abs(E_mc) > 1e-12:
    normalized_score = expected_objective / E_mc

print("energies:", expected_objective, E_mc, flush=True)

# Top sampled states
top = sorted(instance_tae.dist.items(), key=lambda kv: kv[1], reverse=True)[:10]

print("\nTOP SAMPLED STATES", flush=True)
for rank, (bitstring, prob) in enumerate(top, start=1):
    sol = bitstring_to_array(bitstring)
    if problem_name == "CUSTOM" or problem_name == "RANDOM":
        info = custom_info(sol, n)
    else:
        info = evaluate_solution(problem_name, model, sol)
    
    print(
        f"[{rank:02d}] bitstring={bitstring} "
        f"prob={prob:.8f} ",
        flush=True,
    )

    if problem_name != "CUSTOM" and problem_name != "RANDOM":
        print(
            f"objective={info['objective']}",
            flush=True,
        )

    if info.get("feasible") is not None:
        print(f"     feasible={info['feasible']}", flush=True)

    # Print a compact set of relevant extras
    extras = []
    for key in [
        "cut_value",
        "cover_size",
        "packing_value",
        "budget_usage",
        "slack_value",
        "expected_return",
        "risk_value",
        "portfolio_size",
        "partition_difference",
        "violation_count",
        "qap_value",
    ]:
        if key in info:
            extras.append(f"{key}={short_repr(info[key])}")

    if "coloring" in info:
        extras.append(f"coloring={short_repr(info['coloring'])}")
    if "assignment" in info:
        extras.append(f"assignment={short_repr(info['assignment'])}")

    if "num_constraint_violations" in info:
        extras.append(f"#constraint_violations={info['num_constraint_violations']}")
    if "num_assignment_violations" in info:
        extras.append(f"#assignment_violations={info['num_assignment_violations']}")
    if "num_edge_conflicts" in info:
        extras.append(f"#edge_conflicts={info['num_edge_conflicts']}")

    if extras:
        print("     " + ", ".join(extras), flush=True)

sep = "-" * 120

print(sep, flush=True)
print("RESULTS SUMMARY".center(120), flush=True)
print(sep, flush=True)

print(f"Type           : {type}", flush=True)
print(f"Method         : {method}", flush=True)
print(f"Problem        : {problem_name}", flush=True)
print(f"Sense          : {sense}", flush=True)

if type == "WS":
    print(f"Regularization : ε = {instance_tae.eps}", flush=True)
elif type == "BIAS":
    print(f"Bias iterations: {bias_runs}", flush=True)
    if bias_runs < 0:
        print("Antibias field", flush=True)
elif type == "QPE":
    print(f"Estimated phi", instance_tae.phi)
    print(f"Top solutions", instance_tae.solutions)

print(sep, flush=True)

print_solution_report("CLASSICAL OPTIMUM", info_opt, probability=prob_opt)

print(sep, flush=True)

print("QUANTUM RUN CONFIGURATION", flush=True)
print(f"  Threads          : {threads}", flush=True)
print(f"  Shots            : {shots}", flush=True)
print(f"  GPU enabled      : {gpu_flag}", flush=True)
print(f"  CD enabled       : {cd_flag}", flush=True)

print(sep, flush=True)

print("QUANTUM DISTRIBUTION SUMMARY", flush=True)
print(f"  Expected objective   : {expected_objective}", flush=True)
if normalized_score is not None:
    print(f"  Normalized score     : {normalized_score}", flush=True)
if problem == "MAXCUT": 
    print(f"  Approximation ratio  : {expected_objective / E_mc}", flush=True)
print(f"  Feasible mass        : {feasible_mass}", flush=True)
print(f"  Prob(optimum)        : {prob_opt}", flush=True)

print(sep, flush=True)

print_solution_report("MOST LIKELY SAMPLED STATE", info_mostlikely, probability=prob_mostlikely)

if most_likely_feasible_sample is not None:
    print(sep, flush=True)
    print_solution_report(
        "MOST LIKELY FEASIBLE SAMPLED STATE",
        most_likely_feasible_sample["info"],
        probability=most_likely_feasible_sample["probability"],
    )

if best_feasible_sample is not None:
    print(sep, flush=True)
    print_solution_report(
        "BEST FEASIBLE SAMPLED STATE (by objective)",
        best_feasible_sample["info"],
        probability=best_feasible_sample["probability"],
    )

if method in ["differential", "alpha_spline", "singular", "randomized"]:
    print(sep, flush=True)
    print("SPLINE PARAMETERS", flush=True)
    print(f"  x control pts    : {instance_tae.x}", flush=True)
    print(f"  y control pts    : {instance_tae.y}", flush=True)

    if method == "alpha_spline":
        print(f"  α spline x       : {instance_tae.xa}", flush=True)
        print(f"  α spline y       : {instance_tae.ya}", flush=True)

print(sep, flush=True)
print(f"Trotter step size : {instance_tae.trotter}", flush=True)
print(sep, flush=True)


#########################################################################################################
# Save portfolio top-10 sampled states and Markowitz curve data
#########################################################################################################
if problem_name == "PORTFOLIO":
    save_portfolio_top10_plot_data_json(
        model=model,
        dist=instance_tae.dist,
        x_opt=x_opt,
        dp=dp,
        sd=sd,
        n=n,
        instc=instc,
        method=method,
        tae_type=type,
        shots=shots,
        q=q,
        lam=lam,
        B=B,
        expected_objective=expected_objective,
        feasible_mass=feasible_mass,
        prob_opt=prob_opt,
        use_std=False,
        top_k=10,
    )
#########################################################################################################

#########################################################################################################
# Store in results.json
#########################################################################################################
if problem_name == "MAXCUT":
    plot_maxcut_graph(
        instance_tae=instance_tae,
        sd=sd,
        output=f"maxcut_seed_{sd}.png",
        solution=x_opt,
    )

results_path = Path(f"results/results_d{dp}_s{sd}_n{n}.json")
results = load_results(results_path)
results = update_results1(results, instc=instc, best_x=instance_tae.x, best_y=instance_tae.y, best_expval=expected_objective, best_prob = prob_opt, sol = instance_tae.x_prob, prob=prob_mostlikely, x_opt=x_opt, E_mc=E_mc)
save_results_to_file(results, "results/results", dp, sd, n)
#########################################################################################################