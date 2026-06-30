# Imports
#########################################################################################################
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import json
import math
import random
import argparse

from source.tae_utils import TAE
from source.utils import *
from qiskit_optimization.algorithms import CplexOptimizer
#########################################################################################################


# Argument parser
#########################################################################################################
parser = argparse.ArgumentParser(description="Classical solution")
parser.add_argument("--seed", type=int, required=True, help="Seed for random number generator")
parser.add_argument("--depth", type=int, required=True, help="Depth for TAE")
parser.add_argument("--n", type=int, required=True, help="Number of qubits")
parser.add_argument("--instance", type=int, required=True, help="Number of instance")
args = parser.parse_args()
sd = args.seed
dp = args.depth
n = args.n
instc = args.instance
#########################################################################################################

# Problem setup
#########################################################################################################
instance_tae = TAE(n, dp)
mc, G = instance_tae.gen_problem(seed = sd, min_w = 1, max_w = 10, prob_edge = 1)
qp = mc.graph_to_qp()
res = CplexOptimizer().solve(qp)
x_opt = np.array(res.x, dtype=int)
x_opt_inv = 1 - x_opt
E_mc = mc.obj_val(x_opt)
print(f"Optimal solution: {x_opt}, Objective value: {E_mc}", flush=True)


# Store in results.json
# -------------------------------------------------------------------------------------------------------
results_path = Path(f"classical/results/results_d0_s{sd}_n{n}.json")
results = load_results(results_path)
results = update_results2(results, x_opt=x_opt, E_mc=E_mc)
save_results_to_file(results, "classical/results", 0, sd, n)
# -------------------------------------------------------------------------------------------------------
#########################################################################################################
