import numpy as np
import warnings
import math 
import copy
import json
import os, sys

from types import SimpleNamespace
from qiskit import transpile
from qiskit import qpy
from qiskit.circuit import QuantumCircuit,ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as Estimator
from qiskit_aer.primitives import SamplerV2 as Sampler
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import differential_evolution
from source.qubos_utils import MaxCutQUBO, PortfolioQUBO, MinVertexCoverQUBO, SetPackingQUBO, QuadraticKnapsackQUBO, NumberPartitioningQUBO, GraphColoringQUBO, QuadraticAssignmentQUBO
from source.splines_utils import Bernstein0

'''sys.path.append(os.getenv("HOME")) 

from cunqa.qpu import get_QPUs, qraise, qdrop, run
from cunqa.circuit import CunqaCircuit
from cunqa.qjob import gather
from cunqa.qiskit_deps.transpiler import transpiler'''

       
# Global context and instance for picklable cost function (workers>1 in DE)
#########################################################################################################
_DE_CTX = None
_DE_TAE = None
_WORKER_CTX = None
_DE_GEN = 0
_CUNQA_DEPS = None
#########################################################################################################

# Module level picklable functions for DE with workers>1 
#########################################################################################################
def _ensure_worker_ready():
    global _DE_CTX, _DE_TAE, _WORKER_CTX

    if _DE_TAE is not None:
        return

    _DE_TAE = _make_tae_from_ctx(_DE_CTX)

    backend, estimator, sampler = _make_backend_bundle(
        gpu=_DE_TAE.GPU,
        aer_threads=_DE_CTX["aer_threads"],
        shots=_DE_CTX["shots"],
    )

    _WORKER_CTX = {
        "backend": backend,
        "estimator": estimator,
        "sampler": sampler,
    }

    if _DE_CTX.get("type", "TAE") != "BIAS":
        _WORKER_CTX["circuit"] = transpile(_DE_TAE.circuitTAE(), backend)

def _build_schedule_params(kind, theta, t, ctx):
    m = ctx.get("num_middle_points", 4)
    theta = np.asarray(theta, dtype=float).ravel()

    if kind == "spline":
        t_fix = ctx.get("trotter_given")
        x_fix = ctx.get("x_given")
        y_fix = ctx.get("y_given")

        fix_t = (t_fix is not None)
        fix_xy = (x_fix is not None) or (y_fix is not None)

        if fix_xy and (x_fix is None or y_fix is None):
            raise ValueError("If x and y are fixed, provide BOTH x_given and y_given.")

        if fix_t and not fix_xy:
            trotter = float(t_fix)
            x = list(theta[0:m])
            y = list(theta[m:2*m])
        elif (not fix_t) and fix_xy:
            trotter = float(theta[0])
            x = list(x_fix)
            y = list(y_fix)
        else:
            trotter = float(theta[0])
            x = list(theta[1:1+m])
            y = list(theta[1+m:1+2*m])

        gamma, beta, sel_val, sel_pts = t._spline_gen(x, y, trotter)
        alpha = None
        if t.cd:
            lambd_der = t._spline_der(sel_val, sel_pts)
            alpha = t._alpha_calc(sel_val, lambd_der)

    elif kind == "sin":
        trotter = float(theta[0])
        lambda_s, gamma, beta, lambd_der = t._sin_param_with_derivatives(trotter, 1e-5)
        alpha = t._alpha_calc(lambda_s, lambd_der) if t.cd else None

    elif kind == "lin":
        trotter = float(theta[0])
        lambda_s, gamma, beta, lambd_der = t._lin_param_with_derivatives(trotter)
        alpha = t._alpha_calc(lambda_s, lambd_der) if t.cd else None

    elif kind == "alpha_spline":
        trotter_given = ctx.get("trotter_given")
        x_given = ctx.get("x_given")
        y_given = ctx.get("y_given")

        if trotter_given is None or x_given is None or y_given is None:
            raise ValueError("alpha_spline requires trotter_given, x_given, and y_given.")

        gamma, beta, _, _ = t._spline_gen(x_given, y_given, trotter_given)
        x = list(theta[0:m])
        y = list(theta[m:2*m])
        alpha = t._spline_gen_0(x, y)

    else:
        raise ValueError(f"Unknown schedule kind: {kind}")

    return t._build_param_map(gamma, beta, alpha)

def _evaluate_schedule(kind, theta):
    global _DE_CTX, _DE_TAE, _WORKER_CTX

    _ensure_worker_ready()

    t = _DE_TAE
    estimator = _WORKER_CTX["estimator"]
    sampler = _WORKER_CTX["sampler"]
    backend = _WORKER_CTX["backend"]
    tcircuit = _WORKER_CTX.get("circuit", None)

    params = _build_schedule_params(kind, theta, t, _DE_CTX)
    print(f"Starting evaluation: {kind}", flush=True)
    if _DE_CTX.get("type", "TAE") == "BIAS":
        bias0 = {i: 0.0 for i in range(t.n)}
        circuit0 = t.circuitTAE(bias0)
        tcircuit0 = transpile(circuit0, backend)

        return _eval_with_optional_bias(
            t,
            tcircuit0,
            params,
            backend,
            estimator,
            sampler,
            shots=_DE_CTX["shots"],
            aer_threads=_DE_CTX["aer_threads"],
            bias_iter=getattr(t, "bias_iter", int(_DE_CTX.get("bias_iter", 0))),
        )

    return t._estimate_cost(tcircuit, params, estimator)

def spline_cost(theta):
    return _evaluate_schedule("spline", theta)

def sin_cost(theta):
    return _evaluate_schedule("sin", theta) 

def lin_cost(theta):
    return _evaluate_schedule("lin", theta) 

def alpha_spline_cost(theta):
    return _evaluate_schedule("alpha_spline", theta) 

def _set_de_context(*, n, depth, cd, h, J, terms, weights, offset, obs, shots, aer_threads=1, GPU,  type="TAE", pre_sol=None, eps=0.25, bias_iter=5, **extra):
    global _DE_CTX, _DE_TAE
    _DE_CTX = dict(
        n=int(n),
        depth=int(depth),
        cd=bool(cd),
        h=h,
        J=J,
        terms=terms,
        weights=weights,
        offset=offset,
        obs=obs,
        shots=int(shots),
        aer_threads=int(aer_threads),
        GPU = bool(GPU),
        type=type,
        pre_sol=pre_sol,
        eps=float(eps),
        bias_iter=bias_iter,
    )
    _DE_CTX.update(extra) 
    _DE_TAE = None      
 
def _eval_with_optional_bias(t, circuit, params, backend, estimator, sampler, *, shots, aer_threads, bias_iter=5):
    """
    Evaluate the cost with optional bias. If the cost after applying the bias is not smaller than the previous cost,
    the opposite method (anti-bias) will be used — but ONLY allowed to switch in the first iteration.
    """

    bound = circuit.assign_parameters(params)
    job = estimator.run([(bound, t.obs)])
    result = job.result()[0]
    base_cost = float(result.data.evs)

    iters = int(bias_iter)
    if iters == 0:
        return base_cost

    antibias = (iters < 0)  # If bias_iter is negative, start with anti-bias
    iters = abs(iters)

    print(f"Initial cost (no bias): {base_cost}", flush=True)

    prob_dist, _ = t._get_prob(bound, shots, aer_threads)
    
    prev_dist = prob_dist
    prev_cost = base_cost

    for i in range(iters):
        # choose field
        exp = t._bias_calc(prob_dist)
        if antibias:
            exp = {q: -v for q, v in exp.items()}
            print(f"Iteration {i + 1}: Applying anti-bias.", flush=True)
        else:
            print(f"Iteration {i + 1}: Applying bias.", flush=True)

        # evaluate
        circuit0 = t.circuitTAE(exp)
        tcircuit0 = transpile(circuit0, backend)
        bound = tcircuit0.assign_parameters(params)
        job = estimator.run([(bound, t.obs)])
        result = job.result()[0]
        cost = float(result.data.evs)

        print(f"Cost after {'anti-bias' if antibias else 'bias'}: {cost}", flush=True)
        
        job = sampler.run([bound])
        counts_int = job.result()[0].data.meas.get_int_counts()
        counts_bin = job.result()[0].data.meas.get_counts()
        shots = sum(counts_int.values())
        prob_dist = {key: val / shots for key, val in counts_bin.items()}

        # ONLY allow switching on the FIRST iteration
        if i == 0 and cost >= prev_cost:
            antibias = not antibias
            print(f"Cost did not decrease on first iteration; switching to " 
                  f"{'anti-bias' if antibias else 'bias'} (one-time).", flush=True)

            # recompute with flipped type and re-evaluate once
            exp = t._bias_calc(prev_dist)
            if antibias:
                exp = {q: -v for q, v in exp.items()}

            circuit0 = t.circuitTAE(exp)
            tcircuit0 = transpile(circuit0, backend)
            bound = tcircuit0.assign_parameters(params)
            job = estimator.run([(bound, t.obs)])
            result = job.result()[0]
            cost = float(result.data.evs)
            print(f"New cost after one-time switch: {cost}", flush=True)

            job = sampler.run([bound])
            counts_int = job.result()[0].data.meas.get_int_counts()
            counts_bin = job.result()[0].data.meas.get_counts()
            shots = sum(counts_int.values())
            prob_dist = {key: val / shots for key, val in counts_bin.items()}

    return cost
    
def _make_tae_from_ctx(ctx):
    typ = ctx.get("type", "TAE")
    m = ctx.get("num_middle_points", 4)

    if typ == "WS":
        from source.ws_utils import WarmStartTAE
        t = WarmStartTAE(
            ctx["n"], ctx["depth"],
            cd=ctx["cd"], GPU=ctx["GPU"],
            pre_sol=ctx["pre_sol"], eps=ctx.get("eps", 0.25),
            num_middle_points=m
        )
    elif typ == "BIAS":
        from source.bias_utils import BiasFTAE
        t = BiasFTAE(
            ctx["n"], ctx["depth"],
            cd=ctx["cd"], GPU=ctx["GPU"],
            bias_iter=ctx.get("bias_iter", 5),
            num_middle_points=m
        )
    else:
        t = TAE(
            ctx["n"], ctx["depth"],
            cd=ctx["cd"], GPU=ctx["GPU"],
            num_middle_points=m
        )

    for k in ("h","J","terms","weights","offset","obs"):
        setattr(t, k, ctx[k])
    return t    

def _make_backend_bundle(*, gpu: bool, aer_threads: int, shots: int):
    """
    Create a configured Aer backend plus matching Estimator/Sampler.
    """
    backend = AerSimulator()

    if gpu:
        backend.set_options(
            method="statevector",
            device="GPU",
            max_parallel_threads=aer_threads,
            max_parallel_shots=aer_threads,
        )
    else:
        backend.set_options(
            max_parallel_threads=aer_threads,
        )

    run_options = {"shots": int(shots)}

    estimator = Estimator.from_backend(
        backend=backend,
        options={"run_options": run_options},
    )

    sampler = Sampler.from_backend(
        backend=backend,
        options={"run_options": run_options},
    )

    return backend, estimator, sampler

def de_verbose_callback(xk, convergence):
    global _DE_GEN, _DE_CTX
    _DE_GEN += 1

    xk = np.asarray(xk)
    m = _DE_CTX.get("num_middle_points", 4)

    print("----------------------------------------------------", flush=True)
    print(f"Generation: {_DE_GEN}", flush=True)

    if len(xk) == 1:
        trotter = float(xk[0])
        print(f"Current best trotter: {trotter:.6f}", flush=True)

    elif len(xk) == 2 * m:
        x = sorted(list(xk[0:m]))
        y = list(xk[m:2*m])
        print(f"Current best x: {x}", flush=True)
        print(f"Current best y: {y}", flush=True)

    elif len(xk) == 1 + 2 * m:
        trotter = float(xk[0])
        x = sorted(list(xk[1:1+m]))
        y = list(xk[1+m:1+2*m])
        print(f"Current best trotter: {trotter:.6f}", flush=True)
        print(f"Current best x: {x}", flush=True)
        print(f"Current best y: {y}", flush=True)

    else:
        print(f"Current best theta (len={len(xk)}): {xk}", flush=True)

    print(f"Convergence metric: {convergence}", flush=True)
    return False

def _get_cunqa_deps():
    """
    Import CUNQA only when needed.

    This prevents normal Aer / local workflows and multiprocessing workers
    from importing CUNQA at module import time.
    """
    global _CUNQA_DEPS

    if _CUNQA_DEPS is not None:
        return _CUNQA_DEPS

    home = os.getenv("HOME")
    if home and home not in sys.path:
        sys.path.append(home)

    from cunqa.qpu import get_QPUs, qraise, qdrop, run as qpu_run
    from cunqa.qjob import gather
    from cunqa.qiskit_deps.transpiler import transpiler

    _CUNQA_DEPS = SimpleNamespace(
        get_QPUs=get_QPUs,
        qraise=qraise,
        qdrop=qdrop,
        run=qpu_run,
        gather=gather,
        transpiler=transpiler,
    )

    return _CUNQA_DEPS
#########################################################################################################

# TAE instance
#########################################################################################################
class TAE():
    
    def __init__(self, n, depth, type = "TAE", cd: bool = False, GPU: bool = False, num_middle_points: int = 4, flag = None):
        self.depth = depth
        self.cd = cd
        self.n = n
        self.GPU = GPU
        self.type = type
        self.flag = flag
        self.pre_sol = None
        self.eps = 0.25
        self.method = None
        self.num_middle_points = int(num_middle_points)
        self.kind = "bez"
        self.noise = False
        
        # Solution attributes
        self.trotter, self.x, self.y, self.xa, self.ya, self.energy = (None,) * 6
   
        # Problem attributes
        self.terms, self.weights, self.J, self.h, self.offset, self.obs = (None,) * 6
        
        # Probability attributes
        self.dist, self.x_prob = (None,)*2
        
        # Backend and transpiled circuit 
        self._backend = None
        self._estimator = None
        self._sampler = None
        self._transpiled_circuit = None
        self._param_order = None
        
        # CUNQA attributes
        self.family = None
        self.num_qpus = None
        self.shots = None
        self.qpus = None
        
    def circuitTAE(self):
    
        gammas = ParameterVector("gamma", self.depth)  
        betas  = ParameterVector("beta", self.depth)
        
        if self.cd:
            alphas = ParameterVector("alpha", self.depth)  

        circuit = QuantumCircuit(self.n, name="QAOA")
        
        # -------------------------------------------------------------------------------------
        for i in range(self.n):                                               # Initial State
            circuit.h(i)

        for k in range(self.depth):
            w = np.asarray(self.weights, dtype=float)

            # ---------------------------------------------------------------------------------
            for wk, term in zip(w, self.terms):                               # Problem Hamiltonian
                idx = [i for i, b in enumerate(term) if b > 0.5]

                if len(idx) == 1:
                    q = idx[0]
                    circuit.rz(-2* wk * gammas[k], q)

                elif len(idx) == 2:
                    i, j = idx
                    circuit.rzz(-2 * wk * gammas[k], i, j)

            # ---------------------------------------------------------------------------------
            for i in range(self.n):                                           # Mixer Hamiltonian
                circuit.rx(2 * betas[k], i)

            if self.cd:
            # ---------------------------------------------------------------------------------
                for wk, term in zip(w, self.terms):                           # CD Hamiltonian
                    idx = [i for i, b in enumerate(term) if b > 0.5]

                    if len(idx) == 1:
                        q = idx[0]
                        circuit.ry(2 * wk * alphas[k], q)

                    elif len(idx) == 2:
                        i, j = idx

                        # YZ interaction 
                        circuit.rx(np.pi/2, i)
                        circuit.rzz(wk * alphas[k], i, j)
                        circuit.rx(-np.pi/2, i)

                        # ZY interaction
                        circuit.rx(np.pi/2, j)
                        circuit.rzz(wk * alphas[k], i, j)
                        circuit.rx(-np.pi/2, j)

        circuit.measure_all()
        return circuit
    
    def gen_problem(self, problem="MAXCUT", **kwargs):
        problem_type = str(problem).upper()

        if problem_type == "MAXCUT":
            seed = kwargs.get("seed")
            min_w = kwargs.get("min_w", 1)
            max_w = kwargs.get("max_w", 1)
            prob_edge = kwargs.get("prob_edge", 1.0)
            nx = kwargs.get("nx", True)

            mc = MaxCutQUBO(seed, self.n, min_w=min_w, max_w=max_w, prob_edge=prob_edge, nx=nx)
            G = mc.gen_problem()
            
            Q_saved = mc.Q.copy()
            c_saved = mc.constant
            mc.Q = mc.Q
            mc.constant = -mc.constant
            self.obs, self.terms, self.weights, self.J, self.h, self.offset = mc.to_observable()
            
            hamiltonian_data = {
                "terms": [list(term) for term in self.terms],
                "weights": [float(w) for w in self.weights],
                "offset": float(self.offset),
            }

            with open("hamiltonian.json", "w") as f:
                json.dump(hamiltonian_data, f, indent=4)
                
            self.problem = mc
            print("offset", self.offset)
            return mc, mc.graph

        elif problem_type == "PORTFOLIO":
            seed = kwargs.get("seed")
            B = kwargs.get("B", 5)
            q = kwargs.get("q", 0.5)
            lam = kwargs.get("lam", 1.0)

            pf = PortfolioQUBO(seed, self.n)
            pf.gen_problem(B=B, q=q, lam=lam)
            pf.print_Q_cost()
            self.obs, self.terms, self.weights, self.J, self.h, self.offset = pf.to_observable()

            self.problem = pf
            
            return pf

        elif problem_type == "MVC":
            seed = kwargs.get("seed")
            min_w = kwargs.get("min_w", 1)
            max_w = kwargs.get("max_w", 1)
            prob_edge = kwargs.get("prob_edge", 1.0)
            penalty = kwargs.get("penalty", 8.0)
            nx = kwargs.get("nx", True)
            weighted_vertices = kwargs.get("weighted_vertices", False)
            vertex_weights = kwargs.get("vertex_weights", None)

            mvc = MinVertexCoverQUBO(
                seed=seed,
                n=self.n,
                min_w=min_w,
                max_w=max_w,
                prob_edge=prob_edge,
                penalty=penalty,
                nx=nx,
                weighted_vertices=weighted_vertices,
            )
            mvc.gen_problem(penalty=penalty, vertex_weights=vertex_weights)

            # MVC is a minimization QUBO
            self.obs, self.terms, self.weights, self.J, self.h, self.offset = mvc.to_observable()

            self.problem = mvc
            return mvc, mvc.graph

        elif problem_type == "SET_PACKING":
            seed = kwargs.get("seed")
            m = kwargs.get("m", self.n)              # number of constraints/items
            density = kwargs.get("density", 0.3)
            min_w = kwargs.get("min_w", 1)
            max_w = kwargs.get("max_w", 10)
            penalty = kwargs.get("penalty", 6.0)

            sp = SetPackingQUBO(seed, self.n)
            sp.gen_problem(
                m=m,
                density=density,
                min_w=min_w,
                max_w=max_w,
                penalty=penalty,
            )

            Q_saved = sp.Q.copy()
            c_saved = sp.constant
            sp.Q = -sp.Q
            sp.constant = -sp.constant
            self.obs, self.terms, self.weights, self.J, self.h, self.offset = sp.to_observable()
            sp.Q = Q_saved
            sp.constant = c_saved

            self.problem = sp
            return sp, None

        elif problem_type in {"QKP", "QUADRATIC_KNAPSACK"}:
            seed = kwargs.get("seed")
            penalty = kwargs.get("penalty", 10.0)
            min_a = kwargs.get("min_a", 1)
            max_a = kwargs.get("max_a", 10)
            min_v = kwargs.get("min_v", 0)
            max_v = kwargs.get("max_v", 10)
            capacity_ratio = kwargs.get("capacity_ratio", 0.5)
            diagonal_terms = kwargs.get("diagonal_terms", False)

            qkp = QuadraticKnapsackQUBO(seed, self.n)
            qkp.gen_problem(
                penalty=penalty,
                min_a=min_a,
                max_a=max_a,
                min_v=min_v,
                max_v=max_v,
                capacity_ratio=capacity_ratio,
                diagonal_terms=diagonal_terms,
            )

            self.n = qkp.total_vars

            # Convert maximization QUBO into minimization Hamiltonian.
            Q_min = -qkp.Q
            c_min = -qkp.constant

            # Normalize Hamiltonian coefficients.
            # This does not change the ground state, but makes Trotter evolution much better behaved.
            ham_scale = max(1.0, float(np.max(np.abs(Q_min))))
            Q_ham = Q_min / ham_scale
            c_ham = c_min / ham_scale

            tmp = copy.deepcopy(qkp)
            tmp.Q = Q_ham
            tmp.constant = c_ham
            tmp.n = qkp.Q.shape[0]
            tmp.sense = "minimize"

            # Store scale in case you want to reconstruct physical energies later.
            tmp.hamiltonian_scale = ham_scale
            qkp.hamiltonian_scale = ham_scale

            self.obs, self.terms, self.weights, self.J, self.h, self.offset = tmp.to_observable()

            self.problem = qkp
            return qkp, None

        elif problem_type in {"NUMBER_PARTITIONING", "NUMPART"}:
            seed = kwargs.get("seed")
            values = kwargs.get("values", None)
            min_s = kwargs.get("min_s", 1)
            max_s = kwargs.get("max_s", 50)

            npart = NumberPartitioningQUBO(seed, self.n)
            npart.gen_problem(values=values, min_s=min_s, max_s=max_s)

            self.obs, self.terms, self.weights, self.J, self.h, self.offset = npart.to_observable()

            self.problem = npart
            return npart, npart.values

        elif problem_type in {"GRAPH_COLORING", "COLORING"}:
            seed = kwargs.get("seed")
            k = kwargs.get("k", 3)
            prob_edge = kwargs.get("prob_edge", 1.0)
            penalty = kwargs.get("penalty", 4.0)
            nx = kwargs.get("nx", True)
            graph = kwargs.get("graph", None)

            gc = GraphColoringQUBO(
                seed=seed,
                num_nodes=self.n,
                k=k,
                prob_edge=prob_edge,
                penalty=penalty,
                nx=nx,
            )
            gc.gen_problem(graph=graph, penalty=penalty)

            self.obs, self.terms, self.weights, self.J, self.h, self.offset = gc.to_observable()

            self.problem = gc
            return gc, gc.graph

        elif problem_type in {"QAP", "QUADRATIC_ASSIGNMENT"}:
            seed = kwargs.get("seed")
            penalty = kwargs.get("penalty", 10.0)
            flow = kwargs.get("flow", None)
            distance = kwargs.get("distance", None)
            linear_cost = kwargs.get("linear_cost", None)
            min_flow = kwargs.get("min_flow", 0)
            max_flow = kwargs.get("max_flow", 10)
            min_dist = kwargs.get("min_dist", 0)
            max_dist = kwargs.get("max_dist", 10)
            symmetric = kwargs.get("symmetric", True)
            zero_diag = kwargs.get("zero_diag", True)

            qap = QuadraticAssignmentQUBO(seed, self.n)
            qap.gen_problem(
                flow=flow,
                distance=distance,
                penalty=penalty,
                linear_cost=linear_cost,
                min_flow=min_flow,
                max_flow=max_flow,
                min_dist=min_dist,
                max_dist=max_dist,
                symmetric=symmetric,
                zero_diag=zero_diag,
            )

            self.obs, self.terms, self.weights, self.J, self.h, self.offset = qap.to_observable()

            self.problem = qap
            return qap, (qap.flow, qap.distance)

        elif problem_type == "TRIVIAL":
            self.terms = [[1 if i == j else 0 for i in range(self.n)] for j in range(self.n)]
            self.weights = [1.0] * self.n
            self.offset = 0.0
            self.J = np.zeros((self.n, self.n))
            self.h = np.ones(self.n)
            self.obs = self._observable(self.terms, self.weights, self.offset)
            self.problem = None
            return None, None

        else:
            warnings.warn(
                "Need to specify a valid type of problem: "
                "MAXCUT, PORTFOLIO, MVC, SET_PACKING, QKP, "
                "NUMBER_PARTITIONING, GRAPH_COLORING, QAP, TRIVIAL",
                UserWarning,
            )
            return None

    def solve_problem(self, shots, threads, method = "differential" , **kwargs):
        self.shots = shots
        self.method = method
        global _DE_TAE
        aer_threads = kwargs.get("aer_threads", 1)
        m = self.num_middle_points
        
        if method == "differential":
            self.kind = "bez"
            if self.flag == "CUNQA":
                self.num_qpus = kwargs.get("num_qpus", 4)
            best_theta, self.energy = self._differential(shots, threads, "all", aer_threads = aer_threads)
            self.trotter = float(best_theta[0])
            self.x = list(best_theta[1:1+m])
            self.y = list(best_theta[1+m:1+2*m])
            if self.flag == "CUNQA":  
                _get_cunqa_deps().qdrop(self.family)
            return self.energy, self.trotter, self.x, self.y
            
        elif method == "sinusoidal":                                                  # Sinusoidal scheduler (trotter step can be provided)
            self.kind = "sin"
            trotter_given = kwargs.get("trotter_given", None)
            if self.flag == "CUNQA":
                self.num_qpus = kwargs.get("num_qpus", 4)
            if trotter_given is None:
                best_theta, self.energy = self._differential(shots, threads, "trotter_sin", aer_threads = aer_threads)
                self.trotter = float(best_theta)
                if self.flag == "CUNQA":  
                    _get_cunqa_deps().qdrop(self.family)
                return self.energy, self.trotter
            else:
                lambda_s, gamma, beta, lambd_der = self._sin_param_with_derivatives(trotter_given, 1e-5)
                
                alpha = self._alpha_calc(lambda_s, lambd_der) if self.cd else None
                params = self._build_param_map(gamma, beta, alpha)
                    
                self._set_backend(shots, aer_threads)
                self.energy = self._estimate_cost(self._transpiled_circuit, params, self._estimator)
                self.trotter = trotter_given
                return self.energy
                         
        elif method == "alpha_spline":                                                # Given spline scheduler and trotter step, optimal spline for alpha
            self.trotter = kwargs.get("trotter_given")
            self.x = kwargs.get("x_given")
            self.y = kwargs.get("y_given")
            best_theta, self.energy = self._differential(shots, threads, "alpha", trotter_given=self.trotter, x_given=self.x, y_given=self.y, aer_threads = aer_threads)
            self.xa = list(best_theta[0:m])
            self.ya = list(best_theta[m:2*m])
            return self.energy, self.xa, self.ya
            
        elif method == "linear":                                                      # Linear scheduler (trotter step can be provided)
            self.kind = "lin"
            trotter_given = kwargs.get("trotter_given", None)
            if self.flag == "CUNQA":
                self.num_qpus = kwargs.get("num_qpus", 4)
            if trotter_given is None:
                best_theta, self.energy = self._differential(shots, threads, "trotter_linear", aer_threads = aer_threads)
                self.trotter = float(best_theta)
                if self.flag == "CUNQA":  
                    _get_cunqa_deps().qdrop(self.family)
                return self.energy, self.trotter
            
            else:
                lambd_s, gamma, beta, lambd_der = self._lin_param_with_derivatives(trotter_given)
                alpha = self._alpha_calc(lambd_s, lambd_der) if self.cd else None
                params = self._build_param_map(gamma, beta, alpha)
                    
                self._set_backend(shots, aer_threads)
                self.energy = self._estimate_cost(self._transpiled_circuit, params, self._estimator)
                self.trotter = trotter_given
                return self.energy
                
        elif method == "singular":                                                    # Spline and/or trotter step provided
            self.kind = "bez"
            t = kwargs.get("trotter_given", None)
            x = kwargs.get("x_given", None)
            y = kwargs.get("y_given", None)
            aer_threads = kwargs.get("aer_threads", None)
            self.num_qpus = kwargs.get("num_qpus", None) if self.flag == "CUNQA" else None
            A = (t is not None) and (x is not None) and (y is not None)
            B = (t is not None) and (x is None) and (y is None)
            C = (t is None) and (x is not None) and (y is not None)
            
            if not (A or B or C):
                warnings.warn(
                    "singular expects exactly ONE of: "
                    "(trotter_given,x_given,y_given) OR (trotter_given only) OR (x_given,y_given only).",
                    UserWarning)
                return None
            
            if A:
                gamma, beta, lambd_s, lambd_p = self._spline_gen(x, y, t)   
                alpha = None
                if self.cd:
                    lambd_der = self._spline_der(lambd_s, lambd_p)
                    alpha = self._alpha_calc(lambd_s, lambd_der)  
                params = self._build_param_map(gamma, beta, alpha)
                   
                if self.flag == "CUNQA":
                    self.shots = shots
                    self._set_cunqa(aer_threads)  
                    
                    cunqa = _get_cunqa_deps()

                    circ = self._transpiled_circuit.assign_parameters(params)

                    jobs = []
                    for i in range(self.num_qpus):
                        jobs.append(
                            cunqa.run(
                                circ,
                                self.qpus[i],
                                shots=self.shots // self.num_qpus,
                            )
                        )
                    counts_list = [result.counts for result in cunqa.gather(jobs)]

                    from collections import Counter
                    total_counts = Counter()
                    for count in counts_list:
                        total_counts.update(count)

                    self.energy = self._counts_to_expval(total_counts)
                    self.dist, self.x_prob = self._counts_to_prob(total_counts)
                    print("CUNQA sampling done", flush=True)
                    _get_cunqa_deps().qdrop(self.family)
                else:       
                    self._set_backend(shots, aer_threads)
                    self.energy = self._estimate_cost(self._transpiled_circuit, params, self._estimator)
                self.trotter = t
                self.x = x
                self.y = y
                return self.energy
                
            elif B:
                best_theta, self.energy = self._differential(shots, threads, "trotter_spline", trotter_given = t, aer_threads = aer_threads)
                self.x = list(best_theta[0:m])
                self.y = list(best_theta[m:2*m])
                self.trotter = t
                return self.energy, self.x, self.y
                
            else:
                best_theta, self.energy = self._differential(shots, threads, "trotter_spline", x_given = x, y_given = y, aer_threads = aer_threads)
                self.trotter = float(best_theta)
                self.x = x
                self.y = y
                return self.energy, self.trotter

        elif method == "pool":                                                        # Pool of splines is provided
            pool = kwargs.get("pool", None) or kwargs.get("splines", None)
            
            if pool is None:
                warnings.warn("pool method requires a dict passed as pool=... (or splines=...)", UserWarning)
                return None
            
            trotter_given = kwargs.get("trotter_given", None)
            
            best_E = float("inf")
            best_key = None
            best_t = None
            best_x = None
            best_y = None
            

            for k, v in pool.items():
                x = v.get("x"); y = v.get("y")
                if trotter_given is not None:
                    gamma, beta, lambd_s, lambd_p = self._spline_gen(x, y, trotter_given)
                    alpha = None
                    if self.cd:
                        lambd_der = self._spline_der(lambd_s, lambd_p)
                        alpha = self._alpha_calc(lambd_s, lambd_der)

                    params = self._build_param_map(gamma, beta, alpha)
                    circuit = self.circuitTAE().assign_parameters(params)
                    cost = self._get_expval(circuit, shots, 1)
                    E = cost 
                    t = trotter_given
                    
                else:
                    best_theta, E = self._differential(shots, threads, "trotter_spline", x_given = x, y_given = y, aer_threads = aer_threads)
                    t = float(best_theta)
                    
                print(f"Spline {k} from pool evaluated, resulting energy: {E}")  
                if E < best_E:
                    best_E, best_key = float(E), k
                    best_t, best_x, best_y = float(t), list(x), list(y)
                _DE_GEN = 0
                  
            self.energy, self.trotter, self.x, self.y = best_E, best_t, best_x, best_y
            return best_E, best_t, best_x, best_y, best_key
 
        elif method == "randomized":                                                  # Random splines and trotter steps are generated and evaluated, best is returned
            self.trotter = kwargs.get("trotter_given")
            iters = kwargs.get("iterations", 100)
            epochs = kwargs.get("epochs", 1)
            mut = kwargs.get("mutation", 5)
            aer_threads = kwargs.get("aer_threads",32)
            
            self._set_backend(shots, aer_threads)
            top = self._random_epoch(iters)
            
            for i in range(epochs):
                print(f"Epoch {i+1}/{epochs} - Starting with {len(top)} candidates", flush=True)
                top = self._mutated_epoch(top, mut)
                
            best = min(top, key=lambda r: float(r["cost"]))
            self.x = best["x"]
            self.y = best["y"]
            self.energy = float(best["cost"])
            if self.flag == "CUNQA":  
                _get_cunqa_deps().qdrop(self.family)
            return self.energy, self.x, self.y      
                     
        else:
            warnings.warn(
                "Need to specify a method: Differential evolution splines, Sinuoidal function, Linear function, Randomized splines",
                UserWarning
            )
            return None

    def instance_prob(self, shots, threads, method = "spline"):
     
        if method == "spline": 
            
            '''if self.flag == "CUNQA":  

                gamma, beta, sel_val, sel_pts = self._spline_gen(self.x, self.y, self.trotter)
                alpha = None
                if self.cd:
                    lambd_der = self._spline_der(sel_val, sel_pts)
                    alpha = self._alpha_calc(sel_val, lambd_der)

                params = self._build_param_map(gamma, beta, alpha)
                print("Running CUNQA sampling with ", self.num_qpus, " QPUs...", flush=True)
                self.shots = shots
                self._set_cunqa(threads)  
                
                cunqa = _get_cunqa_deps()

                circ = self._transpiled_circuit.assign_parameters(params)

                jobs = []
                for i in range(self.num_qpus):
                    jobs.append(
                        cunqa.run(
                            circ,
                            self.qpus[i],
                            shots=self.shots // self.num_qpus,
                        )
                    )
                counts_list = [result.counts for result in cunqa.gather(jobs)]

                from collections import Counter
                total_counts = Counter()
                for count in counts_list:
                    total_counts.update(count)
                print("CUNQA sampling done", flush=True)
                _get_cunqa_deps().qdrop(self.family)
                self.dist, self.x_prob = self._counts_to_prob(total_counts)
                print("Distribution obtained from CUNQA counts", flush=True)
                print(f"Distribution: {self.dist}", flush=True)
                print(f"Probabilities: {self.x_prob}", flush=True)
                self.energy = 1
                return self.dist, self.x_prob
            
            else:     
                 '''
            gamma, beta, sel_val, sel_pts = self._spline_gen(self.x, self.y, self.trotter)
            
            spline_data = {
                "x": np.asarray(self.x, dtype=float).tolist(),
                "y": np.asarray(self.y, dtype=float).tolist(),
                "trotter": float(self.trotter),
            }

            with open("spline_params.json", "w") as f:
                json.dump(spline_data, f, indent=4)
            
            alpha = None
            if self.cd:
                lambd_der = self._spline_der(sel_val, sel_pts)
                alpha = self._alpha_calc(sel_val, lambd_der)

            params = self._build_param_map(gamma, beta, alpha) 
            circuit = self.circuitTAE().assign_parameters(params)
            
            with open("circuit_1.qpy", "wb") as f:
                qpy.dump(circuit, f)
            
            self.dist, self.x_prob = self._get_prob(circuit, shots, threads)
            return self.dist, self.x_prob

        elif method == "sinusoidal":
            
            lambda_s, gamma, beta, lambd_der = self._sin_param_with_derivatives(self.trotter, 1e-5)
            alpha = self._alpha_calc(lambda_s, lambd_der) if self.cd else None
            params = self._build_param_map(gamma, beta, alpha)
                
            circuit = self.circuitTAE().assign_parameters(params)
            self.dist, self.x_prob = self._get_prob(circuit, shots, threads)
            return self.dist, self.x_prob

        elif method == "linear":
            
            lambda_s, gamma, beta, lambd_der = self._lin_param_with_derivatives(self.trotter)
            alpha = self._alpha_calc(lambda_s, lambd_der) if self.cd else None
            params = self._build_param_map(gamma, beta, alpha)
                
            circuit = self.circuitTAE().assign_parameters(params)
            self.dist, self.x_prob = self._get_prob(circuit, shots, threads)
            return self.dist, self.x_prob
       
        elif method == "alpha_spline":

            gamma, beta, sel_val, sel_pts = self._spline_gen(self.x, self.y, self.trotter)
            alpha = self._spline_gen_0(self.xa, self.ya) if self.cd else None
            params = self._build_param_map(gamma, beta, alpha)
                
            circuit = self.circuitTAE().assign_parameters(params)
            self.dist, self.x_prob = self._get_prob(circuit, shots, threads)
            return self.dist, self.x_prob  
    # -------------------------------------------------- 

    # Splines
    # -------------------------------------------------- 
    def _spline_gen(self, x, y, trotter):
        if len(x) == 1:
            middle_points= [(x, y)]
        else:
            middle_points = [(x[i], y[i]) for i in range(len(x))]

        control_points = [[(0, 0)] + middle_points + [(1, 1)]]
                    
        s = Bernstein0(control_points)
        times = np.linspace(s.grid[0], s.grid[-1], 5000)

        evaluated = np.asarray(s.evaluate(times), dtype=float)
        original_points = evaluated.T[0, :]
        corresponding_values = evaluated.T[1, :]  
        
        target_points = np.linspace(0, 1, self.depth)

        selected_points = []
        selected_values = []
        last_selected_index = -1
        
        for i, target in enumerate(target_points):
            remaining_targets = self.depth - i - 1

            start = last_selected_index + 1
            stop = len(original_points) - remaining_targets

            candidate_indices = np.arange(start, stop)

            distances = np.abs(original_points[candidate_indices] - target)
            best_local_index = int(np.argmin(distances))
            closest_to_last_selected = int(candidate_indices[best_local_index])

            selected_points.append(original_points[closest_to_last_selected])
            selected_values.append(corresponding_values[closest_to_last_selected])

            last_selected_index = closest_to_last_selected
                
        selected_points = np.array(selected_points)
        selected_values = np.array(selected_values)
        
        gamma = selected_values * trotter
        beta = (1 - selected_values) * trotter 
        return gamma, beta, selected_values, selected_points
    
    def _spline_gen_0(self, x, y):
        if len(x) == 1:
            middle_points= [(x, y)]
        else:
            middle_points = [(x[i], y[i]) for i in range(len(x))]

        control_points = [[(0, 0)] + middle_points + [(1, 0)]]    
           
        '''if self.GPU:
            s = Bernstein0(control_points)   # or a Bernstein0 variant for (1,0) if you have it
        else:
            import splines
            s = splines.Bernstein(control_points)'''
        s = Bernstein0(control_points)  
        times = np.linspace(s.grid[0], s.grid[-1], 500)
        original_points = s.evaluate(times).T[0,:]
        corresponding_values = s.evaluate(times).T[1,:]  
        target_points = np.linspace(0, 1, self.depth)
        
        selected_values = []
        
        for target in target_points:
            closest_index = int(np.argmin(np.abs(original_points - target)))
            selected_values.append(corresponding_values[closest_index])
        alpha = np.array(selected_values)
        return alpha
    
    def _spline_der(self, sel_vals, sel_points):
        lambda_der=[]
        for i in range(len(sel_points)):
            if i == 0:
                lambda_der.append(sel_vals[i+1]/sel_points[i+1])
            elif i==len(sel_points)-1:
                lambda_der.append((sel_vals[i]-sel_vals[i-1])/(sel_points[i]-sel_points[i-1]))
            else:
                lambda_der.append((sel_vals[i+1]-sel_vals[i-1])/(sel_points[i+1]-sel_points[i-1]))
        return lambda_der
        
    def _alpha_calc(self, lamb, lamb_der):

        n = len(self.J)
        
        # Square pointwise
        sq_hi = self.h ** 2
        sq_Jij = self.J ** 2
        sq_sq_hi = sq_hi**2
        sq_sq_Jij = sq_Jij ** 2
        
        # Sums of h_i: power of 2 and 4
        sum_sq_hi = np.sum(sq_hi)
        sum_sq_sq_hi = np.sum(sq_sq_hi)
        
        # Sums of J_ij: power of 2 and 4
        sum_sq_Jij = 0
        sum_sq_sq_Jij = 0
        for i in range(n):
            for j in range(i + 1, n):  
                sum_sq_Jij += sq_Jij[i, j]
                sum_sq_sq_Jij += sq_sq_Jij[i, j]
        
        # Sum of squared terms with i/=j condition
        sum_sq_terms = 0
        for i in range(n):
            for j in range(n):
                if i != j: 
                    sum_sq_terms += sq_hi[i] * sq_Jij[i, j]
                    
        # Sum of squared terms with i<j, k<l conditions
        sum_kl_terms = 0
        for i in range(n):
            for j in range(i + 1, n):                                   # Only i < j
                for k in range(n):
                    for l in range(k + 1, n):                           # Only k < l
                        sum_kl_terms += sq_Jij[i, j] * sq_Jij[k, l]
        
        # First term
        termA = -(sum_sq_hi + 2*sum_sq_Jij)/4
        
        # Second term
        termB = sum_sq_hi + 8*sum_sq_Jij
        
        # Third term
        termC = sum_sq_hi + sum_sq_sq_hi + 8*sum_sq_Jij + 2*sum_sq_sq_Jij + 6*sum_sq_terms + 6*sum_kl_terms
            
        # R calculation for each lamb[t]
        R = [(1 - 2 * lamb[t]) * termB + lamb[t]**2 * termC for t in range(len(lamb))]
        
        # Alpha calculation for each lamb[t]
        alph = [termA / r for r in R]  
        
        # -2 * Alpha(t) * Lambda_derivative
        alph_final = [-2 * a * ld for a, ld in zip(alph, lamb_der)]
        
        return alph_final
    # -------------------------------------------------- 
    
    # Sinusoidal
    # --------------------------------------------------
    def _sinusoidal(self, step):
        s = np.sin(np.pi / 2 * np.sin((np.pi * step) / (2 * (self.depth-1)))**2)**2
        return s
    
    def _derivative_of_sinusoidal(self, step, h=1e-5):
        s1 = self._sinusoidal(step + h)
        s2 = self._sinusoidal(step - h)
        derivative = (s1 - s2) / (2 * h)
        return derivative

    def _sin_param_with_derivatives(self, trotter, h=1e-5):
        gamma = []
        beta = []
        sch = []
        derivatives = []
        for step in range( self.depth):
            s = self._sinusoidal(step)
            g = s * trotter
            b = (1 - s) * trotter
            gamma.append(g)
            beta.append(b)
            sch.append(s)
            derivative = self._derivative_of_sinusoidal(step, h)
            derivatives.append(derivative)
            
        return sch, gamma, beta, derivatives
    # --------------------------------------------------
    
    # Linear
    # --------------------------------------------------
    def _linear(self, step):
        l = step/(self.depth-1)
        return l
    
    def _lin_param_with_derivatives(self, trotter):
        gamma = []
        beta = []
        sch = []
        derivatives = []
        for step in range(self.depth):
            s = self._linear(step)
            g = s * trotter
            b = (1 - s) * trotter
            gamma.append(g)
            beta.append(b)
            sch.append(s)
            derivatives.append(1/(self.depth-1))
        return sch, gamma, beta, derivatives
    # --------------------------------------------------
    
    # Randomized evolution
    # --------------------------------------------------
    def _generate_random_points(self):
        m = self.num_middle_points
        x_values = np.random.uniform(0.0, 1.0, size=m).tolist()
        y_values = np.random.uniform(0.0, 1.0, size=m).tolist()
        return x_values, y_values
    
    def _mutate_xy(self, x, y, delta=0.1, min_mutations=1, max_mutations=None):

        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        n = x.size

        if max_mutations is None:
            max_mutations = n

        k = np.random.randint(min_mutations, max_mutations + 1)
        idxs = np.random.choice(n, size=k, replace=False)

        dx = np.random.uniform(-delta, delta, size=k)
        dy = np.random.uniform(-delta, delta, size=k)

        x[idxs] = np.clip(x[idxs] + dx, 0.0, 1.0)
        y[idxs] = np.clip(y[idxs] + dy, 0.0, 1.0)

        return x.tolist(), y.tolist()

    def _random_epoch(self, iters):

        records = [] 
        valid = 0
        
        while valid < iters:
            x, y = self._generate_random_points()
            print(f"Points generated, epoch: {valid}", flush = True)
            gamma, beta, selec_val, selec_points = self._spline_gen(x, y, self.trotter)
            alpha = None
            if self.cd:
                lambd_der = self._spline_der(selec_val, selec_points)
                alpha = self._alpha_calc(selec_val, lambd_der)
            param_map = self._build_param_map(gamma, beta, alpha)

            circuit = self._transpiled_circuit.assign_parameters(param_map)
            job = self._estimator.run([(circuit, self.obs)])
            result = job.result()[0]
            cost = float(result.data.evs) 
            
            print("Energy calculated", flush = True)
            records.append({
                "x": x,
                "y": y,
                "cost": float(cost),
            })

            valid += 1

        # ---- keep top 10% ----
        fraction = 0.10
        k = max(1, int(len(records) * fraction))

        top = sorted(records, key=lambda r: r["cost"])[:k]

        print(f"Kept bottom {k}/{len(records)} runs:")
        
        for r in top:
            print(f"cost ={r['cost']:.6f} | x={r['x']} | y={r['y']}")
        
        return top      

    def _mutated_epoch(self, top, mut, delta=0.1):
        records_mut = []
        ep = 0

        for cand_idx, cand in enumerate(top):
            x_best = cand["x"]
            y_best = cand["y"]
            e_best = float(cand["cost"])

            print(f"--- Mutating candidate {cand_idx} starting cost={e_best:.6f} ---", flush=True)

            for _ in range(mut):
                print(f"Points mutated, epoch: {ep}", flush=True)

                x_new, y_new = self._mutate_xy(
                    x_best, y_best,
                    delta=delta,
                    min_mutations=1,
                    max_mutations=None
                )

                gamma, beta, selec_val, selec_points = self._spline_gen(x_new, y_new, self.trotter)
                alpha = None
                if self.cd:
                    lambd_der = self._spline_der(selec_val, selec_points)
                    alpha = self._alpha_calc(selec_val, lambd_der)
                param_map = self._build_param_map(gamma, beta, alpha)

                circuit = self._transpiled_circuit.assign_parameters(param_map)
                job = self._estimator.run([(circuit, self.obs)])
                result = job.result()[0]
                cost = float(result.data.evs) 
                print(f"Energy calculated: {cost:.6f}", flush=True)

                if cost < e_best:
                    print(f"Improved! {e_best:.6f} -> {cost:.6f}", flush=True)
                    x_best, y_best, e_best = x_new, y_new, cost

                ep += 1

            records_mut.append({"x": x_best, "y": y_best, "cost": e_best})

        fraction = 0.10
        k = max(1, int(len(records_mut) * fraction))

        top_mut = sorted(records_mut, key=lambda r: float(r["cost"]))[:k]

        print(f"Kept lowest {k}/{len(records_mut)} mutated runs:", flush=True)
        for r in top_mut:
            print(f"cost={float(r['cost']):.6f} | x={r['x']} | y={r['y']}", flush=True)

        return top_mut
    # --------------------------------------------------
    
    # Solve methods
    # --------------------------------------------------
    def _estimate_cost(self, circuit, params, estimator, obs=None):
        obs = self.obs if obs is None else obs
        bound = circuit.assign_parameters(params)
        result = estimator.run([(bound, obs)]).result()[0]
        return float(result.data.evs)
    
    def _build_param_map(self, gamma, beta, alpha=None):
        params = {
            **{f"gamma[{i}]": float(gamma[i]) for i in range(self.depth)},
            **{f"beta[{i}]": float(beta[i]) for i in range(self.depth)},
        }
        if alpha is not None:
            params.update({f"alpha[{i}]": float(alpha[i]) for i in range(self.depth)})
        return params
    
    def _counts_to_expval(self, counts, reverse_bit_order=True):
        shots = sum(counts.values())
        problem = self.problem
        sense = getattr(problem, "sense", "minimize").lower()

        expval = 0.0
        for bitstring, count in counts.items():
            bits = bitstring[::-1] if reverse_bit_order else bitstring
            x = np.array([int(b) for b in bits], dtype=int)

            val = float(problem.objective_value(x))

            # DE minimizes, so maximize problems must be negated
            if sense == "maximize":
                val = -val

            expval += (count / shots) * val

        return expval
    
    def _counts_to_prob(self, counts, reverse_bit_order=True):
        shots = sum(counts.values())
        print("shots calculated from counts: ", shots, flush=True)
        if shots == 0:
            raise ValueError("Counts dictionary has zero shots.")

        dist = {}

        for bitstring, count in counts.items():
            bits = bitstring[::-1] if reverse_bit_order else bitstring
            dist[bits] = count / shots

        x_prob = max(dist, key=dist.get)
        print("Distribution obtained (CUNQA)", flush=True)
        return dist, x_prob
    
    def _observable(self, terms, weights, offset):
        T = np.asarray(terms, dtype=float)
        w = np.asarray(weights, dtype=float)
        reverse_qubit_order = True
        labels = []
        for row in T:
            mask = row > 0.5  
            if reverse_qubit_order:
                mask = mask[::-1]
            label = ''.join('Z' if b else 'I' for b in mask)
            labels.append(label)

        op = SparsePauliOp.from_list(list(zip(labels, w.astype(complex))))
        if offset != 0.0:
            op += SparsePauliOp.from_list([('I' * self.n, complex(offset))])
        return op
    
    def _generation_print(self, xk, convergence):
        m = self.num_middle_points

        trotter = float(xk[0])
        x = list(xk[1:1+m])
        y = list(xk[1+m:1+2*m])

        print("----------------------------------------------------", flush=True)
        print(f"Current best trotter: {trotter}", flush=True)
        print(f"Current best x: {x}", flush=True)
        print(f"Current best y: {y}", flush=True)
        print(f"Convergence: {convergence}", flush=True)

        return False
    
    def _inner_cost(self, theta):
        
        print("Inner cost function evaluation.", flush = True)
        # Parameter management ---------------------------------------------
        m = self.num_middle_points
        trotter = float(theta[0])
        x = list(theta[1:1+m])
        y = list(theta[1+m:1+2*m])

        if self.kind == "bez":
            gamma, beta, sel_val, sel_pts = self._spline_gen(x, y, trotter)
            alpha = None
            if self.cd:
                lambd_der = self._spline_der(sel_val, sel_pts)
                alpha = self._alpha_calc(sel_val, lambd_der)
                
        elif self.kind == "sin":
            trotter = float(theta[0])
            lambda_s, gamma, beta, lambd_der = self._sin_param_with_derivatives(trotter, 1e-5)
            alpha = self._alpha_calc(lambda_s, lambd_der) if self.cd else None

        elif self.kind == "lin":
            trotter = float(theta[0])
            lambda_s, gamma, beta, lambd_der = self._lin_param_with_derivatives(trotter)
            alpha = self._alpha_calc(lambda_s, lambd_der) if self.cd else None

        params = self._build_param_map(gamma, beta, alpha)
            
        # Circuit run ------------------------------------------------------
        if self.flag == "STANDARD":
            print(f"Inner cost function evaluation - GPU mode: {self.GPU}.", flush = True)
            values = [params[p.name] for p in self._param_order]
            job = self._estimator.run([(self._transpiled_circuit, self.obs, values)])
            result = job.result()[0]
            cost = float(result.data.evs)
            print("Cost obtained", flush = True)
            return cost 
        
        elif self.flag == "CUNQA":
            
            cunqa = _get_cunqa_deps()

            circ = self._transpiled_circuit.assign_parameters(params)

            jobs = []
            for i in range(self.num_qpus):
                jobs.append(
                    cunqa.run(
                        circ,
                        self.qpus[i],
                        shots=self.shots // self.num_qpus,
                    )
                )

            counts_list = [result.counts for result in cunqa.gather(jobs)]

            from collections import Counter

            total_counts = Counter()
            for count in counts_list:
                total_counts.update(count)

            cost = self._counts_to_expval(total_counts)
            print("CUNQA sampling done", flush=True)
            return cost
    
    def _get_expval(self, circuit, shots, threads):
        backend, estimator, _ = _make_backend_bundle(
            gpu=self.GPU,
            aer_threads=threads,
            shots=shots,
        )
        circuit = transpile(circuit, backend)
        job = estimator.run([(circuit, self.obs)])
        result = job.result()[0]
        return float(result.data.evs)
        
    def _get_prob(self, circuit, shots, threads):
        backend, _, sampler = _make_backend_bundle(
            gpu=self.GPU,
            aer_threads=threads,
            shots=shots,
        )
        circuit = transpile(circuit, backend)
        job = sampler.run([circuit], shots=int(shots))
        counts_int = job.result()[0].data.meas.get_int_counts()
        counts_bin = job.result()[0].data.meas.get_counts()
        total_shots = sum(counts_int.values())
        final_distribution_bin = {key: val / total_shots for key, val in counts_bin.items()}
        x_prob = max(final_distribution_bin, key=final_distribution_bin.get)
        return final_distribution_bin, x_prob
    
    def _set_cunqa(self, threads):
        cunqa = _get_cunqa_deps()
        circuit = self.circuitTAE()
        print("Cores:", threads, flush = True)
        print("QPUs:", self.num_qpus, flush = True)
        print("Cores per QPU:", (threads) // self.num_qpus, flush = True)
        if self.GPU:
            print("Running GPU simulation", flush = True) # WIP
            self.family = cunqa.qraise(self.num_qpus, "01:00:00", simulator="Aer", co_located =  True, cores=(threads) // self.num_qpus, gpu = True)
        else:
            if self.noise: 
                print("Running noisy simulation", flush = True)
                self.family = cunqa.qraise(self.num_qpus, "04:00:00 --noise-properties  /mnt/netapp1/Store_CESGA/home/cesga/jsouto/TAE/source/backend_properties.json", simulator="Aer", co_located =  True, cores=(threads) // self.num_qpus)
            else:
                print("Running ideal simulation with shots:", self.shots, flush = True)
                self.family = cunqa.qraise(self.num_qpus, "01:00:00", simulator="Aer", co_located =  True, cores=(threads) // self.num_qpus, n_nodes= math.ceil(threads / 64)) # , classical_comm=True 
        self.qpus = cunqa.get_QPUs(co_located = True, family = self.family) 
        self._transpiled_circuit = cunqa.transpiler(circuit, self.qpus[0])
        
    def _set_backend(self, shots, aer_threads):
        self._backend, self._estimator, self._sampler = _make_backend_bundle(
            gpu=self.GPU,
            aer_threads=aer_threads,
            shots=shots,
        )
        self._transpiled_circuit = transpile(self.circuitTAE(), self._backend)
        self._param_order = list(self._transpiled_circuit.parameters)
            
    def _differential(self, shots, threads, to_opt="all", **extra_ctx):
        aer_threads = extra_ctx.get("aer_threads", 1)
        m = self.num_middle_points
        # ============================================================
        # CASE: optimize everything (trotter + spline control points)
        # ============================================================
        if to_opt == "all":
            bounds = [(0.0, 1.0)] + [(0.0, 1.0)] * m + [(0.0, 1.0)] * m
            print("GPU usage is set to:", self.GPU, flush = True)
            if threads == 1:
                print("Using inner cost function.", flush = True)
                if self.flag == "CUNQA":
                    self.shots = shots
                    self._set_cunqa(aer_threads)
                else:
                    self._set_backend(shots, aer_threads)
                
                res = differential_evolution(
                    self._inner_cost,
                    bounds=bounds,
                    strategy = "best1exp",
                    maxiter=10,
                    tol=1e-5,
                    disp=True,
                    popsize=10,
                    mutation=0.7,
                    recombination=0.7,
                    polish=False,
                    updating="immediate",
                    callback=self._generation_print
                    )
                return res.x, float(res.fun)
            
            else:
                _set_de_context(
                    n=self.n,
                    depth=self.depth,
                    cd=self.cd,
                    h=self.h,
                    J=self.J,
                    terms=self.terms,
                    weights=self.weights,
                    offset=self.offset,
                    obs=self.obs,
                    shots=shots,
                    num_middle_points = self.num_middle_points,
                    aer_threads=aer_threads,
                    GPU=self.GPU,
                    type=self.type,
                    pre_sol=getattr(self, "pre_sol", None),
                    eps=getattr(self, "eps", 0.25),
                    bias_iter=getattr(self, "bias_iter", 5),
                )

                res = differential_evolution(
                    spline_cost,
                    bounds=bounds,
                    maxiter=1,
                    tol=1e-5,
                    disp=True,
                    popsize=10,
                    mutation=0.7,
                    recombination=0.7,
                    polish=False,
                    workers=threads,
                    updating="deferred",
                    callback=de_verbose_callback)

                return res.x, float(res.fun)

        # ============================================================
        # CASE: optimize trotter only (sinusoidal ansatz)
        # ============================================================
        elif to_opt == "trotter_sin":
            bounds = (
                [(0.0, 1.0)]           # trotter
            )
            print("GPU usage is set to:", self.GPU, flush = True)
            if threads == 1:
                print("Using inner cost function.", flush = True)
                if self.flag == "CUNQA":
                    self.shots = shots
                    self._set_cunqa(aer_threads)
                else:
                    self._set_backend(shots, aer_threads)
                
                res = differential_evolution(
                    self._inner_cost,
                    bounds=bounds,
                    strategy = "best1exp",
                    maxiter=10,
                    tol=1e-5,
                    disp=True,
                    popsize=10,
                    mutation=0.7,
                    recombination=0.7,
                    polish=False,
                    updating="immediate",
                    callback=self._generation_print
                    )
                return res.x, float(res.fun)
            
            else:
                _set_de_context(
                    n=self.n,
                    depth=self.depth,
                    cd=self.cd,
                    h=self.h,
                    J=self.J,
                    terms=self.terms,
                    weights=self.weights,
                    offset=self.offset,
                    obs=self.obs,
                    shots=shots,
                    num_middle_points = self.num_middle_points,
                    aer_threads=aer_threads,
                    GPU=self.GPU,
                    type=self.type,
                    pre_sol=getattr(self, "pre_sol", None),
                    eps=getattr(self, "eps", 0.25),
                    bias_iter=getattr(self, "bias_iter", 5),
                )

                res = differential_evolution(
                    sin_cost,
                    bounds=bounds,
                    maxiter=10,
                    tol=1e-5,
                    disp=True,
                    popsize=10,
                    mutation=0.7,
                    recombination=0.7,
                    polish=False,
                    workers=threads,
                    updating="deferred",
                    callback=de_verbose_callback)

                return res.x, float(res.fun)

        # ============================================================
        # CASE: optimize trotter and/or spline control points (spline)
        #   - supports fixing trotter and/or (x,y) via extra_ctx
        # ============================================================
        elif to_opt == "trotter_spline":
            t_fix = extra_ctx.get("trotter_given", None)
            x_fix = extra_ctx.get("x_given", None)
            y_fix = extra_ctx.get("y_given", None)

            fix_t = (t_fix is not None)
            fix_xy = (x_fix is not None) or (y_fix is not None)

            if fix_xy and (x_fix is None or y_fix is None):
                warnings.warn("Provide both x_given and y_given (or neither).", UserWarning)
                return None

            # ----------------------------
            # bounds selection based on what is fixed
            # ----------------------------
            if fix_t and not fix_xy:
                bounds  = [(0.0, 1.0)] * (2*m)              # optimize x,y only
            elif (not fix_t) and fix_xy:
                bounds = [(0.0, 1.0)]                          # optimize trotter only
            else:
                bounds = [(0.0, 1.0)] * (1 + 2*m)      # optimize trotter,x,y
                t_fix = extra_ctx.get("trotter_given", None)

            _set_de_context(
                n=self.n,
                depth=self.depth,
                cd=self.cd,
                h=self.h,
                J=self.J,
                terms=self.terms,
                weights=self.weights,
                offset=self.offset,
                obs=self.obs,
                shots=shots,
                num_middle_points = self.num_middle_points,
                aer_threads=aer_threads,
                GPU=self.GPU,
                type=self.type,
                pre_sol=getattr(self, "pre_sol", None),
                eps=getattr(self, "eps", 0.25),
                bias_iter=getattr(self, "bias_iter", 5),
                **extra_ctx
            )

            res = differential_evolution(
                spline_cost,
                bounds=bounds,
                maxiter=10,
                tol=1e-5,
                disp=True,
                popsize=10,                                            # for good measure (cases with varying number of dimensions)
                mutation=0.5,
                recombination=0.7,
                polish=False,
                workers=threads,
                updating="deferred",
                callback=de_verbose_callback)

            return res.x, float(res.fun)

        # ============================================================
        # CASE: optimize trotter only (linear ansatz)
        # ============================================================
        elif to_opt == "trotter_linear":
            bounds = (
                [(0.0, 1.0)]           # trotter
            )
            print("GPU usage is set to:", self.GPU, flush = True)
            if threads == 1:
                print("Using inner cost function.", flush = True)
                if self.flag == "CUNQA":
                    self.shots = shots
                    self._set_cunqa(aer_threads)
                else:
                    self._set_backend(shots, aer_threads)
                
                res = differential_evolution(
                    self._inner_cost,
                    bounds=bounds,
                    strategy = "best1exp",
                    maxiter=10,
                    tol=1e-5,
                    disp=True,
                    popsize=10,
                    mutation=0.7,
                    recombination=0.7,
                    polish=False,
                    updating="immediate",
                    callback=self._generation_print
                    )
                return res.x, float(res.fun)
            
            else:
                _set_de_context(
                    n=self.n,
                    depth=self.depth,
                    cd=self.cd,
                    h=self.h,
                    J=self.J,
                    terms=self.terms,
                    weights=self.weights,
                    offset=self.offset,
                    obs=self.obs,
                    shots=shots,
                    num_middle_points = self.num_middle_points,
                    aer_threads=aer_threads,
                    GPU=self.GPU,
                    type=self.type,
                    pre_sol=getattr(self, "pre_sol", None),
                    eps=getattr(self, "eps", 0.25),
                    bias_iter=getattr(self, "bias_iter", 5),
                )

                res = differential_evolution(
                    lin_cost,
                    bounds=bounds,
                    maxiter=10,
                    tol=1e-5,
                    disp=True,
                    popsize=10,
                    mutation=0.7,
                    recombination=0.7,
                    polish=False,
                    workers=threads,
                    updating="deferred",
                    callback=de_verbose_callback)

                return res.x, float(res.fun)

        # ============================================================
        # CASE: optimize alpha parameters only (x/y control points)
        #   - trotter and spline points can be provided via extra_ctx
        # ============================================================
        elif to_opt == "alpha":
            bounds = [(0.0, 1.0)] * m + [(0.0, 1.0)] * m
            _set_de_context(
                n=self.n,
                depth=self.depth,
                cd=self.cd,
                h=self.h,
                J=self.J,
                terms=self.terms,
                weights=self.weights,
                offset=self.offset,
                obs=self.obs,
                shots=shots,
                num_middle_points = self.num_middle_points,
                aer_threads=aer_threads,
                GPU=self.GPU,
                type=self.type,
                pre_sol=getattr(self, "pre_sol", None),
                eps=getattr(self, "eps", 0.25),
                bias_iter=getattr(self, "bias_iter", 5),
                trotter_given=extra_ctx.get("trotter_given"),
                x_given=extra_ctx.get("x_given"),
                y_given=extra_ctx.get("y_given"),
            )

            res = differential_evolution(
                alpha_spline_cost,
                bounds=bounds,
                maxiter=1,
                tol=1e-5,
                disp=True,
                popsize=80,
                mutation=0.5,
                recombination=0.7,
                polish=False,
                workers=threads,
                updating="deferred",
                callback=de_verbose_callback)

            return res.x, float(res.fun)       
    # --------------------------------------------------
#########################################################################################################
