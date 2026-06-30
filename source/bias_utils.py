import numpy as np
import warnings
from qiskit.circuit import QuantumCircuit,ParameterVector
from source.tae_utils_v2 import TAE, _eval_with_optional_bias


class BiasFTAE(TAE):
    
    def __init__(self, n, depth, type = "BIAS", cd: bool = False, GPU: bool = False, num_middle_points: int = 4, bias_iter = 5, flag = None):
        super().__init__(n, depth, type=type, cd=cd, GPU=GPU, num_middle_points=num_middle_points, flag = None)
        self.bias_iter = bias_iter

    def circuitTAE(self, bias):
    
        gammas = ParameterVector("gamma", self.depth)  
        betas  = ParameterVector("beta", self.depth)
        
        if self.cd:
            alphas = ParameterVector("alpha", self.depth)  

        circuit = QuantumCircuit(self.n, name="QAOA")
        
        # Bias calc
        # -------------------------------------------------------------------------------------
        l_min = []
        thetas = []
        for i in range(len(bias)): 
            l_min.append(-np.sqrt((bias[i])**2+1)) 
            thetas.append(2*np.atan((bias[i]+l_min[i])/(-1)))
        # -------------------------------------------------------------------------------------
        
        # -------------------------------------------------------------------------------------
        for idx, theta in enumerate(thetas):                                  # Initial State
            circuit.ry(theta, idx)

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
                circuit.rz(2 * bias[i], i)
                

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

    def solve_problem(self, shots, threads, method = "differential" , **kwargs):
        self.method = method
        global _DE_TAE
        
        if method == "differential":                                                  # Optimal spline and trotter step (trotter step can be provided)
            best_theta, self.energy = self._differential(shots, threads, "all")
            self.trotter = float(best_theta[0])
            self.x= list(best_theta[1:5])
            self.y = list(best_theta[5:9])
            return self.energy, self.trotter, self.x, self.y
            
        elif method == "sinusoidal":                                                  # Sinusoidal scheduler (trotter step can be provided)
            trotter_given = kwargs.get("trotter_given", None)
            if trotter_given is None:
                best_theta, self.energy = self._differential(shots, threads, "trotter_sin")
                self.trotter = float(best_theta)
                return self.energy, self.trotter
            else:
                lambda_s, gamma, beta, lambd_der = self._sin_param_with_derivatives(trotter_given, 1e-5)
                if self.cd:
                    alpha = self._alpha_calc(lambda_s, lambd_der)
                    params = (
                        {f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                        {f"beta[{i}]":  beta[i]  for i in range(self.depth)} |
                        {f"alpha[{i}]": alpha[i] for i in range(self.depth)}
                    )
                else:
                    params = (
                        {f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                        {f"beta[{i}]":  beta[i]  for i in range(self.depth)}
                    )
                
                bias0 = {i: 0.0 for i in range(self.n)}
                circuit0 = self.circuitTAE(bias0)
                cost = _eval_with_optional_bias(
                    self, circuit0, params,
                    shots=shots, aer_threads=1,
                    bias_iter=self.bias_iter)

                self.energy = cost - self.offset
                self.trotter = trotter_given
                return self.energy
                         
        elif method == "alpha_spline":                                                # Given spline scheduler and trotter step, optimal spline for alpha
            self.trotter = kwargs.get("trotter_given")
            self.x = kwargs.get("x_given")
            self.y = kwargs.get("y_given")
            best_theta, self.energy = self._differential(shots, threads, "alpha", trotter_given=self.trotter, x_given=self.x, y_given=self.y)
            self.xa= list(best_theta[0:4])
            self.ya = list(best_theta[4:8])
            return self.energy, self.xa, self.ya
            
        elif method == "linear":                                                      # Linear scheduler (trotter step can be provided)
            trotter_given = kwargs.get("trotter_given", None)
            
            if trotter_given is None:
                best_theta, self.energy = self._differential(shots, threads, "trotter_linear")
                self.trotter = float(best_theta)
                return self.energy, self.trotter
            
            else:
                lambda_s, gamma, beta, lambd_der = self._lin_param_with_derivatives(trotter_given)
                if self.cd:
                    alpha = self._alpha_calc(lambda_s, lambd_der)
                    params = (
                        {f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                        {f"beta[{i}]":  beta[i]  for i in range(self.depth)} |
                        {f"alpha[{i}]": alpha[i] for i in range(self.depth)}
                    )
                else:
                    params = (
                        {f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                        {f"beta[{i}]":  beta[i]  for i in range(self.depth)}
                    )
                bias0 = {i: 0.0 for i in range(self.n)}
                circuit0 = self.circuitTAE(bias0)
                cost = _eval_with_optional_bias(
                    self, circuit0, params,
                    shots=shots, aer_threads=1,
                    bias_iter=self.bias_iter)
                self.energy = cost - self.offset
                self.trotter = trotter_given
                return self.energy
                
        elif method == "singular":                                                    # Spline and/or trotter step provided
            t = kwargs.get("trotter_given", None)
            x = kwargs.get("x_given", None)
            y = kwargs.get("y_given", None)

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
                lambd_der = self._spline_der(lambd_s, lambd_p)
                params = ({f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                 {f"beta[{i}]":  beta[i]  for i in range(self.depth)})

                if self.cd:
                    alpha = self._alpha_calc(lambd_s, lambd_der)
                    params |= {f"alpha[{i}]": alpha[i] for i in range(self.depth)}

                bias0 = {i: 0.0 for i in range(self.n)}
                circuit0 = self.circuitTAE(bias0)
                cost = _eval_with_optional_bias(
                    self, circuit0, params,
                    shots=shots, aer_threads=1,
                    bias_iter=self.bias_iter)
                
                self.energy = cost - self.offset
                self.trotter = t
                self.x = x
                self.y = y
                return self.energy
                
            elif B:
                best_theta, self.energy = self._differential(shots, threads, "trotter_spline", trotter_given = t)
                self.x= list(best_theta[0:4])
                self.y = list(best_theta[4:8])
                self.trotter = t
                return self.energy, self.x, self.y
                
            else:
                best_theta, self.energy = self._differential(shots, threads, "trotter_spline", x_given = x, y_given = y)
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
                    lambd_der = self._spline_der(lambd_s, lambd_p)
                    params = ({f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                    {f"beta[{i}]":  beta[i]  for i in range(self.depth)})

                    if self.cd:
                        alpha = self._alpha_calc(lambd_s, lambd_der)
                        params |= {f"alpha[{i}]": alpha[i] for i in range(self.depth)}

                    bias0 = {i: 0.0 for i in range(self.n)}
                    circuit0 = self.circuitTAE(bias0)
                    cost = _eval_with_optional_bias(
                        self, circuit0, params,
                        shots=shots, aer_threads=1,
                        bias_iter=self.bias_iter)
                    
                    E = cost - self.offset
                    t = trotter_given
                    
                else:
                    best_theta, E = self._differential(shots, threads, "trotter_spline", x_given = x, y_given = y)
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
            top = self._random_epoch(iters, shots, threads)
            for i in range(epochs):
                print(f"Epoch {i+1}/{epochs} - Starting with {len(top)} candidates", flush=True)
                top = self._mutated_epoch(top, mut, shots, threads)
            best = min(top, key=lambda r: float(r["cost"]))
            self.x = best["x"]
            self.y = best["y"]
            self.energy = float(best["cost"])
            return self.energy, self.x, self.y      
                     
        else:
            warnings.warn(
                "Need to specify a method: Differential evolution splines, Sinuoidal function, Linear function, Randomized splines",
                UserWarning
            )
            return None
    
    def _bias_calc(self, prob_dist):
        
        expectations = {}
        for qubit_idx in range(self.n):  # loop over qubits
            exp_value = 0
            for bitstring, prob in prob_dist.items():
                exp_value += prob * (1 - 2 * int(bitstring[qubit_idx]))
            expectations[qubit_idx] = exp_value

        #for qubit, exp in expectations.items():
            #print(f"Expectation value for qubit {qubit}: {exp}")
            
        return expectations
    
    def postprocess_bias(self, shots, threads=1, *, schedule="spline"):

        if schedule == "spline":
            if self.method == "alpha_spline":
                gamma, beta, sel_val, sel_pts = self._spline_gen(self.x, self.y, self.trotter)
                params = ({f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                        {f"beta[{i}]":  beta[i]  for i in range(self.depth)})

                if self.cd:
                    alpha = self._spline_gen_0(self.xa, self.ya)
                    params |= {f"alpha[{i}]": alpha[i] for i in range(self.depth)}
            else:
                gamma, beta, sel_val, sel_pts = self._spline_gen(self.x, self.y, self.trotter)
                params = ({f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                        {f"beta[{i}]":  beta[i]  for i in range(self.depth)})

                if self.cd:
                    lambd_der = self._spline_der(sel_val, sel_pts)
                    alpha = self._alpha_calc(sel_val, lambd_der)
                    params |= {f"alpha[{i}]": alpha[i] for i in range(self.depth)}

        elif schedule == "sinusoidal":
            lambda_s, gamma, beta, lambd_der = self._sin_param_with_derivatives(self.trotter, 1e-5)
            params = ({f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                    {f"beta[{i}]":  beta[i]  for i in range(self.depth)})

            if self.cd:
                alpha = self._alpha_calc(lambda_s, lambd_der)
                params |= {f"alpha[{i}]": alpha[i] for i in range(self.depth)}

        elif schedule == "linear":
            lambda_s, gamma, beta, lambd_der = self._lin_param_with_derivatives(self.trotter)
            params = ({f"gamma[{i}]": gamma[i] for i in range(self.depth)} |
                    {f"beta[{i}]":  beta[i]  for i in range(self.depth)})

            if self.cd:
                alpha = self._alpha_calc(lambda_s, lambd_der)
                params |= {f"alpha[{i}]": alpha[i] for i in range(self.depth)}

        else:
            raise ValueError(f"Unknown schedule='{schedule}'. Use 'spline', 'sinusoidal', or 'linear'.")

        iters = int(getattr(self, "iter", 0))
        self.bias_prob_list = []

        bias0 = {i: 0.0 for i in range(self.n)}
        circuit = self.circuitTAE(bias0).assign_parameters(params)

        cost = self._get_expval(circuit, shots, threads)
        prob_dist, _ = self._get_prob(circuit, shots, threads)
        self.bias_prob_list.append(prob_dist)

        for _ in range(iters):
            exp = self._bias_calc(prob_dist)
            circuit = self.circuitTAE(exp).assign_parameters(params)
            cost = self._get_expval(circuit, shots, threads)
            prob_dist, _ = self._get_prob(circuit, shots, threads)
            self.bias_prob_list.append(prob_dist)

        self.dist = self.bias_prob_list[-1]
        self.x_prob = max(self.dist, key=self.dist.get)
        self.energy = float(cost - self.offset)

        return self.bias_prob_list
    
    def _random_epoch(self, iters, shots, threads):

        records = [] 
        valid = 0
        
        while valid < iters:
            x, y = self.generate_random_points()
            print(f"Points generated, epoch: {valid}", flush = True)
            gamma, beta, selec_val, selec_points = self._spline_gen(x, y, self.trotter)
            
            if self.cd:
                lambd_der = self._spline_der(selec_val, selec_points)
                ld = np.asarray(lambd_der, dtype=float).ravel()
                if not np.all(ld >= 0):
                    continue
                alpha = self._alpha_calc(selec_val, lambd_der)

            params = (
                {f"gamma[{i}]": float(gamma[i]) for i in range(len(gamma))}
                | {f"beta[{i}]":  float(beta[i])  for i in range(len(beta))}
            )

            if self.cd:
                params |= {f"alpha[{i}]": float(alpha[i]) for i in range(len(alpha))}

            bias0 = {i: 0.0 for i in range(self.n)}
            circuit0 = self.circuitTAE(bias0)
            cost = _eval_with_optional_bias(
                self, circuit0, params,
                shots=shots, aer_threads=1,
                bias_iter=self.bias_iter) - self.offset

            print("Energy calculated", flush = True)
            records.append({
                "x": x,
                "y": y,
                "cost": float(cost),
            })

            valid += 1

        # ---- keep 10% ----
        fraction = 0.10
        k = max(1, int(len(records) * fraction))

        top = sorted(records, key=lambda r: r["cost"])[:k]

        print(f"Kept bottom {k}/{len(records)} runs:")
        
        for r in top:
            print(f"cost ={r['cost']:.6f} | x={r['x']} | y={r['y']}")
        
        return top      

    def _mutated_epoch(self, top, mut, shots, threads, delta=0.1):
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

                # Only compute derivative constraint + alpha if CD is enabled
                if self.cd:
                    lambd_der = self._spline_der(selec_val, selec_points)
                    ld = np.asarray(lambd_der, dtype=float).ravel()

                    if not np.all(ld >= 0):
                        ep += 1
                        continue

                    alpha = self._alpha_calc(selec_val, lambd_der)

                params = (
                    {f"gamma[{i}]": float(gamma[i]) for i in range(len(gamma))}
                    | {f"beta[{i}]":  float(beta[i])  for i in range(len(beta))}
                )

                if self.cd:
                    params |= {f"alpha[{i}]": float(alpha[i]) for i in range(len(alpha))}

                bias0 = {i: 0.0 for i in range(self.n)}
                circuit0 = self.circuitTAE(bias0)
                cost = _eval_with_optional_bias(
                    self, circuit0, params,
                    shots=shots, aer_threads=1,
                    bias_iter=self.bias_iter) - self.offset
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