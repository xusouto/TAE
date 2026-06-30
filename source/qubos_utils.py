import copy
import numpy as np
from abc import ABC, abstractmethod
from qiskit.quantum_info import SparsePauliOp


class QUBO(ABC):
    def __init__(self, seed: int, n: int):
        self.seed = seed
        self.n = n
        self.Q = None
        self.constant = 0.0

    @abstractmethod
    def gen_problem(self, *args, **kwargs):
        """
        Subclasses must build self.Q and optional metadata.
        """
        pass
    
    def solve_classically(self, require_feasible=False):
        """
        Exact brute-force solution of the QUBO.

        Parameters
        ----------
        require_feasible : bool
            If True and the model defines is_feasible(x), only feasible
            bitstrings are considered.
        """
        if self.Q is None:
            raise ValueError("Q has not been built yet. Call gen_problem() first.")

        n = self.Q.shape[0]
        best_x = None
        best_value = None

        sense = getattr(self, "sense", "minimize").lower()

        for i in range(2 ** n):
            x = np.array([(i >> k) & 1 for k in range(n)], dtype=int)

            if require_feasible and hasattr(self, "is_feasible"):
                try:
                    if not self.is_feasible(x):
                        continue
                except Exception:
                    pass

            if hasattr(self, "objective_value"):
                value = float(self.objective_value(x))
            else:
                value = float(self.evaluate_qubo(x))

            if best_value is None:
                best_x = x.copy()
                best_value = value
            else:
                if sense == "minimize" and value < best_value:
                    best_x = x.copy()
                    best_value = value
                elif sense == "maximize" and value > best_value:
                    best_x = x.copy()
                    best_value = value

        if best_x is None:
            raise ValueError("No feasible solution found.")

        return best_x, best_value
    
    def solve_classically_full(self, require_feasible=False):
        """
        Exact brute-force solution with decoded problem-specific info.
        """
        best_x, best_value = self.solve_classically(require_feasible=require_feasible)

        result = {
            "x": best_x.tolist(),
            "objective": float(best_value),
        }

        if hasattr(self, "is_feasible"):
            try:
                result["feasible"] = self.is_feasible(best_x)
            except Exception:
                pass

        if hasattr(self, "cover_size"):
            try:
                result["cover_size"] = self.cover_size(best_x)
            except Exception:
                pass

        if hasattr(self, "packing_value"):
            try:
                result["packing_value"] = self.packing_value(best_x)
            except Exception:
                pass

        if hasattr(self, "cut_value"):
            try:
                result["cut_value"] = self.cut_value(best_x)
            except Exception:
                pass

        if hasattr(self, "expected_return"):
            try:
                result["expected_return"] = self.expected_return(best_x)
            except Exception:
                pass

        if hasattr(self, "risk_value"):
            try:
                result["risk_value"] = self.risk_value(best_x)
            except Exception:
                pass

        if hasattr(self, "portfolio_size"):
            try:
                result["portfolio_size"] = self.portfolio_size(best_x)
            except Exception:
                pass

        return best_x, best_value, result

    def solve_classically_topk(self, k=10, require_feasible=False):
        if self.Q is None:
            raise ValueError("Q has not been built yet. Call gen_problem() first.")

        n = self.Q.shape[0]
        sense = getattr(self, "sense", "minimize").lower()

        solutions = []  # will store (value, x)

        for i in range(2 ** n):
            x = np.array([(i >> k) & 1 for k in range(n)], dtype=int)

            if require_feasible and hasattr(self, "is_feasible"):
                try:
                    if not self.is_feasible(x):
                        continue
                except Exception:
                    pass

            if hasattr(self, "objective_value"):
                value = float(self.objective_value(x))
            else:
                value = float(self.evaluate_qubo(x))

            solutions.append((value, x.copy()))

        if not solutions:
            raise ValueError("No feasible solution found.")

        # Sort depending on optimization sense
        reverse = (sense == "maximize")
        solutions.sort(key=lambda t: t[0], reverse=reverse)

        # Keep top-k
        topk = solutions[:k]

        return topk
    
    def solve_classically_full_topk(self, k=10, require_feasible=False):
        topk = self.solve_classically_topk(k=k, require_feasible=require_feasible)

        results = []

        for value, x in topk:
            result = {
                "x": x.tolist(),
                "objective": float(value),
            }

            if hasattr(self, "is_feasible"):
                try:
                    result["feasible"] = self.is_feasible(x)
                except Exception:
                    pass

            if hasattr(self, "cover_size"):
                try:
                    result["cover_size"] = self.cover_size(x)
                except Exception:
                    pass

            if hasattr(self, "packing_value"):
                try:
                    result["packing_value"] = self.packing_value(x)
                except Exception:
                    pass

            if hasattr(self, "cut_value"):
                try:
                    result["cut_value"] = self.cut_value(x)
                except Exception:
                    pass

            if hasattr(self, "expected_return"):
                try:
                    result["expected_return"] = self.expected_return(x)
                except Exception:
                    pass

            if hasattr(self, "risk_value"):
                try:
                    result["risk_value"] = self.risk_value(x)
                except Exception:
                    pass

            if hasattr(self, "portfolio_size"):
                try:
                    result["portfolio_size"] = self.portfolio_size(x)
                except Exception:
                    pass

            results.append(result)

        return results
    
    def _ising(self):
        """
        Convert QUBO
            E(x) = x^T Q x + constant
        into Ising
            E(z) = offset + sum_i h_i z_i + sum_{i<j} J_ij z_i z_j
        using x_i = (1 - z_i)/2
        """
        if self.Q is None:
            raise ValueError("Q has not been built yet. Call gen_problem() first.")

        Q = np.array(self.Q, dtype=float)
        Q = 0.5 * (Q + Q.T)  # enforce symmetry

        pauli_terms = []
        weights = []

        J = np.zeros((self.n, self.n))
        h = np.zeros(self.n)

        # 2-body couplings
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if Q[i, j] != 0:
                    J[i, j] = Q[i, j] / 2.0
                    J[j, i] = J[i, j]

                    term = np.zeros(self.n, dtype=int)
                    term[i] = 1
                    term[j] = 1
                    pauli_terms.append(term.tolist())
                    weights.append(J[i, j])

        # 1-body fields
        for i in range(self.n):
            h[i] = -0.5 * np.sum(Q[i, :])
            if h[i] != 0:
                term = np.zeros(self.n, dtype=int)
                term[i] = 1
                pauli_terms.append(term.tolist())
                weights.append(h[i])

        # constant shift
        offset = (np.sum(Q) + np.trace(Q)) / 4.0 + self.constant

        return pauli_terms, weights, J, h, offset

    def to_ising(self):
        return self._ising()

    def _observable(self, terms, weights, offset, reverse_qubit_order=True):
        if len(terms) == 0:
            op = SparsePauliOp.from_list([("I" * self.n, complex(offset))])
            return op

        T = np.asarray(terms, dtype=int)
        w = np.asarray(weights, dtype=float)

        labels = []
        for row in T:
            mask = row.astype(bool)
            if reverse_qubit_order:
                mask = mask[::-1]
            label = "".join("Z" if b else "I" for b in mask)
            labels.append(label)

        op = SparsePauliOp.from_list(list(zip(labels, w.astype(complex))))
        if offset != 0.0:
            op += SparsePauliOp.from_list([("I" * self.n, complex(offset))])
        return op

    def to_observable(self, reverse_qubit_order=True):
        terms, weights, J, h, offset = self._ising()
        op = self._observable(terms, weights, offset, reverse_qubit_order)
        return op, terms, weights, J, h, offset

    def evaluate_qubo(self, x):
        """
        Evaluate x^T Q x + constant for binary vector x.
        """
        x = np.asarray(x, dtype=float)
        return float(x @ self.Q @ x + self.constant)
    
class MaxCutQUBO(QUBO):
    def __init__(self, seed, n, min_w=1, max_w=1, prob_edge=1.0, nx=True):
        super().__init__(seed, n)
        self.min_w = min_w
        self.max_w = max_w
        self.prob_edge = prob_edge
        self.nx = nx
        self.graph = None
        self.sense = "minimize"

    def gen_graph(self):
        rng = np.random.default_rng(self.seed)

        if self.nx:
            import networkx as nx
            G = nx.complete_graph(self.n)
            print(G)
            for (u, v) in list(G.edges()):
                if self.prob_edge < 1.0 and rng.random() > self.prob_edge:
                    G.remove_edge(u, v)
                    continue

                if self.min_w == self.max_w:
                    w = float(self.min_w)
                else:
                    w = float(rng.integers(self.min_w, self.max_w + 1))

                G.edges[u, v]["weight"] = w

            self.graph = G

        else:
            G = np.zeros((self.n, self.n), dtype=float)
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if rng.random() > self.prob_edge:
                        continue

                    if self.min_w == self.max_w:
                        w = float(self.min_w)
                    else:
                        w = float(rng.integers(self.min_w, self.max_w + 1))

                    G[i, j] = G[j, i] = w

            self.graph = G

        return self.graph

    def gen_problem(self):
        """
        Build QUBO for minimizing negative cut:
            min x^T Q x
        equivalent to maximizing cut value.
        """
        self.gen_graph()

        Q = np.zeros((self.n, self.n), dtype=float)

        if self.nx:
            for u, v, data in self.graph.edges(data=True):
                w = float(data.get("weight", 1.0))
                # contribution: -w(x_u + x_v - 2 x_u x_v)
                Q[u, u] += -w
                Q[v, v] += -w
                Q[u, v] += w
                Q[v, u] += w
        else:
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    w = self.graph[i, j]
                    if w == 0:
                        continue
                    Q[i, i] += -w
                    Q[j, j] += -w
                    Q[i, j] += w
                    Q[j, i] += w

        self.Q = 0.5 * (Q + Q.T)
        self.constant = 0.0
        return self.Q

    def cut_value(self, x):
        """
        Positive cut value.
        """
        x = np.asarray(x, dtype=int)

        if self.nx:
            value = 0.0
            for i, j, data in self.graph.edges(data=True):
                w = float(data.get("weight", 1.0))
                if x[i] != x[j]:
                    value += w
            return value

        value = 0.0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if x[i] != x[j]:
                    value += self.graph[i, j]
        return float(value)

    def objective_value(self, x):
        """
        QUBO objective being minimized = negative cut value.
        """
        return self.evaluate_qubo(x)
    
class PortfolioQUBO(QUBO):
    def __init__(self, seed, n):
        super().__init__(seed, n)
        self.mu = None
        self.sigma = None

        self.B = None
        self.q = None
        self.lam = None

        self.mdl = None
        self.relax_mdl = None
        self.sense = "minimize"

    def _simulate_portfolio(self):
        """
        Simulate asset returns and covariance matrix.
        """
        N = 250
        rng = np.random.default_rng(self.seed)

        mu_i = rng.uniform(-0.5, 0.5, size=self.n)
        sigma_i = rng.uniform(0.1, 0.8, size=self.n)

        z = rng.standard_normal(size=(self.n, N))
        W = np.cumsum(z, axis=1) / np.sqrt(N)

        k_over_N = (np.arange(1, N + 1) / N)[None, :]
        drift = (mu_i[:, None] - 0.5 * sigma_i[:, None] ** 2) * k_over_N
        diff = sigma_i[:, None] * W

        S = np.empty((self.n, N + 1))
        S[:, 0] = 1.0
        S[:, 1:] = np.exp(drift + diff)

        R = S[:, 1:] / S[:, :-1] - 1.0

        self.mu = R.mean(axis=1)
        self.sigma = np.cov(R, rowvar=True, bias=False)

    def gen_problem(self, B=3, q=2.0, lam=3.0):
        """
        Build minimization QUBO:
            q x^T Sigma x - mu^T x + lam (sum(x) - B)^2
        """
        self._simulate_portfolio()

        n = self.n
        ones = np.ones(n)
        J = np.ones((n, n))

        self.B = int(B)
        self.q = float(q)
        self.lam = float(lam)

        Q = self.q * self.sigma + self.lam * J
        Q = Q + np.diag(-self.mu - 2.0 * self.lam * self.B * ones)

        self.Q = 0.5 * (Q + Q.T)
        self.constant = self.lam * (self.B ** 2)
        
        energy_scale = 100.0
        self.Q *= energy_scale
        self.constant *= energy_scale
        
        self.mdl = {
            "type": "QUBO",
            "sense": "minimize",
            "n": n,
            "vars": [{"name": f"x{i}", "type": "binary"} for i in range(n)],
            "Q": self.Q,
            "constant": self.constant,
            "B": self.B,
            "q": self.q,
            "lam": self.lam,
            "mu": self.mu,
            "sigma": self.sigma,
        }

        return self.mdl, self.Q

    def scale_qubo(self, scale):
        """
        Scale the QUBO energy landscape without changing the optimum.
        """
        if self.Q is None:
            raise ValueError("Q has not been built yet.")

        self.Q *= float(scale)
        self.constant *= float(scale)

        if hasattr(self, "mdl") and self.mdl is not None:
            self.mdl["Q"] = self.Q
            self.mdl["constant"] = self.constant
            self.mdl["energy_scale"] = float(scale)
            
    def relax_problem(self):
        if self.mdl is None:
            raise ValueError("Call gen_problem() first.")

        relaxed = copy.deepcopy(self.mdl)
        for var in relaxed["vars"]:
            var["type"] = "continuous"
            var["lb"] = 0.0
            var["ub"] = 1.0
        self.relax_mdl = relaxed
        return relaxed

    def portfolio_size(self, x):
        """
        Number of selected assets.
        """
        x = np.asarray(x, dtype=float)
        return int(np.sum(x))

    def is_feasible(self, x, tol=1e-9):
        """
        Feasible if the selected cardinality matches B.
        """
        if self.B is None:
            raise ValueError("Call gen_problem() first.")
        x = np.asarray(x, dtype=float)
        return bool(abs(np.sum(x) - self.B) <= tol)

    def selected_assets(self, x):
        """
        Indices of selected assets.
        """
        x = np.asarray(x, dtype=int)
        if x.shape != (self.n,):
            raise ValueError(f"x must have shape ({self.n},)")
        return np.flatnonzero(x).tolist()

    def expected_return(self, x):
        """
        Portfolio expected return: mu^T x
        """
        if self.mu is None:
            raise ValueError("Call gen_problem() first.")
        x = np.asarray(x, dtype=float)
        return float(np.dot(self.mu, x))

    def risk_value(self, x):
        """
        Quadratic risk term: x^T Sigma x
        """
        if self.sigma is None:
            raise ValueError("Call gen_problem() first.")
        x = np.asarray(x, dtype=float)
        return float(x @ self.sigma @ x)

    def cardinality_penalty(self, x):
        """
        Penalty term: lam (sum(x) - B)^2
        """
        if self.B is None or self.lam is None:
            raise ValueError("Call gen_problem() first.")
        x = np.asarray(x, dtype=float)
        return float(self.lam * (np.sum(x) - self.B) ** 2)

    def original_objective_value(self, x):
        """
        Original portfolio objective:
            q x^T Sigma x - mu^T x + lam (sum(x) - B)^2
        """
        if self.q is None:
            raise ValueError("Call gen_problem() first.")
        x = np.asarray(x, dtype=float)
        return float(
            self.q * self.risk_value(x)
            - self.expected_return(x)
            + self.cardinality_penalty(x)
        )

    def objective_value(self, x):
        """
        QUBO objective x^T Q x + constant.
        """
        return self.evaluate_qubo(x)

    def print_Q_cost(self, top_k=10):
        if self.Q is None:
            raise ValueError("Call gen_problem() first.")

        cost_dict = {}
        for i in range(2 ** self.n):
            x = np.array([(i >> k) & 1 for k in range(self.n)], dtype=float)
            bitstring = "".join(str(int(b)) for b in x)
            cost_dict[bitstring] = float(x @ self.Q @ x + self.constant)

        cost_sorted = dict(sorted(cost_dict.items(), key=lambda item: item[1]))
        best_selection, best_cost = next(iter(cost_sorted.items()))

        print("\n-------------------------------------")
        print("    selection\t  |\t  cost")
        print("-------------------------------------")
        num = 0
        for k, v in cost_sorted.items():
            print("%10s\t  |\t%.4f" % (k, v))
            num += 1
            if num >= top_k:
                break
        print("     ...\t  |\t  ...")
        print("-------------------------------------")

        return best_selection, best_cost
    
    def efficient_frontier_bin(
        self,
        n_points=100,
        target_returns=None,
        use_std=False,
        bounds=None,
        verbose=False,
    ):
        """
        Compute the discrete binary efficient frontier for the portfolio QUBO.

        This frontier only uses portfolios allowed by the binary QUBO model:

            x_i in {0, 1}
            sum_i x_i = B

        For plotting in risk-return space, each binary portfolio is converted
        to equal weights:

            w = x / sum(x)

        A portfolio is kept on the frontier if no other feasible binary
        portfolio has:

            risk <= this risk
            return >= this return

        with at least one strict improvement.

        Parameters
        ----------
        n_points : int
            Kept only for compatibility. Not used here.

        target_returns : array-like or None
            Kept only for compatibility. Not used here.

        use_std : bool
            If False, risk = variance = w.T @ Sigma @ w.
            If True, risk = standard deviation = sqrt(w.T @ Sigma @ w).

        bounds : list[tuple] or None
            Kept only for compatibility. Not used here.

        verbose : bool
            If True, print the number of feasible binary portfolios and
            frontier portfolios.

        Returns
        -------
        frontier : dict
            {
                "risk": np.ndarray,
                "return": np.ndarray,
                "weights": np.ndarray,
                "target_returns": np.ndarray,
                "use_std": bool,
                "x": np.ndarray,
                "objective": np.ndarray,
                "selected_assets": list[list[int]],
            }
        """
        if self.mu is None or self.sigma is None:
            raise ValueError("Call gen_problem() first.")

        if self.B is None:
            raise ValueError("Call gen_problem() first so B is defined.")

        mu = np.asarray(self.mu, dtype=float)
        sigma = np.asarray(self.sigma, dtype=float)
        sigma = 0.5 * (sigma + sigma.T)

        n = self.n

        if mu.shape != (n,):
            raise ValueError(f"mu must have shape ({n},).")

        if sigma.shape != (n, n):
            raise ValueError(f"sigma must have shape ({n}, {n}).")

        points = []

        for i in range(2 ** n):
            x = np.array([(i >> k) & 1 for k in range(n)], dtype=int)

            if hasattr(self, "is_feasible"):
                if not self.is_feasible(x):
                    continue
            else:
                if int(np.sum(x)) != int(self.B):
                    continue

            portfolio_size = int(np.sum(x))

            if portfolio_size == 0:
                continue

            # Equal-weight portfolio corresponding to the binary selection.
            w = x.astype(float) / portfolio_size

            variance = float(w @ sigma @ w)
            risk = float(np.sqrt(max(variance, 0.0))) if use_std else variance
            ret = float(mu @ w)

            points.append({
                "x": x,
                "weights": w,
                "risk": risk,
                "return": ret,
                "variance": variance,
                "objective": float(self.objective_value(x)),
                "original_objective": (
                    float(self.original_objective_value(x))
                    if hasattr(self, "original_objective_value")
                    else None
                ),
                "selected_assets": np.flatnonzero(x).tolist(),
            })

        if not points:
            raise ValueError("No feasible binary portfolios found.")

        # Sort by increasing risk. If risk is equal, keep the highest return first.
        points.sort(key=lambda p: (p["risk"], -p["return"]))

        frontier = []
        best_return_so_far = -np.inf
        tol = 1e-15

        for p in points:
            if p["return"] > best_return_so_far + tol:
                frontier.append(p)
                best_return_so_far = p["return"]

        if verbose:
            print(
                f"[binary frontier] feasible portfolios={len(points)}, "
                f"frontier portfolios={len(frontier)}",
                flush=True,
            )

        return {
            "risk": np.asarray([p["risk"] for p in frontier], dtype=float),
            "return": np.asarray([p["return"] for p in frontier], dtype=float),
            "weights": np.asarray([p["weights"] for p in frontier], dtype=float),
            "target_returns": np.asarray([p["return"] for p in frontier], dtype=float),
            "use_std": bool(use_std),

            # Extra useful data
            "x": np.asarray([p["x"] for p in frontier], dtype=int),
            "objective": np.asarray([p["objective"] for p in frontier], dtype=float),
            "original_objective": np.asarray(
                [
                    np.nan if p["original_objective"] is None else p["original_objective"]
                    for p in frontier
                ],
                dtype=float,
            ),
            "selected_assets": [p["selected_assets"] for p in frontier],
        }
    
    def efficient_frontier(
        self,
        n_points=100,
        target_returns=None,
        use_std=False,
        bounds=None,
        verbose=False,
    ):
        """
        Compute the classical Markowitz efficient frontier.

        This is the continuous-weight optimal curve:

            minimize    w.T @ Sigma @ w
            subject to  mu.T @ w = target_return
                        sum(w) = 1
                        0 <= w_i <= 1

        Parameters
        ----------
        n_points : int
            Number of target-return points used to build the frontier.

        target_returns : array-like or None
            Optional explicit target returns. If None, the range is built
            from min(mu) to max(mu).

        use_std : bool
            If False, risk = variance = w.T @ Sigma @ w.
            If True, risk = standard deviation = sqrt(w.T @ Sigma @ w).

        bounds : list[tuple] or None
            Bounds for each weight. If None, uses long-only bounds:
            [(0, 1), ..., (0, 1)].

        verbose : bool
            If True, print failed SLSQP targets.

        Returns
        -------
        frontier : dict
            {
                "risk": np.ndarray,
                "return": np.ndarray,
                "weights": np.ndarray,
                "target_returns": np.ndarray,
                "use_std": bool,
            }
        """
        if self.mu is None or self.sigma is None:
            raise ValueError("Call gen_problem() first.")

        try:
            from scipy.optimize import minimize
        except ImportError as exc:
            raise ImportError(
                "efficient_frontier requires scipy. Install scipy or load it in your environment."
            ) from exc

        mu = np.asarray(self.mu, dtype=float)
        sigma = np.asarray(self.sigma, dtype=float)
        sigma = 0.5 * (sigma + sigma.T)

        n = self.n

        if mu.shape != (n,):
            raise ValueError(f"mu must have shape ({n},).")

        if sigma.shape != (n, n):
            raise ValueError(f"sigma must have shape ({n}, {n}).")

        if bounds is None:
            bounds = [(0.0, 1.0) for _ in range(n)]

        if target_returns is None:
            r_min = float(np.min(mu))
            r_max = float(np.max(mu))
            target_returns = np.linspace(r_min, r_max, n_points)
        else:
            target_returns = np.asarray(target_returns, dtype=float)

        risks = []
        returns = []
        weights = []
        successful_targets = []

        w0 = np.ones(n) / n

        for target in target_returns:
            constraints = [
                {
                    "type": "eq",
                    "fun": lambda w: np.sum(w) - 1.0,
                },
                {
                    "type": "eq",
                    "fun": lambda w, target=target: np.dot(mu, w) - target,
                },
            ]

            result = minimize(
                fun=lambda w: float(w @ sigma @ w),
                x0=w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={
                    "maxiter": 1000,
                    "ftol": 1e-12,
                    "disp": False,
                },
            )

            if not result.success:
                if verbose:
                    print(f"SLSQP failed for target return {target}: {result.message}")
                continue

            w = np.asarray(result.x, dtype=float)

            # Clean very small numerical noise
            w[np.abs(w) < 1e-12] = 0.0

            variance = float(w @ sigma @ w)
            risk = float(np.sqrt(max(variance, 0.0))) if use_std else variance
            ret = float(mu @ w)

            risks.append(risk)
            returns.append(ret)
            weights.append(w.copy())
            successful_targets.append(float(target))

            # Warm start next optimization
            w0 = w.copy()

        return {
            "risk": np.asarray(risks, dtype=float),
            "return": np.asarray(returns, dtype=float),
            "weights": np.asarray(weights, dtype=float),
            "target_returns": np.asarray(successful_targets, dtype=float),
            "use_std": bool(use_std),
        }  
          
class MinVertexCoverQUBO(QUBO):
    def __init__(
        self,
        seed,
        n,
        min_w=1,
        max_w=1,
        prob_edge=1.0,
        penalty=8.0,
        nx=True,
        weighted_vertices=True,
    ):
        super().__init__(seed, n)
        self.min_w = min_w
        self.max_w = max_w
        self.prob_edge = prob_edge
        self.penalty = float(penalty)
        self.nx = nx
        self.weighted_vertices = weighted_vertices

        self.graph = None
        self.vertex_weights = None
        self.sense = "minimize"

    def gen_graph(self):
        rng = np.random.default_rng(self.seed)

        if self.nx:
            import networkx as nx
            G = nx.complete_graph(self.n)

            for (u, v) in list(G.edges()):
                if self.prob_edge < 1.0 and rng.random() > self.prob_edge:
                    G.remove_edge(u, v)

            self.graph = G

        else:
            G = np.zeros((self.n, self.n), dtype=int)
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if rng.random() <= self.prob_edge:
                        G[i, j] = 1
                        G[j, i] = 1
            self.graph = G

        if self.weighted_vertices:
            print("Weighted vertices", flush = True)
            if self.min_w == self.max_w:
                w = np.full(self.n, float(self.min_w))
            else:
                w = rng.integers(self.min_w, self.max_w + 1, size=self.n).astype(float)
        else:
            w = np.ones(self.n, dtype=float)

        self.vertex_weights = w
        return self.graph

    def gen_problem(self, penalty=None, vertex_weights=None):
        """
        Build QUBO for Minimum Vertex Cover:

            min sum_j w_j x_j + P sum_(i,j in E) (1 - x_i - x_j + x_i x_j)

        After dropping the additive constant P * |E|, this becomes:

            min x^T Q x + constant

        with constant = P * |E|.
        """
        self.gen_graph()

        P = self.penalty if penalty is None else float(penalty)

        if vertex_weights is not None:
            w = np.asarray(vertex_weights, dtype=float)
            if w.shape != (self.n,):
                raise ValueError(f"vertex_weights must have shape ({self.n},)")
            self.vertex_weights = w
        elif self.vertex_weights is None:
            self.vertex_weights = np.ones(self.n, dtype=float)

        w = self.vertex_weights
        Q = np.zeros((self.n, self.n), dtype=float)
        degrees = np.zeros(self.n, dtype=float)
        m = 0  # number of edges

        if self.nx:
            for u, v in self.graph.edges():
                degrees[u] += 1.0
                degrees[v] += 1.0
                m += 1

                # +P x_u x_v in objective, but x^T Q x with symmetric Q
                # counts off-diagonal twice, so place P/2 in each symmetric entry
                Q[u, v] += P / 2.0
                Q[v, u] += P / 2.0
        else:
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if self.graph[i, j] == 0:
                        continue
                    degrees[i] += 1.0
                    degrees[j] += 1.0
                    m += 1
                    Q[i, j] += P / 2.0
                    Q[j, i] += P / 2.0

        # Diagonal terms: w_j - P * deg(j)
        for i in range(self.n):
            Q[i, i] += w[i] - P * degrees[i]

        self.Q = 0.5 * (Q + Q.T)
        self.constant = P * m

        return self.Q

    def is_vertex_cover(self, x):
        x = np.asarray(x, dtype=int)

        if x.shape != (self.n,):
            raise ValueError(f"x must have shape ({self.n},)")

        if self.nx:
            for u, v in self.graph.edges():
                if x[u] + x[v] < 1:
                    return False
            return True

        for i in range(self.n):
            for j in range(i + 1, self.n):
                if self.graph[i, j] != 0 and x[i] + x[j] < 1:
                    return False
        return True

    def cover_size(self, x):
        x = np.asarray(x, dtype=float)
        return float(np.sum(x))

    def cover_weight(self, x):
        x = np.asarray(x, dtype=float)
        if self.vertex_weights is None:
            raise ValueError("Vertex weights have not been initialized.")
        return float(np.dot(self.vertex_weights, x))

    def objective_value(self, x):
        """
        Full penalized MVC objective:
            sum_j w_j x_j + P sum_(i,j in E) (1 - x_i - x_j + x_i x_j)
        """
        return self.evaluate_qubo(x)

    def constraint_violations(self, x):
        x = np.asarray(x, dtype=int)
        violations = []

        if self.nx:
            for u, v in self.graph.edges():
                if x[u] + x[v] < 1:
                    violations.append((u, v))
        else:
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if self.graph[i, j] != 0 and x[i] + x[j] < 1:
                        violations.append((i, j))

        return violations
     
class SetPackingQUBO(QUBO):
    def __init__(self, seed, n):
        super().__init__(seed, n)
        self.A = None
        self.weights = None
        self.penalty = None
        self.m = None
        self.mdl = None
        self.relax_mdl = None
        self.sense = "maximize"

    def gen_instance(self, m, density=0.3, min_w=1, max_w=10, ensure_nonempty_rows=True):
        """
        Randomly generate a set packing instance.

        Parameters
        ----------
        m : int
            Number of constraints/items (rows of A).
        density : float
            Probability that A[i,j] = 1.
        min_w, max_w : int or float
            Range for set profits.
        ensure_nonempty_rows : bool
            If True, each row gets at least 2 ones when possible.
        """
        rng = np.random.default_rng(self.seed)

        A = (rng.random((m, self.n)) < density).astype(int)

        if ensure_nonempty_rows:
            for i in range(m):
                nz = np.flatnonzero(A[i])
                if len(nz) == 0:
                    # force at least 2 active vars if possible, otherwise 1
                    k = min(2, self.n)
                    cols = rng.choice(self.n, size=k, replace=False)
                    A[i, cols] = 1
                elif len(nz) == 1 and self.n >= 2:
                    # force at least one conflict pair in the row
                    missing = np.setdiff1d(np.arange(self.n), nz)
                    j = rng.choice(missing)
                    A[i, j] = 1

        if min_w == max_w:
            weights = np.full(self.n, float(min_w))
        else:
            weights = rng.integers(min_w, max_w + 1, size=self.n).astype(float)

        self.A = A
        self.weights = weights
        self.m = m
        return A, weights

    def gen_problem(
        self,
        A=None,
        weights=None,
        penalty=1.0,
        m=None,
        density=0.3,
        min_w=1,
        max_w=10,
    ):
        """
        Build QUBO for Set Packing.

        Two modes:
        1. Explicit instance:
           gen_problem(A=..., weights=..., penalty=...)
        2. Random instance:
           gen_problem(m=..., density=..., min_w=..., max_w=..., penalty=...)
        """
        if A is None:
            if m is None:
                raise ValueError("Provide either A explicitly or specify m for random generation.")
            A, auto_weights = self.gen_instance(
                m=m,
                density=density,
                min_w=min_w,
                max_w=max_w,
            )
            if weights is None:
                weights = auto_weights

        A = np.asarray(A, dtype=int)
        if A.ndim != 2:
            raise ValueError("A must be a 2D array.")
        if A.shape[1] != self.n:
            raise ValueError(f"A must have shape (m, {self.n}).")

        if weights is None:
            w = np.ones(self.n, dtype=float)
        else:
            w = np.asarray(weights, dtype=float)
            if w.shape != (self.n,):
                raise ValueError(f"weights must have shape ({self.n},)")

        P = float(penalty)
        Q = np.zeros((self.n, self.n), dtype=float)

        # objective: sum_j w_j x_j
        for j in range(self.n):
            Q[j, j] += w[j]

        # penalties: for each row, penalize every conflicting pair
        for i in range(A.shape[0]):
            cols = np.flatnonzero(A[i])
            for p in range(len(cols)):
                for q in range(p + 1, len(cols)):
                    u = cols[p]
                    v = cols[q]
                    Q[u, v] += -P / 2.0
                    Q[v, u] += -P / 2.0

        self.A = A
        self.weights = w
        self.penalty = P
        self.m = A.shape[0]
        self.Q = 0.5 * (Q + Q.T)
        self.constant = 0.0
        

        self.mdl = {
            "type": "QUBO",
            "sense": "maximize",
            "n": self.n,
            "m": self.m,
            "vars": [{"name": f"x{i}", "type": "binary"} for i in range(self.n)],
            "Q": self.Q,
            "constant": self.constant,
            "A": self.A,
            "weights": self.weights,
            "penalty": self.penalty,
        }

        return self.mdl, self.Q

    def relax_problem(self):
        if self.mdl is None:
            raise ValueError("Call gen_problem() first.")

        relaxed = copy.deepcopy(self.mdl)
        for var in relaxed["vars"]:
            var["type"] = "continuous"
            var["lb"] = 0.0
            var["ub"] = 1.0
        self.relax_mdl = relaxed
        return relaxed

    def is_feasible(self, x):
        x = np.asarray(x, dtype=int)
        return bool(np.all(self.A @ x <= 1))

    def packing_value(self, x):
        x = np.asarray(x, dtype=float)
        return float(np.dot(self.weights, x))

    def constraint_violations(self, x):
        x = np.asarray(x, dtype=int)
        lhs = self.A @ x
        return np.flatnonzero(lhs > 1).tolist()

    def row_occupancies(self, x):
        x = np.asarray(x, dtype=int)
        return self.A @ x

    def objective_value(self, x):
        return self.evaluate_qubo(x)

class QuadraticKnapsackQUBO(QUBO):
    def __init__(self, seed, n):
        super().__init__(seed, n)
        self.v = None
        self.a = None
        self.b = None
        self.penalty = None

        self.num_slack_bits = 0
        self.total_vars = n

        self.mdl = None
        self.relax_mdl = None
        self.sense = "maximize"

    def _slack_weights(self, u):
        if u < 0:
            raise ValueError("Upper bound for slack must be nonnegative.")
        if u == 0:
            return []

        weights = []
        bit = 1
        while bit <= u:
            weights.append(bit)
            bit *= 2

        return weights

    def gen_instance(
        self,
        min_a=1,
        max_a=10,
        min_v=0,
        max_v=10,
        capacity_ratio=0.5,
        diagonal_terms=False,
    ):
        """
        Randomly generate a quadratic knapsack instance.

        Parameters
        ----------
        min_a, max_a : int
            Range of item weights.
        min_v, max_v : int
            Range of quadratic profits/interactions.
        capacity_ratio : float
            Capacity as a fraction of total item weight.
        diagonal_terms : bool
            If True, include linear/self-profit terms on the diagonal of v.
        """
        rng = np.random.default_rng(self.seed)

        # item weights
        a = rng.integers(min_a, max_a + 1, size=self.n).astype(float)

        # symmetric quadratic value matrix
        v = np.zeros((self.n, self.n), dtype=float)
        for i in range(self.n):
            start_j = i if diagonal_terms else i + 1
            for j in range(start_j, self.n):
                val = float(rng.integers(min_v, max_v + 1))
                v[i, j] = val
                v[j, i] = val

        if not diagonal_terms:
            np.fill_diagonal(v, 0.0)

        total_weight = np.sum(a)
        b = max(1, int(round(capacity_ratio * total_weight)))

        self.v = 0.5 * (v + v.T)
        self.a = a
        self.b = float(b)

        return self.v, self.a, self.b

    def gen_problem(
        self,
        v=None,
        a=None,
        b=None,
        penalty=10.0,
        min_a=1,
        max_a=10,
        min_v=0,
        max_v=10,
        capacity_ratio=0.5,
        diagonal_terms=False,
    ):
        """
        Build QUBO for quadratic knapsack.

        Two modes:
        1. Explicit instance:
           gen_problem(v=..., a=..., b=..., penalty=...)
        2. Random instance:
           gen_problem(min_a=..., max_a=..., min_v=..., max_v=..., capacity_ratio=..., penalty=...)
        """
        if v is None or a is None or b is None:
            v, a, b = self.gen_instance(
                min_a=min_a,
                max_a=max_a,
                min_v=min_v,
                max_v=max_v,
                capacity_ratio=capacity_ratio,
                diagonal_terms=diagonal_terms,
            )

        v = np.asarray(v, dtype=float)
        a = np.asarray(a, dtype=float)

        if v.shape != (self.n, self.n):
            raise ValueError(f"v must have shape ({self.n}, {self.n})")
        if a.shape != (self.n,):
            raise ValueError(f"a must have shape ({self.n},)")
        if b < 0:
            raise ValueError("Capacity b must be nonnegative.")

        self.v = 0.5 * (v + v.T)
        self.a = a
        self.b = float(b)
        self.penalty = float(penalty)

        slack_coeffs = self._slack_weights(int(np.floor(self.b)))
        self.num_slack_bits = len(slack_coeffs)

        m = self.n + self.num_slack_bits
        self.total_vars = m

        Q = np.zeros((m, m), dtype=float)

        # original quadratic profit term
        Q[:self.n, :self.n] += self.v

        # penalize equality a^T x + s = b
        c = np.concatenate([self.a, np.asarray(slack_coeffs, dtype=float)])
        P = self.penalty

        for i in range(m):
            Q[i, i] += -P * (c[i] ** 2 - 2.0 * self.b * c[i])

        for i in range(m):
            for j in range(i + 1, m):
                coef = -P * c[i] * c[j]
                Q[i, j] += coef
                Q[j, i] += coef

        self.Q = 0.5 * (Q + Q.T)
        self.constant = -P * (self.b ** 2)

        var_names = [f"x{i}" for i in range(self.n)] + [f"s{k}" for k in range(self.num_slack_bits)]
        self.mdl = {
            "type": "QUBO",
            "sense": "maximize",
            "n_items": self.n,
            "n_total": self.total_vars,
            "vars": [{"name": name, "type": "binary"} for name in var_names],
            "Q": self.Q,
            "constant": self.constant,
            "a": self.a,
            "b": self.b,
            "v": self.v,
            "penalty": self.penalty,
            "slack_weights": slack_coeffs,
        }

        return self.mdl, self.Q

    def relax_problem(self):
        if self.mdl is None:
            raise ValueError("Call gen_problem() first.")

        relaxed = copy.deepcopy(self.mdl)
        for var in relaxed["vars"]:
            var["type"] = "continuous"
            var["lb"] = 0.0
            var["ub"] = 1.0
        self.relax_mdl = relaxed
        return relaxed

    def split_solution(self, y):
        y = np.asarray(y, dtype=int)
        if y.shape != (self.total_vars,):
            raise ValueError(f"Solution must have shape ({self.total_vars},)")
        x = y[:self.n]
        s = y[self.n:]
        return x, s

    def slack_value(self, y):
        _, s = self.split_solution(y)
        coeffs = np.asarray(self.mdl["slack_weights"], dtype=float)
        if len(coeffs) == 0:
            return 0.0
        return float(np.dot(coeffs, s))

    def is_feasible(self, y, tol=1e-9):
        x, _ = self.split_solution(y)
        return abs(np.dot(self.a, x) + self.slack_value(y) - self.b) <= tol

    def budget_usage(self, y):
        x, _ = self.split_solution(y)
        return float(np.dot(self.a, x))

    def packing_value(self, y):
        x, _ = self.split_solution(y)
        x = np.asarray(x, dtype=float)
        return float(x @ self.v @ x)

    def objective_value(self, y):
        return self.evaluate_qubo(y)
     
class NumberPartitioningQUBO(QUBO):
    def __init__(self, seed, n):
        super().__init__(seed, n)
        self.values = None
        self.total_sum = None
        self.mdl = None
        self.relax_mdl = None
        self.sense = "minimize"

    def gen_instance(self, min_s=1, max_s=50):
        """
        Randomly generate a number partitioning instance.

        Parameters
        ----------
        min_s, max_s : int
            Range for the positive integers to partition.
        """
        rng = np.random.default_rng(self.seed)

        if min_s <= 0 or max_s <= 0:
            raise ValueError("NumberPartitioning requires positive integers.")
        if min_s > max_s:
            raise ValueError("min_s must be <= max_s.")

        values = rng.integers(min_s, max_s + 1, size=self.n).astype(float)

        self.values = values
        self.total_sum = float(np.sum(values))
        return self.values

    def gen_problem(self, values=None, min_s=1, max_s=50):
        """
        Build QUBO for Number Partitioning.

        If t = sum_j s_j x_j and c = sum_j s_j, then the partition difference is
            diff = c - 2 t

        Minimizing diff^2 is equivalent to minimizing
            t^2 - c t = x^T Q x

        with
            q_ii = s_i (s_i - c)
            q_ij = s_i s_j   for i != j
        """
        if values is None:
            values = self.gen_instance(min_s=min_s, max_s=max_s)

        s = np.asarray(values, dtype=float)
        if s.shape != (self.n,):
            raise ValueError(f"values must have shape ({self.n},)")
        if np.any(s < 0):
            raise ValueError("values must be nonnegative.")

        c = float(np.sum(s))

        Q = np.outer(s, s)
        for i in range(self.n):
            Q[i, i] = s[i] * (s[i] - c)

        self.values = s
        self.total_sum = c
        self.Q = 0.5 * (Q + Q.T)
        self.constant = 0.0

        self.mdl = {
            "type": "QUBO",
            "sense": "minimize",
            "n": self.n,
            "vars": [{"name": f"x{i}", "type": "binary"} for i in range(self.n)],
            "Q": self.Q,
            "constant": self.constant,
            "values": self.values,
            "total_sum": self.total_sum,
        }

        return self.mdl, self.Q

    def relax_problem(self):
        if self.mdl is None:
            raise ValueError("Call gen_problem() first.")

        relaxed = copy.deepcopy(self.mdl)
        for var in relaxed["vars"]:
            var["type"] = "continuous"
            var["lb"] = 0.0
            var["ub"] = 1.0
        self.relax_mdl = relaxed
        return relaxed

    def subset_sums(self, x):
        """
        Return the sums of the two subsets induced by x.
        x_j = 1  -> value j goes to subset 1
        x_j = 0  -> value j goes to subset 2
        """
        if self.values is None:
            raise ValueError("Problem data has not been initialized.")

        x = np.asarray(x, dtype=int)
        if x.shape != (self.n,):
            raise ValueError(f"x must have shape ({self.n},)")

        sum1 = float(np.dot(self.values, x))
        sum2 = float(self.total_sum - sum1)
        return sum1, sum2

    def partition_difference(self, x):
        """
        Absolute difference between subset sums.
        """
        sum1, sum2 = self.subset_sums(x)
        return float(abs(sum1 - sum2))

    def partition_difference_squared(self, x):
        """
        Squared difference between subset sums.
        """
        d = self.partition_difference(x)
        return float(d * d)

    def is_perfect_partition(self, x, tol=1e-9):
        """
        Check whether the two subset sums are equal.
        """
        return bool(self.partition_difference(x) <= tol)

    def selected_indices(self, x):
        """
        Indices assigned to subset 1.
        """
        x = np.asarray(x, dtype=int)
        return np.flatnonzero(x).tolist()

    def complementary_indices(self, x):
        """
        Indices assigned to subset 2.
        """
        x = np.asarray(x, dtype=int)
        return np.flatnonzero(1 - x).tolist()

    def objective_value(self, x):
        """
        QUBO objective being minimized.
        """
        return self.evaluate_qubo(x)

    def original_objective_value(self, x):
        """
        Original problem objective: squared partition difference.
        """
        return self.partition_difference_squared(x)
    
class GraphColoringQUBO(QUBO):
    def __init__(self, seed, num_nodes, k, prob_edge=1.0, penalty=4.0, nx=True):
        self.num_nodes = int(num_nodes)
        self.k = int(k)
        self.prob_edge = float(prob_edge)
        self.penalty = float(penalty)
        self.nx = nx

        super().__init__(seed, self.num_nodes * self.k)

        self.graph = None
        self.mdl = None
        self.relax_mdl = None
        self.sense = "minimize"

    def _idx(self, node, color):
        """
        Flatten variable x_(node,color) into a single index.
        """
        if not (0 <= node < self.num_nodes):
            raise IndexError("node out of range")
        if not (0 <= color < self.k):
            raise IndexError("color out of range")
        return node * self.k + color

    def _reshape_solution(self, x):
        x = np.asarray(x, dtype=int)
        if x.shape != (self.n,):
            raise ValueError(f"x must have shape ({self.n},)")
        return x.reshape(self.num_nodes, self.k)

    def gen_graph(self):
        rng = np.random.default_rng(self.seed)

        if self.nx:
            import networkx as nx
            G = nx.complete_graph(self.num_nodes)

            for (u, v) in list(G.edges()):
                if self.prob_edge < 1.0 and rng.random() > self.prob_edge:
                    G.remove_edge(u, v)

            self.graph = G
        else:
            G = np.zeros((self.num_nodes, self.num_nodes), dtype=int)
            for i in range(self.num_nodes):
                for j in range(i + 1, self.num_nodes):
                    if rng.random() <= self.prob_edge:
                        G[i, j] = 1
                        G[j, i] = 1
            self.graph = G

        return self.graph

    def gen_problem(self, graph=None, penalty=None):
        """
        Build QUBO for K-graph coloring.

        Variables
        ---------
        x_(i,c) = 1 if node i receives color c, else 0.

        Penalties
        ---------
        1) Each node gets exactly one color:
              P * (sum_c x_(i,c) - 1)^2

        2) Adjacent nodes cannot share a color:
              P * x_(i,c) * x_(j,c)   for each edge (i,j), each color c

        Since the original problem has no separate objective, the QUBO minimizes
        total violation. Any feasible coloring has objective value 0.
        """
        P = self.penalty if penalty is None else float(penalty)

        if graph is None:
            self.gen_graph()
        else:
            if self.nx:
                import networkx as nx
                if not isinstance(graph, nx.Graph):
                    raise TypeError("Expected a networkx.Graph when nx=True.")
                if graph.number_of_nodes() != self.num_nodes:
                    raise ValueError(
                        f"graph must have {self.num_nodes} nodes, got {graph.number_of_nodes()}"
                    )
                self.graph = graph.copy()
            else:
                G = np.asarray(graph, dtype=int)
                if G.shape != (self.num_nodes, self.num_nodes):
                    raise ValueError(
                        f"graph must have shape ({self.num_nodes}, {self.num_nodes})"
                    )
                self.graph = G.copy()

        Q = np.zeros((self.n, self.n), dtype=float)

        # 1) Exactly one color per node:
        #    P (sum_c x_ic - 1)^2
        #  = P [ -sum_c x_ic + 2 sum_{c<d} x_ic x_id + 1 ]
        for i in range(self.num_nodes):
            # diagonal: -P for each color variable of node i
            for c in range(self.k):
                u = self._idx(i, c)
                Q[u, u] += -P

            # pairwise color exclusivity within the same node
            for c1 in range(self.k):
                for c2 in range(c1 + 1, self.k):
                    u = self._idx(i, c1)
                    v = self._idx(i, c2)
                    # Need coefficient 2P * x_u x_v in x^T Q x,
                    # so place P symmetrically.
                    Q[u, v] += P
                    Q[v, u] += P

        # 2) Adjacent nodes cannot share the same color:
        #    P * x_(i,c) * x_(j,c)
        if self.nx:
            for i, j in self.graph.edges():
                for c in range(self.k):
                    u = self._idx(i, c)
                    v = self._idx(j, c)
                    # Need coefficient P * x_u x_v in x^T Q x,
                    # so place P/2 in each symmetric entry.
                    Q[u, v] += P / 2.0
                    Q[v, u] += P / 2.0
        else:
            for i in range(self.num_nodes):
                for j in range(i + 1, self.num_nodes):
                    if self.graph[i, j] == 0:
                        continue
                    for c in range(self.k):
                        u = self._idx(i, c)
                        v = self._idx(j, c)
                        Q[u, v] += P / 2.0
                        Q[v, u] += P / 2.0

        self.Q = 0.5 * (Q + Q.T)
        self.constant = P * self.num_nodes

        var_names = [f"x_{i}_{c}" for i in range(self.num_nodes) for c in range(self.k)]
        self.mdl = {
            "type": "QUBO",
            "sense": "minimize",
            "num_nodes": self.num_nodes,
            "k": self.k,
            "n": self.n,
            "vars": [{"name": name, "type": "binary"} for name in var_names],
            "Q": self.Q,
            "constant": self.constant,
            "penalty": P,
        }

        return self.mdl, self.Q

    def relax_problem(self):
        if self.mdl is None:
            raise ValueError("Call gen_problem() first.")

        relaxed = copy.deepcopy(self.mdl)
        for var in relaxed["vars"]:
            var["type"] = "continuous"
            var["lb"] = 0.0
            var["ub"] = 1.0
        self.relax_mdl = relaxed
        return relaxed

    def node_color_sums(self, x):
        X = self._reshape_solution(x)
        return np.sum(X, axis=1)

    def has_exactly_one_color_per_node(self, x):
        sums = self.node_color_sums(x)
        return bool(np.all(sums == 1))

    def edge_conflicts(self, x):
        """
        Return a list of conflicts of the form (i, j, c), meaning adjacent
        nodes i and j both use color c.
        """
        X = self._reshape_solution(x)
        conflicts = []

        if self.nx:
            for i, j in self.graph.edges():
                for c in range(self.k):
                    if X[i, c] == 1 and X[j, c] == 1:
                        conflicts.append((i, j, c))
        else:
            for i in range(self.num_nodes):
                for j in range(i + 1, self.num_nodes):
                    if self.graph[i, j] == 0:
                        continue
                    for c in range(self.k):
                        if X[i, c] == 1 and X[j, c] == 1:
                            conflicts.append((i, j, c))

        return conflicts

    def assignment_violations(self, x):
        """
        Return nodes that do not have exactly one active color.
        """
        sums = self.node_color_sums(x)
        return [i for i in range(self.num_nodes) if sums[i] != 1]

    def is_feasible(self, x):
        return self.has_exactly_one_color_per_node(x) and len(self.edge_conflicts(x)) == 0

    def decode_coloring(self, x):
        """
        Decode a feasible one-hot solution into {node: color}.
        Raises if a node does not have exactly one selected color.
        """
        X = self._reshape_solution(x)
        coloring = {}

        for i in range(self.num_nodes):
            active = np.flatnonzero(X[i])
            if len(active) != 1:
                raise ValueError(
                    f"Node {i} does not have exactly one color in the provided solution."
                )
            coloring[i] = int(active[0])

        return coloring

    def color_classes(self, x):
        """
        Return {color: [nodes]} for a one-hot solution.
        """
        coloring = self.decode_coloring(x)
        classes = {c: [] for c in range(self.k)}
        for node, color in coloring.items():
            classes[color].append(node)
        return classes

    def objective_value(self, x):
        return self.evaluate_qubo(x)

    def violation_count(self, x):
        """
        Count structural violations:
        - one count for each node with invalid color assignment
        - one count for each conflicting edge-color pair
        """
        return len(self.assignment_violations(x)) + len(self.edge_conflicts(x))
    
class QuadraticAssignmentQUBO(QUBO):
    def __init__(self, seed, n):
        """
        Parameters
        ----------
        seed : int
            Random seed.
        n : int
            Number of facilities = number of locations.
            The resulting QUBO has n^2 binary variables.
        """
        self.size = int(n)
        super().__init__(seed, self.size * self.size)

        self.flow = None
        self.distance = None
        self.linear_cost = None
        self.penalty = None

        self.mdl = None
        self.relax_mdl = None
        self.sense = "minimize"

    def _idx(self, facility, location):
        """
        Flatten x_(facility, location) to a single binary-variable index.
        """
        if not (0 <= facility < self.size):
            raise IndexError("facility out of range")
        if not (0 <= location < self.size):
            raise IndexError("location out of range")
        return facility * self.size + location

    def _reshape_solution(self, x):
        x = np.asarray(x, dtype=int)
        if x.shape != (self.n,):
            raise ValueError(f"x must have shape ({self.n},)")
        return x.reshape(self.size, self.size)

    def gen_instance(
        self,
        min_flow=0,
        max_flow=10,
        min_dist=0,
        max_dist=10,
        symmetric=True,
        zero_diag=True,
    ):
        """
        Randomly generate a QAP instance.

        Parameters
        ----------
        min_flow, max_flow : int
            Range for flow matrix entries.
        min_dist, max_dist : int
            Range for distance matrix entries.
        symmetric : bool
            If True, generate symmetric flow and distance matrices.
        zero_diag : bool
            If True, set diagonal entries of both matrices to zero.
        """
        rng = np.random.default_rng(self.seed)
        n = self.size

        if symmetric:
            F = np.zeros((n, n), dtype=float)
            D = np.zeros((n, n), dtype=float)

            for i in range(n):
                for j in range(i, n):
                    fij = float(rng.integers(min_flow, max_flow + 1))
                    dij = float(rng.integers(min_dist, max_dist + 1))
                    F[i, j] = F[j, i] = fij
                    D[i, j] = D[j, i] = dij
        else:
            F = rng.integers(min_flow, max_flow + 1, size=(n, n)).astype(float)
            D = rng.integers(min_dist, max_dist + 1, size=(n, n)).astype(float)

        if zero_diag:
            np.fill_diagonal(F, 0.0)
            np.fill_diagonal(D, 0.0)

        self.flow = F
        self.distance = D
        self.linear_cost = np.zeros((n, n), dtype=float)

        return self.flow, self.distance

    def gen_problem(
        self,
        flow=None,
        distance=None,
        penalty=10.0,
        linear_cost=None,
        min_flow=0,
        max_flow=10,
        min_dist=0,
        max_dist=10,
        symmetric=True,
        zero_diag=True,
    ):
        """
        Build QUBO for the Quadratic Assignment Problem.

        Original problem:
            minimize  sum_{i,k} sum_{j,l} f_{ik} d_{jl} x_{ij} x_{kl}
        subject to
            sum_j x_{ij} = 1   for each facility i
            sum_i x_{ij} = 1   for each location j
            x_{ij} in {0,1}

        Optional linear assignment costs c_{ij} can be included as:
            + sum_{i,j} c_{ij} x_{ij}

        Penalty reformulation:
            + P * sum_i (sum_j x_{ij} - 1)^2
            + P * sum_j (sum_i x_{ij} - 1)^2
        """
        n = self.size

        if flow is None or distance is None:
            flow, distance = self.gen_instance(
                min_flow=min_flow,
                max_flow=max_flow,
                min_dist=min_dist,
                max_dist=max_dist,
                symmetric=symmetric,
                zero_diag=zero_diag,
            )

        F = np.asarray(flow, dtype=float)
        D = np.asarray(distance, dtype=float)

        if F.shape != (n, n):
            raise ValueError(f"flow must have shape ({n}, {n})")
        if D.shape != (n, n):
            raise ValueError(f"distance must have shape ({n}, {n})")

        if linear_cost is None:
            C = np.zeros((n, n), dtype=float)
        else:
            C = np.asarray(linear_cost, dtype=float)
            if C.shape != (n, n):
                raise ValueError(f"linear_cost must have shape ({n}, {n})")

        P = float(penalty)
        m = self.n
        Q = np.zeros((m, m), dtype=float)

        # Original quadratic objective:
        # sum_{i,k} sum_{j,l} f_ik d_jl x_ij x_kl
        for i in range(n):
            for j in range(n):
                u = self._idx(i, j)

                # optional linear assignment cost on the diagonal
                Q[u, u] += C[i, j]

                for k in range(n):
                    for l in range(n):
                        v = self._idx(k, l)
                        Q[u, v] += F[i, k] * D[j, l]

        # Penalties enforcing one location per facility:
        # P * (sum_j x_ij - 1)^2
        for i in range(n):
            vars_i = [self._idx(i, j) for j in range(n)]

            for u in vars_i:
                Q[u, u] += -P

            for a in range(len(vars_i)):
                for b in range(a + 1, len(vars_i)):
                    u = vars_i[a]
                    v = vars_i[b]
                    # need coefficient 2P x_u x_v in x^T Q x
                    Q[u, v] += P
                    Q[v, u] += P

        # Penalties enforcing one facility per location:
        # P * (sum_i x_ij - 1)^2
        for j in range(n):
            vars_j = [self._idx(i, j) for i in range(n)]

            for u in vars_j:
                Q[u, u] += -P

            for a in range(len(vars_j)):
                for b in range(a + 1, len(vars_j)):
                    u = vars_j[a]
                    v = vars_j[b]
                    Q[u, v] += P
                    Q[v, u] += P

        self.flow = F
        self.distance = D
        self.linear_cost = C
        self.penalty = P
        self.Q = 0.5 * (Q + Q.T)
        self.constant = 2.0 * n * P

        var_names = [f"x_{i}_{j}" for i in range(n) for j in range(n)]
        self.mdl = {
            "type": "QUBO",
            "sense": "minimize",
            "qap_size": n,
            "n_total": self.n,
            "vars": [{"name": name, "type": "binary"} for name in var_names],
            "Q": self.Q,
            "constant": self.constant,
            "flow": self.flow,
            "distance": self.distance,
            "linear_cost": self.linear_cost,
            "penalty": self.penalty,
        }

        return self.mdl, self.Q

    def relax_problem(self):
        if self.mdl is None:
            raise ValueError("Call gen_problem() first.")

        relaxed = copy.deepcopy(self.mdl)
        for var in relaxed["vars"]:
            var["type"] = "continuous"
            var["lb"] = 0.0
            var["ub"] = 1.0
        self.relax_mdl = relaxed
        return relaxed

    def row_sums(self, x):
        """
        Sum across locations for each facility.
        Feasible assignments require all row sums to equal 1.
        """
        X = self._reshape_solution(x)
        return np.sum(X, axis=1)

    def col_sums(self, x):
        """
        Sum across facilities for each location.
        Feasible assignments require all column sums to equal 1.
        """
        X = self._reshape_solution(x)
        return np.sum(X, axis=0)

    def is_feasible(self, x):
        rs = self.row_sums(x)
        cs = self.col_sums(x)
        return bool(np.all(rs == 1) and np.all(cs == 1))

    def assignment_violations(self, x):
        """
        Return facility and location indices violating one-to-one assignment.
        """
        rs = self.row_sums(x)
        cs = self.col_sums(x)

        return {
            "facility_violations": [i for i in range(self.size) if rs[i] != 1],
            "location_violations": [j for j in range(self.size) if cs[j] != 1],
        }

    def decode_assignment_matrix(self, x):
        """
        Return the solution as an (n x n) assignment matrix.
        """
        return self._reshape_solution(x).copy()

    def decode_assignment(self, x):
        """
        Decode a feasible one-hot assignment into {facility: location}.
        Raises if a facility is not assigned to exactly one location.
        """
        X = self._reshape_solution(x)
        assignment = {}

        for i in range(self.size):
            active = np.flatnonzero(X[i])
            if len(active) != 1:
                raise ValueError(
                    f"Facility {i} does not have exactly one assigned location."
                )
            assignment[i] = int(active[0])

        return assignment

    def assignment_vector(self, x):
        """
        Return a length-n vector p where p[i] is the location assigned to facility i.
        """
        assignment = self.decode_assignment(x)
        return np.array([assignment[i] for i in range(self.size)], dtype=int)

    def qap_value(self, x):
        """
        Original QAP objective value without penalties:
            sum_{i,k} sum_{j,l} f_ik d_jl x_ij x_kl + sum_{i,j} c_ij x_ij
        """
        if self.flow is None or self.distance is None:
            raise ValueError("Problem data has not been initialized.")

        X = self._reshape_solution(x).astype(float)

        quad = 0.0
        for i in range(self.size):
            for k in range(self.size):
                for j in range(self.size):
                    for l in range(self.size):
                        quad += self.flow[i, k] * self.distance[j, l] * X[i, j] * X[k, l]

        lin = float(np.sum(self.linear_cost * X))
        return float(quad + lin)

    def penalty_value(self, x):
        """
        Total constraint-violation penalty in the reformulated model.
        """
        X = self._reshape_solution(x).astype(float)

        val = 0.0
        for i in range(self.size):
            val += (np.sum(X[i, :]) - 1.0) ** 2
        for j in range(self.size):
            val += (np.sum(X[:, j]) - 1.0) ** 2

        return float(self.penalty * val)

    def objective_value(self, x):
        """
        Full QUBO objective being minimized.
        """
        return self.evaluate_qubo(x)
    
