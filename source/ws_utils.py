import numpy as np
from qiskit.circuit import QuantumCircuit,ParameterVector
from source.tae_utils_v2 import TAE


class WarmStartTAE(TAE):
    
    def __init__(self, n, depth, type = "WS", cd: bool = False, GPU: bool = False, num_middle_points: int = 4, pre_sol = None, eps = 0.45, flag = None, *args, **kwargs):
        super().__init__(n, depth, type=type, cd=cd, GPU=GPU, num_middle_points=num_middle_points, flag = flag)
        self.pre_sol = pre_sol
        self.eps = eps
        #print(f"WarmStartTAE initialized with pre_sol={self.pre_sol} and eps={self.eps}")

    def circuitTAE(self):
        c_stars=[]
        for var in self.pre_sol:
            if var <= self.eps:
                c_stars.append(self.eps)     
            elif var >= 1-self.eps:    
                c_stars.append(1-self.eps)
            else:
                c_stars.append(var)
        thetas = [2 * np.arcsin(np.sqrt(c_star)) for c_star in c_stars]
        
        gammas = ParameterVector("gamma", self.depth)
        betas  = ParameterVector("beta", self.depth)
        
        if self.cd:
            alphas = ParameterVector("alpha", self.depth)

        circuit = QuantumCircuit(self.n, name="WSTAE")
        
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
            for idx, theta in enumerate(thetas):                              # Mixer Hamiltonian
                circuit.ry(theta, idx)
                circuit.rz(-2 * betas[k], idx)
                circuit.ry(-theta, idx)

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