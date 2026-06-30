import os, sys
import numpy as np
import math
import cmath
from source.tae_utils_v2 import TAE
from source.pauli import PauliEvolution
from collections import defaultdict
from scipy.optimize import differential_evolution
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as Estimator
from qiskit_aer.primitives import SamplerV2 as Sampler

sys.path.append(os.getenv("HOME")) 
from cunqa.qpu import get_QPUs, qraise, qdrop, run
from cunqa.circuit import CunqaCircuit
from cunqa.qjob import gather
from cunqa.qiskit_deps.transpiler import transpiler
from collections import Counter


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

class QPE_TAE(TAE):
    
    def __init__(self, n, depth, type = "QPE", cd: bool = False, GPU: bool = False, num_middle_points: int = 4, pre_sol = None, eps = 0.4, flag = None, ws: bool = False):
        super().__init__(n, depth, type=type, cd=cd, GPU=GPU, num_middle_points=num_middle_points, flag = flag)
        self.pre_sol = pre_sol
        self.eps = eps
        self.ws = ws
        self.phi = None
        self.solutions = None
        self.custom = None
        self.time = 1

    def circuitTAE_qiskit(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector
        import numpy as np

        gammas = ParameterVector("gamma", self.depth)
        betas = ParameterVector("beta", self.depth)

        qc = QuantumCircuit(self.n, name="tae_qiskit")

        def _parse_pauli_string(pauli_string):
            return [(q, p) for q, p in enumerate(pauli_string) if p != "I"]

        def _basis_to_z(q, pauli):
            if pauli == "X":
                qc.h(q)
            elif pauli == "Y":
                qc.sdg(q)
                qc.h(q)
            elif pauli == "Z":
                pass

        def _basis_from_z(q, pauli):
            if pauli == "X":
                qc.h(q)
            elif pauli == "Y":
                qc.h(q)
                qc.s(q)
            elif pauli == "Z":
                pass

        def _apply_pauli_evolution(pauli_string, angle):
            """
            Applies exp(-i angle/2 * P) for an arbitrary Pauli string P.
            """
            ops = _parse_pauli_string(pauli_string)

            if len(ops) == 0:
                return

            for q, pauli in ops:
                _basis_to_z(q, pauli)

            target, _ = ops[-1]

            for q, _ in ops[:-1]:
                qc.cx(q, target)

            qc.rz(angle, target)

            for q, _ in reversed(ops[:-1]):
                qc.cx(q, target)

            for q, pauli in reversed(ops):
                _basis_from_z(q, pauli)

        def _two_qubit_pauli_term(i, j, pauli):
            term = ["I"] * self.n
            term[i] = pauli
            term[j] = pauli
            return "".join(term)

        if self.ws == True:
            c_stars = []

            for var in self.pre_sol:
                if var <= self.eps:
                    c_stars.append(self.eps)
                elif var >= 1 - self.eps:
                    c_stars.append(1 - self.eps)
                else:
                    c_stars.append(var)

            thetas = [2 * np.arcsin(np.sqrt(c_star)) for c_star in c_stars]

        # -------------------------------------------------------------------------
        # Initial state
        # -------------------------------------------------------------------------
        hf_bitstring = getattr(self, "hf_bitstring", None)

        if hf_bitstring is not None:
            for i, bit in enumerate(hf_bitstring):
                if bit == "1":
                    qc.x(i)
                elif bit == "0":
                    pass
        else:
            for i in range(self.n):
                if self.ws == True:
                    qc.ry(thetas[i], i)
                else:
                    qc.h(i)

        weights = np.asarray(self.original_weights, dtype=float)
        mixer = getattr(self, "mixer", "rx")

        if mixer == "xy_spin":
            mixer_pairs = getattr(self, "mixer_pairs", [(0, 1), (2, 3)]) # change w/ problem 

        for k in range(self.depth):

            # ---------------------------------------------------------------------
            # Problem Hamiltonian
            # ---------------------------------------------------------------------
            for wk, term in zip(weights, self.terms):
                angle = -2 * float(wk) * gammas[k]
                _apply_pauli_evolution(term, angle)

            # ---------------------------------------------------------------------
            # Mixer Hamiltonian
            # ---------------------------------------------------------------------
            if mixer == "rx":
                for i in range(self.n):
                    if self.ws == True and hf_bitstring is None:
                        qc.ry(thetas[i], i)
                        qc.rx(2 * betas[k], i)
                        qc.ry(-thetas[i], i)
                    else:
                        qc.rx(2 * betas[k], i)

            elif mixer == "xy_spin":
                for i, j in mixer_pairs:
                    xx_term = _two_qubit_pauli_term(i, j, "X")
                    yy_term = _two_qubit_pauli_term(i, j, "Y")

                    _apply_pauli_evolution(xx_term, 2 * betas[k])
                    _apply_pauli_evolution(yy_term, 2 * betas[k])
        return qc

    def circuitTAE(self, gammas, betas): 
        
            circuits=[]
            for c in range(self.num_qpus): 
                circuits.append(CunqaCircuit(self.n + 1, self.n + 1, id= f"cc_{c}")) 
                power = 2**(self.num_qpus - 1 - c)
                if self.ws == True:
                    c_stars=[]
                    for var in self.pre_sol:
                        if var <= self.eps:
                            c_stars.append(self.eps)     
                        elif var >= 1-self.eps:    
                            c_stars.append(1-self.eps)
                        else:
                            c_stars.append(var)
                    thetas = [2 * np.arcsin(np.sqrt(c_star)) for c_star in c_stars]
                    
                # ------------------------------------------------------------------------------------- Start TAE + H(q0) QPE
                circuits[c].h(0)
                for i in range(1, self.n + 1):                                          
                    # ---------------------------------------------------------------------------------
                    if self.ws == True:                                                 # Initial State
                        circuits[c].ry(thetas[i-1], i)
                    else:
                        circuits[c].h(i)

                for k in range(self.depth):
                    w = np.asarray(self.weights, dtype=float)

                    # ---------------------------------------------------------------------------------
                    for wk, term in zip(w, self.terms):                           # Problem Hamiltonian
                        idx = [i for i, b in enumerate(term) if b > 0.5]

                        if len(idx) == 1:
                            q = idx[0]
                            circuits[c].rz(-2*wk*gammas[k], q + 1)

                        elif len(idx) == 2:
                            i, j = idx
                            circuits[c].cx(i + 1, j + 1)
                            circuits[c].rz(-2*wk*gammas[k], j + 1)
                            circuits[c].cx(i + 1, j + 1)

                    # --------------------------------------------------------------------------------- 
                    for i in range(self.n):                                         # Mixer Hamiltonian
                        if self.ws == True:
                            circuits[c].ry(thetas[i], i + 1)
                            circuits[c].rx(2 * betas[k], i + 1)
                            circuits[c].ry(-thetas[i], i + 1)
                        else:
                            circuits[c].rx(2 * betas[k], i + 1)
                # ------------------------------------------------------------------------------------- End TAE''' 
                      
                # ------------------------------------------------------------------------------------- Start Controlled Unitary
                                                      
                w = np.asarray(self.weights, dtype=float)
                # ---------------------------------------------------------------------------------
                for wk, term in zip(w, self.terms):                           # Problem Hamiltonian
                    idx = [i for i, b in enumerate(term) if b > 0.5]

                    if len(idx) == 1:
                        q = idx[0]
                        circuits[c].crz(-2*power*wk*self.time, 0, q + 1)

                    elif len(idx) == 2:
                        i, j = idx
                        circuits[c].cx( i + 1, j + 1)
                        circuits[c].crz(-2*power*wk*self.time, 0, j + 1)
                        circuits[c].cx( i + 1, j + 1)
                # ------------------------------------------------------------------------------------- End Controlled Unitary
                
                # ------------------------------------------------------------------------------------- Start Classical Recv
                for j in range(c):
                    param = -np.pi * 2**(-j - 1)
                    recv_id = c - j - 1
        
                    circuits[c].recv(0, sending_circuit = f"cc_{recv_id}")

                    # Gate conditioned by the received bit
                    with circuits[c].cif(0) as cgates:
                        cgates.rz(param, 0)
                # ------------------------------------------------------------------------------------- End Classical Recv
                
                # ------------------------------------------------------------------------------------- Start Classical Send
                circuits[c].h(0)
                circuits[c].measure(0, 0)
                for j in range(self.num_qpus - c - 1):
                    circuits[c].send(0, recving_circuit = f"cc_{c + j + 1}")
                circuits[c].measure(list(range(1, self.n+1)), list(range(1, self.n+1)))
                # ------------------------------------------------------------------------------------- End Classical Send
                            
            return circuits
        
    def circuitTAE_pauli(self, gammas, betas):

        circuits = []
        pauli_evo = PauliEvolution(n=self.n, data_offset=1)

        def _two_qubit_pauli_term(i, j, pauli):
            term = ["I"] * self.n
            term[i] = pauli
            term[j] = pauli
            return "".join(term)

        def _validate_bitstring(bitstring, name):
            if bitstring is None:
                return None

            if isinstance(bitstring, np.ndarray):
                bitstring = "".join(str(int(bit)) for bit in bitstring)

            elif isinstance(bitstring, list) or isinstance(bitstring, tuple):
                bitstring = "".join(str(int(bit)) for bit in bitstring)

            if len(bitstring) != self.n:
                raise ValueError(
                    f"{name} has length {len(bitstring)}, but expected {self.n}."
                )

            return bitstring

        # -------------------------------------------------------------------------
        # QPE-only diagnostic state.
        #
        # If self.qpe_input_bitstring is set, the circuit prepares this state and
        # skips the full TAE ansatz. This is equivalent to testing:
        #
        #     "What would QPE return if TAE had prepared this state perfectly?"
        #
        # Example:
        #     self.qpe_input_bitstring = "0101"
        # -------------------------------------------------------------------------
        qpe_input_bitstring = _validate_bitstring(
            getattr(self, "qpe_input_bitstring", None),
            "qpe_input_bitstring"
        )

        skip_tae_ansatz = qpe_input_bitstring is not None

        # -------------------------------------------------------------------------
        # Normal TAE initial state.
        #
        # This is only used when qpe_input_bitstring is not set.
        # -------------------------------------------------------------------------
        initial_bitstring = None

        if not skip_tae_ansatz:
            initial_bitstring = getattr(self, "optimal_bitstring", None)

            if initial_bitstring is None:
                initial_bitstring = getattr(self, "hf_bitstring", None)

            initial_bitstring = _validate_bitstring(
                initial_bitstring,
                "initial_bitstring"
            )

        mixer = getattr(self, "mixer", "rx")

        if mixer == "xy_spin":
            mixer_pairs = getattr(self, "mixer_pairs", [(0, 1), (2, 3)])

        w = np.asarray(self.weights, dtype=float)
        wo = np.asarray(self.original_weights, dtype=float)

        for c in range(self.num_qpus):

            circuits.append(CunqaCircuit(self.n + 1, self.n + 1, id=f"cc_{c}"))
            power = 2 ** (self.num_qpus - 1 - c)

            if self.ws == True and not skip_tae_ansatz:
                c_stars = []
                for var in self.pre_sol:
                    if var <= self.eps:
                        c_stars.append(self.eps)
                    elif var >= 1 - self.eps:
                        c_stars.append(1 - self.eps)
                    else:
                        c_stars.append(var)

                thetas = [2 * np.arcsin(np.sqrt(c_star))
                    for c_star in c_stars]

            # -------------------------------------------------------------------------------------
            # Start QPE ancilla
            # -------------------------------------------------------------------------------------

            circuits[c].h(0)

            # -------------------------------------------------------------------------------------
            # Prepare data-register input state
            # -------------------------------------------------------------------------------------

            if skip_tae_ansatz:
                if c == 0:
                    print(f"QPE-only diagnostic mode: skipping TAE ansatz and preparing "
                        f"qpe_input_bitstring={qpe_input_bitstring}",
                        flush=True)

                for i, bit in enumerate(qpe_input_bitstring):
                    if bit == "1":
                        circuits[c].x(i + 1)

            else:
                if initial_bitstring is not None:
                    if c == 0:
                        print(f"Using initial TAE bitstring: {initial_bitstring}",
                            flush=True)

                    for i, bit in enumerate(initial_bitstring):
                        if bit == "1":
                            circuits[c].x(i + 1)

                else:
                    for i in range(1, self.n + 1):
                        if self.ws == True:
                            circuits[c].ry(thetas[i - 1], i)
                        else:
                            circuits[c].h(i)

            # -------------------------------------------------------------------------------------
            # Optional TAE ansatz
            #
            # If qpe_input_bitstring is set, this whole block is skipped.
            # -------------------------------------------------------------------------------------

            if not skip_tae_ansatz:

                for k in range(self.depth):

                    # -------------------------------------------------------------------------
                    # Problem Hamiltonian
                    # -------------------------------------------------------------------------
                    for wk, term in zip(wo, self.terms):
                        angle = -2 * wk * gammas[k]

                        pauli_evo.apply(
                            circuits[c],
                            term,
                            angle
                        )

                    # -------------------------------------------------------------------------
                    # Mixer Hamiltonian
                    # -------------------------------------------------------------------------
                    if mixer == "rx":
                        for i in range(self.n):

                            if self.ws == True and initial_bitstring is None:
                                circuits[c].ry(thetas[i], i + 1)
                                circuits[c].rx(2 * betas[k], i + 1)
                                circuits[c].ry(-thetas[i], i + 1)

                            else:
                                circuits[c].rx(2 * betas[k], i + 1)

                    elif mixer == "xy_spin":
                        for i, j in mixer_pairs:
                            xx_term = _two_qubit_pauli_term(i, j, "X")
                            yy_term = _two_qubit_pauli_term(i, j, "Y")

                            pauli_evo.apply(
                                circuits[c],
                                xx_term,
                                2 * betas[k]
                            )

                            pauli_evo.apply(
                                circuits[c],
                                yy_term,
                                2 * betas[k]
                            )

            # -------------------------------------------------------------------------------------
            # Controlled unitary for QPE
            # -------------------------------------------------------------------------------------

            for _ in range(power):
                for wk, term in zip(w, self.terms):
                    angle = -2 * wk * self.time

                    pauli_evo.apply_controlled(
                        circuits[c],
                        term,
                        angle,
                        control=0)

            # -------------------------------------------------------------------------------------
            # Classical recv
            # -------------------------------------------------------------------------------------

            for j in range(c):

                param = -np.pi * 2 ** (-j - 1)
                recv_id = c - j - 1

                circuits[c].recv(0,
                    sending_circuit=f"cc_{recv_id}")

                with circuits[c].cif(0) as cgates:
                    cgates.rz(param, 0)

            # -------------------------------------------------------------------------------------
            # Classical send / measurements
            # -------------------------------------------------------------------------------------

            circuits[c].h(0)
            circuits[c].measure(0, 0)

            for j in range(self.num_qpus - c - 1):
                circuits[c].send(
                    0,
                    recving_circuit=f"cc_{c + j + 1}"
                )

            circuits[c].measure(
                list(range(1, self.n + 1)),
                list(range(1, self.n + 1))
            )

        return circuits
    
    def circuitTAE_noniter(self, bits):
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector
        import numpy as np

        gammas = ParameterVector("gamma", self.depth)
        betas = ParameterVector("beta", self.depth)

        qc = QuantumCircuit(self.n + 1, name="tae_qiskit")

        def _parse_pauli_string(pauli_string):
            return [(q, p) for q, p in enumerate(pauli_string) if p != "I"]

        def _basis_to_z(q, pauli):
            if pauli == "X":
                qc.h(q)
            elif pauli == "Y":
                qc.sdg(q)
                qc.h(q)
            elif pauli == "Z":
                pass

        def _basis_from_z(q, pauli):
            if pauli == "X":
                qc.h(q)
            elif pauli == "Y":
                qc.h(q)
                qc.s(q)
            elif pauli == "Z":
                pass
                
        def _apply_pauli_evolution(pauli_string, angle):
            """
            Applies exp(-i angle/2 * P) 
            """
            ops = _parse_pauli_string(pauli_string)
            
            if len(ops) == 0:
                return
            
            # Rotate Pauli basis into Z basis.
            for q, pauli in ops:
                _basis_to_z(q + 1, pauli)

            # Use last active qubit as parity target.
            target, _ = ops[-1]
            target = target + 1

            # Compute parity onto target.
            for q, _ in ops[:-1]:
                qc.cx(q + 1, target)

            # Apply Z-parity rotation.
            qc.rz(angle, target)

            # Uncompute parity.
            for q, _ in reversed(ops[:-1]):
                qc.cx(q + 1, target)

            # Undo basis rotations.
            for q, pauli in reversed(ops):
                _basis_from_z(q + 1, pauli)

        def _apply_controlled_pauli_evolution(pauli_string, angle, control=0):
            """
            Applies controlled-exp(-i angle/2 * P) for an arbitrary Pauli string P.
            """
            ops = _parse_pauli_string(pauli_string)
            
            if len(ops) == 0:
                qc.p(-angle / 2, control)
                return
            
            # Rotate Pauli basis into Z basis.
            for q, pauli in ops:
                _basis_to_z(q + 1, pauli)

            # Use last active qubit as parity target.
            target, _ = ops[-1]
            target = target + 1

            # Compute parity onto target.
            for q, _ in ops[:-1]:
                qc.cx(q + 1, target)

            # Controlled Z-parity rotation.
            qc.crz(angle, control, target)

            # Uncompute parity.
            for q, _ in reversed(ops[:-1]):
                qc.cx(q + 1, target)

            # Undo basis rotations.
            for q, pauli in reversed(ops):
                _basis_from_z(q + 1, pauli)

        def _two_qubit_pauli_term(i, j, pauli):
            term = ["I"] * self.n
            term[i] = pauli
            term[j] = pauli
            return "".join(term)
        
        def _feedback_angle_from_bits(bits):
            """
            Computes the IQPE feedback angle

                omega = -2*pi*(0.0 b1 b2 ... br)

            for a fixed classical bitstring bits = "b1b2...br".

            Therefore:
                b1 contributes -pi/2
                b2 contributes -pi/4
                b3 contributes -pi/8
                ...
            """
            omega = 0.0

            for j, bit in enumerate(bits):
                if bit == "1":
                    omega += -np.pi * 2 ** (-j - 1)

            return omega

        if self.ws == True:
            c_stars = []

            for var in self.pre_sol:
                if var <= self.eps:
                    c_stars.append(self.eps)
                elif var >= 1 - self.eps:
                    c_stars.append(1 - self.eps)
                else:
                    c_stars.append(var)

            thetas = [2 * np.arcsin(np.sqrt(c_star)) for c_star in c_stars]

        # -------------------------------------------------------------------------
        # Initial state
        # -------------------------------------------------------------------------
        hf_bitstring = getattr(self, "hf_bitstring", None)
        w = np.asarray(self.weights, dtype=float)
        wo = np.asarray(self.original_weights, dtype=float)

        if hf_bitstring is not None:
            for i, bit in enumerate(hf_bitstring):
                if bit == "1":
                    qc.x(i + 1)
                elif bit == "0":
                    pass
        else:
            for i in range(self.n):
                if self.ws == True:
                    qc.ry(thetas[i], i + 1)
                else:
                    qc.h(i + 1)

        mixer = getattr(self, "mixer", "rx")


        if mixer == "xy_spin":
            mixer_pairs = getattr(self, "mixer_pairs", [(0, 1), (2, 3)]) # change w/ problem 


        # TAE ---------------------------------------------------------------------------
        for k in range(self.depth):

            # ---------------------------------------------------------------------
            # Problem Hamiltonian
            # ---------------------------------------------------------------------
            for wk, term in zip(wo, self.terms):
                angle = -2 * float(wk) * gammas[k]
                _apply_pauli_evolution(term, angle)

            # ---------------------------------------------------------------------
            # Mixer Hamiltonian
            # ---------------------------------------------------------------------
            if mixer == "rx":
                for i in range(self.n):
                    if self.ws == True and hf_bitstring is None:
                        qc.ry(thetas[i], i + 1)
                        qc.rx(2 * betas[k], i + 1)
                        qc.ry(-thetas[i], i + 1)
                    else:
                        qc.rx(2 * betas[k], i + 1)

            elif mixer == "xy_spin":
                for i, j in mixer_pairs:
                    xx_term = _two_qubit_pauli_term(i, j, "X")
                    yy_term = _two_qubit_pauli_term(i, j, "Y")

                    _apply_pauli_evolution(xx_term, 2 * betas[k])
                    _apply_pauli_evolution(yy_term, 2 * betas[k])
                   
        # QPE --------------------------------------------------------------------------- 
        qc.h(0)
        power = 2 ** len(bits)

        for _ in range(power):
            for wk, term in zip(w, self.terms):
                angle = -2 * float(wk) * self.time

                _apply_controlled_pauli_evolution(
                    term,
                    angle,
                    control=0
                )

        # Rotation w/ previous bits
        feedback_angle = _feedback_angle_from_bits(bits)
        qc.rz(feedback_angle, 0)
        qc.h(0)
        
        qc.measure_all()
        return qc

    def solve_problem(self, shots, threads, **kwargs):
        m=self.num_middle_points
        self.t = kwargs.get("trotter_given", None)
        self.x = kwargs.get("x_given", None)
        self.y = kwargs.get("y_given", None)
        aer_threads = kwargs.get("aer_threads", None)
        print("Number of total threads", aer_threads, flush = True)
        self.num_qpus = kwargs.get("num_qpus", None)
        print("Number of QPUs", self.num_qpus, flush = True)
        self.shots = shots
        print("Number of shots", self.shots, flush = True)
        self.custom = kwargs.get("custom_problem", False)
        if self.custom:
            self.weights = kwargs.get("custom_weights", None)
            self.original_weights = kwargs.get("custom_weights", None)
            self.terms = kwargs.get("custom_terms", None)
        
        original_weights = np.asarray(self.original_weights, dtype=float).copy()

        self.ground_energy_original = self._ground_energy_from_terms(
            original_weights,
            self.terms,
        )

        print("Exact ground-state energy before normalization:", self.ground_energy_original, flush=True)

        S = self.norm_ham()

        self.ground_energy_normalized = self._ground_energy_from_terms(
            self.weights,
            self.terms,
        )

        print("Normalization factor S:", S, flush=True)
        print("Exact ground-state energy after normalization:", self.ground_energy_normalized, flush=True)
        print(
            "Recovered original exact energy from normalized:",
            self.ground_energy_normalized * S,
            flush=True,
        )
        opt = self.x is None and self.y is None and self.t is None
        
        if opt:
            self.obs = self.build_observable()
            best_theta, self.energy = self._differential(shots, aer_threads = aer_threads)
            self.t = float(best_theta[0])
            self.x = list(best_theta[1:1+m])
            self.y = list(best_theta[1+m:1+2*m])
            print("X:",self.x)
            print("Y:",self.y)
            print("Trotter step size:", self.t)
            print("Norm. Energy from opt:", self.energy)
            print("Energy from opt:", self.energy * S)
            gamma, beta, _ , _ = self._spline_gen(self.x, self.y, self.t)  
            
            if self.flag == "CUNQA":
                print("Start CUNQA Run", flush = True)
                counts_list, total_counts = self._run_cunqa(aer_threads, gamma, beta)
                
                state_counts = self._remove_phase_bit_from_counts(total_counts, phase_bit_pos=-1)
                self.solutions = self._get_state(counts_list, top_k=10)
                phi_rev, phi = self._get_phi(counts_list)
                energy = self._phi_to_energy(phi_rev) 
                print("Energy from Phi reversed", energy * S, flush = True)
                print("Energy from Phi", self._phi_to_energy(phi) * S, flush = True)
                if self.custom:
                    self.energy = energy * S
                else:
                    self.energy = self._counts_to_expval(state_counts)
                
                state_probs = defaultdict(float)
                total_probability_mass = 0.0
                for counts in counts_list:
                    total_shots = sum(counts.values())
                    for measured_string, count in counts.items():
                        state = measured_string[:-1] 
                        probability = count / total_shots
                        state_probs[state] += probability
                        total_probability_mass += probability
                for state in state_probs:
                    state_probs[state] /= len(counts_list)
                self.dist = state_probs
                self.x_prob = max(state_probs, key=state_probs.get) 
                return self.energy, S
            else:
                print("QISKIT execution", flush = True)
                self._set_backend(shots, aer_threads)
                params = self._build_param_map(gamma, beta, alpha = None)
                bits=""
                all_iteration_distributions = []
                all_phase_distributions = []
                for i in range(self.num_qpus):
                    circuit = self.circuitTAE_noniter(bits)
                    circuit = circuit.assign_parameters(params)     
                    circuit = transpile(circuit, self._backend)
                    job = self._sampler.run([circuit], shots=int(shots))
                    result = job.result()[0]
                    counts_bin = result.data.meas.get_counts()
                    total_shots = sum(counts_bin.values())
                    distribution_bin = {}
                    for bitstring, count in counts_bin.items():
                        clean_bitstring = bitstring.replace(" ", "")
                        distribution_bin[clean_bitstring] = count / total_shots

                    all_iteration_distributions.append(distribution_bin)
                   
                    phase_counts = Counter()

                    for bitstring, count in counts_bin.items():
                        clean_bitstring = bitstring.replace(" ", "")
                        phase_bit = clean_bitstring[-1]
                        phase_counts[phase_bit] += count

                    p0 = phase_counts.get("0", 0) / total_shots
                    p1 = phase_counts.get("1", 0) / total_shots

                    phase_distribution = {
                        "0": p0,
                        "1": p1,
                    }

                    all_phase_distributions.append(phase_distribution)
                            
                    # ---------------------------------------------------------------------
                    # Select the most likely phase bit.
                    # ---------------------------------------------------------------------
                    if p1 > p0:
                        selected_phase_bit = "1"
                    else:
                        selected_phase_bit = "0"

                    # ---------------------------------------------------------------------
                    # Update bits for the next IQPE iteration.
                    # ---------------------------------------------------------------------
                    previous_bits = bits
                    bits = selected_phase_bit + bits

                    # ---------------------------------------------------------------------
                    # Print diagnostics.
                    # ---------------------------------------------------------------------
                    print("", flush=True)
                    print(f"IQPE iteration {i}", flush=True)
                    print(f"Input feedback bits      : {previous_bits}", flush=True)
                    print(f"Selected phase bit       : {selected_phase_bit}", flush=True)
                    print(f"P(0)                     : {p0:.8f}", flush=True)
                    print(f"P(1)                     : {p1:.8f}", flush=True)
                    print(f"Phase-bit margin         : {abs(p1 - p0):.8f}", flush=True)

                    print("Measured bitstring distribution:", flush=True)

                    for bitstring, probability in sorted(
                        distribution_bin.items(),
                        key=lambda item: item[1],
                        reverse=True
                    ):
                        print(
                            f"  bitstring={bitstring} prob={probability:.8f}",
                            flush=True
                        )
                # -------------------------------------------------------------------------
                # Final phase reconstruction.
                # -------------------------------------------------------------------------
                binary_string = bits

                estimated_phi = int(binary_string, 2) / (2 ** len(binary_string))
                estimated_phi_rev = int(binary_string[::-1], 2) / (2 ** len(binary_string))

                self.phi = estimated_phi_rev

                print("", flush=True)
                print("Final non-CUNQA IQPE result", flush=True)
                print("Binary string          :", binary_string, flush=True)
                print("Reversed binary string :", binary_string[::-1], flush=True)
                print("Estimated phi          :", estimated_phi, flush=True)
                print("Estimated phi reversed :", estimated_phi_rev, flush=True)

                energy_from_phi = self._phi_to_energy(estimated_phi)
                energy_from_phi_rev = self._phi_to_energy(estimated_phi_rev)

                print("Energy from phi          :", energy_from_phi * S, flush=True)
                print("Energy from phi reversed :", energy_from_phi_rev * S, flush=True)

                # -------------------------------------------------------------------------
                # Keep the same convention as your CUNQA branch:
                # use phi_rev for the final energy.
                # -------------------------------------------------------------------------
                self.energy = energy_from_phi_rev * S

                # -------------------------------------------------------------------------
                # Store final data-register distribution from the last iteration.
                #
                # Remove the phase bit, i.e. the rightmost bit.
                # -------------------------------------------------------------------------
                final_data_distribution = defaultdict(float)

                final_distribution_bin = all_iteration_distributions[-1]

                for measured_bitstring, probability in final_distribution_bin.items():
                    data_bitstring = measured_bitstring[:-1]
                    final_data_distribution[data_bitstring] += probability

                self.dist = dict(final_data_distribution)
                self.x_prob = max(self.dist, key=self.dist.get)

                self.solutions = sorted(
                    self.dist.items(),
                    key=lambda item: item[1],
                    reverse=True
                )[:10]

                print("Top data-register states from final iteration:", flush=True)

                for rank, (state, probability) in enumerate(self.solutions, start=1):
                    print(
                        f"[{rank:02d}] bitstring={state} prob={probability:.8f}",
                        flush=True
                    )

                return self.energy, S
     
        else:
            gamma, beta, _ , _ = self._spline_gen(self.x, self.y, self.t)           
            if self.flag=="CUNQA":
                print("Start CUNQA Run", flush = True)
                counts_list, total_counts = self._run_cunqa(aer_threads, gamma, beta)
                
                state_counts = self._remove_phase_bit_from_counts(total_counts, phase_bit_pos=-1)
                self.solutions = self._get_state(counts_list, top_k=10)
                phi_rev, phi = self._get_phi(counts_list)
                energy = self._phi_to_energy(phi_rev) 
                print("Energy from Phi reversed", energy * S, flush = True)
                print("Energy from Phi", self._phi_to_energy(phi) * S, flush = True)
                if self.custom:
                    self.energy = energy * S
                else:
                    self.energy = self._counts_to_expval(state_counts)
                    print("Energy from Phi reversed (QUBO)", self.energy, flush = True)
                
                state_probs = defaultdict(float)
                total_probability_mass = 0.0
                for counts in counts_list:
                    total_shots = sum(counts.values())
                    for measured_string, count in counts.items():
                        state = measured_string[:-1] 
                        probability = count / total_shots
                        state_probs[state] += probability
                        total_probability_mass += probability
                for state in state_probs:
                    state_probs[state] /= len(counts_list)
                self.dist = state_probs
                self.x_prob = max(state_probs, key=state_probs.get) 
                
                return self.energy, S
            else:
                print("QISKIT execution", flush = True)
                self._set_backend(shots, aer_threads)
                params = self._build_param_map(gamma, beta, alpha = None)
                bits=""
                all_iteration_distributions = []
                all_phase_distributions = []
                for i in range(self.num_qpus):
                    circuit = self.circuitTAE_noniter(bits)
                    circuit = circuit.assign_parameters(params)     
                    circuit = transpile(circuit, self._backend)
                    job = self._sampler.run([circuit], shots=int(shots))
                    result = job.result()[0]
                    counts_bin = result.data.meas.get_counts()
                    total_shots = sum(counts_bin.values())
                    distribution_bin = {}
                    for bitstring, count in counts_bin.items():
                        clean_bitstring = bitstring.replace(" ", "")
                        distribution_bin[clean_bitstring] = count / total_shots

                    all_iteration_distributions.append(distribution_bin)
                   
                    phase_counts = Counter()

                    for bitstring, count in counts_bin.items():
                        clean_bitstring = bitstring.replace(" ", "")
                        phase_bit = clean_bitstring[-1]
                        phase_counts[phase_bit] += count

                    p0 = phase_counts.get("0", 0) / total_shots
                    p1 = phase_counts.get("1", 0) / total_shots

                    phase_distribution = {
                        "0": p0,
                        "1": p1,
                    }

                    all_phase_distributions.append(phase_distribution)
                            
                    # ---------------------------------------------------------------------
                    # Select the most likely phase bit.
                    # ---------------------------------------------------------------------
                    if p1 > p0:
                        selected_phase_bit = "1"
                    else:
                        selected_phase_bit = "0"


                    # ---------------------------------------------------------------------
                    # Update bits for the next IQPE iteration.
                    # ---------------------------------------------------------------------
                    previous_bits = bits
                    bits = selected_phase_bit + bits

                    # ---------------------------------------------------------------------
                    # Print diagnostics.
                    # ---------------------------------------------------------------------
                    print("", flush=True)
                    print(f"IQPE iteration {i}", flush=True)
                    print(f"Input feedback bits      : {previous_bits}", flush=True)
                    print(f"Selected phase bit       : {selected_phase_bit}", flush=True)
                    print(f"P(0)                     : {p0:.8f}", flush=True)
                    print(f"P(1)                     : {p1:.8f}", flush=True)
                    print(f"Phase-bit margin         : {abs(p1 - p0):.8f}", flush=True)

                    print("Measured bitstring distribution:", flush=True)

                    for bitstring, probability in sorted(
                        distribution_bin.items(),
                        key=lambda item: item[1],
                        reverse=True
                    ):
                        print(
                            f"  bitstring={bitstring} prob={probability:.8f}",
                            flush=True
                        )
                # -------------------------------------------------------------------------
                # Final phase reconstruction.
                # -------------------------------------------------------------------------
                binary_string = bits

                estimated_phi = int(binary_string, 2) / (2 ** len(binary_string))
                estimated_phi_rev = int(binary_string[::-1], 2) / (2 ** len(binary_string))

                self.phi = estimated_phi_rev

                print("", flush=True)
                print("Final non-CUNQA IQPE result", flush=True)
                print("Binary string          :", binary_string, flush=True)
                print("Reversed binary string :", binary_string[::-1], flush=True)
                print("Estimated phi          :", estimated_phi, flush=True)
                print("Estimated phi reversed :", estimated_phi_rev, flush=True)

                energy_from_phi = self._phi_to_energy(estimated_phi)
                energy_from_phi_rev = self._phi_to_energy(estimated_phi_rev)

                print("Energy from phi          :", energy_from_phi * S, flush=True)
                print("Energy from phi reversed :", energy_from_phi_rev * S, flush=True)

                # -------------------------------------------------------------------------
                # Keep the same convention as your CUNQA branch:
                # use phi_rev for the final energy.
                # -------------------------------------------------------------------------
                self.energy = energy_from_phi_rev * S

                # -------------------------------------------------------------------------
                # Store final data-register distribution from the last iteration.
                #
                # Remove the phase bit, i.e. the rightmost bit.
                # -------------------------------------------------------------------------
                final_data_distribution = defaultdict(float)

                final_distribution_bin = all_iteration_distributions[-1]

                for measured_bitstring, probability in final_distribution_bin.items():
                    data_bitstring = measured_bitstring[:-1]
                    final_data_distribution[data_bitstring] += probability

                self.dist = dict(final_data_distribution)
                self.x_prob = max(self.dist, key=self.dist.get)

                self.solutions = sorted(
                    self.dist.items(),
                    key=lambda item: item[1],
                    reverse=True
                )[:10]

                print("Top data-register states from final iteration:", flush=True)

                for rank, (state, probability) in enumerate(self.solutions, start=1):
                    print(
                        f"[{rank:02d}] bitstring={state} prob={probability:.8f}",
                        flush=True
                    )

                return self.energy, S   
                     
    def _run_cunqa(self, threads, gamma, beta):
        if self.custom:
            print("Solving 2-local Hamiltonian.")
            circuits = self.circuitTAE_pauli(gamma, beta)
        else:
            print("Solving QUBO.")
            circuits = self.circuitTAE(gamma, beta)
        
        self.family = qraise(self.num_qpus, "4:00:00", simulator="Aer", classical_comm=True, co_located =  True, cores=(threads) // self.num_qpus, n_nodes= math.ceil(threads / 64)) # , classical_comm=True 
        self.qpus = get_QPUs(co_located = True, family = self.family) 
           
        distr_jobs = run(circuits, self.qpus, shots=self.shots)
        print("Distributed Jobs Done", flush = True)
        result_list = gather(distr_jobs)
        print("Distributed Jobs Gathered", flush = True)
        counts_list = []
        total_counts = Counter()
        for result in result_list:
            counts = result.counts
            counts_list.append(counts)
            total_counts.update(counts)
        print("Run CUNQA Done", flush = True)
        qdrop(self.family)
        return counts_list, total_counts

    def _get_state(self, counts_list, top_k=10):
        state_probs = defaultdict(float)

        for counts in counts_list:
            stripped_counts = self._remove_phase_bit_from_counts(counts, phase_bit_pos=-1)
            total_shots = sum(stripped_counts.values())

            for state, count in stripped_counts.items():
                state_probs[state] += count / total_shots

        for state in state_probs:
            state_probs[state] /= len(counts_list)

        return sorted(
            state_probs.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
    def _get_phi(self, counts_list, top_k_states=4, conditional_on_top_state=False):
        """
        Estimate the QPE phase in two ways:

        1. Marginal phase estimate:
        Uses all shots and marginalizes over the data-register states.

        2. Optional conditional phase estimate:
        For each QPU, finds the most sampled data-register bitstring after
        removing the phase qubit, then estimates the phase bit using only
        shots where the data-register state equals that bitstring.

        This is useful to diagnose whether phase-bit ambiguity is caused by
        several data-register states/eigencomponents overlapping.
        """
        binary_string = ""
        conditional_binary_string = ""

        margins = []
        conditional_margins = []

        for qpu_id, counts in enumerate(counts_list):
            phase_counts = Counter()

            # ---------------------------------------------------------------------
            # Marginal phase-bit estimate over all measured data states
            # ---------------------------------------------------------------------
            for bitstring, count in counts.items():
                bitstring = bitstring.replace(" ", "")

                phase_bit = bitstring[-1]
                phase_counts[phase_bit] += count

            bit = max(phase_counts, key=phase_counts.get)
            binary_string += bit

            total = sum(phase_counts.values())
            p0 = phase_counts.get("0", 0) / total
            p1 = phase_counts.get("1", 0) / total

            margin = abs(p1 - p0)
            margins.append(margin)

            print(
                f"QPU {qpu_id}: phase_counts={dict(phase_counts)}, "
                f"P(0)={p0:.6f}, P(1)={p1:.6f}, "
                f"margin={margin:.6f}, selected={bit}",
                flush=True
            )

            # ---------------------------------------------------------------------
            # Top sampled data-register states for this QPU, without phase qubit
            # ---------------------------------------------------------------------
            stripped_counts = self._remove_phase_bit_from_counts(
                counts,
                phase_bit_pos=-1
            )

            total_state_shots = sum(stripped_counts.values())

            top_states = sorted(
                stripped_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )[:top_k_states]

            print("TOP SAMPLED STATES FOR THIS QPU", flush=True)

            for rank, (state, state_count) in enumerate(top_states, start=1):
                prob = state_count / total_state_shots

                print(
                    f"[{rank:02d}] bitstring={state} prob={prob:.8f}",
                    flush=True
                )

            # ---------------------------------------------------------------------
            # Conditional phase estimate on the most likely data-register state
            # ---------------------------------------------------------------------
            if conditional_on_top_state and len(top_states) > 0:
                dominant_state = top_states[0][0]
                conditional_phase_counts = Counter()

                for bitstring, count in counts.items():
                    bitstring = bitstring.replace(" ", "")

                    state = bitstring[:-1]
                    phase_bit = bitstring[-1]

                    if state == dominant_state:
                        conditional_phase_counts[phase_bit] += count

                conditional_total = sum(conditional_phase_counts.values())

                if conditional_total > 0:
                    conditional_bit = max(
                        conditional_phase_counts,
                        key=conditional_phase_counts.get
                    )

                    conditional_binary_string += conditional_bit

                    conditional_p0 = (
                        conditional_phase_counts.get("0", 0)
                        / conditional_total
                    )
                    conditional_p1 = (
                        conditional_phase_counts.get("1", 0)
                        / conditional_total
                    )

                    conditional_margin = abs(conditional_p1 - conditional_p0)
                    conditional_margins.append(conditional_margin)

                    print(
                        f"CONDITIONAL PHASE ON TOP STATE: "
                        f"bitstring={dominant_state}, "
                        f"shots={conditional_total}, "
                        f"phase_counts={dict(conditional_phase_counts)}, "
                        f"P(0)={conditional_p0:.6f}, "
                        f"P(1)={conditional_p1:.6f}, "
                        f"margin={conditional_margin:.6f}, "
                        f"selected={conditional_bit}",
                        flush=True
                    )

                else:
                    print(
                        f"CONDITIONAL PHASE ON TOP STATE: "
                        f"bitstring={dominant_state}, no shots found.",
                        flush=True
                    )

        avg_margin = np.mean(margins)
        min_margin = np.min(margins)

        print("Average phase-bit margin", avg_margin, flush=True)
        print("Worst phase-bit margin", min_margin, flush=True)
        print("Binary string", binary_string, flush=True)
        print("Reversed binary string", binary_string[::-1], flush=True)

        estimated_phi = int(binary_string, 2) / (2 ** len(binary_string))
        estimated_phi_rev = int(binary_string[::-1], 2) / (2 ** len(binary_string))

        print("Estimated phi", estimated_phi, flush=True)
        print("Estimated phi reversed", estimated_phi_rev, flush=True)

        eigenvalue = cmath.exp(2 * np.pi * 1j * estimated_phi)
        eigenvalue_rev = cmath.exp(2 * np.pi * 1j * estimated_phi_rev)

        print("Eigenvalue", eigenvalue, flush=True)
        print("Eigenvalue reversed", eigenvalue_rev, flush=True)

        if conditional_on_top_state and len(conditional_binary_string) == len(counts_list):
            conditional_avg_margin = np.mean(conditional_margins)
            conditional_min_margin = np.min(conditional_margins)

            conditional_phi = (
                int(conditional_binary_string, 2)
                / (2 ** len(conditional_binary_string))
            )
            conditional_phi_rev = (
                int(conditional_binary_string[::-1], 2)
                / (2 ** len(conditional_binary_string))
            )

            print(
                "Conditional average phase-bit margin",
                conditional_avg_margin,
                flush=True
            )
            print(
                "Conditional worst phase-bit margin",
                conditional_min_margin,
                flush=True
            )
            print(
                "Conditional binary string",
                conditional_binary_string,
                flush=True
            )
            print(
                "Conditional reversed binary string",
                conditional_binary_string[::-1],
                flush=True
            )
            print(
                "Conditional estimated phi",
                conditional_phi,
                flush=True
            )
            print(
                "Conditional estimated phi reversed",
                conditional_phi_rev,
                flush=True
            )
            print(
                "Conditional energy from phi reversed",
                self._phi_to_energy(conditional_phi_rev),
                flush=True
            )
            print(
                "Conditional energy from phi",
                self._phi_to_energy(conditional_phi),
                flush=True
            )

        return estimated_phi_rev, estimated_phi
            
    def _remove_phase_bit_from_counts(self, counts, phase_bit_pos=-1):
        """
        Remove the phase bit q0 from count bitstrings and merge counts.

        By default, phase_bit_pos=-1 assumes q0/c0 is the rightmost bit
        in Qiskit-style count strings: c_n ... c_1 c_0.
        """
        stripped_counts = Counter()

        for bitstring, count in counts.items():
            bitstring = bitstring.replace(" ", "")  # safe if registers introduce spaces

            if phase_bit_pos < 0:
                phase_bit_pos = len(bitstring) + phase_bit_pos

            state = bitstring[:phase_bit_pos] + bitstring[phase_bit_pos + 1:]
            stripped_counts[state] += count

        return stripped_counts
                
    def _phi_to_energy(self, phi):
        """
        Convert QPE phase phi to Hamiltonian energy.
        """
        theta = 2 * np.pi * phi  # angle in [0, 2π)
        
        if theta > np.pi:
            theta -= 2 * np.pi
 
        return theta / self.time
        
    def norm_ham(self):
        """
        Normalize Hamiltonian weights using

            S = sum_k |w_k| * t / pi
            w_k -> w_k / S
            
        """
        weights = np.asarray(self.weights, dtype=float)
        abs_weight_sum = np.sum(np.abs(weights))
        S = abs_weight_sum * self.time / (0.9*np.pi)
        self.weights = weights / S
        return S
    
    def build_observable(self):
        from qiskit.quantum_info import SparsePauliOp

        if self.weights is None or self.terms is None:
            raise ValueError("self.weights and self.terms must be set before building observable.")

        weights = np.asarray(self.original_weights, dtype=float)

        if len(weights) != len(self.terms):
            raise ValueError(
                f"weights and terms must have same length, got "
                f"{len(weights)} weights and {len(self.terms)} terms."
            )

        pauli_terms = []

        for weight, term in zip(weights, self.terms):
            if isinstance(term, str):
                pauli_string = term
            else:
                raise TypeError(
                    "For Pauli Hamiltonians, self.terms must contain Pauli strings "
                    "such as 'XIIII', 'ZZIII', 'IXYII', etc."
                )

            if len(pauli_string) != self.n:
                raise ValueError(
                    f"Pauli string {pauli_string} has length {len(pauli_string)}, "
                    f"but expected {self.n}."
                )

            pauli_terms.append((pauli_string, float(weight)))

        self.observable = SparsePauliOp.from_list(pauli_terms).simplify()

        return self.observable
        
    def _differential(self, shots, aer_threads):
        m = self.num_middle_points
        bounds = [(0.0, 1.0)] * (1 + 2*m)
        self._set_backend(shots, aer_threads)
        res = differential_evolution(
                    self.cost_function,
                    bounds=bounds,
                    strategy = "best1bin",
                    maxiter=100,
                    tol=1e-5,
                    disp=True,
                    popsize=50,
                    mutation=0.7,
                    recombination=0.7,
                    polish=False,
                    updating="immediate",
                    callback=self._generation_print
                    )
        return res.x, float(res.fun)
      
    def _differential_two_stage(self, shots, aer_threads):
        m = self.num_middle_points
        bounds = [(0.0, 1.0)] * (1 + 2*m)

        self._set_backend(shots, aer_threads)

        print("Starting differential evolution: Stage 1 global search", flush=True)

        res1 = differential_evolution(
            self.cost_function,
            bounds=bounds,
            strategy="rand1bin",
            maxiter=60,
            tol=1e-4,
            disp=True,
            popsize=30,
            mutation=(0.5, 1.0),
            recombination=0.7,
            polish=False,
            updating="immediate",
            callback=self._generation_print
        )

        print("Stage 1 finished", flush=True)
        print("Stage 1 best theta:", res1.x, flush=True)
        print("Stage 1 best cost:", float(res1.fun), flush=True)

        best = np.asarray(res1.x, dtype=float)

        t_radius = 0.15
        xy_radius = 0.20

        stage2_bounds = []

        t0 = float(best[0])
        stage2_bounds.append((
            max(0.0, t0 - t_radius),
            min(1.0, t0 + t_radius)
        ))

        for value in best[1:]:
            value = float(value)
            stage2_bounds.append((
                max(0.0, value - xy_radius),
                min(1.0, value + xy_radius)
            ))

        print("Starting differential evolution: Stage 2 local refinement", flush=True)

        res2 = differential_evolution(
            self.cost_function,
            bounds=stage2_bounds,
            strategy="best1bin",
            maxiter=60,
            tol=1e-5,
            disp=True,
            popsize=20,
            mutation=(0.3, 0.7),
            recombination=0.8,
            polish=False,
            updating="immediate",
            callback=self._generation_print
        )

        print("Stage 2 finished", flush=True)
        print("Stage 2 best theta:", res2.x, flush=True)
        print("Stage 2 best cost:", float(res2.fun), flush=True)

        if float(res2.fun) < float(res1.fun):
            return res2.x, float(res2.fun)

        return res1.x, float(res1.fun)
     
    def _differential_separate_trotter(self, shots, aer_threads):
        m = self.num_middle_points

        self._set_backend(shots, aer_threads)

        trotter_grid = [
            0.01,
            0.025,
            0.05,
            0.075,
            0.10,
            0.15,
            0.20,
            0.35,
            0.50,
            0.75,
            1.00,
        ]

        xy_bounds = [(0.0, 1.0)] * (2*m)

        best_t = None
        best_xy = None
        best_cost = np.inf

        print("Starting separate Trotter optimization", flush=True)

        for fixed_t in trotter_grid:
            fixed_t = float(fixed_t)

            print("Optimizing control points for fixed Trotter step:", fixed_t, flush=True)

            def cost_xy_only(xy):
                theta = np.asarray([fixed_t] + list(xy), dtype=float)
                return self.cost_function(theta)

            res_xy = differential_evolution(
                cost_xy_only,
                bounds=xy_bounds,
                strategy="rand1bin",
                maxiter=50,
                tol=1e-4,
                disp=True,
                popsize=25,
                mutation=(0.5, 1.0),
                recombination=0.7,
                polish=False,
                updating="immediate"
            )

            print("Fixed Trotter step:", fixed_t, flush=True)
            print("Best cost for this Trotter step:", float(res_xy.fun), flush=True)
            print("Best xy:", res_xy.x, flush=True)

            if float(res_xy.fun) < best_cost:
                best_cost = float(res_xy.fun)
                best_t = fixed_t
                best_xy = np.asarray(res_xy.x, dtype=float)

        print("Best grid Trotter step:", best_t, flush=True)
        print("Best grid cost:", best_cost, flush=True)

        t_min = max(0.0, best_t - 0.15)
        t_max = min(1.0, best_t + 0.15)

        if t_min == t_max:
            t_min = max(0.0, best_t - 0.05)
            t_max = min(1.0, best_t + 0.05)

        print("Refining only Trotter step", flush=True)
        print("Trotter refinement bounds:", (t_min, t_max), flush=True)

        def cost_t_only(t_array):
            t = float(t_array[0])
            theta = np.asarray([t] + list(best_xy), dtype=float)
            return self.cost_function(theta)

        res_t = differential_evolution(
            cost_t_only,
            bounds=[(t_min, t_max)],
            strategy="best1bin",
            maxiter=40,
            tol=1e-5,
            disp=True,
            popsize=20,
            mutation=(0.3, 0.7),
            recombination=0.8,
            polish=False,
            updating="immediate"
        )

        refined_t = float(res_t.x[0])
        refined_cost = float(res_t.fun)

        print("Refined Trotter step:", refined_t, flush=True)
        print("Refined cost:", refined_cost, flush=True)

        best_theta = np.asarray([refined_t] + list(best_xy), dtype=float)

        return best_theta, refined_cost 
     
    def _set_backend(self, shots, aer_threads):
        self._backend, self._estimator, self._sampler = _make_backend_bundle(
            gpu=self.GPU,
            aer_threads=aer_threads,
            shots=shots,
        )
        
    def cost_function(self, theta):
        m = self.num_middle_points
        trotter = float(theta[0])
        x = list(theta[1:1+m])
        y = list(theta[1+m:1+2*m])
        gamma, beta, sel_val, sel_pts = self._spline_gen(x, y, trotter)
        alpha = None
        params = self._build_param_map(gamma, beta, alpha)
        qc = self.circuitTAE_qiskit()
        self._param_order = list(qc.parameters)
        values = [params[p.name] for p in self._param_order]
        job = self._estimator.run([(qc, self.obs, values)])
        result = job.result()[0]
        cost = float(result.data.evs)
        print("Cost obtained", flush = True)
        return cost
    
    def _ground_energy_from_terms(self, weights, terms):
        from qiskit.quantum_info import SparsePauliOp
        from scipy.sparse.linalg import eigsh
        import numpy as np

        obs = SparsePauliOp.from_list(
            [(term, float(weight)) for term, weight in zip(terms, weights)]
        ).simplify()

        H = obs.to_matrix(sparse=True)
        dim = 2 ** obs.num_qubits

        if dim <= 512:
            energy = np.min(np.linalg.eigvalsh(H.toarray())).real
        else:
            energy = eigsh(
                H,
                k=1,
                which="SA",
                return_eigenvectors=False,
            )[0].real

        return float(energy)