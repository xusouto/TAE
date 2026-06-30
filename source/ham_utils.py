import json
from pathlib import Path

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from scipy.sparse.linalg import eigsh


class RAND_HAM:
    def __init__(
        self,
        n,
        seed=None,
        weight_low=-1.0,
        weight_high=1.0,
        nearest_neighbour=True,
    ):
        self.n = int(n)
        self.seed = seed
        self.weight_low = float(weight_low)
        self.weight_high = float(weight_high)
        self.nearest_neighbour = bool(nearest_neighbour)

        self.data = None
        self.observable = None

    def _pauli_term(self, paulis_by_qubit):
        term = ["I"] * self.n

        for q, p in paulis_by_qubit.items():
            term[q] = p

        return "".join(term)

    def _ground_energy_from_observable(self, observable):
        H = observable.to_matrix(sparse=True)
        dim = 2 ** self.n

        if dim <= 512:
            return float(np.min(np.linalg.eigvalsh(H.toarray())).real)

        return float(
            eigsh(
                H,
                k=1,
                which="SA",
                return_eigenvectors=False,
            )[0].real
        )

    def generate(self):
        rng = np.random.default_rng(self.seed)

        terms = []

        for i in range(self.n):
            for p in ["X", "Y", "Z"]:
                terms.append(self._pauli_term({i: p}))

        if self.nearest_neighbour:
            pairs = [(i, i + 1) for i in range(self.n - 1)]
        else:
            pairs = [
                (i, j)
                for i in range(self.n)
                for j in range(i + 1, self.n)
            ]

        for i, j in pairs:
            for p1 in ["X", "Y", "Z"]:
                for p2 in ["X", "Y", "Z"]:
                    terms.append(self._pauli_term({i: p1, j: p2}))

        weights = rng.uniform(
            self.weight_low,
            self.weight_high,
            size=len(terms),
        ).astype(float)

        self.observable = SparsePauliOp.from_list(
            [(term, weight) for term, weight in zip(terms, weights)]
        ).simplify()

        energy = self._ground_energy_from_observable(self.observable)

        self.data = {
            "energy": [energy],
            "weights": weights.tolist(),
            "terms": terms,
        }

        return self.data

    def generate_molecular(
        self,
        symbols,
        geometry,
        charge=0,
        multiplicity=1,
        basis="sto3g",
        mapping="jordan_wigner",
        active_electrons=None,
        active_orbitals=None,
    ):
        """
        Build a molecular Hamiltonian and convert it to the same format:

            {
                "energy": [ground_state_energy],
                "weights": [...],
                "terms": [...]
            }

        Parameters
        ----------
        symbols : list[str]
            Atomic symbols, e.g. ["H", "H"].

        geometry : list[list[float]] or np.ndarray
            Nuclear coordinates in Angstrom, e.g.
            [[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]].

        charge : int
            Molecular charge.

        multiplicity : int
            Spin multiplicity.

        basis : str
            Basis set, e.g. "sto3g".

        mapping : str
            Fermion-to-qubit mapping. Supported:
            "jordan_wigner", "parity", "bravyi_kitaev".

        active_electrons : int or None
            Optional active-space electron count.

        active_orbitals : int or None
            Optional active-space orbital count.
        """
        try:
            from qiskit_nature.second_q.drivers import PySCFDriver
            from qiskit_nature.second_q.mappers import (
                JordanWignerMapper,
                ParityMapper,
                BravyiKitaevMapper,
            )
            from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
        except ImportError as exc:
            raise ImportError(
                "generate_molecular() requires qiskit-nature and pyscf. "
                "Install them with something like: pip install qiskit-nature pyscf"
            ) from exc

        geometry = np.asarray(geometry, dtype=float)

        if len(symbols) != len(geometry):
            raise ValueError(
                f"symbols and geometry must have the same length, got "
                f"{len(symbols)} symbols and {len(geometry)} coordinates."
            )

        atom_string = "; ".join(
            f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}"
            for symbol, xyz in zip(symbols, geometry)
        )

        driver = PySCFDriver(
            atom=atom_string,
            basis=basis,
            charge=charge,
            spin=multiplicity - 1,
        )

        problem = driver.run()

        if active_electrons is not None or active_orbitals is not None:
            if active_electrons is None or active_orbitals is None:
                raise ValueError(
                    "active_electrons and active_orbitals must either both be "
                    "provided or both be None."
                )

            transformer = ActiveSpaceTransformer(
                num_electrons=active_electrons,
                num_spatial_orbitals=active_orbitals,
            )
            problem = transformer.transform(problem)

        second_q_op = problem.hamiltonian.second_q_op()

        mapping = mapping.lower()

        if mapping in ("jordan_wigner", "jw"):
            mapper = JordanWignerMapper()
        elif mapping in ("parity", "parity_mapper"):
            mapper = ParityMapper()
        elif mapping in ("bravyi_kitaev", "bk"):
            mapper = BravyiKitaevMapper()
        else:
            raise ValueError(
                "Unsupported mapping. Use one of: "
                "'jordan_wigner', 'parity', 'bravyi_kitaev'."
            )

        qubit_op = mapper.map(second_q_op)

        self.observable = SparsePauliOp(
            qubit_op.paulis,
            coeffs=np.asarray(qubit_op.coeffs, dtype=complex),
        ).simplify(atol=1e-12)

        if np.max(np.abs(self.observable.coeffs.imag)) > 1e-10:
            raise ValueError(
                "The mapped molecular Hamiltonian has non-negligible imaginary "
                "coefficients. Check the mapping/operator."
            )

        self.observable = SparsePauliOp(
            self.observable.paulis,
            coeffs=self.observable.coeffs.real,
        ).simplify(atol=1e-12)

        self.n = self.observable.num_qubits

        terms = [pauli.to_label() for pauli in self.observable.paulis]
        weights = [float(coeff.real) for coeff in self.observable.coeffs]

        energy = self._ground_energy_from_observable(self.observable)

        self.data = {
            "energy": [energy],
            "weights": weights,
            "terms": terms,
        }

        return self.data

    def get_observable(self):
        if self.observable is None:
            self.generate()

        return self.observable

    def export_json(self, output_path):
        if self.data is None:
            self.generate()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

        return output_path