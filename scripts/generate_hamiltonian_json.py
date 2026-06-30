#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from scipy.sparse.linalg import eigsh


class HAM_GENERATOR:
    def __init__(
        self,
        n=None,
        seed=None,
        weight_low=-1.0,
        weight_high=1.0,
        nearest_neighbour=True,
    ):
        self.n = None if n is None else int(n)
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
        dim = 2 ** observable.num_qubits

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

    def generate_random(self):
        if self.n is None:
            raise ValueError("n must be provided for a random Hamiltonian.")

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
                "Molecular Hamiltonian generation requires qiskit-nature and pyscf.\n"
                "Install them with:\n\n"
                "    pip install qiskit-nature pyscf\n"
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

        if mapping in {"jordan_wigner", "jw"}:
            mapper = JordanWignerMapper()
        elif mapping in {"parity", "parity_mapper"}:
            mapper = ParityMapper()
        elif mapping in {"bravyi_kitaev", "bk"}:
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

        if len(self.observable.coeffs) == 0:
            raise ValueError("Mapped molecular Hamiltonian is empty.")

        if np.max(np.abs(self.observable.coeffs.imag)) > 1e-10:
            raise ValueError(
                "The mapped molecular Hamiltonian has non-negligible imaginary "
                "coefficients. Check the molecule, mapping, or operator."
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

    def export_json(self, output_path):
        if self.data is None:
            raise ValueError("No Hamiltonian has been generated yet.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

        return output_path


def parse_geometry(geometry_string):
    """
    Parses geometry strings like:

        H 0.0 0.0 -0.37; H 0.0 0.0 0.37

    into:

        symbols = ["H", "H"]
        geometry = [[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]]
    """
    symbols = []
    geometry = []

    atoms = geometry_string.split(";")

    for atom in atoms:
        parts = atom.strip().split()

        if len(parts) != 4:
            raise ValueError(
                "Each atom must have the format: SYMBOL x y z. "
                "Example: 'H 0.0 0.0 -0.37; H 0.0 0.0 0.37'"
            )

        symbols.append(parts[0])
        geometry.append([float(parts[1]), float(parts[2]), float(parts[3])])

    return symbols, geometry


def main():
    parser = argparse.ArgumentParser(
        description="Generate a Hamiltonian JSON with energy, weights, and terms."
    )

    parser.add_argument(
        "--type",
        choices=["random", "molecular"],
        required=True,
        help="Hamiltonian type to generate.",
    )

    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output JSON file.",
    )

    parser.add_argument(
        "-n",
        "--n",
        type=int,
        default=None,
        help="Number of qubits for random Hamiltonian.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for random Hamiltonian.",
    )

    parser.add_argument(
        "--weight-low",
        type=float,
        default=-1.0,
        help="Minimum random weight.",
    )

    parser.add_argument(
        "--weight-high",
        type=float,
        default=1.0,
        help="Maximum random weight.",
    )

    parser.add_argument(
        "--all-to-all",
        action="store_true",
        help="Use all-to-all two-qubit Pauli terms instead of nearest-neighbour.",
    )

    parser.add_argument(
        "--geometry",
        type=str,
        default="H 0.0 0.0 -0.37; H 0.0 0.0 0.37",
        help=(
            "Molecular geometry in Angstrom. "
            "Example: 'H 0.0 0.0 -0.37; H 0.0 0.0 0.37'"
        ),
    )

    parser.add_argument(
        "--charge",
        type=int,
        default=0,
        help="Molecular charge.",
    )

    parser.add_argument(
        "--multiplicity",
        type=int,
        default=1,
        help="Spin multiplicity.",
    )

    parser.add_argument(
        "--basis",
        type=str,
        default="sto3g",
        help="Basis set.",
    )

    parser.add_argument(
        "--mapping",
        type=str,
        default="jordan_wigner",
        choices=["jordan_wigner", "jw", "parity", "bravyi_kitaev", "bk"],
        help="Fermion-to-qubit mapping.",
    )

    parser.add_argument(
        "--active-electrons",
        type=int,
        default=None,
        help="Optional active-space electron count.",
    )

    parser.add_argument(
        "--active-orbitals",
        type=int,
        default=None,
        help="Optional active-space orbital count.",
    )

    args = parser.parse_args()

    generator = HAM_GENERATOR(
        n=args.n,
        seed=args.seed,
        weight_low=args.weight_low,
        weight_high=args.weight_high,
        nearest_neighbour=not args.all_to_all,
    )

    if args.type == "random":
        data = generator.generate_random()

    elif args.type == "molecular":
        symbols, geometry = parse_geometry(args.geometry)

        data = generator.generate_molecular(
            symbols=symbols,
            geometry=geometry,
            charge=args.charge,
            multiplicity=args.multiplicity,
            basis=args.basis,
            mapping=args.mapping,
            active_electrons=args.active_electrons,
            active_orbitals=args.active_orbitals,
        )

    output_path = generator.export_json(args.output)

    print(f"Saved Hamiltonian to: {output_path}")
    print(f"Number of qubits: {generator.n}")
    print(f"Number of terms: {len(data['terms'])}")
    print(f"Ground-state energy: {data['energy'][0]}")


if __name__ == "__main__":
    main()