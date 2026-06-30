import numpy as np


class PauliEvolution:
    def __init__(self, n, data_offset=1):
        self.n = int(n)
        self.data_offset = int(data_offset)  # to account for q0 being the ancilla of IQPE

    def _q(self, logical_q):
        return logical_q + self.data_offset

    def _parse_term(self, term):
        return [(i, p) for i, p in enumerate(term) if p != "I"]

    def _basis_to_z(self, circuit, q, pauli):
        """
        Rotate the Pauli basis into the Z basis.

        For X:
            H X H = Z

        For Y:
            Rx(-pi/2) maps the Y evolution into a Z evolution.
        """
        if pauli == "X":
            circuit.h(q)

        elif pauli == "Y":
            circuit.rx(-np.pi / 2, q)

        elif pauli == "Z":
            pass

        else:
            raise ValueError(f"Unsupported Pauli '{pauli}'.")

    def _basis_from_z(self, circuit, q, pauli):
        """
        Undo the basis rotation.
        """
        if pauli == "X":
            circuit.h(q)

        elif pauli == "Y":
            circuit.rx(np.pi / 2, q)

        elif pauli == "Z":
            pass

        else:
            raise ValueError(f"Unsupported Pauli '{pauli}'.")

    def apply(self, circuit, term, angle):
        """
        Applies exp(-i angle/2 * P) for an arbitrary Pauli string P.

        Examples
        --------
        "XIII" -> 1-local
        "IZYI" -> 2-local
        "XXYY" -> 4-local
        "YXXY" -> 4-local
        """
        ops = self._parse_term(term)

        if len(ops) == 0:
            return

        # Rotate all non-identity Paulis into Z basis.
        for logical_q, pauli in ops:
            q = self._q(logical_q)
            self._basis_to_z(circuit, q, pauli)

        # Use the last active qubit as the parity target.
        target_logical_q, _ = ops[-1]
        target = self._q(target_logical_q)

        # Compute parity of all active qubits onto target.
        for logical_q, _ in ops[:-1]:
            q = self._q(logical_q)
            circuit.cx(q, target)

        # Apply Z-parity rotation.
        circuit.rz(angle, target)

        # Uncompute parity.
        for logical_q, _ in reversed(ops[:-1]):
            q = self._q(logical_q)
            circuit.cx(q, target)

        # Undo basis rotations.
        for logical_q, pauli in reversed(ops):
            q = self._q(logical_q)
            self._basis_from_z(circuit, q, pauli)

    def apply_controlled(self, circuit, term, angle, control=0):
        """
        Applies controlled-exp(-i angle/2 * P) for an arbitrary Pauli string P.
        """
        ops = self._parse_term(term)
        
        if len(ops) == 0:
            circuit.p(-angle / 2, control)
            return
        
        # Rotate all non-identity Paulis into Z basis.
        for logical_q, pauli in ops:
            q = self._q(logical_q)
            self._basis_to_z(circuit, q, pauli)

        # Use the last active qubit as the parity target.
        target_logical_q, _ = ops[-1]
        target = self._q(target_logical_q)

        # Compute parity of all active qubits onto target.
        for logical_q, _ in ops[:-1]:
            q = self._q(logical_q)
            circuit.cx(q, target)

        # Controlled Z-parity rotation.
        circuit.crz(angle, control, target)

        # Uncompute parity.
        for logical_q, _ in reversed(ops[:-1]):
            q = self._q(logical_q)
            circuit.cx(q, target)

        # Undo basis rotations.
        for logical_q, pauli in reversed(ops):
            q = self._q(logical_q)
            self._basis_from_z(circuit, q, pauli)