from typing import Sequence
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXGate, RZGate
from qiskit.quantum_info import Statevector
from utils.graph import Edge
# MaxCut cost: C = sum_{(i,j) in E} (1 - Z_i Z_j)/2  => minimize E[C]

def build_qaoa_maxcut(n: int, edges: list[Edge], p: int,
                      gammas: Sequence[float], betas: Sequence[float]) -> QuantumCircuit:
    assert len(gammas) == p and len(betas) == p
    qc = QuantumCircuit(n)
    # Initial state: |+>^n
    for q in range(n):
        qc.h(q)
    # p layers
    for layer in range(p):
        gamma, beta = gammas[layer], betas[layer]
        # Cost unitary e^{-i gamma C}
        for (i, j) in edges:
            # Implement ZZ with CX-RZ-CX
            qc.cx(i, j)
            qc.rz(2.0 * gamma, j)
            qc.cx(i, j)
        # Mixer e^{-i beta sum X_i} via RX rotations
        for q in range(n):
            qc.rx(2.0 * beta, q)
    return qc


def expectation_maxcut_from_statevector(n: int, edges: list[Edge], sv: Statevector) -> float:
    # E[(1 - Z_i Z_j)/2] = 0.5 * (1 - <Z_i Z_j>)
    probs = np.abs(sv.data) ** 2
    exp = 0.0
    for (i, j) in edges:
        zzij = 0.0
        for bitstring, p in enumerate(probs):
            # parity of i xor j determines eigenvalue of Z_i Z_j
            bi = (bitstring >> i) & 1
            bj = (bitstring >> j) & 1
            eig = 1.0 if (bi == bj) else -1.0
            zzij += eig * p
        exp += 0.5 * (1.0 - zzij)
    return float(exp)


def qaoa_energy(n: int, edges: list[Edge], p: int, gammas: Sequence[float], betas: Sequence[float],
                use_aer: bool = False, noise_model=None, shots: int | None = None) -> float:
    qc = build_qaoa_maxcut(n, edges, p, gammas, betas)
    if not use_aer:
        sv = Statevector.from_instruction(qc)
        return expectation_maxcut_from_statevector(n, edges, sv)
    else:
        # Optional Aer path (shot/noise-based expectation)
        try:
            from qiskit_aer import AerSimulator
            from qiskit_aer.noise import NoiseModel
        except Exception:
            sv = Statevector.from_instruction(qc)
            return expectation_maxcut_from_statevector(n, edges, sv)
        sim = AerSimulator(noise_model=noise_model) if noise_model else AerSimulator()
        # sample bitstrings
        circ = qc.copy()
        circ.measure_all()
        result = sim.run(circ, shots=shots or 4096).result()
        counts = result.get_counts(0)
        exp = 0.0
        total = sum(counts.values())
        for (i, j) in edges:
            zzij = 0.0
            for bitstr, c in counts.items():
                bi = int(bitstr[::-1][i])
                bj = int(bitstr[::-1][j])
                eig = 1.0 if (bi == bj) else -1.0
                zzij += eig * (c / total)
            exp += 0.5 * (1.0 - zzij)
        return float(exp)
