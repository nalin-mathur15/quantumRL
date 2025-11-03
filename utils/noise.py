from typing import Optional

def make_depolarizing_noise(p: float):
    try:
        from qiskit_aer.noise import NoiseModel, depolarizing_error
    except Exception:
        return None
    nm = NoiseModel()
    single = depolarizing_error(p, 1)
    two = depolarizing_error(p, 2)
    nm.add_all_qubit_quantum_error(single, ["rx", "rz", "x", "h"])
    nm.add_all_qubit_quantum_error(two, ["cx"])
    return nm
