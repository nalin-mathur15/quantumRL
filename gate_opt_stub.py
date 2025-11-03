# =============================
# BEGIN: gate_opt_stub.py (bonus)
# =============================
"""
Sketch of a gate-rewrite RL environment:
- State: serialized circuit DAG (features: op type one-hots, qubit ids, topological index)
- Actions: swap-commute adjacent commuting gates; cancel inverse pairs; merge single-qubit rotations
- Reward: -(depth) with shaping when two-qubit count decreases; terminal when no-improvement for K steps

You can build this on top of Qiskit's DAGCircuit + commutativity checks.
"""
from typing import List
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.circuit import Instruction

COMMUTES = {('rz','rx'), ('rx','rz'), ('rz','rz'), ('rx','rx')}

class CircuitRewriteEnv:
    def __init__(self, qc: QuantumCircuit, max_steps=256):
        self.src = qc
        self.max_steps = max_steps
        self.reset()
    def reset(self):
        self.dag = circuit_to_dag(self.src)
        self.steps = 0
        return self._obs()
    def step(self, action):
        # action: (u_idx, v_idx) attempt commute/cancel/merge; this is a stub
        # In practice, index through topological nodes and attempt legal rewrites
        reward = 0.0
        self.steps += 1
        done = self.steps >= self.max_steps
        return self._obs(), reward, done, {}
    def _obs(self):
        # Create simple features per node; real impl should pack tensors
        return [n.name for n in self.dag.topological_op_nodes()]
