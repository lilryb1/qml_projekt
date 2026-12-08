"""Two-qubit fidelity quantum kernel K(x, x') = |<phi(x)|phi(x')>|^2.

Ideal mode uses exact statevector overlaps. Shot-noisy mode models finite-shot
estimation of each fidelity by binomial sampling (as on hardware).
"""

import numpy as np
import pennylane as qml

N_QUBITS = 2
FEATURE_SCALE = 0.5

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev)
def feature_map_state(x):
    qml.RY(x[0], wires=0)
    qml.RY(x[1], wires=1)
    qml.CNOT(wires=[0, 1])
    qml.RZ(x[0] * x[1], wires=1)
    return qml.state()


def compute_states(X):
    """Statevector |phi(x)> for each (standardized) sample, computed once per sample."""
    return np.array([feature_map_state(FEATURE_SCALE * x) for x in X])


def fidelity_matrix(states_a, states_b):
    """Exact fidelities |<phi(a)|phi(b)>|^2, shape (len(states_a), len(states_b))."""
    overlaps = np.conj(states_a) @ states_b.T
    return np.abs(overlaps) ** 2


def project_psd(K):
    """Nearest PSD projection: clip negative eigenvalues (needed after shot noise)."""
    K = 0.5 * (K + K.T)
    eigvals, eigvecs = np.linalg.eigh(K)
    eigvals = np.clip(eigvals, 0.0, None)
    return (eigvecs * eigvals) @ eigvecs.T


def kernel_matrix(states_a, states_b, n_shots=None, rng=None, square=False):
    """Fidelity kernel; if n_shots is set, each entry is a binomial estimate of the fidelity.

    For a square train Gram matrix set square=True so the diagonal stays 1 and the
    matrix is projected to PSD after noise (required by SVC with precomputed kernel).
    """
    K = fidelity_matrix(states_a, states_b)
    if n_shots is None:
        return K

    if rng is None:
        rng = np.random.default_rng()

    p = np.clip(K, 0.0, 1.0)
    if square:
        # Independent estimates for upper triangle; mirror for symmetry; diag = 1.
        n = p.shape[0]
        noisy = np.zeros_like(p)
        iu = np.triu_indices(n, k=1)
        estimates = rng.binomial(n_shots, p[iu]) / n_shots
        noisy[iu] = estimates
        noisy[(iu[1], iu[0])] = estimates
        np.fill_diagonal(noisy, 1.0)
        return project_psd(noisy)

    return rng.binomial(n_shots, p) / n_shots
