"""Phenomenological dispersive IQ readout inspired by IBM Eagle (ibm_kyiv).

Device knobs (χ, κ, T_m) follow published / calibration order-of-magnitude
values. Complex pointer states come from the steady-state cavity response; the
IQ frame is rotated so the clouds sit in opposite quadrants (Q2 / Q4), as in
typical lab demodulation plots.
"""

import numpy as np
import matplotlib.pyplot as plt

# --- ibm_kyiv-inspired resonator / qubit params ---
# χ/2π ≈ 1.11 MHz, κ/2π ≈ 3.80 MHz (Eagle / ibm_kyiv readout literature).
CHI = 2 * np.pi * 1.11e6
KAPPA = 2 * np.pi * 3.80e6
# Intentionally imperfect device tail: short T1 + noisier amp → classifier gaps.
T1 = 30e-6
P_PREP_ERROR = 0.05

# Demodulation gauge: center the pointer pair, rotate onto the anti-diagonal
# (Q2 ↔ Q4), then add a small mixer DC offset. This matches the usual look of
# experimental IQ histograms; the LO phase is arbitrary.
LO_PHASE = np.deg2rad(45.0)
IQ_OFFSET = np.array([0.8, -0.5])

# Plot / ADC-like scale for complex amplitudes.
IQ_SCALE = 10.0
# Higher amp noise → more blob overlap (harder discrimination).
T_REF = 1e-6
SIGMA_AMP = 13.5

# Harder sweep: keep SNR from exploding on long so the T1 trail still matters.
READOUT_SCENARIOS = {
    "short": {
        "n_bar": 7.0,
        "T_m": 0.90e-6,
        "description": "low photons, heavy Gaussian overlap",
    },
    "medium": {
        "n_bar": 14.0,
        "T_m": 3.5e-6,
        "description": "moderate SNR, visible T1 trail",
    },
    "long": {
        "n_bar": 18.0,
        "T_m": 10.0e-6,
        "description": "long integrate, strong T1 trail (hurts LDA)",
    },
}


def _rotate(vec, theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]])


def _rotate_cov(cov, theta):
    c, s = np.cos(theta), np.sin(theta)
    r = np.array([[c, -s], [s, c]])
    return r @ cov @ r.T


def cavity_amplitudes(n_bar, chi=CHI, kappa=KAPPA):
    """Complex steady-state pointer amplitudes α_|0>, α_|1>.

    Drive at the midpoint between the dispersively shifted resonances:
    α_s = ε / (κ/2 + i χ_s) with χ_0=+χ, χ_1=-χ.
    """
    eps = np.sqrt(n_bar) * (kappa / 2.0)
    alpha0 = eps / (kappa / 2.0 + 1j * chi)
    alpha1 = eps / (kappa / 2.0 - 1j * chi)
    return alpha0, alpha1


def pointer_means(n_bar):
    """IQ centers after centering, LO rotation and mixer offset."""
    alpha0, alpha1 = cavity_amplitudes(n_bar)
    raw0 = IQ_SCALE * np.array([alpha0.real, alpha0.imag])
    raw1 = IQ_SCALE * np.array([alpha1.real, alpha1.imag])
    center = 0.5 * (raw0 + raw1)
    mu0 = _rotate(raw0 - center, LO_PHASE) + IQ_OFFSET
    mu1 = _rotate(raw1 - center, LO_PHASE) + IQ_OFFSET
    return mu0, mu1


def amplifier_sigma(T_m, sigma_amp=SIGMA_AMP):
    """Effective cloud width after integration (~ 1/√T_m)."""
    return sigma_amp / np.sqrt(T_m / T_REF)


def state_covariance(sigma, label, theta=LO_PHASE):
    """Slightly anisotropic, state-dependent cloud in the LO frame."""
    if label == 0:
        base = np.array([[1.00, 0.20],
                         [0.20, 0.70]])
    else:
        # Broader, oppositely tilted |1> cloud (harder for LDA).
        base = np.array([[1.45, -0.28],
                         [-0.28, 1.25]])
    return _rotate_cov((sigma ** 2) * base, theta)


def scenario_metrics(params):
    """Scalars for plot titles / result tables (T_m reported in μs)."""
    n_bar = params["n_bar"]
    T_m = params["T_m"]
    mu0, mu1 = pointer_means(n_bar)
    sigma = amplifier_sigma(T_m)
    separation = float(np.linalg.norm(mu1 - mu0))
    snr = separation / sigma
    p_relax = 1.0 - np.exp(-T_m / T1)
    return {
        "n_bar": n_bar,
        "T_m": T_m,
        "T_m_us": T_m * 1e6,
        "sigma": float(sigma),
        "snr": float(snr),
        "p_relax": float(p_relax),
        "separation": separation,
        "mu0": mu0,
        "mu1": mu1,
    }


def _sample_decay_time(T_m, rng):
    """Decay time τ ∈ (0, T_m] conditioned on relaxing during the window."""
    u = rng.random()
    return -T1 * np.log(1.0 - u * (1.0 - np.exp(-T_m / T1)))


def _sample_cloud(mean, cov, n, rng):
    if n <= 0:
        return np.empty((0, 2))
    return rng.multivariate_normal(mean, cov, size=n)


def generate_iq_data(n_samples, params, seed=None):
    """Return X (n_samples, 2) and prepared-state labels y ∈ {0, 1}."""
    rng = np.random.default_rng(seed)
    n_bar = params["n_bar"]
    T_m = params["T_m"]
    mu0, mu1 = pointer_means(n_bar)
    sigma = amplifier_sigma(T_m)
    cov0 = state_covariance(sigma, 0)
    cov1 = state_covariance(sigma, 1)
    p_relax = 1.0 - np.exp(-T_m / T1)

    n0 = n_samples // 2
    n1 = n_samples - n0
    X = np.empty((n_samples, 2))
    y = np.empty(n_samples, dtype=int)

    n0_error = rng.binomial(n0, P_PREP_ERROR)
    n0_good = n0 - n0_error
    X[:n0_good] = _sample_cloud(mu0, cov0, n0_good, rng)
    X[n0_good:n0] = _sample_cloud(mu1, cov1, n0_error, rng)
    y[:n0] = 0

    idx = n0
    for _ in range(n1):
        if rng.random() < P_PREP_ERROR:
            mean, cov = mu0, cov0
        elif rng.random() < p_relax:
            tau = _sample_decay_time(T_m, rng)
            alpha = tau / T_m
            mean = alpha * mu1 + (1.0 - alpha) * mu0
            cov = alpha * cov1 + (1.0 - alpha) * cov0
        else:
            mean, cov = mu1, cov1
        X[idx] = rng.multivariate_normal(mean, cov)
        y[idx] = 1
        idx += 1

    order = rng.permutation(n_samples)
    return X[order], y[order]


def plot_iq_data(X, y, filename=None, title="IQ readout data", means=None):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for label, color in [(0, "tab:blue"), (1, "tab:red")]:
        mask = y == label
        ax.scatter(X[mask, 0], X[mask, 1], s=8, alpha=0.45, color=color, label=f"|{label}>")
    if means is not None:
        mu0, mu1 = means
        ax.scatter([mu0[0], mu1[0]], [mu0[1], mu1[1]], c="k", s=40, marker="x", zorder=5,
                   label="pointer means")
        ax.plot([mu0[0], mu1[0]], [mu0[1], mu1[1]], "k--", lw=0.8, alpha=0.5)
    ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.axvline(0.0, color="0.7", lw=0.8, zorder=0)
    ax.set_xlabel("I")
    ax.set_ylabel("Q")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=150)
        plt.close(fig)
    else:
        plt.show()
