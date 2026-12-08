"""Compare LDA, RBF SVM and Quantum Kernel SVM on synthetic transmon IQ readout data.

Reports mean ± std over multiple seeds. Quantum kernel is evaluated both exactly
(ideal statevector) and with finite-shot fidelity estimates.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from iq_data import (
    READOUT_SCENARIOS,
    generate_iq_data,
    plot_iq_data,
    pointer_means,
    scenario_metrics,
)
from quantum_kernel import compute_states, kernel_matrix

N_SAMPLES = 400
N_SEEDS = 10
SEEDS = list(range(42, 42 + N_SEEDS))
SCENARIOS = READOUT_SCENARIOS
SHOT_SETTINGS = {"ideal": None, "shots=200": 200, "shots=2000": 2000}
CLASSICAL_MODELS = ["LDA", "RBF SVM"]
QUANTUM_MODELS = [f"QKernel ({label})" for label in SHOT_SETTINGS]
MODEL_NAMES = CLASSICAL_MODELS + QUANTUM_MODELS
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def scenario_label(name):
    m = scenario_metrics(SCENARIOS[name])
    return (
        f"{name}\n"
        f"Tm={m['T_m_us']:.2f} μs, SNR≈{m['snr']:.1f}\n"
        f"P(T1)={m['p_relax']:.3f}"
    )


def run_models(X_train, X_test, y_train, rng):
    """Return predictions on the test set for each model."""
    predictions = {}

    lda = LinearDiscriminantAnalysis().fit(X_train, y_train)
    predictions["LDA"] = lda.predict(X_test)

    rbf_svm = SVC(kernel="rbf").fit(X_train, y_train)
    predictions["RBF SVM"] = rbf_svm.predict(X_test)

    train_states = compute_states(X_train)
    test_states = compute_states(X_test)
    for label, n_shots in SHOT_SETTINGS.items():
        name = f"QKernel ({label})"
        K_train = kernel_matrix(
            train_states, train_states, n_shots=n_shots, rng=rng, square=True)
        K_test = kernel_matrix(
            test_states, train_states, n_shots=n_shots, rng=rng, square=False)
        qsvm = SVC(kernel="precomputed").fit(K_train, y_train)
        predictions[name] = qsvm.predict(K_test)

    return predictions


def plot_iq_examples():
    """One IQ scatter plot per readout scenario (fixed seed for visuals)."""
    for name, params in SCENARIOS.items():
        X, y = generate_iq_data(N_SAMPLES, params, seed=SEEDS[0])
        m = scenario_metrics(params)
        means = pointer_means(params["n_bar"])
        plot_iq_data(
            X, y,
            os.path.join(RESULTS_DIR, f"iq_data_{name}.png"),
            title=(
                f"IQ ({name}, ibm_kyiv-like): n̄={m['n_bar']:.0f}, "
                f"Tm={m['T_m_us']:.2f} μs, SNR≈{m['snr']:.1f}, P(T1)={m['p_relax']:.3f}"
            ),
            means=means,
        )


def plot_confusion_matrices(y_test, predictions, title, filename, model_names):
    fig, axes = plt.subplots(1, len(model_names), figsize=(4 * len(model_names), 4))
    if len(model_names) == 1:
        axes = [axes]
    for ax, name in zip(axes, model_names):
        cm = confusion_matrix(y_test, predictions[name], labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["|0>", "|1>"]).plot(ax=ax, colorbar=False)
        ax.set_title(name, fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(stats, filename):
    levels = list(SCENARIOS)
    x = np.arange(len(levels))
    n_models = len(MODEL_NAMES)
    width = 0.8 / n_models
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, name in enumerate(MODEL_NAMES):
        means = [stats[level][name]["accuracy_mean"] for level in levels]
        stds = [stats[level][name]["accuracy_std"] for level in levels]
        offset = (i - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=6, padding=2)
    ax.set_xticks(x, [scenario_label(level) for level in levels])
    ax.set_ylabel("Test accuracy (mean ± std)")
    ax.set_ylim(0.5, 1.08)
    ax.set_title(f"Accuracy vs. readout scenario ({N_SEEDS} seeds)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_quantum_shot_comparison(stats, filename):
    """Ideal vs shot-noisy quantum kernel only — clearer story for the QML slide."""
    levels = list(SCENARIOS)
    x = np.arange(len(levels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, name in enumerate(QUANTUM_MODELS):
        means = [stats[level][name]["accuracy_mean"] for level in levels]
        stds = [stats[level][name]["accuracy_std"] for level in levels]
        bars = ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=3, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, [scenario_label(level) for level in levels])
    ax.set_ylabel("Test accuracy (mean ± std)")
    ax.set_ylim(0.5, 1.08)
    ax.set_title(f"Quantum kernel: ideal vs finite shots ({N_SEEDS} seeds)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def summarize(raw):
    """raw[level][model] -> list of {accuracy, macro_f1} -> mean/std dict."""
    stats = {}
    for level in SCENARIOS:
        stats[level] = {}
        for name in MODEL_NAMES:
            acc = np.array([m["accuracy"] for m in raw[level][name]])
            f1 = np.array([m["macro_f1"] for m in raw[level][name]])
            stats[level][name] = {
                "accuracy_mean": float(acc.mean()),
                "accuracy_std": float(acc.std(ddof=1)),
                "macro_f1_mean": float(f1.mean()),
                "macro_f1_std": float(f1.std(ddof=1)),
            }
    return stats


def format_table(stats):
    lines = [
        f"{'scene':<8}{'T_m_us':>7}{'n_bar':>7}{'SNR':>7}{'P_T1':>7}  "
        f"{'model':<22}{'acc mean':>9}{'acc std':>9}{'F1 mean':>9}{'F1 std':>9}"
    ]
    for level, params in SCENARIOS.items():
        meta = scenario_metrics(params)
        for name in MODEL_NAMES:
            m = stats[level][name]
            lines.append(
                f"{level:<8}{meta['T_m_us']:>7.2f}{meta['n_bar']:>7.1f}"
                f"{meta['snr']:>7.2f}{meta['p_relax']:>7.3f}  "
                f"{name:<22}"
                f"{m['accuracy_mean']:>9.3f}{m['accuracy_std']:>9.3f}"
                f"{m['macro_f1_mean']:>9.3f}{m['macro_f1_std']:>9.3f}"
            )
    return "\n".join(lines)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_iq_examples()

    raw = {level: {name: [] for name in MODEL_NAMES} for level in SCENARIOS}
    # Confusion matrices from the first seed only (for the slides).
    confusion_done = set()

    for seed in SEEDS:
        for level, params in SCENARIOS.items():
            X, y = generate_iq_data(N_SAMPLES, params, seed=seed)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, stratify=y, random_state=seed)
            scaler = StandardScaler().fit(X_train)
            X_train = scaler.transform(X_train)
            X_test = scaler.transform(X_test)

            rng = np.random.default_rng(seed + 17)
            predictions = run_models(X_train, X_test, y_train, rng)

            for name, pred in predictions.items():
                raw[level][name].append({
                    "accuracy": accuracy_score(y_test, pred),
                    "macro_f1": f1_score(y_test, pred, average="macro"),
                })

            if level not in confusion_done:
                meta = scenario_metrics(params)
                plot_confusion_matrices(
                    y_test, predictions,
                    (f"Confusion ({level}): Tm={meta['T_m_us']:.2f} μs, "
                     f"SNR≈{meta['snr']:.1f}, P(T1)={meta['p_relax']:.3f}, seed={seed}"),
                    os.path.join(RESULTS_DIR, f"confusion_{level}.png"),
                    MODEL_NAMES,
                )
                confusion_done.add(level)

    stats = summarize(raw)
    plot_accuracy_comparison(stats, os.path.join(RESULTS_DIR, "accuracy_comparison.png"))
    plot_quantum_shot_comparison(
        stats, os.path.join(RESULTS_DIR, "quantum_shots_comparison.png"))

    table = format_table(stats)
    print(table)
    with open(os.path.join(RESULTS_DIR, "results.txt"), "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()
