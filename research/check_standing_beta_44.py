"""Independent uniform-stem checks for the two Android 44 synthetic experiments.

Uses analytic polynomial integrals and a NumPy RK4 integration. Run with
a Python environment containing numpy and the evidence directory as argument.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np


def assemble(parameters):
    stem = parameters["stem"]
    h = stem["profile"][-1]["height_m"]
    diameter = stem["profile"][0]["diameter_m"]
    assert all(abs(s["diameter_m"] - diameter) < 1e-12 for s in stem["profile"])
    rho = stem["density_kg_m3"]
    mass_stem = rho * math.pi * diameter**2 / 4 * h
    mass_crown = parameters["crown_mass_kg"]
    ei = parameters["elastic_modulus_pa"] * math.pi * diameter**4 / 64
    a = parameters["crown_bottom_m"] / h
    b = parameters["crown_top_m"] / h
    g = parameters["gravity_m_s2"]
    powers = parameters["basis_powers"]
    n = len(powers)
    mass = np.zeros((n, n))
    stiffness = np.zeros((n, n))
    drag = np.zeros((n, n))
    force = np.zeros(n)

    def integral(exponent, lo, hi):
        return (hi**(exponent + 1) - lo**(exponent + 1)) / (exponent + 1)

    for i, p in enumerate(powers):
        force[i] = integral(p, a, b) / (b - a)
        for j, q in enumerate(powers):
            drag[i, j] = integral(p + q, a, b) / (b - a)
            mass[i, j] = mass_stem / (p + q + 1) + mass_crown * drag[i, j]
            bend = 0 if min(p, q) < 2 else (
                ei / h**3 * p * (p - 1) * q * (q - 1) / (p + q - 3)
            )
            e = p + q - 2
            stem_compression = mass_stem * (integral(e, 0, 1) - integral(e + 1, 0, 1))
            crown_compression = mass_crown * (
                integral(e, 0, a)
                + (b * integral(e, a, b) - integral(e + 1, a, b)) / (b - a)
            )
            stiffness[i, j] = bend - g * p * q / h * (stem_compression + crown_compression)
    root = parameters["root_rotational_stiffness_nm_rad"]
    if root is not None:
        stiffness[0, 0] += root / h**2
    assert np.linalg.eigvalsh(mass).min() > 0
    assert np.linalg.eigvalsh(stiffness).min() > 0
    return h, powers, mass, stiffness, drag, force


def forward(parameters, wind, obs, beta, initial, max_step=.001):
    h, powers, mass, stiffness, drag, force = assemble(parameters)
    n = len(powers)
    damping = parameters["structural_damping_rate_s_inv"] * mass + beta * drag
    # Invert mass once. This RK4 integrates the first-order state, separately
    # from the mobile app's implicit trapezoidal method.
    system = np.block([
        [np.zeros((n, n)), np.eye(n)],
        [-np.linalg.solve(mass, stiffness), -np.linalg.solve(mass, damping)],
    ])
    forcing = np.r_[np.zeros(n), np.linalg.solve(mass, beta * force)]
    wt = np.asarray(wind["time_s"])
    wu = np.asarray(wind["speed_x_m_s"])
    times = np.asarray(obs["time_s"])
    shape = np.asarray([[(z / h)**k for k in powers] for z in obs["heights_m"]])
    state = np.array(initial, dtype=float)
    initial_x = shape @ state[:n]
    trajectory = [np.zeros(len(shape))]

    def rhs(t, y):
        return system @ y + forcing * np.interp(t, wt, wu)

    for left, right in zip(times, times[1:]):
        sub = math.ceil((right - left) / max_step)
        step = (right - left) / sub
        for i in range(sub):
            t = left + i * step
            k1 = rhs(t, state)
            k2 = rhs(t + step / 2, state + step * k1 / 2)
            k3 = rhs(t + step / 2, state + step * k2 / 2)
            k4 = rhs(t + step, state + step * k3)
            state += step * (k1 + 2*k2 + 2*k3 + k4) / 6
        trajectory.append(shape @ state[:n] - initial_x)
    return np.array(trajectory)


def rms(a, b):
    return float(np.sqrt(np.mean((a - b)**2)))


def check(folder, filename, true_initial):
    record = json.loads((folder / filename).read_text(encoding="utf-8"))
    p, w, obs = (record[k] for k in ("parameters", "wind", "observations"))
    fit = record["fit"]
    y = np.asarray(obs["displacement_x_m"])
    pred = np.asarray(fit["predictions_x_m"])
    truth = record["known_beta_kg_s"]
    same_step = forward(p, w, obs, truth, true_initial, max_step=.0015)
    exact = forward(p, w, obs, truth, true_initial)
    independent_fit = forward(p, w, obs, fit["beta_kg_s"], fit["initial_generalized_q_v"])
    train = fit["training_frames"]
    reference_rms = rms(y, exact)
    same_step_rms = rms(y, same_step)
    integration_rms = rms(pred, independent_fit)
    stored_train = rms(y[:train], pred[:train])
    stored_test = rms(y[train:], pred[train:])
    assert same_step_rms < 1e-7
    assert reference_rms < 1e-6
    assert integration_rms < .002
    assert abs(stored_train - fit["train_rmse_m"]) < 1e-12
    assert abs(stored_test - fit["validation_rmse_m"]) < 1e-12
    assert abs(fit["beta_kg_s"] - truth) < 1.5
    return {
        "control": filename,
        "true_beta_kg_s": truth,
        "estimated_beta_kg_s": fit["beta_kg_s"],
        "absolute_beta_error_kg_s": abs(fit["beta_kg_s"] - truth),
        "relative_beta_error_percent": 100 * abs(fit["beta_kg_s"] - truth) / truth,
        "independent_reference_rmse_m": reference_rms,
        "same_reference_step_rmse_m": same_step_rms,
        "app_prediction_vs_independent_rk4_rmse_m": integration_rms,
        "training_rmse_m": stored_train,
        "held_out_rmse_m": stored_test,
        "noise_sensitivity_interval_kg_s": [
            fit["noise_profile_lower_kg_s"], fit["noise_profile_upper_kg_s"]
        ],
        "integration_refinement_rmse_m": fit["integration_refinement_rmse_m"],
        "basis_refinement_rmse_m": fit["basis_refinement_rmse_m"],
        "confidence_status": "conditional_model_estimate",
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    summary = [
        check(folder, "forced-fit.json", [.035, -.02, .01, .018, -.012, .003]),
        check(folder, "elastic-base-fit.json", [.01, .03, -.01, .01, -.015, .005]),
    ]
    text = json.dumps(summary, indent=2)
    (folder / "independent-verification.json").write_text(text + "\n", encoding="utf-8")
    print(text)
