import logging
import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LinearRegression
from typing import Tuple
import json

from system_type import SystemType

def load_test_data(filename: str) -> dict:
    with open(filename) as f:
        return json.load(f)

def to_array(data: dict, key: str) -> NDArray[np.float64]:
    return np.array(data[key], dtype=np.float64)

def add_acceleration(data: NDArray[np.float64]) -> NDArray[np.float64]:
    time = data[:, 0]
    velocity = data[:, 2]
    acceleration = np.gradient(velocity, time)
    return np.column_stack((data, acceleration))

def fit_feedforward_model(*datasets: NDArray[np.float64]) -> Tuple[float, float, float]:
    combined = np.vstack(datasets)
    vel = combined[:, 2]
    acc = combined[:, 4]
    torque = combined[:, 3]
    x = np.column_stack([np.sign(vel), vel, acc])
    model = LinearRegression(fit_intercept=False).fit(x, torque)
    return tuple(model.coef_)

def fit_gravity_model(gravity_hold: NDArray[np.float64], system_type: SystemType) -> float:
    angles_or_positions = gravity_hold[:, 0]
    torques = gravity_hold[:, 1]

    if system_type == SystemType.ELEVATOR:
        # Linear relation: torque = kG * position
        Xg = angles_or_positions.reshape(-1, 1)
    elif system_type == SystemType.WRIST:
        # Cosine relation: torque = kG * cos(angle)
        from numpy import cos, radians
        Xg = cos(radians(angles_or_positions)).reshape(-1, 1)
    else:  # SIMPLE
        # No gravity compensation
        return 0.0

    model = LinearRegression(fit_intercept=False).fit(Xg, torques)
    return model.coef_[0]

def analyze(log_filename: str, system_type: SystemType):
    data = load_test_data(log_filename)
    quasistatic_forward = add_acceleration(to_array(data, "quasistatic-forward"))
    quasistatic_reverse = add_acceleration(to_array(data, "quasistatic-reverse"))
    dynamic_forward = add_acceleration(to_array(data, "dynamic-forward"))
    dynamic_reverse = add_acceleration(to_array(data, "dynamic-reverse"))
    gravity_hold = to_array(data, "gravity-hold")

    logging.info("Fitting FeedForward Model..")
    kS, kV, kA = fit_feedforward_model(
        quasistatic_forward, quasistatic_reverse, dynamic_forward, dynamic_reverse
    )
    logging.info(f"Finished FeedForward Model!\n kS: {kS:.5f}, kV: {kV:.5f}, kA: {kA:.5f}")

    logging.info("Finding kG..")
    kG = fit_gravity_model(gravity_hold, system_type)
    logging.info(f"Finished Gravity Model!\n kG: {kG:.5f}")

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    logging.info("Loading logging data..")
    system_type = SystemType.ELEVATOR
    filename = "test_data.json"
    analyze(filename, system_type)


if __name__ == "__main__":
    main()
