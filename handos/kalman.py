from __future__ import annotations

import numpy as np

from .constants import (
    DEFAULT_INITIAL_VELOCITY_VARIANCE,
    DEFAULT_MEASUREMENT_NOISE,
    DEFAULT_PROCESS_NOISE,
    DEFAULT_VELOCITY_THRESHOLD,
)

# Floor on measurement variance so R stays positive-definite and S is never
# singular even if a caller passes measurement_noise=0 (infinite trust).
MIN_MEASUREMENT_VARIANCE = 1e-9


def _validate_step(measurement, dt: float) -> np.ndarray:
    if not dt > 0:  # also rejects NaN, which would silently corrupt the state
        raise ValueError("dt must be a positive, finite number")
    z = np.asarray(measurement, dtype=float)
    if z.shape != (2,) or not np.all(np.isfinite(z)):
        raise ValueError("measurement must be two finite values")
    return z


def _predict_update(x, P, F, Q, H, r, z, dim):
    """One Kalman predict/update step using the numerically stable Joseph form."""
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    R = np.eye(H.shape[0]) * max(float(r), MIN_MEASUREMENT_VARIANCE)
    S = H @ P_pred @ H.T + R
    # K = P_pred @ H.T @ inv(S), solved rather than inverted for stability.
    K = np.linalg.solve(S, (P_pred @ H.T).T).T
    ikh = np.eye(dim) - K @ H
    x_new = x_pred + K @ (z - H @ x_pred)
    # Joseph form keeps P symmetric positive-semidefinite under FP pressure.
    P_new = ikh @ P_pred @ ikh.T + K @ R @ K.T
    return x_new, P_new


class KalmanCV:
    """Constant-velocity Kalman filter. State vector: [x, y, vx, vy]."""

    DIM = 4

    def __init__(
        self,
        process_noise: float = DEFAULT_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_MEASUREMENT_NOISE,
    ) -> None:
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    @property
    def state(self) -> np.ndarray:
        return np.zeros(self.DIM) if self.x is None else self.x.copy()

    @property
    def velocity(self) -> np.ndarray:
        return np.zeros(2) if self.x is None else self.x[2:4].copy()

    def initialize(self, x: float, y: float) -> None:
        self.x = np.array([x, y, 0.0, 0.0])
        v = DEFAULT_INITIAL_VELOCITY_VARIANCE
        self.P = np.diag([1.0, 1.0, v, v])

    def _F(self, dt: float) -> np.ndarray:
        return np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=float,
        )

    def _Q(self, dt: float) -> np.ndarray:
        dt2 = dt * dt
        dt3 = dt2 * dt
        return self.q * np.array(
            [
                [dt3 / 3, 0, dt2 / 2, 0],
                [0, dt3 / 3, 0, dt2 / 2],
                [dt2 / 2, 0, dt, 0],
                [0, dt2 / 2, 0, dt],
            ]
        )

    def update(self, measurement, dt: float) -> list[float]:
        z = _validate_step(measurement, dt)
        if self.x is None:
            self.initialize(z[0], z[1])
            return [float(self.x[0]), float(self.x[1])]
        self.x, self.P = _predict_update(
            self.x, self.P, self._F(dt), self._Q(dt), self.H, self.r, z, self.DIM
        )
        return [float(self.x[0]), float(self.x[1])]

    def predict(self, dt: float) -> list[float]:
        if self.x is None:
            return [0.0, 0.0]
        p = self._F(dt) @ self.x
        return [float(p[0]), float(p[1])]


class KalmanCA:
    """Constant-acceleration Kalman filter. State: [x, y, vx, vy, ax, ay]."""

    DIM = 6
    _AXES = ((0, 2, 4), (1, 3, 5))

    def __init__(
        self,
        process_noise: float = DEFAULT_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_MEASUREMENT_NOISE,
    ) -> None:
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.H = np.zeros((2, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    @property
    def state(self) -> np.ndarray:
        return np.zeros(self.DIM) if self.x is None else self.x.copy()

    @property
    def velocity(self) -> np.ndarray:
        return np.zeros(2) if self.x is None else self.x[2:4].copy()

    def initialize(self, x: float, y: float) -> None:
        self.x = np.array([x, y, 0.0, 0.0, 0.0, 0.0])
        v = DEFAULT_INITIAL_VELOCITY_VARIANCE
        self.P = np.diag([1.0, 1.0, v, v, v, v])

    def _F(self, dt: float) -> np.ndarray:
        h = 0.5 * dt * dt
        return np.array(
            [
                [1, 0, dt, 0, h, 0],
                [0, 1, 0, dt, 0, h],
                [0, 0, 1, 0, dt, 0],
                [0, 0, 0, 1, 0, dt],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        )

    def _Q(self, dt: float) -> np.ndarray:
        g = np.array([dt ** 3 / 6.0, dt ** 2 / 2.0, dt])
        block = self.q * np.outer(g, g)
        Q = np.zeros((6, 6))
        for axis in self._AXES:
            for i, ri in enumerate(axis):
                for j, cj in enumerate(axis):
                    Q[ri, cj] = block[i, j]
        return Q

    def update(self, measurement, dt: float) -> list[float]:
        z = _validate_step(measurement, dt)
        if self.x is None:
            self.initialize(z[0], z[1])
            return [float(self.x[0]), float(self.x[1])]
        self.x, self.P = _predict_update(
            self.x, self.P, self._F(dt), self._Q(dt), self.H, self.r, z, self.DIM
        )
        return [float(self.x[0]), float(self.x[1])]

    def predict(self, dt: float) -> list[float]:
        if self.x is None:
            return [0.0, 0.0]
        p = self._F(dt) @ self.x
        return [float(p[0]), float(p[1])]


class AdaptiveKalman:
    """Selects CV or CA by velocity magnitude, migrating shared state."""

    def __init__(
        self,
        velocity_threshold: float = DEFAULT_VELOCITY_THRESHOLD,
        process_noise: float = DEFAULT_PROCESS_NOISE,
        measurement_noise: float = DEFAULT_MEASUREMENT_NOISE,
    ) -> None:
        self.threshold = float(velocity_threshold)
        self.cv = KalmanCV(process_noise, measurement_noise)
        self.ca = KalmanCA(process_noise, measurement_noise)
        self._active = self.cv

    @property
    def active_model(self) -> str:
        return "cv" if self._active is self.cv else "ca"

    @property
    def velocity(self) -> np.ndarray:
        return self._active.velocity

    def update(self, measurement, dt: float) -> list[float]:
        out = self._active.update(measurement, dt)
        speed = float(np.linalg.norm(self._active.velocity))
        target = self.ca if speed >= self.threshold else self.cv
        if target is not self._active:
            self._migrate(self._active, target)
            self._active = target
        return out

    def predict(self, dt: float) -> list[float]:
        return self._active.predict(dt)

    @staticmethod
    def _migrate(src, dst) -> None:
        if src.x is None:
            return
        v = DEFAULT_INITIAL_VELOCITY_VARIANCE
        if dst.DIM >= src.DIM:  # CV -> CA: keep x,y,vx,vy; zero accel
            dst.x = np.zeros(dst.DIM)
            dst.x[:4] = src.x[:4]
            dst.P = np.diag([1.0, 1.0, v, v, v, v])
            dst.P[:4, :4] = src.P[:4, :4]
        else:  # CA -> CV: drop acceleration
            dst.x = src.x[:4].copy()
            dst.P = src.P[:4, :4].copy()


__all__ = ["KalmanCV", "KalmanCA", "AdaptiveKalman"]
