from __future__ import annotations

import numpy as np

from .constants import (
    DEFAULT_INITIAL_VELOCITY_VARIANCE,
    DEFAULT_MEASUREMENT_NOISE,
    DEFAULT_PROCESS_NOISE,
    DEFAULT_VELOCITY_THRESHOLD,
)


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
        z = np.asarray(measurement, dtype=float)
        if self.x is None:
            self.initialize(z[0], z[1])
            return [float(self.x[0]), float(self.x[1])]
        F = self._F(dt)
        Q = self._Q(dt)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        R = np.eye(2) * self.r
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ (z - self.H @ x_pred)
        self.P = (np.eye(self.DIM) - K @ self.H) @ P_pred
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
        z = np.asarray(measurement, dtype=float)
        if self.x is None:
            self.initialize(z[0], z[1])
            return [float(self.x[0]), float(self.x[1])]
        F = self._F(dt)
        Q = self._Q(dt)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        R = np.eye(2) * self.r
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ (z - self.H @ x_pred)
        self.P = (np.eye(self.DIM) - K @ self.H) @ P_pred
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
