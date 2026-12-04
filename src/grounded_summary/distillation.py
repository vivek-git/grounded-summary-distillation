"""Numerical reference for text-anchor representation distillation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite 2D matrix")
    return result


@dataclass(frozen=True)
class ProcrustesMap:
    teacher_mean: np.ndarray
    student_mean: np.ndarray
    rotation: np.ndarray
    scale: float
    effective_rank: int
    scale_rule: str

    def transform(self, teacher_states: np.ndarray) -> np.ndarray:
        states = _matrix(teacher_states, "teacher_states")
        if states.shape[1] != self.rotation.shape[0]:
            raise ValueError("Teacher hidden width does not match fitted map")
        return self.student_mean + self.scale * (states - self.teacher_mean) @ self.rotation


def fit_procrustes(teacher_states: np.ndarray, student_states: np.ndarray,
                   scale_rule: str = "frobenius_ratio") -> ProcrustesMap:
    teacher = _matrix(teacher_states, "teacher_states")
    student = _matrix(student_states, "student_states")
    if teacher.shape[0] != student.shape[0] or teacher.shape[0] < 2:
        raise ValueError("Need at least two paired anchor states")
    teacher_mean, student_mean = teacher.mean(axis=0), student.mean(axis=0)
    x, y = teacher - teacher_mean, student - student_mean
    x_norm, y_norm = np.linalg.norm(x), np.linalg.norm(y)
    if min(x_norm, y_norm) <= np.finfo(np.float64).eps:
        raise ValueError("Cannot align collapsed representations")
    u, singular_values, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    rotation = u @ vt
    if scale_rule == "frobenius_ratio":
        scale = y_norm / x_norm
    elif scale_rule == "least_squares":
        projected = x @ rotation
        denominator = np.sum(projected ** 2)
        if denominator <= np.finfo(np.float64).eps:
            raise ValueError("Degenerate projected teacher states")
        scale = np.sum(projected * y) / denominator
    else:
        raise ValueError("Unknown scale rule")
    cutoff = singular_values[0] * max(x.shape[1], y.shape[1]) * np.finfo(np.float64).eps
    rank = int(np.count_nonzero(singular_values > cutoff))
    if rank == 0:
        raise ValueError("No paired covariance signal")
    return ProcrustesMap(teacher_mean, student_mean, rotation, float(scale), rank, scale_rule)


def cosine_representation_loss(student: np.ndarray, mapped_teacher: np.ndarray) -> float:
    student, teacher = _matrix(student, "student"), _matrix(mapped_teacher, "mapped_teacher")
    if student.shape != teacher.shape:
        raise ValueError("Mapped states must have the same shape")
    sn, tn = np.linalg.norm(student, axis=1), np.linalg.norm(teacher, axis=1)
    valid = (sn > 1e-12) & (tn > 1e-12)
    if not valid.any():
        raise ValueError("No nonzero aligned anchors")
    cosine = np.sum(student[valid] * teacher[valid], axis=1) / (sn[valid] * tn[valid])
    return float(np.mean(1.0 - np.clip(cosine, -1.0, 1.0)))
