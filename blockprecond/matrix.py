"""Block-preconditioner state and exact current-matrix application."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._native import block_update_2x2 as native_block_update
from .layout import BlockLayout


@dataclass
class MatrixVersion:
    version: int
    checksum: str


class BlockPreconditioner:
    """Block-diagonal preconditioner with no cached inverse.

    The default compact representation stores one symmetric 2x2 block as three
    float64 values.  For ``P`` parameters this is ``3P/2`` numeric state
    elements, matching the 1.5P state cap.  Larger blocks are supported through
    the dense NumPy solver path.
    """

    def __init__(
        self,
        layout: BlockLayout,
        packed: Optional[np.ndarray] = None,
        matrices: Optional[list[np.ndarray]] = None,
        *,
        ridge: float = 0.0,
        version: int = 1,
    ) -> None:
        layout.validate_partition()
        self.layout = layout
        self.ridge = float(ridge)
        self.version = int(version)
        self._checksum = ""

        if layout.block_size == 2 and layout.n_params % 2 == 0 and matrices is None:
            if packed is None:
                packed = self._default_packed(layout.num_blocks)
            packed = np.asarray(packed, dtype=np.float64)
            if packed.shape != (layout.num_blocks, 3):
                raise ValueError("packed must have shape (num_blocks, 3)")
            if not np.all(np.isfinite(packed)):
                raise ValueError("packed block matrix contains non-finite values")
            self.packed = packed.copy()
            self.matrices = None
        else:
            if matrices is None:
                matrices = [
                    np.eye(size, dtype=np.float64) for size in layout.block_sizes
                ]
            if len(matrices) != layout.num_blocks:
                raise ValueError("matrices length must equal num_blocks")
            self.matrices = [np.asarray(matrix, dtype=np.float64).copy() for matrix in matrices]
            self.packed = None
            for block_id, matrix in enumerate(self.matrices):
                if matrix.shape != (layout.block_sizes[block_id],) * 2:
                    raise ValueError("block matrix shape does not match layout")
                if not np.all(np.isfinite(matrix)):
                    raise ValueError("block matrix contains non-finite values")

        self._zero_block_ids = self._find_zero_blocks()
        self._refresh_checksum()

    @staticmethod
    def _default_packed(num_blocks: int) -> np.ndarray:
        rng = np.random.default_rng(20261211)
        packed = np.empty((num_blocks, 3), dtype=np.float64)
        packed[:, 0] = rng.uniform(0.8, 2.6, size=num_blocks)
        packed[:, 2] = rng.uniform(0.8, 2.6, size=num_blocks)
        packed[:, 1] = rng.uniform(-0.35, 0.35, size=num_blocks) * np.minimum(
            packed[:, 0], packed[:, 2]
        )
        return packed

    def _find_zero_blocks(self) -> tuple[int, ...]:
        zero: list[int] = []
        if self.packed is not None:
            mask = np.all(self.packed == 0.0, axis=1)
            zero.extend(int(block) for block in np.flatnonzero(mask))
        else:
            for block_id, matrix in enumerate(self.matrices or []):
                if np.all(matrix == 0.0):
                    zero.append(block_id)
        return tuple(zero)

    @property
    def zero_block_ids(self) -> tuple[int, ...]:
        return self._zero_block_ids

    @property
    def checksum(self) -> str:
        return self._checksum

    @property
    def state_elements(self) -> int:
        if self.packed is not None:
            return int(self.packed.size)
        return int(sum(matrix.size for matrix in self.matrices or []))

    @property
    def state_ratio(self) -> float:
        return self.state_elements / max(1, self.layout.n_params)

    def _refresh_checksum(self) -> None:
        if self.packed is not None:
            payload = self.packed.tobytes() + self.layout.fingerprint().encode()
        else:
            digest = hashlib.sha256(self.layout.fingerprint().encode())
            for matrix in self.matrices or []:
                digest.update(matrix.tobytes())
            payload = digest.digest()
        self._checksum = hashlib.sha256(payload).hexdigest()[:24]

    def replace_packed(
        self,
        packed: np.ndarray,
        *,
        bump_version: bool = True,
        in_place: bool = False,
    ) -> None:
        if self.packed is None:
            raise TypeError("this preconditioner uses dense block matrices")
        packed = np.asarray(packed, dtype=np.float64)
        if packed.shape != self.packed.shape:
            raise ValueError("replacement packed shape does not match current layout")
        if not np.all(np.isfinite(packed)):
            raise ValueError("replacement matrix contains non-finite values")
        if in_place:
            self.packed[:] = packed
        else:
            self.packed = packed.copy()
        self._zero_block_ids = self._find_zero_blocks()
        if bump_version:
            self.version += 1
        self._refresh_checksum()

    def set_block(self, block_id: int, matrix: np.ndarray) -> None:
        if not 0 <= block_id < self.layout.num_blocks:
            raise IndexError("block id out of range")
        matrix = np.asarray(matrix, dtype=np.float64)
        if self.packed is not None:
            if matrix.shape != (2, 2):
                raise ValueError("2x2 packed preconditioner requires a 2x2 block")
            self.packed[block_id, 0] = matrix[0, 0]
            self.packed[block_id, 1] = matrix[0, 1]
            self.packed[block_id, 2] = matrix[1, 1]
        else:
            expected = self.layout.block_sizes[block_id]
            if matrix.shape != (expected, expected):
                raise ValueError("block matrix shape does not match layout")
            self.matrices[block_id] = matrix.copy()
        self._zero_block_ids = self._find_zero_blocks()
        self.version += 1
        self._refresh_checksum()

    def _numpy_update_2x2(
        self,
        packed: np.ndarray,
        gradient: np.ndarray,
        parameter: np.ndarray,
        alpha: float,
        direction: Optional[np.ndarray],
    ) -> None:
        blocks = packed.shape[0]
        grad_blocks = gradient.reshape(blocks, 2)
        param_blocks = parameter.reshape(blocks, 2)
        a = packed[:, 0]
        off = packed[:, 1]
        c = packed[:, 2]
        g0 = grad_blocks[:, 0]
        g1 = grad_blocks[:, 1]
        determinant = a * c - off * off
        zero_mask = (a == 0.0) & (off == 0.0) & (c == 0.0)
        safe_det = np.where(zero_mask, 1.0, determinant)
        if np.any(~zero_mask & ((safe_det <= 0.0) | ~np.isfinite(safe_det))):
            raise np.linalg.LinAlgError("a non-zero 2x2 block is not positive definite")
        inverse_det = 1.0 / safe_det
        d0 = -(c * g0 - off * g1) * inverse_det
        d1 = -(-off * g0 + a * g1) * inverse_det
        d0 = np.where(zero_mask, -g0, d0)
        d1 = np.where(zero_mask, -g1, d1)
        if direction is not None:
            direction_blocks = direction.reshape(blocks, 2)
            direction_blocks[:, 0] = d0
            direction_blocks[:, 1] = d1
        param_blocks[:, 0] += alpha * d0
        param_blocks[:, 1] += alpha * d1

    def apply_update(
        self,
        parameter: np.ndarray,
        gradient: np.ndarray,
        alpha: float,
        direction: Optional[np.ndarray] = None,
        *,
        block_range: tuple[int, int] | None = None,
        use_native: bool = True,
    ) -> None:
        """Apply ``parameter -= alpha * M^{-1} gradient`` for current blocks."""
        if parameter.shape != (self.layout.n_params,) or gradient.shape != parameter.shape:
            raise ValueError("parameter and gradient must have layout length")
        if direction is not None and direction.shape != parameter.shape:
            raise ValueError("direction must have parameter shape")

        if self.packed is not None:
            if block_range is None:
                packed = self.packed
                grad_view = gradient
                param_view = parameter
                direction_view = direction
            else:
                start_block, end_block = block_range
                start_coordinate = 2 * start_block
                end_coordinate = 2 * end_block
                packed = self.packed[start_block:end_block]
                grad_view = gradient[start_coordinate:end_coordinate]
                param_view = parameter[start_coordinate:end_coordinate]
                direction_view = (
                    direction[start_coordinate:end_coordinate] if direction is not None else None
                )

            if use_native:
                try:
                    native_block_update(packed, grad_view, param_view, alpha, direction_view)
                    return
                except (RuntimeError, np.linalg.LinAlgError, ValueError):
                    if not use_native:
                        raise
            self._numpy_update_2x2(
                packed, grad_view, param_view, alpha, direction_view
            )
            return

        start_block, end_block = block_range or (0, self.layout.num_blocks)
        for block_id in range(start_block, end_block):
            interval = self.layout.block_slice(block_id)
            g = gradient[interval]
            p = parameter[interval]
            matrix = self.matrices[block_id] + self.ridge * np.eye(
                self.layout.block_sizes[block_id], dtype=np.float64
            )
            if block_id in self._zero_block_ids:
                block_direction = -g
            else:
                block_direction = np.linalg.solve(matrix, -g)
            if direction is not None:
                direction[interval] = block_direction
            p[:] += alpha * block_direction

    def solve_block(self, block_id: int, gradient: np.ndarray) -> np.ndarray:
        start, end = self.layout.block_interval(block_id)
        g = np.asarray(gradient, dtype=np.float64)
        if g.shape != (end - start,):
            raise ValueError("gradient has wrong block length")
        if self.packed is not None:
            packed = self.packed[block_id]
            result = np.empty(2, dtype=np.float64)
            self._numpy_update_2x2(
                packed[None, :],
                g,
                np.zeros(2, dtype=np.float64),
                1.0,
                result,
            )
            return result
        matrix = self.matrices[block_id] + self.ridge * np.eye(end - start)
        if block_id in self._zero_block_ids:
            return -g
        return np.linalg.solve(matrix, -g)
