"""Публичная multi-index модель на общем HPAO-движке."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np

from ...engine.common import utils
from ...engine.common.index_fit import fit_index
from ...engine.common.logger import IndexProfiler
from ...solver.ao import solve as solve_ao
from ...solver.direct_wls import solve as solve_direct_wls
from ...solver.grassman import solve as solve_grassman
from ...solver.loo1_wls import solve as solve_loo1_wls
from ...solver.LSMR import HPAOResult, solve as solve_lsmr
from ..ADP_Config import ADP_Config
from ..ADP_Solver import ADP_solver
from ..ADP_Statistic import ADP_Statistics
from ..loo1_wls import LOO1WLSConfig
from . import ADP_multi_index_utils as model_utils
from .ADP_multi_index_result import ADP_multi_index_result


class ADP_multi_index:
    def __init__(
        self,
        index_dim: int,
        config: ADP_Config | None = None,
        solver: ADP_solver | None = None,
    ) -> None:
        """Выбрать актуальный HPAO solver; custom solver возвращает HPAOResult."""
        self.index_dim = model_utils.validate_index_dim(index_dim)
        self.config = config or ADP_Config()
        if solver is None:
            if self.config.estimator == "loo1_wls":
                self.solver = ADP_solver(solve_loo1_wls)
            elif self.config.estimator == "direct_wls":
                self.solver = ADP_solver(solve_direct_wls, max_steps=5, tol=1e-6)
            elif self.config.whitened_moments is not None:
                self.solver = ADP_solver(solve_ao, max_steps=5)
            else:
                self.solver = ADP_solver(solve_lsmr, max_steps=5, tol=1e-6)
        else:
            self.solver = solver
        self.ADP_multi_index_result = ADP_multi_index_result

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        progress: Callable[[dict], None] | None = None,
    ) -> ADP_multi_index:
        """Оценить индекс тем же outer-циклом и seed scheme, что CLI.

        ESTIMATOR: используется HPAO, normalized statistics для estimator=new,
        выбор best/last и независимые потоки centers/init/directions.
        """
        config, solver = self.config, self.solver
        solve_fn: Callable[..., HPAOResult]
        if config.estimator == "loo1_wls":
            if config.gpu:
                raise NotImplementedError(
                    "estimator='loo1_wls' does not support gpu=True"
                )
            if solver.method in (solve_lsmr, solve_grassman):
                raise ValueError(
                    "estimator='loo1_wls' requires ADP.solver.loo1_wls.solve"
                )
            if "config" in solver.settings:
                raise ValueError("duplicate solver settings: config")
            loo1_cfg = config.loo1_wls or LOO1WLSConfig()

            def _solve_loo1(
                index: np.ndarray,
                training_X: np.ndarray,
                neighborhoods: object,
            ) -> HPAOResult:
                return solver.method(
                    index,
                    training_X,
                    neighborhoods,
                    config=loo1_cfg,
                    **solver.settings,
                )

            solve_fn = _solve_loo1
            use_metric_context = False
        elif config.estimator == "direct_wls":
            if config.gpu:
                raise NotImplementedError(
                    "estimator='direct_wls' does not support gpu=True"
                )
            if solver.method in (solve_lsmr, solve_grassman, solve_loo1_wls):
                raise ValueError(
                    "estimator='direct_wls' requires ADP.solver.direct_wls.solve"
                )

            def _solve_direct(
                index: np.ndarray,
                context: object,
            ) -> HPAOResult:
                return solver.method(
                    index,
                    context,
                    lambda_prox=config.lambda_penalty,
                    **solver.settings,
                )

            solve_fn = _solve_direct
            use_metric_context = False
        else:
            if config.gpu_solver and solver.method not in (solve_lsmr, solve_grassman):
                raise NotImplementedError(
                    "gpu_solver supports built-in LSMR or Grassmann; "
                    "use gpu=True, gpu_solver=False for CPU solvers"
                )
            wm_cfg = config.whitened_moments
            active_guard = (
                wm_cfg.guard
                if (
                    wm_cfg is not None
                    and wm_cfg.guard is not None
                    and wm_cfg.guard.radius < 1.0
                )
                else None
            )
            if active_guard is not None and solver.method is not solve_ao:
                raise ValueError(
                    "active TrajectoryGuard requires ADP.solver.ao.solve"
                )

            def _solve_hpao(
                index: np.ndarray,
                statistics: ADP_Statistics,
                **metric_context: object,
            ) -> HPAOResult:
                extra = dict(metric_context)
                if active_guard is not None:
                    extra["guard"] = active_guard
                return solver.fit_current(
                    statistics,
                    index,
                    normalized=config.estimator == "new",
                    lambda_prox=config.lambda_penalty,
                    **extra,
                )

            solve_fn = _solve_hpao
            use_metric_context = solver.settings.get("metric_power", 0) != 0

        profiler = IndexProfiler()
        try:
            fitted = fit_index(
                X,
                Y,
                config=config,
                mode="multi",
                index_dim=self.index_dim,
                profiler=profiler,
                solver_metric_context=use_metric_context,
                solve=solve_fn,
                progress=progress,
                trace_indices=True,
            )
        finally:
            profiler.finish()
            self.profile_ = profiler.model_profile()

        result = self.ADP_multi_index_result(
            beta_init=fitted.initial_index.T.copy(),
            beta_final=fitted.index.T.copy(),
            trace=cast(list[dict], fitted.metadata["trace"]),
            stop_reason=cast(str, fitted.metadata["stop_reason"]),
        )
        self.result_ = result
        self.beta_ = result.beta_final
        self.trace_ = result.trace
        self.coefficients_ = fitted.coefficients.copy()
        self.solver_diagnostics_ = [row["solver"] for row in self.trace_]
        self.effective_parameters_ = dict(fitted.metadata)
        self.effective_parameters_.update(
            gpu=config.gpu,
            gpu_solver=config.gpu_solver,
            smart_weights=config.smart_weights,
            h_min=config.h_min,
        )
        self.n_features_in_ = fitted.index.shape[-1]
        self.effective_parameters_["index_dim"] = self.index_dim
        self.basis_ = self.beta_
        self.eigenvalues_ = fitted.eigenvalues.copy()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Преобразовать наблюдения в координаты оценённого EDR-базиса."""
        self._check_fitted()
        return utils._prepare_transform(X, self.n_features_in_) @ self.basis_

    def _check_fitted(self) -> None:
        """Проверить наличие результата fit."""
        model_utils.require_fitted(self)
