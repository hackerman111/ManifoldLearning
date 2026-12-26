"""Общий single/multi outer-цикл для моделей и CLI; HPAO statistics/solver."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import cast

import numpy as np

from ...core.ADP_Config import ADP_Config
from ...core.ADP_Statistic import ADP_Statistics
from ...core.experimental_centers import AdaptiveCentersConfig
from ...core.loo1_wls import LOO1WLSConfig
from ...core.whitened_moments import WhitenedMomentsConfig
from ...solver.direct_wls import build_direct_wls_context
from ...solver.LSMR import HPAOResult
from . import utils
from .calculus import (
    calculate_alpha_k,
    calculate_rho_k,
    generate_isotropic_proj,
    generate_multi_proj,
    generate_proj,
    pairwise_distance2,
    search_bandwidth,
)
from .control_variate import (
    ControlVariateDiagnostics,
    calculate_control_variate_statistics,
    fit_cross_fitted_mixture,
)
from .experimental_geometry import projected_components
from .experimental_step import (
    experimental_metadata,
    experimental_statistics,
    validate_experiment,
)
from .gaussian_refine import refine_gaussian, subspace_distance_fast
from .initialize import (
    initialize_basis_local_with_spectrum,
    initialize_basis_pilot,
    initialize_basis_random,
)
from .logger import IndexProfiler
from .loo1_wls import (
    _calculate_multi_weight_streaming,
    build_loo1_neighborhoods,
    calculate_alpha_k_streaming,
    compute_loo1_step_observables,
    initialize_basis_local_streaming,
    search_bandwidth_streaming,
    select_safe_step,
    subcritical_eigenvalues,
)
from .statistic import calculate_statistics
from .weights import calculate_multi_weight, calculate_weight
from .whitened_moments import (
    WhitenedMomentsDiagnostics,
    calculate_whitened_statistics,
)


@dataclass(frozen=True, slots=True)
class IndexFitResult:
    """Результат outer-цикла; multi index хранится строками (m,d)."""

    initial_index: np.ndarray
    index: np.ndarray
    coefficients: np.ndarray
    eigenvalues: np.ndarray
    metadata: dict[str, object]


def validate_sizes(
    config: ADP_Config, mode: str, n: int, d: int, index_dim: int
) -> tuple[int, int, int]:
    """Проверить размеры и training split до построения статистик."""
    if mode not in {"single", "multi"}:
        raise ValueError("mode must be single or multi")
    if n < 2:
        raise ValueError("n must be at least two")
    if config.index_init != "random" and n <= d + 1:
        raise ValueError("n must exceed d + 1 unless index_init is random")
    if mode == "single" and index_dim != 1:
        raise ValueError("index_dim must equal 1 in single mode")
    if mode == "multi" and not 1 <= index_dim < d:
        raise ValueError("index_dim must lie between 1 and d - 1 in multi mode")
    if mode == "single" and config.index_init == "pilot":
        raise ValueError("pilot initialization is multi-index only")
    n_lin = config.N_lin or 2 * d
    n_centers = config.N_J or n
    n_directions = (
        0
        if config.estimator in {"loo1_wls", "direct_wls"}
        else (config.N_phi or min(config.N_loc, d))
    )
    utils._check_model_sizes(
        n,
        d,
        config.N_loc,
        n_lin,
        n_centers,
        config.index_init,
    )
    if config.training_set == "exclude_centers":
        training_size = n - n_centers
        if training_size < 2:
            raise ValueError("excluding center indices leaves fewer than two rows")
        if config.N_loc > training_size:
            raise ValueError("N_loc cannot exceed the training-set size")
        if config.index_init in {"local", "local-cv"} and n_lin > training_size:
            raise ValueError("N_lin cannot exceed the training-set size")
    if (
        mode == "multi"
        and config.estimator not in {"loo1_wls", "direct_wls"}
        and n_directions <= index_dim
    ):
        raise ValueError("N_phi must exceed index_dim in multi mode")
    return n_lin, n_centers, n_directions


def _initial_index(
    mode: str,
    d: int,
    index_dim: int,
    config: ADP_Config,
    X: np.ndarray,
    Y: np.ndarray,
    centers: np.ndarray,
    distance2: np.ndarray,
    n_lin: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Построить исходный индекс и спектр по текущему протоколу CLI."""
    if config.index_init == "random":
        basis = initialize_basis_random(rng, d, index_dim)
        spectrum = np.empty(0)
    elif config.index_init == "pilot":
        basis = initialize_basis_pilot(
            X,
            Y,
            index_dim,
            seed=config.seed,
        )
        spectrum = np.empty(0)
    else:
        basis, spectrum = initialize_basis_local_with_spectrum(
            X,
            Y,
            centers,
            distance2,
            n_lin,
            config.kernel,
            config.local_ridge,
            index_dim,
            mass_weighted=config.estimator in {"new", "direct_wls"},
            **({"ridge_selection": "loo"} if config.index_init == "local-cv" else {}),
        )
    index = basis[:, 0] if mode == "single" else basis.T
    return index, spectrum


def canonical_index(
    mode: str,
    result: HPAOResult,
    prior: np.ndarray,
    *,
    mass: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Проверить индекс и канонизировать multi basis через малый фактор."""
    index = np.array(result.index, dtype=float, copy=True)
    if mode == "single":
        norm = np.linalg.norm(index)
        if index.shape != prior.shape or not np.isfinite(norm) or norm == 0:
            raise RuntimeError("single-index solver returned an invalid index")
        index /= norm
        if np.dot(index, prior) < 0:
            index = -index
        return index, np.ones(1)

    coefficients = np.asarray(result.coefficients, dtype=float)
    if index.shape != prior.shape or coefficients.shape[1:] != (index.shape[0],):
        raise RuntimeError("multi-index solver returned incompatible shapes")
    if not all(np.all(np.isfinite(value)) for value in (index, coefficients)):
        raise RuntimeError("multi-index solver returned non-finite values")
    if not np.allclose(
        index @ index.T,
        np.eye(index.shape[0]),
        rtol=1e-8,
        atol=1e-10,
    ):
        raise RuntimeError("multi-index solver returned a non-orthonormal index")

    if mass is None:
        weighted_coefficients = coefficients
    else:
        # ESTIMATOR: новая версия использует G=sum_j mass_j l_j l_j^T.
        mass = np.asarray(mass, dtype=float)
        if mass.shape != (len(coefficients),):
            raise RuntimeError("multi-index mass has incompatible shape")
        if not np.all(np.isfinite(mass)) or np.any(mass <= 0):
            raise RuntimeError("multi-index mass must be finite and positive")
        weighted_coefficients = np.sqrt(mass)[:, None] * coefficients

    # EXACT при заданных mass: SVD малого фактора без структурной d x d матрицы.
    _, singular_values, right_vectors = np.linalg.svd(
        weighted_coefficients,
        full_matrices=False,
    )
    values = np.square(singular_values)
    threshold = (
        np.finfo(float).eps
        * max(weighted_coefficients.shape)
        * (singular_values[0] if len(singular_values) else 0.0)
    )
    if len(values) < index.shape[0] or singular_values[index.shape[0] - 1] <= threshold:
        raise RuntimeError("local coefficients do not identify a multi-index")
    index = right_vectors @ index
    signs = np.sign(index[np.arange(len(index)), np.argmax(np.abs(index), axis=1)])
    index *= np.where(signs == 0, 1.0, signs)[:, None]
    return index, values / values[0]


def _localization_eigenvalues(
    eigenvalues: np.ndarray,
    experiment: AdaptiveCentersConfig,
    experimental_active: bool,
    wm_cfg: WhitenedMomentsConfig | None,
) -> np.ndarray:
    """Map canonical squared singular values to localization tensor weights."""
    if wm_cfg is not None:
        if wm_cfg.spectrum_beta == 0.0:
            loc = np.ones_like(eigenvalues, dtype=float)
        else:
            loc = np.power(
                np.clip(eigenvalues, 0.0, None), 0.5 * wm_cfg.spectrum_beta
            )
    else:
        loc = eigenvalues
    if experimental_active:
        loc = np.maximum(loc, experiment.lambda_floor)
    return loc


def fit_index(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    config: ADP_Config,
    mode: str,
    index_dim: int,
    solve: Callable[..., HPAOResult],
    profiler: IndexProfiler,
    progress: Callable[[dict], None] | None = None,
    quality: Callable[[np.ndarray], float] | None = None,
    displacement_scale: float | None = None,
    trace_indices: bool = False,
    solver_metric_context: bool = False,
    statistics_function: Callable[..., ADP_Statistics] | None = None,
) -> IndexFitResult:
    """Выполнить текущий estimator; truth используется только внешней метрикой.

    X=(n,d), Y=(n,); возвращаются single (d,) либо multi (m,d).
    ESTIMATOR: перенос legacy-классов на этот явно выбранный HPAO-путь
    меняет local refit, нормировку и seed scheme; CLI-формулы сохранены.
    """
    if config.estimator == "loo1_wls":
        if mode != "multi":
            raise NotImplementedError(
                "estimator='loo1_wls' is only implemented for multi-index models"
            )
        if config.gpu:
            raise NotImplementedError("estimator='loo1_wls' does not support gpu=True")
        return _fit_multi_loo1_wls(
            X,
            Y,
            config=config,
            index_dim=index_dim,
            solve=solve,
            profiler=profiler,
            progress=progress,
            quality=quality,
            displacement_scale=displacement_scale,
            trace_indices=trace_indices,
        )

    if config.estimator == "direct_wls" and config.gpu:
        raise NotImplementedError("estimator='direct_wls' does not support gpu=True")

    X, Y = utils._prepare_xy(X, Y, require_overdetermined=config.index_init != "random")
    n, d = X.shape
    n_lin, n_centers, n_directions = validate_sizes(config, mode, n, d, index_dim)
    validate_experiment(config, mode, n_centers, d, index_dim)
    if statistics_function is None:
        statistics_function = calculate_statistics
    gpu_statistics = None
    if config.gpu:
        from ...gpu import require_cupy

        require_cupy()  # Ошибка CUDA до дорогой CPU-инициализации.
    if config.h_min is None:
        raise ValueError("h_min must be configured for the current index engine")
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
    if active_guard is not None and active_guard.reference.shape != (d, index_dim):
        raise ValueError("guard reference shape must match (d, index_dim)")

    center_seed, init_seed, direction_seed = np.random.SeedSequence(config.seed).spawn(
        3
    )
    with profiler.stage("initialization"):
        center_rng = np.random.default_rng(center_seed)
        center_indices = (
            np.arange(n)
            if n_centers == n
            else center_rng.choice(n, size=n_centers, replace=False)
        )
        centers = X[center_indices].copy()
        requested_displacement_scale = displacement_scale
        displacement_scale = 0.0
        if config.center_displacement > 0:
            # ESTIMATOR/data protocol: TeX centers x_j = X_i + nu sigma_X z_j.
            requested_scale = requested_displacement_scale
            displacement_scale = (
                float(requested_scale)
                if requested_scale is not None
                else float(np.sqrt(np.mean(np.var(X, axis=0))))
            )
            if not np.isfinite(displacement_scale) or displacement_scale <= 0:
                raise ValueError("center displacement scale must be positive")
            centers += (
                config.center_displacement
                * displacement_scale
                * center_rng.standard_normal(centers.shape)
            )

        if config.training_set == "exclude_centers":
            # ESTIMATOR/data protocol: testing indices не участвуют в fit.
            training_mask = np.ones(n, dtype=bool)
            training_mask[center_indices] = False
            training_X = X[training_mask]
            training_Y = Y[training_mask]
        else:
            training_X = X
            training_Y = Y
        test_Y = Y[center_indices]

        distance2 = pairwise_distance2(training_X, centers)
        if active_guard is not None:
            ref = active_guard.reference
            index = ref[:, 0].copy() if mode == "single" else ref.T.copy()
            initial_eigenvalues = np.ones(index_dim)
        else:
            index, initial_eigenvalues = _initial_index(
                mode,
                d,
                index_dim,
                config,
                training_X,
                training_Y,
                centers,
                distance2,
                n_lin,
                np.random.default_rng(init_seed),
            )
        if config.gpu:
            from .gpu_statistics import GPUStatistics

            gpu_statistics = GPUStatistics(
                training_X, training_Y, keep_on_device=config.gpu_solver
            )
        initial_index = index.copy()
        initial_quality = quality(index) if quality is not None else None

    with profiler.stage("bandwidth"):
        h = search_bandwidth(
            distance2,
            config.N_loc,
            config.kernel,
            lower=config.h_min,
        )

    direction_rng = np.random.default_rng(direction_seed)
    factor = 1.0
    eigenvalues = np.ones(index_dim)
    diagnostics: dict[str, object] = {}
    trace: list[dict[str, object]] = []
    best_error = float("inf")
    best_iteration = 0
    best_index = index.copy()
    best_eigenvalues = eigenvalues.copy()
    best_diagnostics: dict[str, object] = {}
    best_coefficients = np.empty(0)
    is_direct_wls = config.estimator == "direct_wls"
    normalized = config.estimator in {"new", "direct_wls"}
    weight_estimator = "new" if is_direct_wls else config.estimator
    direction_mode = config.direction_mode
    if direction_mode == "auto":
        direction_mode = "isotropic" if normalized and mode == "multi" else "localized"
    stop_reason = "h_min"
    outer_iteration = 0
    fixed_directions: np.ndarray | None = None
    experiment = config.experimental_centers or AdaptiveCentersConfig()
    experimental_active = experiment.active
    sparse_experiment = experimental_active and (
        experiment.projection_search
        or experiment.projected_statistics
        or experiment.selection != "all"
    )
    if wm_cfg is not None and sparse_experiment:
        raise ValueError(
            "whitened_moments cannot be combined with sparse experimental_centers"
        )
    skip_full_directions = (
        wm_cfg is not None
        and wm_cfg.skip_directions_when_full
        and n_directions >= d
    )
    selection_rng = np.random.default_rng(
        np.random.SeedSequence([cast(int, center_seed.entropy), 92817])
    )
    geometry = None

    if active_guard is not None and active_guard.radius == 0.0:
        stop_reason = "guard_zero_radius"
    else:
        while True:
            directions: np.ndarray | None = None
            if not is_direct_wls and not skip_full_directions:
                with profiler.stage("directions"):
                    if fixed_directions is None:
                        if direction_mode == "isotropic":
                            directions = generate_isotropic_proj(
                                direction_rng,
                                n_centers,
                                n_directions,
                                d,
                            )
                        elif mode == "single":
                            directions = generate_proj(
                                direction_rng,
                                n_centers,
                                n_directions,
                                index,
                                factor,
                            )
                        else:
                            directions = generate_multi_proj(
                                direction_rng,
                                n_centers,
                                n_directions,
                                index.T,
                                eigenvalues,
                                factor,
                            )
                        if not config.redraw_directions:
                            # ESTIMATOR: fixed sketch переиспользует направления
                            # первого шага.
                            fixed_directions = directions
                    else:
                        directions = fixed_directions

            with profiler.stage("statistics"):
                # Keep the direction sampler at the mass-matching scale.
                # Only the window can expand beyond the target mean mass.
                mass_factor = factor
                if outer_iteration > 0 and h < experiment.relax_below_h:
                    factor *= h / experiment.relax_below_h
                localization_eigenvalues = _localization_eigenvalues(
                    eigenvalues, experiment, experimental_active, wm_cfg
                )
                experimental_diagnostic = None
                full_response_mean = None
                effective_tensor = (
                    "orthogonal"
                    if mode == "multi" and outer_iteration == 0
                    else config.multi_tensor
                )
                cv_diag: ControlVariateDiagnostics | None = None
                wm_diag: WhitenedMomentsDiagnostics | None = None
                if sparse_experiment:
                    statistics, full_response_mean, experimental_diagnostic = (
                        experimental_statistics(
                            training_X,
                            training_Y,
                            centers,
                            index.T,
                            localization_eigenvalues,
                            h,
                            factor,
                            distance2,
                            directions,
                            config,
                            effective_tensor,
                            selection_rng,
                            geometry,
                        )
                    )
                else:
                    if mode == "single":
                        weights = calculate_weight(
                            training_X,
                            centers,
                            index,
                            h,
                            factor,
                            config.kernel,
                            block_size=config.batch_size,
                            distance2=distance2,
                            estimator=weight_estimator,
                        )
                    else:
                        weights = calculate_multi_weight(
                            training_X,
                            centers,
                            index.T,
                            localization_eigenvalues,
                            h,
                            factor,
                            config.kernel,
                            block_size=config.batch_size,
                            distance2=distance2,
                            tensor=effective_tensor,
                        )
                    cv_cfg = config.control_variate
                    if is_direct_wls:
                        statistics = build_direct_wls_context(
                            training_X,
                            training_Y,
                            weights,
                            n_centers,
                        )
                    elif wm_cfg is not None:
                        wm_stats, full_response_mean, wm_diag = (
                            calculate_whitened_statistics(
                                training_X,
                                training_Y,
                                weights,
                                directions,
                                index_dim=index_dim,
                                n_centers=n_centers,
                                batch_size=config.batch_size,
                                scale=wm_cfg.scale,
                                rank_rtol=wm_cfg.rank_rtol,
                            )
                        )
                        if wm_stats is None:
                            stop_reason = "no_active_windows"
                            break
                        statistics = wm_stats
                    elif (
                        cv_cfg is not None
                        and outer_iteration >= cv_cfg.min_step
                        and gpu_statistics is None
                    ):
                        basis_dm = index[:, None] if mode == "single" else index.T
                        g_hat, oof_r2 = fit_cross_fitted_mixture(
                            training_X @ basis_dm,
                            training_Y,
                            cv_cfg,
                            seed=config.seed + 7919 * (outer_iteration + 1),
                        )
                        statistics, cv_diag = calculate_control_variate_statistics(
                            training_X,
                            training_Y,
                            g_hat,
                            basis_dm,
                            weights,
                            cast(np.ndarray, directions),
                            batch_size=config.batch_size,
                            normalized=normalized,
                            local_ridge=cv_cfg.local_ridge,
                            eta_mode=cv_cfg.eta_mode,
                            eta=cv_cfg.eta,
                            oof_r2=oof_r2,
                        )
                    elif gpu_statistics is None:
                        statistics = statistics_function(
                            training_X,
                            training_Y,
                            weights,
                            cast(np.ndarray, directions),
                            batch_size=config.batch_size,
                            normalized=normalized,
                        )
                    else:
                        statistics = gpu_statistics.calculate(
                            weights,
                            cast(np.ndarray, directions),
                            batch_size=config.batch_size,
                            normalized=normalized,
                        )

            with profiler.stage("solver"):
                if solver_metric_context:
                    if mode != "multi":
                        raise ValueError("solver metric context requires multi-index")
                    result = solve(
                        index,
                        statistics,
                        metric_alpha=float(factor),
                        metric_eigenvalues=localization_eigenvalues.copy(),
                        metric_tensor=effective_tensor,
                    )
                else:
                    result = solve(index, statistics)
                expected_coefficients = (
                    (len(statistics.mass),)
                    if mode == "single"
                    else (len(statistics.mass), index_dim)
                )
                if result.coefficients.shape != expected_coefficients or not np.all(
                    np.isfinite(result.coefficients)
                ):
                    raise RuntimeError("solver returned invalid local coefficients")
                try:
                    index, eigenvalues = canonical_index(
                        mode,
                        result,
                        index,
                        mass=statistics.mass if normalized else None,
                    )
                    if index.ndim == 1:
                        coefficients = result.coefficients * float(
                            result.index @ index
                        )
                    else:
                        # EXACT: поворот coefficients сохраняет prediction.
                        rotation = index @ result.index.T
                        coefficients = result.coefficients @ rotation.T
                except RuntimeError:
                    if wm_cfg is None or wm_cfg.spectrum_beta != 0.0:
                        raise
                    index = np.array(result.index, dtype=float, copy=True)
                    eigenvalues = np.ones(index_dim)
                    coefficients = np.array(result.coefficients, dtype=float, copy=True)
                diagnostics = dict(result.diagnostics)

            outer_iteration += 1
            fit_error = float(
                np.sum(
                    np.square(
                        test_Y
                        - (
                            statistics.S
                            if full_response_mean is None
                            else full_response_mean
                        )
                    )
                )
            )
            step_quality = quality(index) if quality is not None else None
            trace.append(
                {
                    "iteration": outer_iteration - 1,
                    "h": float(h),
                    "factor_name": "rho" if mode == "single" else "alpha",
                    "factor": float(factor),
                    "h_over_factor": (
                        float(h / factor) if factor > 0 else float("inf")
                    ),
                    "err": fit_error,
                    "quality": step_quality,
                    "eigenvalues": tuple(float(value) for value in eigenvalues),
                    "tensor": effective_tensor if mode == "multi" else None,
                    "solver": diagnostics,
                }
            )
            if cv_diag is not None:
                trace[-1]["control_variate"] = {
                    "eta_used": cv_diag.eta_used,
                    "var_ratio": cv_diag.var_ratio,
                    "oof_r2": cv_diag.oof_r2,
                }
            if wm_diag is not None:
                trace[-1]["whitened_moments"] = {
                    "active_windows": wm_diag.active_windows,
                    "total_windows": wm_diag.total_windows,
                    "dropped_windows": wm_diag.dropped_windows,
                    "mean_rank": wm_diag.mean_rank,
                    "min_rank": wm_diag.min_rank,
                    "max_rank": wm_diag.max_rank,
                    "full_row_space": wm_diag.full_row_space,
                }
            if experimental_active:
                if experiment.relax_below_h:
                    trace[-1]["mass_alpha"] = float(mass_factor)
                trace[-1]["experimental_centers"] = experimental_diagnostic or {
                    "selection": "all",
                    "selected_centers": n_centers,
                    "step_error_centers": n_centers,
                    "mass_coverage": 1.0,
                    "fallback": None,
                    "localization_eigenvalues": tuple(
                        map(float, localization_eigenvalues)
                    ),
                }
            if trace_indices:
                row = trace[-1]
                row.update(diagnostics)
                row["k"] = outer_iteration - 1
                row["rho" if mode == "single" else "alpha"] = float(factor)
                row["beta" if mode == "single" else "basis"] = (
                    index.copy() if mode == "single" else index.T.copy()
                )
                row["mean_mass"] = float(np.mean(statistics.mass))
                if mode == "single":
                    row["cosine_initial"] = float(abs(initial_index @ index))
                else:
                    row["distance_initial"] = float(
                        np.linalg.norm(
                            index - (index @ initial_index.T) @ initial_index
                        )
                        / np.sqrt(index_dim)
                    )
            if progress is not None:
                progress(deepcopy(trace[-1]))
            if fit_error < best_error:
                best_error = fit_error
                best_iteration = outer_iteration - 1
                best_index = index.copy()
                best_eigenvalues = eigenvalues.copy()
                best_diagnostics = diagnostics
                best_coefficients = coefficients.copy()

            del statistics
            if config.outer_steps is not None and outer_iteration >= config.outer_steps:
                stop_reason = "outer_steps"
                break
            next_h = h / config.a
            if next_h < config.h_min:
                break

            with profiler.stage("update"):
                if mode == "single":
                    next_factor = calculate_rho_k(
                        training_X,
                        centers,
                        index,
                        next_h,
                        config.N_loc,
                        config.kernel,
                        distance2=distance2,
                        estimator=weight_estimator,
                    )
                else:
                    next_eigenvalues = _localization_eigenvalues(
                        eigenvalues, experiment, experimental_active, wm_cfg
                    )
                    if experimental_active and experiment.projection_search:
                        geometry = projected_components(
                            training_X,
                            centers,
                            index.T,
                            next_eigenvalues,
                            next_h,
                            distance2,
                            tensor=config.multi_tensor,
                        )
                        next_factor = geometry.alpha(config.N_loc)
                    else:
                        next_factor = calculate_alpha_k(
                            training_X,
                            centers,
                            index.T,
                            next_eigenvalues,
                            next_h,
                            config.N_loc,
                            config.kernel,
                            distance2=distance2,
                            tensor=config.multi_tensor,
                            block_size=config.batch_size,
                            alpha_floor=(
                                wm_cfg.alpha_floor if wm_cfg is not None else 0.0
                            ),
                        )
                if next_factor is None:
                    stop_reason = "local_mass_limit"
                    break
                factor = next_factor
                h = float(next_h)

    last_diagnostics = diagnostics
    if trace_indices and trace:
        trace[-1]["stop_reason"] = stop_reason
    selected_iteration = outer_iteration - 1
    if trace:
        if config.select_step == "best":
            index = best_index
            eigenvalues = best_eigenvalues
            diagnostics = best_diagnostics
            coefficients = best_coefficients
            selected_iteration = best_iteration
    else:
        coefficients = np.empty(0)
        selected_iteration = -1

    pre_refine_basis: np.ndarray | None = None
    gaussian_refine_meta: dict[str, object] | None = None
    if wm_cfg is not None and wm_cfg.gaussian_refine is not None:
        refine_cfg = wm_cfg.gaussian_refine
        refine_seed = (
            refine_cfg.seed
            if refine_cfg.seed is not None
            else int(
                np.random.SeedSequence([config.seed, 2000001]).generate_state(1)[0]
            )
        )
        pilot_Q = index[:, None] if mode == "single" else index.T
        pre_refine_basis = index.copy() if mode == "single" else pilot_Q.copy()
        refined_Q = refine_gaussian(
            training_X,
            training_Y,
            pilot_Q,
            degree=refine_cfg.degree,
            orders=refine_cfg.orders,
            seed=refine_seed,
            extra=refine_cfg.extra_columns,
            kappa=refine_cfg.kappa,
            rtol=refine_cfg.rtol,
        )
        shift_distance = subspace_distance_fast(pilot_Q, refined_Q)
        index = refined_Q[:, 0] if mode == "single" else refined_Q.T
        gaussian_refine_meta = {
            "degree": refine_cfg.degree,
            "orders": refine_cfg.orders,
            "extra_columns": refine_cfg.extra_columns,
            "kappa": refine_cfg.kappa,
            "rtol": refine_cfg.rtol,
            "seed": refine_seed,
            "shift_distance": shift_distance,
        }

    metadata: dict[str, object] = {
        "experimental_centers": experimental_metadata(config),
        "gpu": bool(config.gpu),
        "gpu_solver": bool(config.gpu_solver),
        "N_lin": n_lin,
        "N_J": n_centers,
        "N_phi": n_directions,
        "outer_iterations": outer_iteration,
        "stop_reason": stop_reason,
        "estimator": config.estimator,
        "direction_mode": direction_mode,
        "multi_tensor": config.multi_tensor,
        "selection": config.select_step,
        "selected_iteration": selected_iteration,
        "selected_error": (
            float("nan")
            if not trace
            else (
                best_error
                if config.select_step == "best"
                else trace[selected_iteration]["err"]
            )
        ),
        "selected_eigenvalues": tuple(float(value) for value in eigenvalues),
        "initial_quality": initial_quality,
        "last_quality": trace[-1]["quality"] if trace else initial_quality,
        "initial_eigenvalues": tuple(
            float(value) for value in initial_eigenvalues[: index_dim + 1]
        ),
        "training_set": config.training_set,
        "training_size": len(training_X),
        "center_displacement": config.center_displacement,
        "center_displacement_scale": displacement_scale,
        "redraw_directions": config.redraw_directions,
        "trace": trace,
        "diagnostics": diagnostics,
        "last_diagnostics": last_diagnostics,
    }
    if pre_refine_basis is not None and gaussian_refine_meta is not None:
        metadata["pre_refine_basis"] = pre_refine_basis
        metadata["gaussian_refine"] = gaussian_refine_meta
    if experimental_active:
        selected_diagnostic = trace[selected_iteration]["experimental_centers"]
        assert isinstance(selected_diagnostic, dict)
        selected_pool = selected_diagnostic.get(
            "selected_pool_indices", tuple(range(n_centers))
        )
        metadata["coefficient_center_indices"] = tuple(
            map(int, center_indices[np.asarray(selected_pool, dtype=np.intp)])
        )
    return IndexFitResult(initial_index, index, coefficients, eigenvalues, metadata)


def _fit_multi_loo1_wls(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    config: ADP_Config,
    index_dim: int,
    solve: Callable[..., HPAOResult],
    profiler: IndexProfiler,
    progress: Callable[[dict], None] | None = None,
    quality: Callable[[np.ndarray], float] | None = None,
    displacement_scale: float | None = None,
    trace_indices: bool = False,
) -> IndexFitResult:
    """Outer-цикл opt-in multi-index варианта LOO1-WLS-ADP без random sketch."""
    X, Y = utils._prepare_xy(X, Y, require_overdetermined=config.index_init != "random")
    n, d = X.shape
    n_lin, n_centers, n_directions = validate_sizes(config, "multi", n, d, index_dim)
    validate_experiment(config, "multi", n_centers, d, index_dim)
    if config.h_min is None:
        raise ValueError("h_min must be configured for the current index engine")

    loo1_cfg = config.loo1_wls or LOO1WLSConfig()
    center_seed, init_seed, _ = np.random.SeedSequence(config.seed).spawn(3)

    with profiler.stage("initialization"):
        center_rng = np.random.default_rng(center_seed)
        center_indices = (
            np.arange(n)
            if n_centers == n
            else center_rng.choice(n, size=n_centers, replace=False)
        )
        centers = X[center_indices].copy()
        requested_displacement_scale = displacement_scale
        displacement_scale = 0.0
        if config.center_displacement > 0:
            displacement_scale = (
                float(requested_displacement_scale)
                if requested_displacement_scale is not None
                else float(np.sqrt(np.mean(np.var(X, axis=0))))
            )
            if not np.isfinite(displacement_scale) or displacement_scale <= 0:
                raise ValueError("center displacement scale must be positive")
            centers += (
                config.center_displacement
                * displacement_scale
                * center_rng.standard_normal(centers.shape)
            )

        if config.training_set == "exclude_centers":
            training_mask = np.ones(n, dtype=bool)
            training_mask[center_indices] = False
            training_X = X[training_mask]
            training_Y = Y[training_mask]
        else:
            training_X = X
            training_Y = Y
        test_Y = Y[center_indices]

        if loo1_cfg.stream_distances is None:
            use_streaming = (
                n_centers * len(training_X) > loo1_cfg.stream_distance_threshold
            )
        else:
            use_streaming = bool(loo1_cfg.stream_distances)

        init_rng = np.random.default_rng(init_seed)
        distance2: np.ndarray | None = None
        if not use_streaming:
            distance2 = pairwise_distance2(training_X, centers)

        if config.index_init == "random":
            basis = initialize_basis_random(init_rng, d, index_dim)
            initial_eigenvalues = np.empty(0)
        elif config.index_init == "pilot":
            basis = initialize_basis_pilot(
                training_X,
                training_Y,
                index_dim,
                seed=config.seed,
            )
            initial_eigenvalues = np.empty(0)
        elif use_streaming:
            basis, initial_eigenvalues = initialize_basis_local_streaming(
                training_X,
                training_Y,
                centers,
                n_lin,
                config.kernel,
                config.local_ridge,
                index_dim,
                mass_weighted=True,
                ridge_selection=("loo" if config.index_init == "local-cv" else "fixed"),
                block_size=config.batch_size,
            )
        else:
            assert distance2 is not None
            basis, initial_eigenvalues = initialize_basis_local_with_spectrum(
                training_X,
                training_Y,
                centers,
                distance2,
                n_lin,
                config.kernel,
                config.local_ridge,
                index_dim,
                mass_weighted=True,
                ridge_selection=("loo" if config.index_init == "local-cv" else "fixed"),
            )
        index = basis.T
        initial_index = index.copy()
        initial_quality = quality(index) if quality is not None else None

    with profiler.stage("bandwidth"):
        if use_streaming:
            h = search_bandwidth_streaming(
                training_X,
                centers,
                config.N_loc,
                config.kernel,
                lower=config.h_min,
                block_size=config.batch_size,
            )
        else:
            assert distance2 is not None
            h = search_bandwidth(
                distance2,
                config.N_loc,
                config.kernel,
                lower=config.h_min,
            )

    min_neighbors = (
        loo1_cfg.min_neighbors if loo1_cfg.min_neighbors is not None else index_dim + 2
    )
    factor = 1.0
    eigenvalues = np.ones(index_dim, dtype=float)
    diagnostics: dict[str, object] = {}
    trace: list[dict[str, object]] = []
    best_error = float("inf")
    best_iteration = 0
    best_index = index.copy()
    best_eigenvalues = eigenvalues.copy()
    best_diagnostics: dict[str, object] = {}
    best_coefficients = np.empty(0)
    stop_reason = "h_min"
    outer_iteration = 0
    need_observables = (
        loo1_cfg.safe_step_selection
        or loo1_cfg.debias_spectrum
        or loo1_cfg.freeze_weak_axes
    )
    step_obs_list: list[dict[str, object]] = []
    step_snapshots: list[
        tuple[np.ndarray, np.ndarray, dict[str, object], np.ndarray]
    ] = []
    frozen_h: list[float | None] = [None] * index_dim
    prev_index_for_freeze: np.ndarray | None = None

    while True:
        effective_tensor = "orthogonal" if outer_iteration == 0 else config.multi_tensor
        with profiler.stage("statistics"):
            if use_streaming:
                weights = _calculate_multi_weight_streaming(
                    training_X,
                    centers,
                    index.T,
                    eigenvalues,
                    h,
                    factor,
                    config.kernel,
                    block_size=config.batch_size,
                    tensor=effective_tensor,
                )
            else:
                weights = calculate_multi_weight(
                    training_X,
                    centers,
                    index.T,
                    eigenvalues,
                    h,
                    factor,
                    config.kernel,
                    block_size=config.batch_size,
                    distance2=distance2,
                    tensor=effective_tensor,
                )
            neighborhoods = build_loo1_neighborhoods(
                training_X,
                training_Y,
                weights,
                min_neighbors=min_neighbors,
                total_centers=n_centers,
            )

        with profiler.stage("solver"):
            result = solve(index, training_X, neighborhoods)
            if not isinstance(result, HPAOResult):
                raise TypeError("LOO1-WLS solver must return HPAOResult")
            raw_index = np.array(result.index, dtype=float, copy=True)
            raw_coefficients = np.asarray(result.coefficients, dtype=float)
            if raw_index.shape != (index_dim, d) or raw_coefficients.shape != (
                n_centers,
                index_dim,
            ):
                raise RuntimeError("LOO1-WLS solver returned incompatible shapes")
            if not (
                np.all(np.isfinite(raw_index)) and np.all(np.isfinite(raw_coefficients))
            ):
                raise RuntimeError("LOO1-WLS solver returned non-finite values")
            if not np.allclose(
                raw_index @ raw_index.T,
                np.eye(index_dim),
                rtol=1e-8,
                atol=1e-10,
            ):
                raise RuntimeError("LOO1-WLS solver returned a non-orthonormal index")

            active_coefficients = raw_coefficients[neighborhoods.active_centers]
            vt, eigenvalues = subcritical_eigenvalues(
                active_coefficients,
                neighborhoods.mass,
                exponent=loo1_cfg.spectrum_exponent,
            )
            index = vt @ raw_index
            signs = np.sign(
                index[np.arange(len(index)), np.argmax(np.abs(index), axis=1)]
            )
            index *= np.where(signs == 0, 1.0, signs)[:, None]
            # EXACT: поворот coefficients сохраняет локальные предсказания.
            rotation = index @ raw_index.T
            coefficients = raw_coefficients @ rotation.T
            diagnostics = dict(result.diagnostics)

        step_obs: dict[str, object] | None = None
        if need_observables:
            step_obs = compute_loo1_step_observables(
                index.T,
                training_X,
                neighborhoods,
                ridge=loo1_cfg.ridge,
                leverage_cap=loo1_cfg.leverage_cap,
                smooth_cap_eps=loo1_cfg.smooth_cap_eps,
                center_chunk=loo1_cfg.center_chunk,
            )
            step_obs_list.append(step_obs)
            admissible_risks = [
                float(obs["norm_risk"])  # type: ignore[arg-type]
                for obs in step_obs_list
                if np.isfinite(float(obs["norm_risk"]))  # type: ignore[arg-type]
                and float(obs["rho"]) >= loo1_cfg.rho_min  # type: ignore[arg-type]
                and float(obs["n_eff"])  # type: ignore[arg-type]
                >= loo1_cfg.c_eff_min * len(training_X)
            ]
            if not admissible_risks:
                admissible_risks = [
                    float(obs["norm_risk"])  # type: ignore[arg-type]
                    for obs in step_obs_list
                    if np.isfinite(float(obs["norm_risk"]))  # type: ignore[arg-type]
                ]
            running_sigma2 = min(admissible_risks) if admissible_risks else 0.0
            e_hat = np.asarray(step_obs["slope_energy"], dtype=float)
            nu_hat = np.asarray(step_obs["noise_var_factor"], dtype=float)

            if loo1_cfg.debias_spectrum:
                floor_e = 1e-12 * max(float(e_hat[0]), 1e-12)
                sig_energy = np.maximum(e_hat - running_sigma2 * nu_hat, floor_e)
                ratios = np.maximum(sig_energy / sig_energy[0], 1e-12)
                if loo1_cfg.spectrum_exponent == 0.0:
                    eigenvalues = np.ones(index_dim, dtype=float)
                else:
                    eigenvalues = np.power(ratios, 0.5 * loo1_cfg.spectrum_exponent)
                    eigenvalues[0] = 1.0

            if loo1_cfg.freeze_weak_axes:
                if prev_index_for_freeze is not None:
                    cos_mat = np.abs(index @ prev_index_for_freeze.T)
                    new_frozen: list[float | None] = [None] * index_dim
                    used_prev: set[int] = set()
                    for a_idx in range(index_dim):
                        best_prev = int(np.argmax(cos_mat[a_idx]))
                        if (
                            best_prev not in used_prev
                            and float(cos_mat[a_idx, best_prev]) >= 0.5
                            and frozen_h[best_prev] is not None
                        ):
                            new_frozen[a_idx] = frozen_h[best_prev]
                            used_prev.add(best_prev)
                    frozen_h = new_frozen
                # Freeze only after initial bias-dominated steps (k >= 2).
                if outer_iteration >= 2:
                    f_vals = e_hat / np.maximum(running_sigma2 * nu_hat, 1e-30)
                    for a_idx in range(1, index_dim):
                        if (
                            frozen_h[a_idx] is None
                            and float(f_vals[a_idx])
                            < 1.0 + loo1_cfg.snr_freeze_threshold
                        ):
                            frozen_h[a_idx] = float(
                                h / np.sqrt(max(float(eigenvalues[a_idx]), 1e-12))
                            )
                prev_index_for_freeze = index.copy()

            if loo1_cfg.safe_step_selection:
                step_snapshots.append(
                    (
                        index.copy(),
                        eigenvalues.copy(),
                        diagnostics,
                        coefficients.copy(),
                    )
                )

        outer_iteration += 1
        final_objective = float(cast(float, diagnostics["final_objective"]))
        fit_error = final_objective / float(np.sum(neighborhoods.mass))
        response_error = float(np.sum(np.square(test_Y - neighborhoods.full_S)))
        step_quality = quality(index) if quality is not None else None
        trace.append(
            {
                "iteration": outer_iteration - 1,
                "h": float(h),
                "factor_name": "alpha",
                "factor": float(factor),
                "h_over_factor": float(h / factor) if factor > 0 else float("inf"),
                "err": fit_error,
                "response_err": response_error,
                "quality": step_quality,
                "eigenvalues": tuple(float(value) for value in eigenvalues),
                "tensor": effective_tensor,
                "solver": diagnostics,
            }
        )
        if step_obs is not None:
            trace[-1]["observables"] = {
                "raw_risk": float(step_obs["raw_risk"]),  # type: ignore[arg-type]
                "rho": float(step_obs["rho"]),  # type: ignore[arg-type]
                "norm_risk": float(step_obs["norm_risk"]),  # type: ignore[arg-type]
                "n_eff": float(step_obs["n_eff"]),  # type: ignore[arg-type]
                "mu_max": float(step_obs["mu_max"]),  # type: ignore[arg-type]
                "slope_energy": tuple(
                    float(v) for v in np.asarray(step_obs["slope_energy"], dtype=float)
                ),
                "noise_var_factor": tuple(
                    float(v)
                    for v in np.asarray(step_obs["noise_var_factor"], dtype=float)
                ),
                "frozen_h": tuple(frozen_h),
            }
        if trace_indices:
            row = trace[-1]
            row.update(diagnostics)
            row["k"] = outer_iteration - 1
            row["alpha"] = float(factor)
            row["basis"] = index.T.copy()
            row["mean_mass"] = float(np.mean(neighborhoods.full_mass))
            row["distance_initial"] = float(
                np.linalg.norm(index - (index @ initial_index.T) @ initial_index)
                / np.sqrt(index_dim)
            )
        if progress is not None:
            progress(deepcopy(trace[-1]))
        if fit_error < best_error:
            best_error = fit_error
            best_iteration = outer_iteration - 1
            best_index = index.copy()
            best_eigenvalues = eigenvalues.copy()
            best_diagnostics = diagnostics
            best_coefficients = coefficients.copy()

        del neighborhoods
        if config.outer_steps is not None and outer_iteration >= config.outer_steps:
            stop_reason = "outer_steps"
            break
        next_h = h / config.a
        if next_h < config.h_min:
            break

        if loo1_cfg.freeze_weak_axes:
            for a_idx in range(1, index_dim):
                fh = frozen_h[a_idx]
                if fh is not None and fh > 0.0:
                    cap_ell = (next_h / fh) ** 2
                    eigenvalues[a_idx] = float(
                        max(min(float(eigenvalues[a_idx]), cap_ell), 1e-12)
                    )

        with profiler.stage("update"):
            if use_streaming:
                next_factor = calculate_alpha_k_streaming(
                    training_X,
                    centers,
                    index.T,
                    eigenvalues,
                    next_h,
                    config.N_loc,
                    config.kernel,
                    tensor=config.multi_tensor,
                    block_size=config.batch_size,
                )
            else:
                next_factor = calculate_alpha_k(
                    training_X,
                    centers,
                    index.T,
                    eigenvalues,
                    next_h,
                    config.N_loc,
                    config.kernel,
                    distance2=distance2,
                    tensor=config.multi_tensor,
                    block_size=config.batch_size,
                )
            if next_factor is None:
                stop_reason = "local_mass_limit"
                break
            if loo1_cfg.monotone_alpha_cap:
                next_factor = min(float(next_factor), float(factor))
            factor = next_factor
            h = float(next_h)

    last_diagnostics = diagnostics
    if trace_indices:
        trace[-1]["stop_reason"] = stop_reason
    selected_iteration = outer_iteration - 1
    safe_selection_info: dict[str, object] | None = None
    if config.select_step == "best":
        if loo1_cfg.safe_step_selection and step_obs_list:
            safe_selection_info = select_safe_step(
                step_obs_list,
                n_eval=len(training_X),
                rho_min=loo1_cfg.rho_min,
                c_eff_min=loo1_cfg.c_eff_min,
                snr_guard_threshold=loo1_cfg.snr_guard_threshold,
                lepskii_multiplier=loo1_cfg.lepskii_multiplier,
            )
            selected_iteration = int(
                safe_selection_info["selected_iteration"]  # type: ignore[arg-type]
            )
            index, eigenvalues, diagnostics, coefficients = step_snapshots[
                selected_iteration
            ]
        else:
            index = best_index
            eigenvalues = best_eigenvalues
            diagnostics = best_diagnostics
            coefficients = best_coefficients
            selected_iteration = best_iteration

    metadata: dict[str, object] = {
        "experimental_centers": experimental_metadata(config),
        "loo1_wls": asdict(loo1_cfg),
        "stream_distances": use_streaming,
        "gpu": False,
        "gpu_solver": False,
        "N_lin": n_lin,
        "N_J": n_centers,
        "N_phi": n_directions,
        "outer_iterations": outer_iteration,
        "stop_reason": stop_reason,
        "estimator": config.estimator,
        "direction_mode": "none",
        "multi_tensor": config.multi_tensor,
        "selection": (
            "safe"
            if config.select_step == "best" and loo1_cfg.safe_step_selection
            else config.select_step
        ),
        "safe_selection": safe_selection_info,
        "selected_iteration": selected_iteration,
        "selected_error": (
            float(safe_selection_info["selected_norm_risk"])  # type: ignore[arg-type]
            if safe_selection_info is not None
            else (
                best_error
                if config.select_step == "best"
                else trace[selected_iteration]["err"]
            )
        ),
        "selected_eigenvalues": tuple(float(value) for value in eigenvalues),
        "initial_quality": initial_quality,
        "last_quality": trace[-1]["quality"],
        "initial_eigenvalues": tuple(
            float(value) for value in initial_eigenvalues[: index_dim + 1]
        ),
        "training_set": config.training_set,
        "training_size": len(training_X),
        "center_displacement": config.center_displacement,
        "center_displacement_scale": displacement_scale,
        "redraw_directions": config.redraw_directions,
        "trace": trace,
        "diagnostics": diagnostics,
        "last_diagnostics": last_diagnostics,
    }
    return IndexFitResult(initial_index, index, coefficients, eigenvalues, metadata)
