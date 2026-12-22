r"""Feature bank public API exports.

This module consolidates and re-exports the feature extractors and
feature functions so users can import them directly from
:mod:`eegdash.features.feature_bank`.
"""

from .avalanches import (
    avalanche_alpha_exponent,
    avalanche_bin_preprocessor,
    avalanche_branching_parameter,
    avalanche_dcc,
    avalanche_detect_preprocessor,
    avalanche_events_preprocessor,
    avalanche_exponents_preprocessor,
    avalanche_gamma_exponent,
    avalanche_standardize_mad_preprocessor,
    avalanche_standardize_preprocessor,
    avalanche_tau_exponent,
)
from .complexity import (
    complexity_approx_entropy,
    complexity_detrended_fluctuation_analysis,
    complexity_entropy_preprocessor,
    complexity_hurst_exp,
    complexity_lempel_ziv,
    complexity_multiscale_entropy,
    complexity_sample_entropy,
    complexity_svd_entropy,
)
from .connectivity import (
    connectivity_coherency_preprocessor,
    connectivity_corrected_imaginary_phase_locking_value,
    connectivity_directed_phase_lag_index,
    connectivity_imaginary_coherence,
    connectivity_lagged_coherence,
    connectivity_magnitude_square_coherence,
    connectivity_max_cross_correlation,
    connectivity_phase_diff_preprocessor,
    connectivity_phase_lag_index,
    connectivity_phase_locking_value,
    connectivity_spectral_correlation,
    connectivity_temporal_correlation,
    connectivity_weighted_phase_lag_index,
)
from .csp import CommonSpatialPattern
from .dimensionality import (
    dimensionality_higuchi_fractal_dim,
    dimensionality_katz_fractal_dim,
    dimensionality_petrosian_fractal_dim,
)
from .pick import (
    pick_channel_pairs_preprocessor,
    pick_channels_preprocessor,
)
from .signal import (
    StandardizedSignalType,
    signal_bandpass_filter_preprocessor,
    signal_decorrelation_time,
    signal_envelope_preprocessor,
    signal_hjorth_activity,
    signal_hjorth_complexity,
    signal_hjorth_mobility,
    signal_kurtosis,
    signal_line_length,
    signal_mean,
    signal_peak_to_peak,
    signal_quantile,
    signal_root_mean_square,
    signal_skewness,
    signal_standardize_mad_preprocessor,
    signal_standardize_preprocessor,
    signal_std,
    signal_variance,
    signal_zero_crossings,
)
from .spectral import (
    spectral_bands_power,
    spectral_db_preprocessor,
    spectral_edge,
    spectral_entropy,
    spectral_hjorth_activity,
    spectral_hjorth_complexity,
    spectral_hjorth_mobility,
    spectral_moment,
    spectral_normalized_preprocessor,
    spectral_peak_frequency,
    spectral_preprocessor,
    spectral_root_total_power,
    spectral_slope,
)
from .utils import preprocessor_as_feature

__all__ = [
    # Avalanches
    "avalanche_events_preprocessor",
    "avalanche_bin_preprocessor",
    "avalanche_detect_preprocessor",
    "avalanche_exponents_preprocessor",
    "avalanche_branching_parameter",
    "avalanche_alpha_exponent",
    "avalanche_tau_exponent",
    "avalanche_gamma_exponent",
    "avalanche_dcc",
    # Complexity
    "complexity_entropy_preprocessor",
    "complexity_approx_entropy",
    "complexity_multiscale_entropy",
    "complexity_sample_entropy",
    "complexity_svd_entropy",
    "complexity_lempel_ziv",
    "complexity_hurst_exp",
    "complexity_detrended_fluctuation_analysis",
    # Connectivity
    "connectivity_coherency_preprocessor",
    "connectivity_phase_diff_preprocessor",
    "connectivity_temporal_correlation",
    "connectivity_spectral_correlation",
    "connectivity_max_cross_correlation",
    "connectivity_magnitude_square_coherence",
    "connectivity_imaginary_coherence",
    "connectivity_lagged_coherence",
    "connectivity_phase_locking_value",
    "connectivity_corrected_imaginary_phase_locking_value",
    "connectivity_phase_lag_index",
    "connectivity_weighted_phase_lag_index",
    "connectivity_directed_phase_lag_index",
    # CSP
    "CommonSpatialPattern",
    # Dimensionality
    "dimensionality_higuchi_fractal_dim",
    "dimensionality_petrosian_fractal_dim",
    "dimensionality_katz_fractal_dim",
    # Pick
    "pick_channel_pairs_preprocessor",
    "pick_channels_preprocessor",
    # Signal
    "StandardizedSignalType",
    "signal_standardize_preprocessor",
    "signal_standardize_mad_preprocessor",
    # Legacy aliases of the two standardizers above, kept for backwards
    # compatibility: they moved here from the avalanches module.
    "avalanche_standardize_preprocessor",
    "avalanche_standardize_mad_preprocessor",
    "signal_bandpass_filter_preprocessor",
    "signal_envelope_preprocessor",
    "signal_mean",
    "signal_variance",
    "signal_skewness",
    "signal_kurtosis",
    "signal_std",
    "signal_root_mean_square",
    "signal_peak_to_peak",
    "signal_quantile",
    "signal_zero_crossings",
    "signal_line_length",
    "signal_hjorth_activity",
    "signal_hjorth_mobility",
    "signal_hjorth_complexity",
    "signal_decorrelation_time",
    # Spectral
    "spectral_preprocessor",
    "spectral_normalized_preprocessor",
    "spectral_db_preprocessor",
    "spectral_root_total_power",
    "spectral_moment",
    "spectral_entropy",
    "spectral_peak_frequency",
    "spectral_edge",
    "spectral_slope",
    "spectral_bands_power",
    "spectral_hjorth_activity",
    "spectral_hjorth_mobility",
    "spectral_hjorth_complexity",
    # Utils
    "preprocessor_as_feature",
]
