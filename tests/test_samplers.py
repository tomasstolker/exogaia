import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from exogaia.data import GaiaAstrometry, HipparcosAstrometry
from exogaia.leastsq import LeastSquares
from exogaia.models import HipparcosGaiaPMAnomaly
from exogaia.results import SamplingResults
from exogaia.samplers import MCMCSampler, NestedSampler
from exogaia.utils import param_dict_to_list
from tests.test_leastsq import ORBIT_PARAMETERS
from tests.test_leastsq import least_squares as _least_squares_fixture

least_squares = _least_squares_fixture


def test_run_mcmc_sampler(least_squares: LeastSquares, tmp_path: Path) -> None:
    least_squares.best_param = np.array(param_dict_to_list(ORBIT_PARAMETERS))
    scales = [0.1, 0.1, 0.1, 0.1, 0.1, 10.0, 0.05, 0.05, 0.1, 0.1, 0.1, 0.1]
    least_squares.param_cov = np.diag(np.array(scales) ** 2)
    sampler = MCMCSampler(
        epoch_astrometry=least_squares.epoch_astrometry,
        least_squares=least_squares,
    )

    sampler.run_ptmcmc(
        pickle_file=str(tmp_path / "exogaia.pkl"),
        n_temps=2,
        n_walkers=30,
        n_steps=20,
        n_sweeps=1,
        progress=False,
    )

    results = SamplingResults(pickle_file=str(tmp_path / "exogaia.pkl"))
    assert results.orig_samples.shape == (20, 30, 12)


@pytest.fixture
def sampling_results(
    least_squares: LeastSquares, tmp_path: Path
) -> SamplingResults:
    rng = np.random.default_rng(43)
    center = np.array(param_dict_to_list(ORBIT_PARAMETERS))
    scale = np.array(
        [0.1, 0.1, 0.1, 0.1, 0.1, 10.0, 0.03, 0.03, 0.1, 0.1, 0.1, 0.1]
    )
    samples = rng.normal(center, scale, size=(20, 30, 12))
    pickle_file = tmp_path / "exogaia.pkl"
    with pickle_file.open("wb") as file:
        pickle.dump(
            {
                "samples": samples,
                "ln_like": rng.normal(size=(20, 30)),
                "ln_z": None,
                "data_table": least_squares.data_table,
                "epoch_astrometry": least_squares.epoch_astrometry,
                "param_indices": MCMCSampler(
                    least_squares.epoch_astrometry
                ).param_indices,
            },
            file,
        )
    return SamplingResults(burnin=5, pickle_file=str(pickle_file))


@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("plot_walkers", {"n_walkers": 5}),
        ("plot_posterior", {}),
        ("plot_residuals", {"n_samples": 5, "seed": 42}),
        ("plot_orbit", {"n_samples": 5}),
    ],
)
def test_plot_sampling_results(
    sampling_results: SamplingResults,
    tmp_path: Path,
    method: str,
    kwargs: dict,
) -> None:
    plot_file = tmp_path / f"{method}.png"
    figure = getattr(sampling_results, method)(
        plot_file=str(plot_file), **kwargs
    )

    assert figure is not None
    assert plot_file.is_file()
    plt.close(figure)


def test_nested_sampler_transforms_prior_cube() -> None:
    epoch_astrometry = GaiaAstrometry(primary_mass=(1.0, 0.1), verbose=False)
    epoch_astrometry.data_table = pd.DataFrame()
    sampler = NestedSampler(epoch_astrometry, restrict_node=True)

    period_prior = sampler.priors["per"]
    expected_period = np.sqrt(period_prior.min_val * period_prior.max_val)

    transformed = sampler.prior_transform(np.full(12, 0.5))

    assert transformed.shape == (12,)
    assert transformed[5] == pytest.approx(expected_period)
    assert 0.0 <= transformed[11] <= np.pi


@pytest.fixture
def hgca_astrometry(least_squares: LeastSquares):
    gaia = least_squares.epoch_astrometry
    gaia_dr3 = GaiaAstrometry(
        primary_mass=(1.0, 0.1), gaia_release="DR3", verbose=False
    )
    gaia_dr3.data_table = gaia.data_table[
        gaia.data_table["obs_time_tcb"] <= gaia_dr3.time_end.tcb.jyear
    ].copy()
    gaia_dr3.data_table["relative_time_year"] = (
        gaia_dr3.data_table["obs_time_tcb"] - gaia_dr3.ref_epoch.tcb.jyear
    )

    hip = HipparcosAstrometry(hip_id=1, primary_mass=(1.0, 0.1), verbose=False)
    hip.data_table = gaia.data_table.copy()
    hip.data_table["obs_time_tcb"] = (
        hip.ref_epoch.tcb.jyear + hip.data_table["relative_time_year"]
    )
    hip.hgca_epoch_hip = np.array([1991.2, 1991.3])
    hip.hgca_epoch_gaia = np.array([2016.1, 2016.0])
    hip.hgca_pm_hip = np.array([3.4, -2.3])
    hip.hgca_pm_gaia = np.array([3.1, -2.2])
    hip.hgca_pm_hg = np.array([3.0, -2.1])
    hip.hgca_cov_hip = np.array([[0.16, 0.06], [0.06, 0.25]])
    hip.hgca_cov_gaia = np.array([[0.09, -0.02], [-0.02, 0.12]])
    hip.hgca_cov_hg = np.array([[0.04, 0.01], [0.01, 0.05]])
    return gaia_dr3, hip


@pytest.mark.parametrize("release", ["DR3", "DR4"])
@pytest.mark.parametrize("period,ecc,tau", [(400.0, 0.2, 0.3), (7000.0, 0.7, 0.8)])
def test_nested_sampler_hgca_anomalies(
    least_squares: LeastSquares,
    hgca_astrometry,
    release: str,
    period: float,
    ecc: float,
    tau: float,
) -> None:
    gaia_dr3, hip = hgca_astrometry
    gaia = gaia_dr3 if release == "DR3" else least_squares.epoch_astrometry
    sampler_gaia = NestedSampler(gaia)
    sampler_joint = NestedSampler(
        gaia,
        hipparcos_astrometry=hip,
        hgca_gaia_astrometry=gaia_dr3 if release == "DR4" else None,
    )
    model_param = {**ORBIT_PARAMETERS, "per": period, "ecc": ecc, "tau": tau}
    params = np.asarray(param_dict_to_list(model_param))

    anomaly = HipparcosGaiaPMAnomaly(
        gaia_dr3,
        hip,
        verbose=False,
        orbit_ref_epoch=gaia.ref_epoch.tcb.jyear,
    )
    chi2 = anomaly.calc_chi2(model_param)
    cov = np.block(
        [
            [hip.hgca_cov_hip + hip.hgca_cov_hg, hip.hgca_cov_hg],
            [hip.hgca_cov_hg, hip.hgca_cov_gaia + hip.hgca_cov_hg],
        ]
    )
    expected = -0.5 * (chi2 + np.linalg.slogdet(cov)[1] + 4 * np.log(2 * np.pi))

    assert sampler_joint.log_likelihood(params) - sampler_gaia.log_likelihood(
        params
    ) == pytest.approx(expected)
    assert sampler_joint.hgca_model.projected_anomaly(
        model_param, sampler_joint.hgca_projections
    ) == pytest.approx(anomaly.dpm_model, abs=1e-10)

    shifted = params.copy()
    shifted[3:5] += [1.0, -2.0]
    assert sampler_joint.log_likelihood(shifted) - sampler_gaia.log_likelihood(
        shifted
    ) == pytest.approx(expected)


@pytest.mark.parametrize("pm_field", ["hgca_pm_hip", "hgca_pm_gaia", "hgca_pm_hg"])
def test_nested_sampler_hgca_both_anomalies(
    least_squares: LeastSquares, hgca_astrometry, pm_field: str
) -> None:
    gaia_dr3, hip = hgca_astrometry
    gaia = least_squares.epoch_astrometry
    params = np.asarray(param_dict_to_list(ORBIT_PARAMETERS))
    sampler_gaia = NestedSampler(gaia)
    sampler_joint = NestedSampler(
        gaia, hipparcos_astrometry=hip, hgca_gaia_astrometry=gaia_dr3
    )
    anomaly = sampler_joint.hgca_model.projected_anomaly(
        ORBIT_PARAMETERS, sampler_joint.hgca_projections
    )
    observed = np.r_[
        hip.hgca_pm_hip - hip.hgca_pm_hg, hip.hgca_pm_gaia - hip.hgca_pm_hg
    ]
    cov = np.block(
        [
            [hip.hgca_cov_hip + hip.hgca_cov_hg, hip.hgca_cov_hg],
            [hip.hgca_cov_hg, hip.hgca_cov_gaia + hip.hgca_cov_hg],
        ]
    )
    residual = observed - anomaly
    expected = -0.5 * (
        residual @ np.linalg.solve(cov, residual)
        + np.linalg.slogdet(cov)[1]
        + 4 * np.log(2 * np.pi)
    )
    assert sampler_joint.log_likelihood(params) - sampler_gaia.log_likelihood(
        params
    ) == pytest.approx(expected)

    getattr(hip, pm_field)[:] += [0.5, -0.3]
    changed = NestedSampler(
        gaia, hipparcos_astrometry=hip, hgca_gaia_astrometry=gaia_dr3
    )
    assert changed.log_likelihood(params) != pytest.approx(
        sampler_joint.log_likelihood(params)
    )


def test_nested_sampler_requires_hgca_data(least_squares: LeastSquares) -> None:
    hip = HipparcosAstrometry(hip_id=1, primary_mass=(1.0, 0.1), verbose=False)
    hip.data_table = least_squares.data_table.copy()

    with pytest.raises(ValueError, match="add_hgca"):
        NestedSampler(least_squares.epoch_astrometry, hipparcos_astrometry=hip)


def test_nested_sampler_rejects_mismatched_dr3_source(
    hgca_astrometry,
) -> None:
    gaia, hip = hgca_astrometry
    gaia.source_id = 123
    hip.gaia_dr3_id = 456

    with pytest.raises(ValueError, match="source IDs"):
        NestedSampler(gaia, hipparcos_astrometry=hip)


def test_nested_sampler_derives_dr3_for_hgca(
    least_squares: LeastSquares, hgca_astrometry
) -> None:
    gaia_dr3, hip = hgca_astrometry
    gaia = least_squares.epoch_astrometry
    gaia.source_id = 123
    hip.gaia_dr3_id = 456
    original_table = gaia.data_table.copy(deep=True)
    original_epoch = gaia.ref_epoch

    sampler = NestedSampler(gaia, hipparcos_astrometry=hip)
    explicit = NestedSampler(
        gaia, hipparcos_astrometry=hip, hgca_gaia_astrometry=gaia_dr3
    )
    derived = sampler.hgca_gaia_astrometry
    assert derived.gaia_release == "DR3"
    assert derived.sim_data == gaia.sim_data
    np.testing.assert_array_equal(
        derived.data_table["obs_time_tcb"], gaia_dr3.data_table["obs_time_tcb"]
    )
    np.testing.assert_allclose(
        derived.data_table["relative_time_year"],
        derived.data_table["obs_time_tcb"] - derived.ref_epoch.tcb.jyear,
    )
    np.testing.assert_allclose(
        derived.data_table["relative_time_day"],
        365.25 * derived.data_table["relative_time_year"],
    )
    assert gaia.data_table.equals(original_table)
    assert gaia.ref_epoch == original_epoch
    params = np.asarray(param_dict_to_list(ORBIT_PARAMETERS))
    assert sampler.log_likelihood(params) == pytest.approx(
        explicit.log_likelihood(params)
    )


def test_nested_sampler_rejects_missing_dr3_window(
    least_squares: LeastSquares, hgca_astrometry
) -> None:
    _, hip = hgca_astrometry
    gaia = least_squares.epoch_astrometry
    gaia.data_table["obs_time_tcb"] = 2019.0
    with pytest.raises(ValueError, match="DR3-window"):
        NestedSampler(gaia, hipparcos_astrometry=hip)


def test_nested_sampler_rejects_nonfinite_gaia_times(
    least_squares: LeastSquares, hgca_astrometry
) -> None:
    _, hip = hgca_astrometry
    gaia = least_squares.epoch_astrometry
    gaia.data_table.loc[0, "obs_time_tcb"] = np.nan
    with pytest.raises(ValueError, match="observation times must be finite"):
        NestedSampler(gaia, hipparcos_astrometry=hip)


def test_nested_sampler_rejects_degenerate_dr3_scans(
    least_squares: LeastSquares, hgca_astrometry
) -> None:
    _, hip = hgca_astrometry
    gaia = least_squares.epoch_astrometry
    gaia.data_table["sin_scan_ang"] = 1.0
    gaia.data_table["cos_scan_ang"] = 0.0
    with pytest.raises(ValueError, match="five-parameter fit"):
        NestedSampler(gaia, hipparcos_astrometry=hip)


def test_nested_sampler_crops_dr3_window_boundaries(
    least_squares: LeastSquares, hgca_astrometry
) -> None:
    dr3, hip = hgca_astrometry
    gaia = least_squares.epoch_astrometry
    start = dr3.time_start.tcb.jyear
    end = dr3.time_end.tcb.jyear
    gaia.data_table.loc[:3, "obs_time_tcb"] = [
        start - 1e-5, start, end, end + 1e-5
    ]
    sampler = NestedSampler(gaia, hipparcos_astrometry=hip)
    times = sampler.hgca_gaia_astrometry.data_table["obs_time_tcb"].to_numpy()
    assert np.all((times >= start) & (times <= end))
    assert start in times
    assert end in times


def test_nested_sampler_other_releases_require_dr3_for_hgca(
    least_squares: LeastSquares, hgca_astrometry
) -> None:
    _, hip = hgca_astrometry
    least_squares.epoch_astrometry.gaia_release = "DR2"
    with pytest.raises(ValueError, match="hgca_gaia_astrometry"):
        NestedSampler(least_squares.epoch_astrometry, hipparcos_astrometry=hip)


def test_nested_sampler_rejects_invalid_hgca_baseline(hgca_astrometry) -> None:
    gaia, hip = hgca_astrometry
    hip.hgca_epoch_gaia = hip.hgca_epoch_hip.copy()
    with pytest.raises(ValueError, match="positive baseline"):
        NestedSampler(gaia, hipparcos_astrometry=hip)


def test_nested_sampler_joint_dynesty_results(
    least_squares: LeastSquares, hgca_astrometry, tmp_path: Path
) -> None:
    _, hip = hgca_astrometry
    sampler = NestedSampler(
        least_squares.epoch_astrometry,
        hipparcos_astrometry=hip,
    )
    pickle_file = tmp_path / "joint.pkl"
    sampler.run_dynesty(
        pickle_file=str(pickle_file),
        output_folder=str(tmp_path / "dynesty"),
        n_live_points=25,
        evidence_tolerance=1e12,
    )

    with pickle_file.open("rb") as file:
        result = pickle.load(file)
    assert result["hipparcos_astrometry"].hip_id == hip.hip_id
    assert result["hgca_gaia_astrometry"].gaia_release == "DR3"
    assert result["samples"].shape[1] == 12
    assert np.all(np.isfinite(result["ln_like"]))
    assert SamplingResults(str(pickle_file)).n_params == 12
