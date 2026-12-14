"""
Module with the ``LeastSquares`` class.
"""

import warnings

from numbers import Real

import matplotlib.pyplot as plt
import numpy as np

from astropy import units as u
from beartype import beartype, typing
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar, least_squares
from scipy.stats import chi2, norm
from tqdm.auto import tqdm

from exogaia.data import EpochAstrometry
from exogaia.utils import (
    calc_sma_from_ti,
    calc_mass_from_sma,
    param_list_to_dict,
    print_section,
    thiele_innes_to_campbell,
)


def _format_mass_for_plot(mass: float) -> str:
    """Format a mass value for use inside a Matplotlib mathtext label."""
    if not np.isfinite(mass):
        return r"\mathrm{n/a}"
    if mass == 0:
        return "0"

    coefficient, exponent = f"{mass:.3e}".split("e")
    exponent = int(exponent)
    if exponent == 0:
        return coefficient

    return rf"{coefficient} \times 10^{{{exponent}}}"


class LeastSquares:
    """
    Least-squares fit of the epoch astrometry. The best-fit
    parameters and astrometric model, and the corresponding
    parameter covariance matrix and RUWE are stored as the
    ``best_model``, ``best_param``, ``param_cov``, and ``ruwe``
    attributes after running any of the class methods.

    The ``bic`` attribute starts at ``None`` and stores the
    Bayesian information criterion of the latest successful
    fit. Compare values for the same observations and
    measurement uncertainties.
    """

    @beartype
    def __init__(self, epoch_astrometry: EpochAstrometry = None) -> None:
        """
        Parameters
        ----------
        epoch_astrometry : EpochAstrometry
            ``EpochAstrometry`` object that contains the data.

        Returns
        -------
        NoneType
            None
        """

        self.epoch_astrometry = epoch_astrometry
        self.primary_mass = epoch_astrometry.primary_mass
        self.data_table = epoch_astrometry.data_table
        self.ref_epoch = epoch_astrometry.ref_epoch
        self.time_start = epoch_astrometry.time_start
        self.time_end = epoch_astrometry.time_end
        pos_err = self.data_table["centroid_pos_error_al"].to_numpy()
        self.inv_cov = np.diag(1.0 / pos_err**2)

        # Initialize attributes for least-squares results

        self.best_model = None
        self.best_param = None
        self.param_cov = None
        self.ruwe = None
        self.ruwe_effective = None
        self.chi2 = None
        self.chi2_red = None
        self.bic = None
        self.n_dof = None
        self.f2_stat = None
        self.fit_success = None
        self.jitter = None
        self.jitter_sigma = None

    def __repr__(self):
        """
        Representation of the ``LeastSquares`` object that includes
        the best-fit model parameters from the last method called.

        Returns
        -------
        str
            Model parameters from the latest fit.
        """

        class_name = self.__class__.__name__

        if self.best_param is None:
            return f"{class_name}(No parameters available)"

        param_sets = {
            5: (
                ["Δα", "Δδ", "ϖ", "μ_α", "μ_δ"],
                ["mas", "mas", "mas", "mas/yr", "mas/yr"],
            ),
            7: (
                ["Δα", "Δδ", "ϖ", "μ_α", "μ_δ", "a_α", "a_δ"],
                ["mas", "mas", "mas", "mas/yr", "mas/yr", "mas/yr^2", "mas/yr^2"],
            ),
            9: (
                ["Δα", "Δδ", "ϖ", "μ_α", "μ_δ", "a_α", "a_δ", "ȧ_α", "ȧ_δ"],
                [
                    "mas",
                    "mas",
                    "mas",
                    "mas/yr",
                    "mas/yr",
                    "mas/yr^2",
                    "mas/yr^2",
                    "mas/yr^3",
                    "mas/yr^3",
                ],
            ),
            12: (
                [
                    "Δα",
                    "Δδ",
                    "ϖ",
                    "μ_α",
                    "μ_δ",
                    "P",
                    "e",
                    "τ",
                    "a",
                    "i",
                    "ω",
                    "Ω",
                ],
                [
                    "mas",
                    "mas",
                    "mas",
                    "mas/yr",
                    "mas/yr",
                    "days",
                    "",
                    "",
                    "mas",
                    "rad",
                    "rad",
                    "rad",
                ],
            ),
        }

        n_param = len(self.best_param)

        param_labels, param_units = param_sets[n_param]

        params = ""
        count_param = 0
        for param_key, param_val, param_unit in zip(
            param_labels, self.best_param, param_units
        ):
            if len(params) > 0:
                params += ", "

            # if count_param == 5:
            #     params += "\n"

            if len(param_unit) == 0:
                params += f"{param_key} = {param_val:.6g}"
            else:
                params += f"{param_key} = {param_val:.6g} {param_unit}"

            count_param += 1

        return f"{class_name}({params})"

    def _plot_title(self) -> str:
        """Format the Gaia designation and adopted primary mass."""
        gaia_release = getattr(self.epoch_astrometry, "gaia_release", None)
        source_id = getattr(self.epoch_astrometry, "source_id", None)

        if source_id is None and self.epoch_astrometry.sim_data:
            designation = "Simulated Gaia astrometry"
        else:
            release = str(gaia_release).upper() if gaia_release else "(unknown release)"
            source = str(source_id) if source_id is not None else "(unknown ID)"
            designation = f"Gaia {release} {source}"

        mass_title = "Primary mass unavailable"
        if self.primary_mass is not None:
            mass, mass_sigma = self.primary_mass
            if mass is not None and np.isfinite(mass):
                mass_value = f"{mass:.4g}"
                if mass_sigma is not None and np.isfinite(mass_sigma):
                    mass_value += rf" \pm {mass_sigma:.4g}"
                mass_title = rf"Primary mass $= {mass_value}\,M_\odot$"

        return f"{designation}\n{mass_title}"

    def _annotate_source(self, ax) -> None:
        """Place the Gaia designation and primary mass inside a panel."""
        ax.text(
            0.02,
            0.98,
            self._plot_title(),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
            zorder=10,
        )

    @beartype
    def calc_excess_noise(
        self, verbose: bool = True
    ) -> typing.Tuple[typing.Optional[Real], typing.Optional[Real]]:
        """
        Compute the astrometric excess noise (AEN).

        The astrometric excess noise is estimated by introducing an
        additive jitter term, ε, to the formal astrometric uncertainties
        and solving for the value of ε that makes the astrometric
        solution statistically consistent with the data. Specifically,
        ε is determined such that the weighted sum of squared residuals,

            Σ_i r_i² / (σ_i² + ε²),

        is equal to the number of degrees of freedom of the astrometric fit.

        The AEN quantifies the amount of additional astrometric scatter
        required beyond the formal measurement uncertainties.

        Parameters
        ----------
        verbose : bool
            Print some information (default: True).

        Returns
        -------
        tuple(float, float)
            Astrometric excess noise and uncertainty (mas).
        """

        if verbose:
            print_section("Astrometric excess noise")

        obs_pos = self.data_table["centroid_pos_al"].to_numpy()
        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()

        self.singl_5param(plot_file=None, verbose=False)
        residuals = obs_pos - self.best_model

        @beartype
        def objective(params: np.ndarray) -> float:
            """
            Objective function for estimating astrometric excess
            noise (AEN). The function evaluates the squared
            deviation between the weighted sum of astrometric
            residuals and the number of degrees of freedom, which
            is minimized to determine the AEN.

            Parameters
            ----------
            params : np.ndarray
                Array with one model parameter, the astrometric
                excess noise that is tested by the ``minimize``
                function.

            Returns
            -------
            float
                Squared mismatch between the weighted residual sum
                and the number of degrees of freedom. This quantity
                is minimized to obtain ε.
            """

            model = np.sum(residuals**2 / (obs_err**2 + params[0] ** 2))
            return (model - self.n_dof) ** 2

        # Initial AEN for the optimization
        aen_init = np.sqrt(max(0.1, np.mean(residuals**2) - np.mean(obs_err**2)))

        aen = None
        aen_sigma = None

        if self.chi2_red < 1.0:
            warnings.warn(
                "The reduced chi-squared is smaller than 1.0 so the "
                "residuals do not warrant including AEN in the fit."
            )

        else:
            result = minimize(
                objective, x0=[aen_init], bounds=[(0.0, None)], method="L-BFGS-B"
            )

            if result.success:
                # Best-fit AEN
                aen = result.x[0]

                # Inverse Hessian (1x1 matrix)
                inv_hess = result.hess_inv.todense()

                # Uncertainty on AEN (mas)
                aen_sigma = np.sqrt(inv_hess[0, 0])

                if verbose:
                    print(f"Number of iterations = {result.nit}")
                    print(f"Number of function evaluations = {result.nfev}")
                    print(f"Number of Jacobian evaluations: {result.njev}")
                    print(
                        f"\nAstrometric excess noise (mas) = "
                        f"{aen:.4f} +/- {aen_sigma:.4f}"
                    )

            else:
                warnings.warn(f"The minimization was not successful: {result.message}")

        return aen, aen_sigma

    def least_squares(
        self,
        design: np.ndarray,
        obs_pos: typing.Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray, Real]:
        """
        Method for calculating a least-squares fit for a given
        design matrix and 1D position measurements.

        Parameters
        ----------
        design : np.ndarray
            Array with the design matrix for the linear fit.
        obs_pos : np.ndarray, None
            Array with the 1D astrometric measurements in mas. The
            position measurements are selected from the
            ``EpochAstrometry`` if  the argument is set to ``None``.
        verbose : bool
            Print some information (default: True).

        Returns
        -------
        np.ndarray
            Array with the best-fit model astrometry.
        np.ndarray
            Array with the best-fit parameters
        np.ndarray
            Array with the parameter covariance matrix.
        float
            RUWE of the fit.
        """

        # Epoch astrometry data
        if obs_pos is None:
            obs_pos = self.data_table["centroid_pos_al"].to_numpy()

        # Number of model parameters
        n_param = design.shape[1]

        # Normal matrix equations
        # Symmetric positive definite
        dt_cinv_d = design.T @ self.inv_cov @ design
        dt_cinv_y = design.T @ self.inv_cov @ obs_pos

        # Cholesky factorization
        # a_matrix = cho_fac cho_fac^T
        cho_fac = cho_factor(dt_cinv_d, lower=True)

        # Solves (a_matrix cho_fac) = b_matrix
        best_param = cho_solve(cho_fac, dt_cinv_y)
        best_model = design @ best_param

        # Parameter covariances
        cov_matrix = cho_solve(cho_fac, np.eye(n_param))

        # Linear model: obs_pos = design x best_param
        # Minimize weighted chi^2: chi^2 = (y - A theta)^T C^-1 (y - A theta)
        # y = obs_pos, A = design, theta = params
        # Setting delta_chi^2/delta_theta = 0
        # Solution: theta = (A^T C^-1 A)^-1 A^T C^-1 y
        # This is slower than cho_factor + cho_solve
        # best_param = np.linalg.solve(dt_cinv_d, dt_cinv_y)
        # best_model = design @ best_param
        # cov_matrix = np.linalg.inv(dt_cinv_d)

        # Fit residuals
        fit_res = obs_pos - best_model

        # Number of data points
        n_obs = len(obs_pos)

        # Number of degrees of freedom
        self.n_dof = n_obs - n_param

        # Reduced chi^2
        self.chi2 = fit_res @ self.inv_cov @ fit_res
        self.chi2_red = self.chi2 / self.n_dof
        self.bic = self.chi2 + n_param * np.log(n_obs)

        # RUWE
        if self.epoch_astrometry.sim_data:
            ruwe = np.sqrt(self.chi2_red)
        else:
            uwe = np.sqrt(self.chi2_red)
            u0_norm = self.epoch_astrometry.u0_norm

            if u0_norm is not None:
                ruwe = uwe / u0_norm
            else:
                ruwe = np.nan

        # F2 is approximately standard normal under the chi-square model
        # See Equation 1 in Halbwachs et al. (2023)
        if self.n_dof > 0:
            self.f2_stat = np.sqrt(9.0 * self.n_dof / 2.0) * (
                np.cbrt(self.chi2_red) + 2.0 / (9.0 * self.n_dof) - 1.0
            )
        else:
            self.f2_stat = np.nan

        # Uncertainty inflation such that F2 will be zero
        # See Equation 2 in Halbwachs et al. (2023)
        infl_fact = np.sqrt(self.chi2_red / ((1.0 - 2.0 / (9.0 * self.n_dof)) ** 3))

        # Parameter covariances
        # param_cov = cho_solve(cho_fac, np.eye(a_matrix.shape[0]))
        # param_sig = np.sqrt(np.diag(param_cov))

        # Covariance inflation
        if infl_fact > 1.0:
            cov_matrix *= infl_fact**2

        # Uncorrelated uncertainties
        param_sig = np.sqrt(np.diag(cov_matrix))

        def significance(
            param_1: Real, param_2: Real, sigma_1: Real, sigma_2: Real, rho: Real
        ) -> Real:
            """
            Compute the combined significance of two correlated
            parameters, taking into account their uncertainties
            and correlation.

            Parameters
            ----------
            param_1 : float
                The value of the first parameter.
            param_2 : float
                The value of the second parameter.
            sigma_1 : float
                The uncertainty of the first parameter.
            sigma_2 : float
                The uncertainty of the second parameter.
            rho : float
                The correlation coefficient between param_1 and param_2,
                must be between -1 and 1.

            Returns
            -------
            float
                The combined significance of the two parameters.
            """

            return (
                1
                / (sigma_1 * sigma_2)
                * np.sqrt(
                    (
                        param_1**2 * sigma_2**2
                        + param_2**2 * sigma_1**2
                        - 2 * param_1 * param_2 * rho * sigma_1 * sigma_2
                    )
                    / (1 - rho**2)
                )
            )

        # Significance of adding acceleration parameters
        # Calculated as: vector_magnitude / vector_uncertainty
        # See Equation 3 in Halbwachs et al. (2023)

        if n_param in [7, 9]:
            rho = cov_matrix[5][6] / (param_sig[5] * param_sig[6])

            sig_7param = significance(
                best_param[5], best_param[6], param_sig[5], param_sig[6], rho
            )

        else:
            sig_7param = None

        if n_param == 9:
            rho = cov_matrix[7][8] / (param_sig[7] * param_sig[8])

            sig_9param = significance(
                best_param[7], best_param[8], param_sig[7], param_sig[8], rho
            )

        else:
            sig_9param = None

        if verbose:
            print(f"Reduced chi^2 = {self.chi2_red:.3f}")
            print(f"BIC = {self.bic:.3f}")
            print(f"RUWE = {ruwe:.3f}")
            print(f"F2 estimator = {self.f2_stat:.3f}")
            print(f"Inflation factor = {infl_fact:.3f}")

            if sig_7param is not None:
                print(f"Significance dmu/dt = {sig_7param:.3f}")

            if sig_9param is not None:
                print(f"Significance d^2mu/d^2t = {sig_9param:.3f}")

        return best_model, best_param, cov_matrix, ruwe

    @beartype
    def singl_5param(
        self,
        plot_file: typing.Optional[str] = None,
        verbose: bool = True,
    ) -> typing.Optional[Figure]:
        """
        Method for a least-squares fit of the the epoch astrometry
        with a 5-parameter model for a single star.

        Parameters
        ----------
        plot_file : str, None
            File name of the plot with the results. No plot
            is created when the argument is set to ``None``.
        verbose : bool
            Print some information (default: True).

        Returns
        -------
        Figure
            Matplotlib ``Figure`` object.
        """

        if verbose:
            print_section("Single star (5 parameters)")

        # Epoch astrometry data

        obs_time = self.data_table["obs_time_tcb"].to_numpy()
        obs_pos = self.data_table["centroid_pos_al"].to_numpy()
        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()
        rel_yr = self.data_table["relative_time_year"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()
        par_fac = self.data_table["parallax_factor_al"].to_numpy()

        # Design matrix for least-squares fit

        design = np.column_stack(
            [
                sin_scan_ang,
                cos_scan_ang,
                par_fac,
                rel_yr * sin_scan_ang,
                rel_yr * cos_scan_ang,
            ]
        )

        self.best_model, self.best_param, self.param_cov, self.ruwe = (
            self.least_squares(design, verbose=verbose)
        )

        param_sig = np.sqrt(np.diag(self.param_cov))

        residuals = obs_pos - self.best_model

        res_ra, res_dec = sin_scan_ang * residuals, cos_scan_ang * residuals

        if verbose:
            print("\nBest-fit parameters:")
            print(
                f"   - RA offset = {self.best_param[0]:.3f} +/- {param_sig[0]:.3f} mas"
            )
            print(
                f"   - Dec offset = {self.best_param[1]:.3f} +/- {param_sig[1]:.3f} mas"
            )
            print(
                f"   - Parallax = {self.best_param[2]:.3f} +/- {param_sig[2]:.3f} mas"
            )
            print(
                f"   - mu in RA = {self.best_param[3]:.3f} +/- {param_sig[3]:.3f} mas/yr"
            )
            print(
                f"   - mu in Dec = {self.best_param[4]:.3f} +/- {param_sig[4]:.3f} mas/yr"
            )

        # Create plot with residuals

        fig = None

        if plot_file is not None:
            from exogaia.models import StarModel

            model_param = param_list_to_dict(self.best_param)

            star_model = StarModel(
                epoch_astrometry=self.epoch_astrometry, verbose=False
            )

            delta_ra_obs, delta_dec_obs, _ = star_model.calc_2d_model(
                model_param=model_param, obs_time=None
            )

            time_full = np.linspace(
                self.time_start.tcb.jyear, self.time_end.tcb.jyear, 1000
            )

            delta_ra_full, delta_dec_full, _ = star_model.calc_2d_model(
                model_param=model_param, obs_time=time_full
            )

            fig, axs = plt.subplots(
                1, 2, figsize=(14, 5.5), gridspec_kw={"wspace": -0.05}
            )

            axs[0].set_aspect("equal", adjustable="box")

            axs[0].plot(
                delta_ra_full,
                delta_dec_full,
                ls="-",
                lw=1.0,
                marker="none",
                color="black",
                zorder=1,
            )

            axs[0].plot(
                delta_ra_obs[0] + res_ra[0],
                delta_dec_obs[0] + res_dec[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:green",
                mec="black",
                zorder=3,
            )

            axs[0].plot(
                delta_ra_obs[1:-1] + res_ra[1:-1],
                delta_dec_obs[1:-1] + res_dec[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:purple",
                mec="black",
                zorder=2,
            )

            axs[0].plot(
                delta_ra_obs[-1] + res_ra[-1],
                delta_dec_obs[-1] + res_dec[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:red",
                mec="black",
                zorder=3,
            )

            axs[0].set_title(
                rf"$\Delta$RA = {self.best_param[0]:.3f} mas $\pm$ {param_sig[0]:.3f} mas"
                + "\n"
                rf"$\Delta$Dec = {self.best_param[1]:.3f} mas $\pm$ {param_sig[1]:.3f} mas"
                + "\n"
                rf"$\varpi$ = {self.best_param[2]:.3f} $\pm$ {param_sig[2]:.3f} mas"
                + "\n"
                rf"$\mu_\mathrm{{RA}}$ = {self.best_param[3]:.3f} $\pm$ {param_sig[3]:.3f} mas/yr"
                + "\n"
                rf"$\mu_\mathrm{{Dec}}$ = {self.best_param[4]:.3f} $\pm$ {param_sig[4]:.3f} mas/yr"
            )

            axs[1].axhline(0.0, color="silver", lw=0.8, ls="--", zorder=1)

            axs[1].errorbar(
                obs_time[0],
                residuals[0],
                yerr=obs_err[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:green",
                ecolor="black",
                mec="black",
                zorder=2,
            )

            axs[1].errorbar(
                obs_time[1:-1],
                residuals[1:-1],
                yerr=obs_err[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:purple",
                ecolor="black",
                mec="black",
                zorder=1,
            )

            axs[1].errorbar(
                obs_time[-1],
                residuals[-1],
                yerr=obs_err[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:red",
                ecolor="black",
                mec="black",
                zorder=2,
            )

            axs[0].set_xlabel(r"$\Delta\alpha$ (mas)")
            axs[0].set_ylabel(r"$\Delta\delta$ (mas)")
            axs[0].invert_xaxis()

            axs[1].set_xlabel("Time (yr)")
            axs[1].set_ylabel("Residuals (mas)")

            axs[1].text(
                0.03,
                0.92,
                f"RUWE = {self.ruwe:.3f}",
                ha="left",
                va="center",
                transform=axs[1].transAxes,
                fontsize=12,
            )

            axs[-1].set_title(self._plot_title(), fontsize=11)
            fig.subplots_adjust(top=0.79)
            fig.savefig(plot_file)

        return fig

    @beartype
    def accel_7param(
        self,
        plot_file: typing.Optional[str] = None,
        verbose: bool = True,
    ) -> typing.Optional[Figure]:
        """
        Method for a least-squares fit of the the epoch astrometry
        with a 7-parameter model for a star with a proper motion
        acceleration.

        Parameters
        ----------
        plot_file : str, None
            File name of the plot with the results. No plot
            is created when the argument is set to ``None``.
        verbose : bool
            Print some information (default: True).

        Returns
        -------
        Figure
            Matplotlib ``Figure`` object.
        """

        if verbose:
            print_section("Binary star (7 parameters)")

        # Epoch astrometry data

        obs_time = self.data_table["obs_time_tcb"].to_numpy()
        obs_pos = self.data_table["centroid_pos_al"].to_numpy()
        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()
        rel_yr = self.data_table["relative_time_year"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()
        par_fac = self.data_table["parallax_factor_al"].to_numpy()

        # Design matrix for least-squares fit

        design = np.column_stack(
            [
                sin_scan_ang,
                cos_scan_ang,
                par_fac,
                rel_yr * sin_scan_ang,
                rel_yr * cos_scan_ang,
                0.5 * rel_yr**2 * sin_scan_ang,
                0.5 * rel_yr**2 * cos_scan_ang,
            ]
        )

        self.best_model, self.best_param, self.param_cov, self.ruwe = (
            self.least_squares(design, verbose=verbose)
        )

        param_sig = np.sqrt(np.diag(self.param_cov))

        residuals = obs_pos - self.best_model

        res_ra, res_dec = (
            sin_scan_ang * residuals,
            cos_scan_ang * residuals,
        )

        if verbose:
            print("\nBest-fit parameters:")
            print(
                f"   - RA offset = {self.best_param[0]:.3f} +/- {param_sig[0]:.3f} mas"
            )
            print(
                f"   - Dec offset = {self.best_param[1]:.3f} +/- {param_sig[1]:.3f} mas"
            )
            print(
                f"   - Parallax = {self.best_param[2]:.3f} +/- {param_sig[2]:.3f} mas"
            )
            print(
                f"   - mu in RA = {self.best_param[3]:.3f} +/- {param_sig[3]:.3f} mas/yr"
            )
            print(
                f"   - mu in Dec = {self.best_param[4]:.3f} +/- {param_sig[4]:.3f} mas/yr"
            )
            print(
                f"   - dmu/dt in RA = {self.best_param[5]:.3f} +/- {param_sig[5]:.3f} mas/yr^2"
            )
            print(
                f"   - dmu/dt in Dec = {self.best_param[6]:.3f} +/- {param_sig[6]:.3f} mas/yr^2"
            )

        fig = None

        if plot_file is not None:
            from exogaia.models import StarModel

            # Stellar track

            model_param = param_list_to_dict(self.best_param)

            star_model = StarModel(
                epoch_astrometry=self.epoch_astrometry, verbose=False
            )

            delta_ra_obs, delta_dec_obs, _ = star_model.calc_2d_model(
                model_param=model_param, obs_time=None
            )

            time_full = np.linspace(
                self.time_start.tcb.jyear, self.time_end.tcb.jyear, 1000
            )

            delta_ra_full, delta_dec_full, _ = star_model.calc_2d_model(
                model_param=model_param, obs_time=time_full
            )

            # Stellar track, without acceleration

            param_no_accel = model_param.copy()

            del param_no_accel["pm_dot_ra"]
            del param_no_accel["pm_dot_dec"]

            star_no_accel = StarModel(
                epoch_astrometry=self.epoch_astrometry, verbose=False
            )

            delta_ra_no_accel, delta_dec_no_accel, _ = star_no_accel.calc_2d_model(
                model_param=param_no_accel, obs_time=None
            )

            delta_ra_no_accel_full, delta_dec_no_accel_full, _ = (
                star_no_accel.calc_2d_model(
                    model_param=param_no_accel, obs_time=time_full
                )
            )

            # Acceleration

            delta_ra_accel = delta_ra_full - delta_ra_no_accel_full
            delta_dec_accel = delta_dec_full - delta_dec_no_accel_full

            # Create plot with residuals

            fig, axs = plt.subplots(
                1, 3, figsize=(18, 5.5), gridspec_kw={"wspace": 0.25}
            )

            # axs[0].set_aspect("equal", adjustable="box")
            # axs[1].set_aspect("equal", adjustable="box")

            axs[0].plot(
                delta_ra_full,
                delta_dec_full,
                ls="-",
                lw=1.5,
                marker="none",
                color="black",
                zorder=1,
            )

            axs[0].plot(
                delta_ra_obs[0] + res_ra[0],
                delta_dec_obs[0] + res_dec[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:green",
                mec="black",
                zorder=3,
            )

            axs[0].plot(
                delta_ra_obs[1:-1] + res_ra[1:-1],
                delta_dec_obs[1:-1] + res_dec[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:purple",
                mec="black",
                zorder=2,
            )

            axs[0].plot(
                delta_ra_obs[-1] + res_ra[-1],
                delta_dec_obs[-1] + res_dec[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:red",
                mec="black",
                zorder=3,
            )

            axs[0].set_title(
                rf"$\Delta$RA = {self.best_param[0]:.3f} mas $\pm$ {param_sig[0]:.3f} mas"
                + "\n"
                rf"$\Delta$Dec = {self.best_param[1]:.3f} mas $\pm$ {param_sig[1]:.3f} mas"
                + "\n"
                rf"$\varpi$ = {self.best_param[2]:.3f} $\pm$ {param_sig[2]:.3f} mas"
                + "\n"
                rf"$\mu_\mathrm{{RA}}$ = {self.best_param[3]:.3f} $\pm$ {param_sig[3]:.3f} mas/yr"
                + "\n"
                rf"$\mu_\mathrm{{Dec}}$ = {self.best_param[4]:.3f} $\pm$ {param_sig[4]:.3f} mas/yr"
            )

            axs[0].set_xlabel(r"$\Delta\alpha$ (mas)")
            axs[0].set_ylabel(r"$\Delta\delta$ (mas)")
            axs[0].invert_xaxis()

            axs[1].plot(
                delta_ra_accel,
                delta_dec_accel,
                ls="-",
                lw=1.5,
                marker="none",
                color="black",
            )

            for i, res_item in enumerate(residuals):
                if i == 0:
                    color = "tab:green"
                    zorder = 3

                elif i == len(residuals) - 1:
                    color = "tab:red"
                    zorder = 3

                else:
                    color = "tab:purple"
                    zorder = 2

                x1 = (
                    delta_ra_obs[i]
                    - delta_ra_no_accel[i]
                    + sin_scan_ang[i] * (res_item + obs_err[i])
                )
                x2 = (
                    delta_ra_obs[i]
                    - delta_ra_no_accel[i]
                    + sin_scan_ang[i] * (res_item - obs_err[i])
                )
                y1 = (
                    delta_dec_obs[i]
                    - delta_dec_no_accel[i]
                    + cos_scan_ang[i] * (res_item + obs_err[i])
                )
                y2 = (
                    delta_dec_obs[i]
                    - delta_dec_no_accel[i]
                    + cos_scan_ang[i] * (res_item - obs_err[i])
                )

                axs[1].plot(
                    [x1, x2],
                    [y1, y2],
                    "-",
                    lw=1,
                    color=color,
                    zorder=zorder,
                )

            axs[1].plot(
                (delta_ra_obs + res_ra - delta_ra_no_accel)[0],
                (delta_dec_obs + res_dec - delta_dec_no_accel)[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:green",
                mec="black",
                zorder=3,
            )

            axs[1].plot(
                (delta_ra_obs + res_ra - delta_ra_no_accel)[1:-1],
                (delta_dec_obs + res_dec - delta_dec_no_accel)[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:purple",
                mec="black",
                zorder=2,
            )

            axs[1].plot(
                (delta_ra_obs + res_ra - delta_ra_no_accel)[-1],
                (delta_dec_obs + res_dec - delta_dec_no_accel)[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:red",
                mec="black",
                zorder=3,
            )

            axs[1].set_title(
                rf"$\dot{{\mu}}_\mathrm{{RA}}$ = {self.best_param[5]:.3f} "
                rf"$\pm$ {param_sig[5]:.3f} mas/yr$^2$" + "\n"
                rf"$\dot{{\mu}}_\mathrm{{Dec}}$ = {self.best_param[6]:.3f} "
                rf"$\pm$ {param_sig[6]:.3f} mas/yr$^2$"
            )

            axs[1].set_xlabel(r"$\Delta\alpha$ (mas)")
            axs[1].set_ylabel(r"$\Delta\delta$ (mas)")
            axs[1].invert_xaxis()

            axs[2].axhline(0.0, color="silver", lw=0.8, ls="--", zorder=1)

            axs[2].errorbar(
                obs_time[0],
                residuals[0],
                yerr=obs_err[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:green",
                ecolor="black",
                mec="black",
                zorder=3,
            )

            axs[2].errorbar(
                obs_time[1:-1],
                residuals[1:-1],
                yerr=obs_err[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:purple",
                ecolor="black",
                mec="black",
                zorder=2,
            )

            axs[2].errorbar(
                obs_time[-1],
                residuals[-1],
                yerr=obs_err[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:red",
                ecolor="black",
                mec="black",
                zorder=3,
            )

            axs[2].set_xlabel("Time (yr)")
            axs[2].set_ylabel("Residuals (mas)")
            axs[2].text(
                0.04,
                0.92,
                f"RUWE = {self.ruwe:.3f}",
                ha="left",
                va="center",
                transform=axs[2].transAxes,
                fontsize=12,
            )

            axs[-1].set_title(self._plot_title(), fontsize=11)
            fig.subplots_adjust(top=0.79)
            fig.savefig(plot_file)

        return fig

    @beartype
    def accel_9param(
        self,
        plot_file: typing.Optional[str] = None,
        verbose: bool = True,
    ) -> typing.Optional[Figure]:
        """
        Method for a least-squares fit of the the epoch astrometry
        with a 9-parameter model for a star with a proper motion
        acceleration and second-order derivative.

        Parameters
        ----------
        plot_file : str, None
            File name of the plot with the results. No plot
            is created when the argument is set to ``None``.
        verbose : bool
            Print some information (default: True).

        Returns
        -------
        Figure
            Matplotlib ``Figure`` object.
        """

        if verbose:
            print_section("Binary star (9 parameters)")

        # Epoch astrometry data

        obs_time = self.data_table["obs_time_tcb"].to_numpy()
        obs_pos = self.data_table["centroid_pos_al"].to_numpy()
        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()
        rel_yr = self.data_table["relative_time_year"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()
        par_fac = self.data_table["parallax_factor_al"].to_numpy()

        # Design matrix for least-squares fit

        design = np.column_stack(
            [
                sin_scan_ang,
                cos_scan_ang,
                par_fac,
                rel_yr * sin_scan_ang,
                rel_yr * cos_scan_ang,
                0.5 * rel_yr**2 * sin_scan_ang,
                0.5 * rel_yr**2 * cos_scan_ang,
                (1.0 / 6.0) * rel_yr**3 * sin_scan_ang,
                (1.0 / 6.0) * rel_yr**3 * cos_scan_ang,
            ]
        )

        self.best_model, self.best_param, self.param_cov, self.ruwe = (
            self.least_squares(design, verbose=verbose)
        )

        param_sig = np.sqrt(np.diag(self.param_cov))

        residuals = obs_pos - self.best_model

        res_ra, res_dec = (
            sin_scan_ang * residuals,
            cos_scan_ang * residuals,
        )

        if verbose:
            print("\nBest-fit parameters:")
            print(
                f"   - RA offset = {self.best_param[0]:.3f} +/- {param_sig[0]:.3f} mas"
            )
            print(
                f"   - Dec offset = {self.best_param[1]:.3f} +/- {param_sig[1]:.3f} mas"
            )
            print(
                f"   - Parallax = {self.best_param[2]:.3f} +/- {param_sig[2]:.3f} mas"
            )
            print(
                f"   - mu in RA = {self.best_param[3]:.3f} +/- {param_sig[3]:.3f} mas/yr"
            )
            print(
                f"   - mu in Dec = {self.best_param[4]:.3f} +/- {param_sig[4]:.3f} mas/yr"
            )
            print(
                f"   - dmu/dt in RA = {self.best_param[5]:.3f} +/- {param_sig[5]:.3f} mas/yr^2"
            )
            print(
                f"   - dmu/dt in Dec = {self.best_param[6]:.3f} +/- {param_sig[6]:.3f} mas/yr^2"
            )
            print(
                f"   - d^2mu/d^2t in RA = {self.best_param[7]:.3f} +/- {param_sig[7]:.3f} mas/yr^3"
            )
            print(
                f"   - d^2mu/d^2t in Dec = {self.best_param[8]:.3f} +/- {param_sig[8]:.3f} mas/yr^3"
            )

        fig = None

        if plot_file is not None:
            from exogaia.models import StarModel

            # Stellar track

            model_param = param_list_to_dict(self.best_param)

            star_model = StarModel(
                epoch_astrometry=self.epoch_astrometry, verbose=False
            )

            delta_ra_obs, delta_dec_obs, _ = star_model.calc_2d_model(
                model_param=model_param, obs_time=None
            )

            time_full = np.linspace(
                self.time_start.tcb.jyear, self.time_end.tcb.jyear, 1000
            )

            delta_ra_full, delta_dec_full, _ = star_model.calc_2d_model(
                model_param=model_param, obs_time=time_full
            )

            # Stellar track, without acceleration

            param_no_accel = model_param.copy()

            del param_no_accel["pm_dot_ra"]
            del param_no_accel["pm_dot_dec"]
            del param_no_accel["pm_dotdot_ra"]
            del param_no_accel["pm_dotdot_dec"]

            star_no_accel = StarModel(
                epoch_astrometry=self.epoch_astrometry, verbose=False
            )

            delta_ra_no_accel, delta_dec_no_accel, _ = star_no_accel.calc_2d_model(
                model_param=param_no_accel, obs_time=None
            )

            delta_ra_no_accel_full, delta_dec_no_accel_full, _ = (
                star_no_accel.calc_2d_model(
                    model_param=param_no_accel, obs_time=time_full
                )
            )

            # Acceleration

            delta_ra_accel = delta_ra_full - delta_ra_no_accel_full
            delta_dec_accel = delta_dec_full - delta_dec_no_accel_full

            # Create plot with residuals

            fig, axs = plt.subplots(
                1, 3, figsize=(18, 5.5), gridspec_kw={"wspace": 0.25}
            )

            # axs[0].set_aspect("equal", adjustable="box")
            # axs[1].set_aspect("equal", adjustable="box")

            axs[0].plot(
                delta_ra_full,
                delta_dec_full,
                ls="-",
                lw=1.5,
                marker="none",
                color="black",
            )

            axs[0].plot(
                delta_ra_obs[0] + res_ra[0],
                delta_dec_obs[0] + res_dec[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:green",
                mec="black",
                zorder=3,
            )

            axs[0].plot(
                delta_ra_obs[1:-1] + res_ra[1:-1],
                delta_dec_obs[1:-1] + res_dec[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:purple",
                mec="black",
                zorder=2,
            )

            axs[0].plot(
                delta_ra_obs[-1] + res_ra[-1],
                delta_dec_obs[-1] + res_dec[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:red",
                mec="black",
                zorder=3,
            )

            axs[0].set_title(
                rf"$\Delta$RA = {self.best_param[0]:.3f} mas $\pm$ {param_sig[0]:.3f} mas"
                + "\n"
                rf"$\Delta$Dec = {self.best_param[1]:.3f} mas $\pm$ {param_sig[1]:.3f} mas"
                + "\n"
                rf"$\varpi$ = {self.best_param[2]:.3f} $\pm$ {param_sig[2]:.3f} mas"
                + "\n"
                rf"$\mu_\mathrm{{RA}}$ = {self.best_param[3]:.3f} $\pm$ {param_sig[3]:.3f} mas/yr"
                + "\n"
                rf"$\mu_\mathrm{{Dec}}$ = {self.best_param[4]:.3f} $\pm$ {param_sig[4]:.3f} mas/yr"
            )

            axs[0].set_xlabel(r"$\Delta\alpha$ (mas)")
            axs[0].set_ylabel(r"$\Delta\delta$ (mas)")
            axs[0].invert_xaxis()

            axs[1].plot(
                delta_ra_accel,
                delta_dec_accel,
                ls="-",
                lw=1.5,
                marker="none",
                color="black",
            )

            for i, res_item in enumerate(residuals):
                if i == 0:
                    color = "tab:green"
                    zorder = 3

                elif i == len(residuals) - 1:
                    color = "tab:red"
                    zorder = 3

                else:
                    color = "tab:purple"
                    zorder = 2

                x1 = (
                    delta_ra_obs[i]
                    - delta_ra_no_accel[i]
                    + sin_scan_ang[i] * (res_item + obs_err[i])
                )
                x2 = (
                    delta_ra_obs[i]
                    - delta_ra_no_accel[i]
                    + sin_scan_ang[i] * (res_item - obs_err[i])
                )
                y1 = (
                    delta_dec_obs[i]
                    - delta_dec_no_accel[i]
                    + cos_scan_ang[i] * (res_item + obs_err[i])
                )
                y2 = (
                    delta_dec_obs[i]
                    - delta_dec_no_accel[i]
                    + cos_scan_ang[i] * (res_item - obs_err[i])
                )

                axs[1].plot(
                    [x1, x2],
                    [y1, y2],
                    "-",
                    lw=1,
                    color=color,
                    zorder=zorder,
                )

            axs[1].plot(
                (delta_ra_obs + res_ra - delta_ra_no_accel)[0],
                (delta_dec_obs + res_dec - delta_dec_no_accel)[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:green",
                mec="black",
                zorder=3,
            )

            axs[1].plot(
                (delta_ra_obs + res_ra - delta_ra_no_accel)[1:-1],
                (delta_dec_obs + res_dec - delta_dec_no_accel)[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:purple",
                mec="black",
                zorder=2,
            )

            axs[1].plot(
                (delta_ra_obs + res_ra - delta_ra_no_accel)[-1],
                (delta_dec_obs + res_dec - delta_dec_no_accel)[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                color="tab:red",
                mec="black",
                zorder=3,
            )

            axs[1].set_title(
                rf"$\dot{{\mu}}_\mathrm{{RA}}$ = {self.best_param[5]:.3f} "
                rf"$\pm$ {param_sig[5]:.3f} mas/yr$^2$" + "\n"
                rf"$\dot{{\mu}}_\mathrm{{Dec}}$ = {self.best_param[6]:.3f} "
                rf"$\pm$ {param_sig[6]:.3f} mas/yr$^2$" + "\n"
                rf"$\ddot{{\mu}}_\mathrm{{RA}}$ = {self.best_param[7]:.3f} "
                rf"$\pm$ {param_sig[7]:.3f} mas/yr$^3$" + "\n"
                rf"$\ddot{{\mu}}_\mathrm{{Dec}}$ = {self.best_param[8]:.3f} "
                rf"$\pm$ {param_sig[8]:.3f} mas/yr$^3$"
            )

            axs[1].set_xlabel(r"$\Delta\alpha$ (mas)")
            axs[1].set_ylabel(r"$\Delta\delta$ (mas)")
            axs[1].invert_xaxis()

            axs[2].axhline(0.0, color="silver", lw=0.8, ls="--", zorder=1)

            axs[2].errorbar(
                obs_time[0],
                residuals[0],
                yerr=obs_err[0],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:green",
                ecolor="black",
                mec="black",
                zorder=3,
            )

            axs[2].errorbar(
                obs_time[1:-1],
                residuals[1:-1],
                yerr=obs_err[1:-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:purple",
                ecolor="black",
                mec="black",
                zorder=2,
            )

            axs[2].errorbar(
                obs_time[-1],
                residuals[-1],
                yerr=obs_err[-1],
                ls="none",
                marker="s",
                ms=5.0,
                mew=1.2,
                elinewidth=1.2,
                color="tab:red",
                ecolor="black",
                mec="black",
                zorder=3,
            )

            axs[2].set_xlabel("Time (yr)")
            axs[2].set_ylabel("Residuals (mas)")
            axs[2].text(
                0.04,
                0.92,
                f"RUWE = {self.ruwe:.3f}",
                ha="left",
                va="center",
                transform=axs[2].transAxes,
                fontsize=12,
            )

            axs[-1].set_title(self._plot_title(), fontsize=9)
            fig.subplots_adjust(top=0.79)
            fig.savefig(plot_file)

        return fig

    @beartype
    def orbit_grid(
        self,
        n_points: int = 30,
        map_type: str = "chi2_det",
        plot_file: typing.Optional[str] = None,
        verbose: bool = True,
        n_sigma: typing.Optional[typing.Sequence[Real]] = None,
        fit_jitter: bool = False,
    ) -> typing.Optional[Figure]:
        """
        Explore a grid of orbital period, eccentricity, and relative
        time of periastron. For each combination, the Kepler equation
        is solved and the five astrometric parameters and four
        Thiele-Innes constants are optimized with linear least squares.
        With jitter enabled, each weighted linear fit is repeated as
        needed to optimize the extra noise amplitude. The best grid
        point optimizes the Gaussian likelihood. The BIC counts all
        twelve orbit parameters and, when fitted, one jitter parameter.

        Parameters
        ----------
        n_points : int
            Number of grid points in the period, eccentricity, and
            epoch of periastron dimensions. The default is 30, so
            calculating a grid with shape (30, 30, 30).
        map_type : str
            Either 'uwe' or 'ruwe', to plot a map of the UWE or RUWE,
            'chi2_det', to plot a map of the detection significance,
            :math:`\\chi^2_\\mathrm{single} - \\chi^2_\\mathrm{orbit}`,
            or 'chi2_param', to plot a map of the parameter
            confidence, :math:`\\chi^2 - \\chi^2_\\mathrm{min}`
            (default: 'chi2_det'). If the RUWE normalization is
            unavailable, 'ruwe' falls back to 'uwe'. With jitter enabled,
            the two chi-square maps use Gaussian likelihood-ratio differences.
            The UWE and RUWE maps use the formal measurement uncertainties.
        plot_file : str, None
            File name of the plot with the results. No plot
            is created when the argument is set to ``None``.
        verbose : bool
            Print some information (default: True).
        n_sigma : sequence of float, None
            Gaussian-equivalent significance levels for the
            confidence contours when ``map_type="chi2_param"``.
            If ``None``, 1, 3, and 5 sigma contours are used.
        fit_jitter : bool
            Fit a common along-scan jitter amplitude between 0 and 10 mas
            at each grid point, adding it in quadrature to the formal
            uncertainties. The five-parameter reference fit used for the
            detection map also fits jitter. Default is ``False``.

        Returns
        -------
        Figure, None
            Matplotlib ``Figure`` object. A ``None`` is returned if
            ``plot_file`` is set to ``None``.
        """

        n_param = 12 + int(fit_jitter)
        if verbose:
            print_section(f"Orbit grid ({n_param} parameters)")

        if map_type not in ["uwe", "ruwe", "chi2_det", "chi2_param"]:
            raise ValueError(
                "The argument of 'map_type' should be set to "
                "'uwe', 'ruwe', 'chi2_det', or 'chi2_param'."
            )

        if n_points < 2:
            raise ValueError("The number of grid points must be at least 2.")

        u0_norm = (
            1.0 if self.epoch_astrometry.sim_data else self.epoch_astrometry.u0_norm
        )
        if u0_norm is None or not np.isfinite(u0_norm) or u0_norm <= 0.0:
            u0_norm = None
            if map_type == "ruwe":
                warnings.warn(
                    "RUWE normalization is unavailable. Plotting UWE instead.",
                )
                map_type = "uwe"

        if n_sigma is None:
            n_sigma = [1.0, 3.0, 5.0]

        if map_type == "chi2_param":
            n_sigma = np.unique(n_sigma)

        # Epoch astrometry data

        obs_pos = self.data_table["centroid_pos_al"].to_numpy()
        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()
        rel_yr = self.data_table["relative_time_year"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()
        par_fac = self.data_table["parallax_factor_al"].to_numpy()

        formal_var = obs_err**2
        max_jitter = 10.0  # (mas)

        if obs_pos.size <= n_param:
            raise ValueError(
                f"More than {n_param} observations are required for an orbital fit"
            )

        # The five astrometric columns are shared by every trial orbit.
        single_design = np.column_stack(
            (
                sin_scan_ang,
                cos_scan_ang,
                par_fac,
                rel_yr * sin_scan_ang,
                rel_yr * cos_scan_ang,
            )
        )

        if fit_jitter:

            def solve_with_jitter(design):
                """
                Fit the linear coefficients and a common along-scan jitter.

                Refit the linear coefficients by weighted least squares at each trial
                jitter. Select the jitter that minimizes the full Gaussian negative
                log-likelihood, including the normalization for the total variance.

                Parameters
                ----------
                design : ndarray of shape (n_obs, n_params)
                    Design matrix with one row per along-scan observation and one
                    column per linear coefficient.

                Returns
                -------
                tuple
                    Negative log-likelihood, unreduced chi-square, best-fit jitter
                    (mas), fitted along-scan positions (mas), fitted linear
                    coefficients, and weighted design matrix at the best-fit jitter.
                """

                def fit_at_jitter(jitter):
                    """
                    Refit the linear coefficients at a fixed along-scan jitter.

                    Add the jitter in quadrature to the formal uncertainties.
                    Divide each observation and its design row by the resulting
                    total standard deviation before solving the least-squares problem.

                    Parameters
                    ----------
                    jitter : float
                        Along-scan jitter standard deviation (mas).

                    Returns
                    -------
                    tuple
                        Full Gaussian negative log-likelihood, chi-square,
                        trial jitter (mas), fitted along-scan positions (mas),
                        fitted linear coefficients, and weighted design matrix.
                    """

                    # Add jitter in quadrature to the formal uncertainties

                    jitter_var = jitter**2
                    fit_var = formal_var + jitter_var
                    inv_sigma = 1.0 / np.sqrt(fit_var)

                    # Divide each design row and observation by its
                    # total uncertainty to solve the weighted problem
                    # with ordinary least squares

                    weighted_design = design * inv_sigma[:, None]
                    weighted_obs = obs_pos * inv_sigma

                    params = np.linalg.lstsq(weighted_design, weighted_obs, rcond=None)[
                        0
                    ]

                    model = design @ params
                    chi2_fit = np.sum(((obs_pos - model) * inv_sigma) ** 2)

                    # The Gaussian normalization accounts for the
                    # increase in variance as jitter grows. Include
                    # it when optimizing over jitter.

                    minus_two_log_like = (
                        chi2_fit + (np.log(2.0 * np.pi) + np.log(fit_var)).sum()
                    )

                    return (
                        minus_two_log_like,
                        chi2_fit,
                        jitter,
                        model,
                        params,
                        weighted_design,
                    )

                # Optimize jitter using the scalar objective

                def neg_log_likelihood(jitter):
                    fit_result = fit_at_jitter(jitter)
                    return fit_result[0]

                result = minimize_scalar(
                    neg_log_likelihood,
                    bounds=(0.0, max_jitter),
                    method="bounded",
                    options={"xatol": 1e-8},
                )

                if not result.success:
                    raise RuntimeError("The grid jitter fit did not converge")

                return fit_at_jitter(result.x)

            if map_type == "chi2_det":
                # Fit jitter independently for the five-parameter single-star model
                # so the detection map compares the optimized likelihoods of both models.
                null_score = solve_with_jitter(single_design)[0]

        else:
            # With fixed uncertainties, the Gaussian normalization cancels in
            # likelihood differences, so the reference score is ordinary chi-square.
            self.singl_5param(plot_file=None, verbose=False)
            null_score = self.chi2

        # Grid for the log10(P/days)
        logp_list = np.linspace(np.log10(5e1), np.log10(1e5), n_points)

        # Grid for the eccentricity
        ecc_list = np.linspace(1e-6, 1.0 - 1e-6, n_points, endpoint=False)

        # Grid for the relative time of periastron
        tau_list = np.linspace(1e-6, 1.0 - 1e-6, n_points, endpoint=False)

        from exogaia.models import KeplerModel

        kepler_model = KeplerModel(
            epoch_astrometry=self.epoch_astrometry, verbose=False
        )

        # Intialize the grid map with NaNs
        map_grid = np.full((logp_list.size, ecc_list.size, tau_list.size), np.nan)

        global_ruwe = np.nan
        global_uwe = np.nan
        global_jitter = None
        global_score = np.inf
        global_chi2 = np.inf
        global_chi2_red = None
        global_n_dof = None
        global_model = None
        global_param = None
        global_cov = None

        if verbose:
            pbar = tqdm(total=len(logp_list) * len(ecc_list))

        for logp_idx, logp_item in enumerate(logp_list):
            for ecc_idx, ecc_item in enumerate(ecc_list):
                for tau_idx, tau_item in enumerate(tau_list):
                    # Period (days)
                    period = 10.0**logp_item

                    # Solve the Kepler equation
                    x_orb, y_orb = kepler_model.solve_kepler(period, ecc_item, tau_item)

                    # Linear least-squares fit
                    # See equation 9 in Holl et al. (2023)
                    # delta RA = B x_orb + G y_orb
                    # delta Dec = A x_orb + F y_orb
                    # eta_orb = x_orb (A cos(psi) + B sin(psi)) + y_orb (F cos(psi) + G sin(psi))

                    design = np.column_stack(
                        (
                            single_design,
                            x_orb * cos_scan_ang,  # delta eta / delta A
                            x_orb * sin_scan_ang,  # delta eta / delta B
                            y_orb * cos_scan_ang,  # delta eta / delta F
                            y_orb * sin_scan_ang,  # delta eta / delta G
                        )
                    )

                    if fit_jitter:
                        (
                            score,
                            trial_chi2,
                            jitter,
                            best_model,
                            best_param,
                            weighted_design,
                        ) = solve_with_jitter(design)
                        # P, e and tau are fixed at each grid point.
                        n_dof = obs_pos.size - design.shape[1] - 1
                        chi2_red = trial_chi2 / n_dof
                        chi2_formal = np.sum(((obs_pos - best_model) / obs_err) ** 2)
                        uwe = np.sqrt(chi2_formal / (obs_pos.size - design.shape[1]))
                        ruwe = uwe / u0_norm if u0_norm is not None else None

                    else:
                        best_model, best_param, param_cov, ruwe = self.least_squares(
                            design, obs_pos=obs_pos, verbose=False
                        )

                        score = trial_chi2 = self.chi2
                        chi2_red = self.chi2_red
                        n_dof = self.n_dof
                        uwe = np.sqrt(chi2_red)

                    # With fitted jitter, the deviance includes the change
                    # in Gaussian normalization as well as chi-square.
                    if score < global_score:
                        if ruwe is not None:
                            global_ruwe = ruwe
                        else:
                            global_ruwe = np.nan

                        global_uwe = uwe
                        global_score = score
                        global_chi2 = trial_chi2
                        global_chi2_red = chi2_red
                        global_n_dof = n_dof
                        global_model = best_model.copy()
                        global_param = np.hstack(
                            [best_param, period, ecc_item, tau_item]
                        )

                        # Conditional covariance at fixed P, e, tau and jitter.
                        if fit_jitter:
                            global_jitter = jitter
                            design_inverse = np.linalg.pinv(weighted_design)
                            global_cov = design_inverse @ design_inverse.T
                        else:
                            global_cov = param_cov.copy()

                    if map_type == "ruwe":
                        if ruwe is not None:
                            map_grid[logp_idx, ecc_idx, tau_idx] = ruwe

                    elif map_type == "uwe":
                        map_grid[logp_idx, ecc_idx, tau_idx] = uwe

                    else:
                        # Form the likelihood-ratio difference after the search.
                        map_grid[logp_idx, ecc_idx, tau_idx] = score

                if verbose:
                    pbar.update(1)

        if verbose:
            pbar.close()

        # Check is a solution was found

        if global_cov is None or global_param is None:
            raise RuntimeError(
                "No valid least-squares solution was found in the orbit grid"
            )

        # Conditional marginal uncertainties of the linear parameters

        global_sigma = np.sqrt(np.diag(global_cov))

        # Calculate the semi-major axis of the photocenter (mas)
        # The TI elements in global_param are in mas

        sma_0, sma_0_sigma = calc_sma_from_ti(global_param, global_cov)

        # Calculate companion mass (Msun)

        f_mass, mass_2 = calc_mass_from_sma(
            sma_0, global_param[9], global_param[2], self.primary_mass[0]
        )

        # Relative semi-major axis (i.e. a = a1 + a2) in au
        # Primary and companion masses in Msun
        # global_param[9] = period (days)

        sma = ((global_param[9] / 365.25) ** 2 * (self.primary_mass[0] + mass_2)) ** (
            1.0 / 3.0
        )

        # Bayesian information criterion
        # BIC = -2 * log(L_max) + k * log(N), where k is the number of
        # fitted parameters and N is the number of measurements

        bic = global_score + n_param * np.log(obs_pos.size)

        if not fit_jitter:
            # The score is chi-square. Add the fixed Gaussian
            # normalization to recover the full -2 * log(L_max).

            bic += np.sum(np.log(2.0 * np.pi) + np.log(formal_var))

        # Print best-fit parameters

        if verbose:
            print(f"\nBest-fit chi-square = {global_chi2:.3f}")
            print(f"Best-fit reduced chi-square = {global_chi2_red:.3f}")
            print(f"Best-fit BIC = {bic:.3f}")
            print(f"Best-fit UWE = {global_uwe:.3f}")
            if fit_jitter:
                print(f"Best-fit jitter (mas) = {global_jitter:.3f}")

            if np.isfinite(global_ruwe):
                print(f"Best-fit RUWE = {global_ruwe:.3f}")
            else:
                print("Best-fit RUWE = unavailable")

            print("\nBest-fit stellar track:")
            print(
                f"   - RA offset (mas) = {global_param[0]:.3f} +/- {global_sigma[0]:.3f}"
            )
            print(
                f"   - Dec offset (mas) = {global_param[1]:.3f} "
                f"+/- {global_sigma[1]:.3f}"
            )
            print(
                f"   - Parallax (mas) = {global_param[2]:.3f} +/- {global_sigma[2]:.3f}"
            )
            print(
                f"   - mu in RA (mas/yr) = {global_param[3]:.3f} "
                f"+/- {global_sigma[3]:.3f}"
            )
            print(
                f"   - mu in Dec (mas/yr) = {global_param[4]:.3f} "
                f"+/- {global_sigma[4]:.3f}"
            )

            print("\nBest-fit orbit:")
            print(f"   - Period (days) = {global_param[9]:.3f}")
            print(f"   - Eccentricity = {global_param[10]:.3f}")
            print(f"   - Relative time of periastron = {global_param[11]:.2f}")
            print(
                f"   - Thiele-Innes A = {global_param[5]:.3f} +/- {global_sigma[5]:.3f}"
            )
            print(
                f"   - Thiele-Innes B = {global_param[6]:.3f} +/- {global_sigma[6]:.3f}"
            )
            print(
                f"   - Thiele-Innes F = {global_param[7]:.3f} +/- {global_sigma[7]:.3f}"
            )
            print(
                f"   - Thiele-Innes G = {global_param[8]:.3f} +/- {global_sigma[8]:.3f}"
            )

            print("\nDerived parameters:")
            print(
                "   - Semi-major axis of photocenter (mas) "
                f"= {sma_0:.3f} +/- {sma_0_sigma:.3f}"
            )
            print(f"   - Relative semi-major axis (au) = {sma:.3f}")
            print(f"   - Mass function (Msun) = {f_mass:.3e}")
            print(f"   - Companion mass (Msun) = {mass_2:.3e}")

        # Store best-fit Campbell parameters, model, and RUWE

        self.best_param = thiele_innes_to_campbell(
            self.epoch_astrometry.source_id,
            sma_0,
            global_param,
            verbose=verbose,
        )

        self.best_model = global_model
        self.ruwe = global_ruwe
        self.chi2 = global_chi2
        self.chi2_red = global_chi2_red
        self.bic = bic
        self.n_dof = global_n_dof
        self.jitter = global_jitter
        self.jitter_sigma = None
        self.ruwe_effective = (
            np.sqrt(global_chi2_red) / u0_norm if u0_norm is not None else None
        )

        # Do not retain the covariance from the five-parameter fit
        # The full orbital covariance is not available from the grid

        self.param_cov = None

        # Create optional figure

        fig = None

        if map_type == "chi2_det":
            # Compare the best single-star and trial orbit likelihoods.
            map_grid = null_score - map_grid

        elif map_type == "chi2_param":
            # Compare each trial orbit with the overall best likelihood.
            map_grid -= global_score

        if plot_file is not None:
            # Check the grid contains finite values

            valid = np.isfinite(map_grid)

            if not np.any(valid):
                raise RuntimeError(
                    f"No finite values are available for the '{map_type}' map."
                )

            # At each grid point, keep the best value across all
            # periastron times. Use infinities for grid points
            # that are not finite.

            if map_type == "chi2_det":
                map_grid_2d = np.max(np.where(valid, map_grid, -np.inf), axis=2)
            else:
                map_grid_2d = np.min(np.where(valid, map_grid, np.inf), axis=2)

            # Mask grid points where every trial was invalid
            # Marks NaN, +inf, and -inf as missing data

            map_grid_2d = np.ma.masked_invalid(map_grid_2d)

            # Create goodness-of-fit plot

            fig = plt.figure(figsize=(4, 3.5), layout="constrained")

            grid_spec = fig.add_gridspec(1, 2, width_ratios=[4.0, 0.25], wspace=0.07)
            ax = fig.add_subplot(grid_spec[0, 0])
            ax_cb = fig.add_subplot(grid_spec[0, 1])

            x_grid, y_grid = np.meshgrid(10.0**logp_list, ecc_list)

            # Transpose to make eccentricity rows and period columns

            c = ax.contourf(x_grid, y_grid, map_grid_2d.T, levels=30)

            cb = Colorbar(
                ax=ax_cb,
                mappable=c,
                orientation="vertical",
                ticklocation="right",
                format="%.1f",
            )

            cb.ax.minorticks_on()

            cb.ax.tick_params(
                which="major",
                width=0.8,
                length=5,
                labelsize=12,
                direction="in",
                color="black",
            )

            if map_type in ["uwe", "ruwe"]:
                cb.ax.set_ylabel(
                    map_type.upper(),
                    rotation=270,
                    labelpad=22,
                    fontsize=13.0,
                )

            elif map_type == "chi2_det":
                cb.ax.set_ylabel(
                    (
                        r"$2\ln(\mathcal{L}_\mathrm{orbit}/\mathcal{L}_\mathrm{single})$"
                        if fit_jitter
                        else r"$\chi^2_\mathrm{single} - \chi^2_\mathrm{orbit}$"
                    ),
                    rotation=270,
                    labelpad=22,
                    fontsize=13.0,
                )

            elif map_type == "chi2_param":
                cb.ax.set_ylabel(
                    (
                        r"$2\ln(\mathcal{L}_\mathrm{max}/\mathcal{L})$"
                        if fit_jitter
                        else r"$\chi^2 - \chi^2_\mathrm{min}$"
                    ),
                    rotation=270,
                    labelpad=22,
                    fontsize=13.0,
                )

                # Match each two-sided Gaussian sigma level to a
                # delta-chi-square threshold for the two parameters
                # shown in the map.
                # norm.sf(n_sigma) gives the probability above +n_sigma
                # in a standard normal distribution. Multiply by 2 to
                # include the lower tail too.
                # chi2.isf finds the delta-chi-square threshold with
                # that same probability above it, using 2 degrees of
                # freedom for the two parameters in the map.

                delta_chi2_levels = chi2.isf(2.0 * norm.sf(n_sigma), df=2)

                # Label each contour with its sigma value

                fmt = {}
                for sigma, level in zip(n_sigma, delta_chi2_levels):
                    fmt[level] = rf"{sigma:g}$\sigma$"

                cs = ax.contour(
                    x_grid,
                    y_grid,
                    map_grid_2d.T,
                    levels=sorted(fmt),
                    colors="white",
                    linestyles="--",
                    linewidths=0.7,
                )

                ax.clabel(cs, fmt=fmt, inline=True, inline_spacing=10, fontsize=7)

            ax.set_xlabel("Period (days)")
            ax.set_ylabel("Eccentricity")
            ax.set_xscale("log")

            fig.suptitle(self._plot_title(), fontsize=11)
            fig.savefig(plot_file)

        return fig

    @beartype
    def orbit_fit(
        self,
        fit_jitter: bool = False,
        plot_file: typing.Optional[str] = None,
        verbose: bool = True,
    ) -> typing.Optional[Figure]:
        """
        Fit a Keplerian astrometric orbit using maximum likelihood and
        (optionally) an additive jitter term, and create a diagnostic
        plot of the along-scan residuals versus time and scan angle.

        This method refines the initial 12-parameter Keplerian orbit
        solution from ``orbit_grid`` by minimizing the full Gaussian
        negative log-likelihood using ``scipy.optimize.least_squares``.
        When enabled, an additional jitter term is fitted and added in
        quadrature to the formal astrometric uncertainties, such that

            var_i = sigma_i^2 + epsilon^2 ,

        where ``epsilon`` is the astrometric jitter (in mas).

        If no prior best-fit solution is available, an initial orbit
        grid search is performed automatically.

        Parameters
        ----------
        fit_jitter : bool
            If ``True``, include an additional jitter term in the
            likelihood and fit for its amplitude. The jitter is
            added in quadrature to the formal astrometric
            uncertainties (default: False).
        plot_file : str or None
            File name for saving the diagnostic plot of the best-fit orbit
            and residuals. If ``None``, no plot is generated or saved.
        verbose : bool
            Print some information (default: True).

        Returns
        -------
        Figure, None
            Matplotlib ``Figure`` object containing the orbit fit and
            astrometric residuals. A ``None`` is returned if the
            argument ``plot_file`` is ``None`` or if the
            fit did not converge.
        """

        if self.best_param is None or len(self.best_param) != 12:
            self.orbit_grid(n_points=30, plot_file=None)

        if verbose:
            print_section("Orbit fit (12 parameters)")

        # Epoch astrometry data

        obs_time = self.data_table["obs_time_tcb"].to_numpy()
        obs_pos = self.data_table["centroid_pos_al"].to_numpy()
        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()

        if obs_pos.size <= 12 + int(fit_jitter):
            raise ValueError("Insufficient observations for the orbital fit")

        # Initial parameter values

        if fit_jitter:
            # Add the initial jitter amplitude of 0.1 mas
            fit_param = np.append(self.best_param, 0.1)

        else:
            fit_param = self.best_param.copy()

        # Lower and upper boundary

        lower = np.array(
            [
                -1000.0,  # Right ascension offset (mas)
                -1000.0,  # Declination offset (mas)
                0.0,  # Parallax (mas)
                -10000.0,  # Proper motion in right ascension (mas/yr)
                -10000.0,  # Proper motion in declination (mas/yr)
                10.0,  # Orbital period, P (days)
                0.0,  # Eccentricity, e
                0.0,  # Periastron phase, tau (fraction of an orbit)
                0.0,  # Photocentre semimajor axis, a_0 (mas)
                0.0,  # Inclination, i (rad)
                0.0,  # Argument of periastron, omega (rad)
                0.0,  # Longitude of the ascending node, Omega (rad)
            ]
        )

        upper = np.array(
            [
                1000.0,  # Right ascension offset (mas)
                1000.0,  # Declination offset (mas)
                1000.0,  # Parallax (mas)
                10000.0,  # Proper motion in right ascension (mas/yr)
                10000.0,  # Proper motion in declination (mas/yr)
                1e6,  # Orbital period, P (days)
                0.99999,  # Eccentricity, e
                1.0,  # Periastron phase, tau (fraction of an orbit)
                1e4,  # Photocentre semimajor axis, a_0 (mas)
                np.pi,  # Inclination, i (rad)
                2.0 * np.pi,  # Argument of periastron, omega (rad)
                2.0 * np.pi,  # Longitude of the ascending node, Omega (rad)
            ]
        )

        # Include jitter in the bounds list

        if fit_jitter:
            lower = np.append(lower, 0.0)  # Along-scan jitter amplitude (mas)
            upper = np.append(upper, 10.0)  # Along-scan jitter amplitude (mas)

        bounds = (lower, upper)

        # Check which parameters are outside the bounds before clipping.

        outside_bounds = (fit_param < lower) | (fit_param > upper)

        if np.any(outside_bounds):
            count = np.count_nonzero(outside_bounds)
            print(f"Warning: {count} fit parameter(s) clipped to their bounds.")

        # Ensure that the initial parameter values are within the bounds

        fit_param = np.clip(fit_param, lower, upper)

        from exogaia.models import KeplerModel

        @beartype
        def like_residuals(params: np.ndarray, obs_err: np.ndarray) -> np.ndarray:
            """
            Compute normalized residuals for a Keplerian orbit model.
            The function evaluates the residuals between the observed
            data and a Keplerian model, normalized by the measurement
            uncertainties.

            Parameters
            ----------
            params : np.ndarray
                Model parameters passed to ``KeplerModel`` and used to
                compute the model residuals.
            obs_err : np.ndarray
                Epoch astrometry uncertainties (mas).

            Returns
            -------
            np.ndarray
                Residuals normalized by the data uncertainties.
            """

            if fit_jitter:
                var = obs_err**2 + params[-1] ** 2  # (mas^2)
                param_list = params[:-1]

            else:
                var = obs_err**2  # (mas^2)
                param_list = params

            kepler_model = KeplerModel(
                epoch_astrometry=self.epoch_astrometry, verbose=False
            )

            model_param = param_list_to_dict(param_list)

            residual = kepler_model.calc_residuals(model_param)
            data_term = residual / np.sqrt(var)

            # The Gaussian log-likelihood contains the normalization term
            #
            #     log(var),
            #
            # but least_squares can only minimize a sum of squared residuals.
            # Therefore, the argument of sqrt() must be non-negative.
            #
            # Since
            #
            #     var = obs_err**2 + jitter**2 >= obs_err**2,
            #
            # we instead use
            #
            #     log(var / obs_err**2)
            #       = log(var) - log(obs_err**2),
            #
            # which is always >= 0 because var / obs_err**2 >= 1.
            #
            # The second term depends only on the fixed observational
            # uncertainties and is therefore a parameter-independent constant.
            # Adding or subtracting such a constant does not change the location
            # of the likelihood maximum, so this formulation is mathematically
            # equivalent for optimization while ensuring real-valued residuals.

            var_term = np.sqrt(np.log(var / obs_err**2))

            return np.concatenate((data_term, var_term))

        result = least_squares(
            like_residuals,
            fit_param,
            args=(obs_err,),
            bounds=bounds,
            method="trf",
            x_scale="jac",
            jac="3-point",
            max_nfev=5000,
        )

        self.fit_success = result.success

        if result.success:
            self.best_param = result.x

            # Covariance from the Moore–Penrose pseudoinverse of J^T J.
            # More numerically stable than np.linalg.inv(jac.T @ jac)

            self.param_cov = np.linalg.pinv(result.jac.T @ result.jac)
            param_sig = np.sqrt(np.diag(self.param_cov))

            if fit_jitter:
                fit_param = self.best_param[:-1]
                fit_var = obs_err**2 + self.best_param[-1] ** 2

            else:
                fit_param = self.best_param
                fit_var = obs_err**2

            fit_model_param = param_list_to_dict(fit_param)

            fit_model = KeplerModel(
                epoch_astrometry=self.epoch_astrometry, verbose=False
            )

            fit_residuals = fit_model.calc_residuals(fit_model_param)

            self.best_model = obs_pos - fit_residuals
            self.chi2 = np.sum(fit_residuals**2 / fit_var)
            self.n_dof = fit_residuals.size - self.best_param.size
            self.chi2_red = self.chi2 / self.n_dof

            # Calculate Bayesian information criterion (BIC)

            self.bic = self.chi2 + self.best_param.size * np.log(fit_residuals.size)

            # Include the change in Gaussian normalization when fitting jitter

            if fit_jitter:
                # The Gaussian -2 log likelihood contains both
                # chi-square and a log-variance term. Subtract the
                # formal-error normalization so the correction is zero
                # at zero jitter and the BICs share a common reference.

                self.bic += np.log(fit_var / obs_err**2).sum()

            # Calculate companion mass (Msun)

            self.f_mass, self.mass_2 = calc_mass_from_sma(
                sma_0=self.best_param[8],
                period=self.best_param[5],
                parallax=self.best_param[2],
                primary_mass=self.primary_mass[0],
            )

            # Relative semi-major axis (i.e. a = a1 + a2) in au
            # Primary and companion masses in Msun

            self.sma_rel = (
                (self.best_param[5] / 365.25) ** 2 * (self.primary_mass[0] + self.mass_2)
            ) ** (1.0 / 3.0)

            # Use the formal uncertainties and the 12 parameters for a
            # consistent comparison between orbit fits with and without jitter

            chi2_formal = np.sum((fit_residuals / obs_err) ** 2)
            uwe = np.sqrt(chi2_formal / (fit_residuals.size - fit_param.size))

            # Use the variance adopted by the fit. When jitter is fitted,
            # chi2_red includes its contribution to the variance and parameter count

            uwe_effective = np.sqrt(self.chi2_red)

            # RUWE normalization. Simulated data use unit normalization.
            u0_norm = self.epoch_astrometry.u0_norm

            if self.epoch_astrometry.sim_data:
                self.ruwe = uwe
                self.ruwe_effective = uwe_effective

            elif u0_norm is not None and np.isfinite(u0_norm) and u0_norm > 0.0:
                self.ruwe = uwe / u0_norm
                self.ruwe_effective = uwe_effective / u0_norm

            else:
                self.ruwe = None
                self.ruwe_effective = None

            if verbose:
                print(f"Chi^2: {self.chi2:.3f}")
                print(f"Reduced chi^2: {self.chi2_red:.3f}")
                print(f"BIC: {self.bic:.3f}")
                print(f"UWE: {uwe:.3f}")

                if self.ruwe is not None:
                    print(f"RUWE: {self.ruwe:.3f}")
                    print(f"Effective RUWE: {self.ruwe_effective:.3f}")
                else:
                    print("RUWE: unavailable")

                print("\nBest-fit stellar track:")

                print(
                    "   - RA offset (mas) = "
                    f"{self.best_param[0]:.3f} "
                    f"+/- {param_sig[0]:.3f}"
                )

                print(
                    "   - Dec offset (mas) = "
                    f"{self.best_param[1]:.3f} "
                    f"+/- {param_sig[1]:.3f}"
                )

                print(
                    "   - Parallax (mas) = "
                    f"{self.best_param[2]:.3f} "
                    f"+/- {param_sig[2]:.3f}"
                )

                print(
                    "   - mu in RA (mas/yr) = "
                    f"{self.best_param[3]:.3f} "
                    f"+/- {param_sig[3]:.3f}"
                )

                print(
                    "   - mu in Dec (mas/yr) = "
                    f"{self.best_param[4]:.3f} "
                    f"+/- {param_sig[4]:.3f}"
                )

                print("\nBest-fit orbit:")

                print(
                    "   - Period (days) = "
                    f"{self.best_param[5]:.3f} "
                    f"+/- {param_sig[5]:.3f}"
                )

                print(
                    "   - Eccentricity = "
                    f"{self.best_param[6]:.3f} "
                    f"+/- {param_sig[6]:.3f}"
                )

                print(
                    "   - Relative time of periastron = "
                    f"{self.best_param[7]:.3f} "
                    f"+/- {param_sig[7]:.3f}"
                )

                print(
                    "   - Semi-major axis of photocenter (mas) = "
                    f"{self.best_param[8]:.3f} "
                    f"+/- {param_sig[8]:.3f}"
                )

                print(
                    "   - Inclination (deg) = "
                    f"{np.degrees(self.best_param[9]):.3f} "
                    f"+/- {np.degrees(param_sig[9]):.3f}"
                )

                print(
                    "   - Argument of periastron (deg) = "
                    f"{np.degrees(self.best_param[10]):.3f} "
                    f"+/- {np.degrees(param_sig[10]):.3f}"
                )

                print(
                    "   - PA of ascending node (deg) = "
                    f"{np.degrees(self.best_param[11]):.3f} "
                    f"+/- {np.degrees(param_sig[11]):.3f}"
                )

                if fit_jitter:
                    print(
                        "   - Jitter (mas) = "
                        f"{self.best_param[12]:.3f} "
                        f"+/- {param_sig[12]:.3f}"
                    )

                print(f"\nNumber of function evaluations: {result.nfev}")
                print(f"Number of Jacobian evaluations: {result.njev}")

                print("\nDerived parameters:")
                print(f"   - Relative semi-major axis (au) = {self.sma_rel:.3f}")
                print(f"   - Mass function (Msun) = {self.f_mass:.3e}")
                print(f"   - Companion mass (Msun) = {self.mass_2:.3e}")

            if fit_jitter:
                # Store the jitter separately
                self.jitter = self.best_param[-1]
                self.jitter_sigma = param_sig[-1]

                # Remove the jitter parameter
                self.best_param = self.best_param[:-1]
                self.param_cov = self.param_cov[:-1, :-1]

            else:
                self.jitter = None
                self.jitter_sigma = None

            fig = None

            if plot_file is not None:
                # Stellar track + orbit model

                model_param = param_list_to_dict(self.best_param)

                kepler_model = KeplerModel(
                    epoch_astrometry=self.epoch_astrometry, verbose=False
                )

                delta_ra_obs, delta_dec_obs = kepler_model.calc_2d_model(
                    model_param=model_param, obs_time=None
                )

                obs_time_full = np.linspace(
                    self.time_start.tcb.jyear, self.time_end.tcb.jyear, 1000
                )

                delta_ra_full, delta_dec_full = kepler_model.calc_2d_model(
                    model_param=model_param, obs_time=obs_time_full
                )

                # Orbit-only model

                delta_ra_orbit, delta_dec_orbit = kepler_model.calc_orbit(
                    model_param=model_param,
                    obs_time=None,
                )

                yr_start = self.ref_epoch
                yr_end = self.ref_epoch + (self.best_param[5] / 365.25) * u.yr

                obs_time_full = np.linspace(yr_start, yr_end, 10000)
                obs_time_full = obs_time_full.tcb.jyear

                delta_ra_orbit_full, delta_dec_orbit_full = kepler_model.calc_orbit(
                    model_param=model_param,
                    obs_time=obs_time_full,
                )

                # Calculate residuals of best-fit model

                residuals = kepler_model.calc_residuals(model_param)

                res_ra, res_dec = (
                    sin_scan_ang * residuals,
                    cos_scan_ang * residuals,
                )

                # Use the same uncertainties as the likelihood in both residual panels.
                plot_err = np.sqrt(fit_var)

                fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
                axs = axs.ravel()

                # axs[0].set_aspect("equal", adjustable="box")
                # axs[1].set_aspect("equal", adjustable="box")

                axs[0].plot(
                    delta_ra_full,
                    delta_dec_full,
                    ls="-",
                    lw=1.5,
                    marker="none",
                    color="black",
                )

                axs[0].plot(
                    delta_ra_obs[0] + res_ra[0],
                    delta_dec_obs[0] + res_dec[0],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    color="tab:green",
                    mec="black",
                    zorder=3,
                )

                axs[0].plot(
                    delta_ra_obs[1:-1] + res_ra[1:-1],
                    delta_dec_obs[1:-1] + res_dec[1:-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    color="tab:purple",
                    mec="black",
                    zorder=2,
                )

                axs[0].plot(
                    delta_ra_obs[-1] + res_ra[-1],
                    delta_dec_obs[-1] + res_dec[-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    color="tab:red",
                    mec="black",
                    zorder=3,
                )

                axs[0].set_title(
                    rf"$\Delta$RA = {self.best_param[0]:.3f} mas "
                    rf"$\pm$ {param_sig[0]:.3f} mas"
                    "\n"
                    rf"$\Delta$Dec = {self.best_param[1]:.3f} mas "
                    rf"$\pm$ {param_sig[1]:.3f} mas"
                    "\n"
                    rf"$\varpi$ = {self.best_param[2]:.3f} "
                    rf"$\pm$ {param_sig[2]:.3f} mas"
                    "\n"
                    rf"$\mu_\mathrm{{RA}}$ = {self.best_param[3]:.3f} "
                    rf"$\pm$ {param_sig[3]:.3f} mas/yr"
                    "\n"
                    rf"$\mu_\mathrm{{Dec}}$ = {self.best_param[4]:.3f} "
                    rf"$\pm$ {param_sig[4]:.3f} mas/yr"
                )

                axs[0].set_xlabel(r"$\Delta\alpha$ (mas)")
                axs[0].set_ylabel(r"$\Delta\delta$ (mas)")
                axs[0].invert_xaxis()

                axs[1].plot(
                    delta_ra_orbit_full,
                    delta_dec_orbit_full,
                    ls="-",
                    lw=1.5,
                    marker="none",
                    color="black",
                )

                for i, res_item in enumerate(residuals):
                    if i == 0:
                        color = "tab:green"
                        zorder = 3

                    elif i == len(residuals) - 1:
                        color = "tab:red"
                        zorder = 3

                    else:
                        color = "tab:purple"
                        zorder = 2

                    x1 = delta_ra_orbit[i] + sin_scan_ang[i] * (res_item + plot_err[i])
                    x2 = delta_ra_orbit[i] + sin_scan_ang[i] * (res_item - plot_err[i])
                    y1 = delta_dec_orbit[i] + cos_scan_ang[i] * (res_item + plot_err[i])
                    y2 = delta_dec_orbit[i] + cos_scan_ang[i] * (res_item - plot_err[i])

                    axs[1].plot(
                        [x1, x2],
                        [y1, y2],
                        "-",
                        lw=1,
                        color=color,
                        zorder=zorder,
                    )

                axs[1].plot(
                    (delta_ra_orbit + res_ra)[0],
                    (delta_dec_orbit + res_dec)[0],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    color="tab:green",
                    mec="black",
                    zorder=3,
                )

                axs[1].plot(
                    (delta_ra_orbit + res_ra)[1:-1],
                    (delta_dec_orbit + res_dec)[1:-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    color="tab:purple",
                    mec="black",
                    zorder=2,
                )

                axs[1].plot(
                    (delta_ra_orbit + res_ra)[-1],
                    (delta_dec_orbit + res_dec)[-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    color="tab:red",
                    mec="black",
                    zorder=3,
                )

                axs[1].plot(
                    0.0,
                    0.0,
                    marker="x",
                    ms=5.0,
                    mew=1.5,
                    ls="none",
                    color="tab:gray",
                    mec="tab:gray",
                    zorder=3,
                    label="Barycenter",
                )

                # Position at time of periastron (in Julian years)

                t_per = (
                    self.ref_epoch.tcb.jyear
                    + (self.best_param[5] * self.best_param[7]) / 365.25
                )

                delta_ra_per, delta_dec_per = kepler_model.calc_orbit(
                    model_param,
                    obs_time=np.array([t_per]),
                )

                # Position at time of apastron (in Julian years)

                period_years = self.best_param[5] / 365.25

                delta_ra_ap, delta_dec_ap = kepler_model.calc_orbit(
                    model_param,
                    obs_time=np.array([t_per + 0.5 * period_years]),
                )

                # Plot periastron and line of apsides

                axs[1].plot(
                    delta_ra_per,
                    delta_dec_per,
                    marker="+",
                    ms=5.0,
                    mew=1.5,
                    ls="none",
                    color="tab:olive",
                    zorder=3,
                    label=rf"Periastron ($t_\mathrm{{per}} = {t_per:.2f}$)",
                )

                axs[1].plot(
                    [delta_ra_per, delta_ra_ap],
                    [delta_dec_per, delta_dec_ap],
                    ls=":",
                    lw=1,
                    marker="none",
                    color="tab:gray",
                    label="Line of apsides",
                )

                # Signed distance perpendicular to the line of nodes

                pan = model_param["pan"]

                node_perp = delta_ra_orbit_full * np.cos(
                    pan
                ) - delta_dec_orbit_full * np.sin(pan)

                # Find the two crossings of the orbit with the line of nodes

                cross_idx = np.where(node_perp[:-1] * node_perp[1:] < 0.0)[0]

                # Linear interpolation to the exact crossing

                node_points = []

                for idx in cross_idx:
                    frac = -node_perp[idx] / (node_perp[idx + 1] - node_perp[idx])

                    node_ra = delta_ra_orbit_full[idx] + frac * (
                        delta_ra_orbit_full[idx + 1] - delta_ra_orbit_full[idx]
                    )

                    node_dec = delta_dec_orbit_full[idx] + frac * (
                        delta_dec_orbit_full[idx + 1] - delta_dec_orbit_full[idx]
                    )

                    node_points.append((node_ra, node_dec))

                # Plot line of nodes

                if len(node_points) == 2:
                    axs[1].plot(
                        [node_points[0][0], node_points[1][0]],
                        [node_points[0][1], node_points[1][1]],
                        ls="--",
                        lw=1.0,
                        color="tab:gray",
                        label="Line of nodes",
                    )
                else:
                    warnings.warn(
                        "Expected two intersections of the orbit "
                        "with the line of nodes, but found "
                        f"{len(node_points)}. The line of nodes "
                        "is not plotted."
                    )

                orbit_parameters_left = (
                    rf"$P = {self.best_param[5]:.3f} \pm "
                    rf"{param_sig[5]:.3f}\ \mathrm{{days}}$",
                    rf"$e = {self.best_param[6]:.3f} \pm {param_sig[6]:.3f}$",
                    rf"$\tau = {self.best_param[7]:.3f} \pm {param_sig[7]:.3f}$",
                    rf"$a_0 = {self.best_param[8]:.3f} \pm "
                    rf"{param_sig[8]:.3f}\ \mathrm{{mas}}$",
                    rf"$i = {np.degrees(self.best_param[9]):.3f} \pm "
                    rf"{np.degrees(param_sig[9]):.3f}\ \mathrm{{deg}}$",
                )
                orbit_parameters_right = (
                    rf"$\omega = {np.degrees(self.best_param[10]):.3f} \pm "
                    rf"{np.degrees(param_sig[10]):.3f}\ \mathrm{{deg}}$",
                    rf"$\Omega = {np.degrees(self.best_param[11]):.3f} \pm "
                    rf"{np.degrees(param_sig[11]):.3f}\ \mathrm{{deg}}$",
                    rf"$a_\mathrm{{rel}} = {self.sma_rel:.3f}\ \mathrm{{au}}$",
                    rf"$f_M = {_format_mass_for_plot(self.f_mass)}\,M_\odot$",
                    rf"$M_2 = {_format_mass_for_plot(self.mass_2)}\,M_\odot$",
                )
                axs[1].set_title(
                    "\n".join(orbit_parameters_left), loc="left", fontsize=11
                )
                axs[1].set_title(
                    "\n".join(orbit_parameters_right),
                    loc="right",
                    fontsize=11,
                    multialignment="left",
                )

                axs[1].set_xlabel(r"$\Delta\alpha$ (mas)")
                axs[1].set_ylabel(r"$\Delta\delta$ (mas)")
                axs[1].invert_xaxis()
                axs[1].legend(loc="upper left", frameon=False, fontsize=8)

                axs[2].axhline(0.0, color="silver", lw=0.8, ls="--", zorder=1)

                axs[2].errorbar(
                    obs_time[0],
                    residuals[0],
                    yerr=plot_err[0],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    elinewidth=1.2,
                    color="tab:green",
                    ecolor="black",
                    mec="black",
                    zorder=3,
                )

                axs[2].errorbar(
                    obs_time[1:-1],
                    residuals[1:-1],
                    yerr=plot_err[1:-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    elinewidth=1.2,
                    color="tab:purple",
                    ecolor="black",
                    mec="black",
                    zorder=2,
                )

                axs[2].errorbar(
                    obs_time[-1],
                    residuals[-1],
                    yerr=plot_err[-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    elinewidth=1.2,
                    color="tab:red",
                    ecolor="black",
                    mec="black",
                    zorder=3,
                )

                axs[2].set_xlabel("Time (yr)")
                axs[2].set_ylabel("Residuals (mas)")

                # Use UWE when the RUWE normalization is unavailable

                if self.ruwe is not None:
                    fit_label = f"RUWE = {self.ruwe:.3f}"
                else:
                    fit_label = f"UWE = {uwe:.3f}"

                axs[2].text(
                    0.04,
                    0.92,
                    fit_label,
                    ha="left",
                    va="center",
                    transform=axs[2].transAxes,
                    fontsize=12,
                )

                if fit_jitter:
                    if self.ruwe_effective is not None:
                        fit_label = f"Effective RUWE = {self.ruwe_effective:.3f}"
                    else:
                        fit_label = f"Effective UWE = {uwe_effective:.3f}"

                    axs[2].text(
                        0.04,
                        0.08,
                        fit_label,
                        ha="left",
                        va="center",
                        transform=axs[2].transAxes,
                        fontsize=12,
                    )

                # Keep the full 360-degree scan direction for signed residuals.

                scan_angle_deg = (
                    np.degrees(np.arctan2(sin_scan_ang, cos_scan_ang)) % 360.0
                )

                axs[3].axhline(0.0, color="silver", lw=0.8, ls="--", zorder=1)

                axs[3].errorbar(
                    scan_angle_deg[0],
                    residuals[0],
                    yerr=plot_err[0],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    elinewidth=1.2,
                    color="tab:green",
                    ecolor="black",
                    mec="black",
                    zorder=3,
                )

                axs[3].errorbar(
                    scan_angle_deg[1:-1],
                    residuals[1:-1],
                    yerr=plot_err[1:-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    elinewidth=1.2,
                    color="tab:purple",
                    ecolor="black",
                    mec="black",
                    zorder=2,
                )

                axs[3].errorbar(
                    scan_angle_deg[-1],
                    residuals[-1],
                    yerr=plot_err[-1],
                    ls="none",
                    marker="s",
                    ms=5.0,
                    mew=1.2,
                    elinewidth=1.2,
                    color="tab:red",
                    ecolor="black",
                    mec="black",
                    zorder=3,
                )

                axs[3].set(
                    xlim=(0.0, 360.0),
                    xticks=np.arange(0.0, 361.0, 60.0),
                    xlabel="Scan angle (deg)",
                    ylabel=r"Residuals (mas)",
                )

                self._annotate_source(axs[0])
                fig.savefig(plot_file)

        else:
            fig = None

            if verbose:
                warnings.warn(f"The fit was not successful: {result.message}")

        return fig
