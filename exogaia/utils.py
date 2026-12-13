"""
Module with utility functions.
"""

import warnings

from pathlib import Path
from numbers import Real

import numpy as np
import pandas as pd

from astroquery.gaia import Gaia
from beartype import beartype, typing
from nsstools import NssSource
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq

# @beartype
# def orbit_sky(
#     nu: typing.Union[Real, np.ndarray],
#     sma: Real,
#     ecc: Real,
#     inc: Real,
#     aop: Real,
#     pan: Real,
# ) -> typing.Tuple[
#     typing.Union[Real, np.ndarray],
#     typing.Union[Real, np.ndarray],
# ]:
#     """
#     Compute the projected sky-plane coordinates of a Keplerian orbit.
#
#     Parameters
#     ----------
#     nu : float or ndarray
#         True anomaly (radians).
#     sma : float
#         Semi-major axis.
#     ecc : float
#         Eccentricity (0 <= e < 1).
#     inc : float
#         Inclination (radians). i = 0 corresponds to a face-on orbit.
#     aop : float
#         Argument of pericenter (radians).
#     pan : float
#         Longitude of the ascending node (radians).
#
#     Returns
#     -------
#     x : float or ndarray
#         Projected x-coordinate on the sky plane.
#         In the units of ``sma``.
#     y : float or ndarray
#         Projected y-coordinate on the sky plane.
#         In the units of ``sma``.
#
#     Notes
#     -----
#     The orbit is first computed in the orbital plane using the standard
#     conic-section equation:
#
#         r = a (1 - e^2) / (1 + e cos(nu))
#
#     The position vector is then rotated by:
#         1) argument of pericenter (aop),
#         2) inclination (inc),
#         3) longitude of ascending node (pan),
#
#     to obtain the sky-plane projection.
#     """
#
#     r = sma * (1.0 - ecc**2.0) / (1.0 + ecc * np.cos(nu))
#
#     # position in orbital plane
#     x_op = r * np.sin(nu)
#     y_op = r * np.cos(nu)
#
#     # rotate by omega
#     x1 = x_op * np.cos(aop) - y_op * np.sin(aop)
#     y1 = x_op * np.sin(aop) + y_op * np.cos(aop)
#
#     # incline
#     x2 = x1 * np.cos(inc)
#
#     # rotate by Omega to sky plane
#     x = x2 * np.cos(-pan) - y1 * np.sin(-pan)
#     y = x2 * np.sin(-pan) + y1 * np.cos(-pan)
#
#     return x, y


def calc_sma_from_ti(
    model_param: np.ndarray,
    param_cov: np.ndarray,
) -> typing.Tuple[Real, Real]:
    """
    Compute the photocenter semi-major axis and derived orbital quantities
    from Thiele–Innes constants.

    The function converts the Thiele–Innes constants (A, B, F, G) into
    the semi-major axis of the photocenter following Eq. A.2 of
    Halbwachs et al. (2023). Uncertainty propagation from the covariance
    matrix of the Thiele–Innes parameters is also performed.

    Using the photocenter semi-major axis and the system parallax and
    period, the astrometric mass function is computed, following
    Eq. 1 of Halbwachs et al. (2023).. The companion mass is then
    obtained by numerically solving the mass function equation for M₂.

    Parameters
    ----------
    model_param : np.ndarray
        Array of fitted model parameters. The relevant entries are
        - ``model_param[2]`` : parallax (mas)
        - ``model_param[5]`` : Thiele–Innes constant A (mas)
        - ``model_param[6]`` : Thiele–Innes constant B (mas)
        - ``model_param[7]`` : Thiele–Innes constant F (mas)
        - ``model_param[8]`` : Thiele–Innes constant G (mas)
        - ``model_param[9]`` : orbital period (days)
    param_cov : np.ndarray
        Covariance matrix of the model parameters. The submatrix
        ``param_cov[5:, 5:]`` should correspond to the covariance
        of the Thiele–Innes constants (A, B, F, G).

    Returns
    -------
    float
        Semi-major axis of the photocenter (mas).
    float
        Uncertainty on the semi-major axis of the photocenter (mas).
    """

    # Convert Thiele-Innes constants into
    # semi-major axis of the photocenter, a0
    # See Eq. A.2 in Halbwachs et al. (2023)

    # u = (A^2 + B^2 + F^2 + G^2) / 2
    # v = AG - BF
    # a = sqrt(u + sqrt((u+v)(u-v)))

    u_param = (
        model_param[5] ** 2
        + model_param[6] ** 2
        + model_param[7] ** 2
        + model_param[8] ** 2
    ) / 2.0

    v_param = model_param[5] * model_param[8] - model_param[6] * model_param[7]

    # All components in the 1D position of eta are in mas
    # Therefore, also the Thiele-Innes components

    sma_0 = np.sqrt(u_param + np.sqrt((u_param + v_param) * (u_param - v_param)))

    # Propagate uncertainties from Thiele-Innes constants to sma_0
    # Gradient of sma_0 to u and v

    w_param = np.sqrt(u_param**2 - v_param**2)
    da_du = np.sqrt(w_param + u_param) / (2.0 * w_param)
    da_dv = -v_param / (2.0 * w_param * np.sqrt(w_param + u_param))

    du_dA = model_param[5]  # A
    du_dB = model_param[6]  # B
    du_dF = model_param[7]  # F
    du_dG = model_param[8]  # G

    dv_dA = model_param[8]  # G
    dv_dB = -model_param[7]  # -F
    dv_dF = -model_param[6]  # -B
    dv_dG = model_param[5]  # A

    grad_a = np.array(
        [
            da_du * du_dA + da_dv * dv_dA,
            da_du * du_dB + da_dv * dv_dB,
            da_du * du_dF + da_dv * dv_dF,
            da_du * du_dG + da_dv * dv_dG,
        ]
    )

    # global_cov[5:, 5:] are covariances of the
    # Thiele-Innes constants in the order A, B, F, G
    # TODO Check if the calculation is correct
    # The uncertainty on sma_0 seems a bit small?

    sma_0_sigma = np.sqrt(grad_a @ param_cov[5:9, 5:9] @ grad_a)

    return sma_0, sma_0_sigma


def calc_mass_from_sma(
    sma_0: Real, period: Real, parallax: Real, primary_mass: Real
) -> typing.Tuple[Real, Real]:
    """
    Compute the photocenter semi-major axis and derived orbital quantities
    from Thiele–Innes constants.

    The function converts the Thiele–Innes constants (A, B, F, G) into
    the semi-major axis of the photocenter following Eq. A.2 of
    Halbwachs et al. (2023). Uncertainty propagation from the covariance
    matrix of the Thiele–Innes parameters is also performed.

    Using the photocenter semi-major axis and the system parallax and
    period, the astrometric mass function is computed, following
    Eq. 1 of Halbwachs et al. (2023).. The companion mass is then
    obtained by numerically solving the mass function equation for M₂.

    Parameters
    ----------
    sma_0 : float
        Semi-major axis of the photocenter (mas).
    period : float
        Orbital period (days).
    parallax : float
        Parallax (mas).
    primary_mass : float
        Mass of the primary star (Msun).

    Returns
    -------
    float
        Mass function (Msun).
    float
        Companion mass (Msun).
    """

    if sma_0 < 0.0:
        raise ValueError("'sma_0' should be nonnegative")

    if period <= 0.0:
        raise ValueError("'period' should be positive")

    if parallax <= 0.0:
        raise ValueError("'parallax' should be positive")

    if primary_mass <= 0.0:
        raise ValueError("'primary_mass' should be positive")

    # Astrometric mass function (Msun), assuming negligible companion flux
    # See Eq. 1 in Halbwachs et al. (2023)

    f_mass = (sma_0 / parallax) ** 3 / (period / 365.25) ** 2

    # Companion mass (Msun)
    # See Eq. 2 in Gaia colab (2025) on Gaia BH3
    # Calculated from f_mass = M2 (M2/(M1+M2))**2

    @beartype
    def find_root(mass_2: Real) -> Real:
        """
        Equation whose root yields the companion mass ``M₂``

            f(M) = M₂³ / (M₁ + M₂)²

        where ``M₁`` is the primary mass and ``f(M)`` is the
        astrometric mass function.

        Parameters
        ----------
        mass_2 : Real
            Trial companion mass (Msun).

        Returns
        -------
        float
            Value of the mass-function equation evaluated at ``mass_2``.
            The root (value equal to zero) corresponds to the physical
            companion mass.
        """

        return mass_2**3 / (primary_mass + mass_2) ** 2 - f_mass

    upper = max(primary_mass, 4.0 * f_mass)
    mass_2 = brentq(find_root, 0.0, upper)

    return f_mass, mass_2


@beartype
def thiele_innes_to_campbell(
    source_id: typing.Optional[typing.Union[int, np.int64]],
    sma_0: Real,
    model_param: np.ndarray,
    verbose: bool = True,
) -> np.ndarray:
    """
    Convert Thiele–Innes orbital parameters into Campbell elements.

    This function constructs a minimal orbital-solution table containing
    the fitted Thiele–Innes constants and other astrometric parameters,
    and uses ``NssSource.campbell()`` to derive the equivalent Campbell
    orbital elements (inclination, argument of periastron, and position
    angle of the ascending node).

    The resulting parameters are returned in a vector suitable for use
    in an orbital model using Campbell elements.

    Parameters
    ----------
    source_id : int, None
        Gaia source ID.
    sma_0 : Real
        Semi-major axis of the photocenter (mas).
    model_param : np.ndarray
        Array containing the astrometric and orbital parameters.
        The expected ordering is
        - ``model_param[0]`` : RA offset (deg)
        - ``model_param[1]`` : Dec offset (deg)
        - ``model_param[2]`` : parallax (mas)
        - ``model_param[3]`` : proper motion in RA (mas yr⁻¹)
        - ``model_param[4]`` : proper motion in Dec (mas yr⁻¹)
        - ``model_param[5]`` : Thiele–Innes constant A (mas)
        - ``model_param[6]`` : Thiele–Innes constant B (mas)
        - ``model_param[7]`` : Thiele–Innes constant F (mas)
        - ``model_param[8]`` : Thiele–Innes constant G (mas)
        - ``model_param[9]`` : orbital period (days)
        - ``model_param[10]`` : eccentricity
        - ``model_param[11]`` : time of periastron passage
    verbose : bool
        Print some information (default: True).

    Returns
    -------
    np.ndarray
        Parameter vector containing the astrometric parameters and
        Campbell orbital elements in the order

        [ra_offset, dec_offset, parallax, pmra, pmdec,
         period, ecc, tau, sma0, inc, aop, pan]

        The inclination, argument of periastron, and PA of the
        ascending node are returned in radians.
    """

    orb_data = {
        "source_id": [source_id],
        "nss_solution_type": ["Orbital"],
        "corr_vec": [[]],
        "ra": [model_param[0]],
        "ra_error": [np.nan],
        "dec": [model_param[1]],
        "dec_error": [np.nan],
        "parallax": [model_param[2]],
        "parallax_error": [np.nan],
        "pmra": [model_param[3]],
        "pmra_error": [np.nan],
        "pmdec": [model_param[4]],
        "pmdec_error": [np.nan],
        "a_thiele_innes": [model_param[5]],
        "a_thiele_innes_error": [np.nan],
        "b_thiele_innes": [model_param[6]],
        "b_thiele_innes_error": [np.nan],
        "f_thiele_innes": [model_param[7]],
        "f_thiele_innes_error": [np.nan],
        "g_thiele_innes": [model_param[8]],
        "g_thiele_innes_error": [np.nan],
        "c_thiele_innes": [np.nan],
        "c_thiele_innes_error": [np.nan],
        "h_thiele_innes": [np.nan],
        "h_thiele_innes_error": [np.nan],
        "period": [model_param[9]],
        "period_error": [np.nan],
        "eccentricity": [model_param[10]],
        "eccentricity_error": [np.nan],
        "t_periastron": [model_param[11]],
        "t_periastron_error": [np.nan],
    }

    df_in = pd.DataFrame(orb_data)

    nss_source = NssSource(star=df_in, indice=0)
    df_campbell = nss_source.campbell()

    if verbose:
        print("\nConversion to Campbell elements:")
        print(f"   - Period = {model_param[9]:.3f} days")
        print(f"   - Eccentricity = {model_param[10]:.3f}")
        print(f"   - Relative time of periastron = {model_param[11]:.3f}")
        print(f"   - Semi-major axis of photocenter (mas) = {sma_0:.3f}")
        print(f"   - Inclination (deg) = {df_campbell['inclination'][0]:.3f}")
        print(
            f"   - Argument of periastron (deg) = {df_campbell['arg_periastron'][0]:.3f}"
        )
        print(f"   - PA of ascending node (deg) = {df_campbell['nodeangle'][0]:.3f}")

    param_list = np.hstack(
        [
            model_param[:5],  # [ra_offset, dec_offset, parallax, pm_ra, pm_dec]
            model_param[9],  # per (days)
            model_param[10],  # ecc
            model_param[11],  # tau
            sma_0,  # a_0 (mas)
            np.radians(df_campbell["inclination"][0]),  # inc (rad)
            np.radians(df_campbell["arg_periastron"][0]),  # aop (rad)
            np.radians(df_campbell["nodeangle"][0]),  # pan (rad)
        ]
    )

    return param_list


@beartype
def param_dict_to_list(param_dict: typing.Dict[str, Real]) -> typing.List[Real]:
    """
    Convert an astrometric parameter dictionary to an ordered list.

    Supports parameter sets of length 5 (single star),
    7 (with acceleration), 9 (with acceleration and
    derivative), or 12 (binary orbit). Parameters are
    returned in the required internal order.

    Parameters
    ----------
    param_dict : dict
        Dictionary with 5, 7, 9, or 12 model parameters.

    Returns
    -------
    list(float)
        List with the model parameter values in the
        required internal order.

    Raises
    ------
    ValueError
        If the number of parameters is not one of the supported cases.
    KeyError
        If required parameters are missing from the dictionary.
    """

    if len(param_dict) not in [5, 7, 9, 12, 13]:
        raise ValueError(
            "Number of parameters in the dictionary is "
            f"{len(param_dict)}, whereas there should "
            "be either 5 (single star), 7 (single star + "
            "acceleration), 9 (single star + acceleration + "
            "derivative), or 12 (binary orbit)."
        )

    param_order = ["ra_offset", "dec_offset", "parallax", "pm_ra", "pm_dec"]

    if len(param_dict) in [7, 9]:
        param_order += ["pm_dot_ra", "pm_dot_dec"]

    if len(param_dict) == 9:
        param_order += ["pm_dotdot_ra", "pm_dotdot_dec"]

    if len(param_dict) == 12:
        param_order += ["per", "ecc", "tau", "sma", "inc", "aop", "pan"]

    if len(param_dict) == 13:
        param_order += ["per", "ecc", "tau", "sma", "inc", "aop", "pan", "mass_2"]

    missing_param = [k for k in param_order if k not in param_dict]

    if len(missing_param) > 0:
        raise KeyError(f"Missing parameters: {missing_param}")

    param_list = [param_dict[k] for k in param_order if k in param_dict]

    return param_list


@beartype
def param_list_to_dict(
    param_list: typing.Union[typing.List[Real], np.ndarray],
) -> typing.Dict[str, Real]:
    """
    Convert an ordered astrometric parameter list to a dictionary.

    Supports parameter sets of length 5 (single star), 7
    (with acceleration), 9 (with acceleration and derivative),
    or 12 (binary orbit).

    Parameters
    ----------
    param_list : list(float), np.ndarray
        List with 5, 7, 9, or 12 model parameters, in the
        required internal order.

    Returns
    -------
    dict
        Dictionary with the model parameters

    Raises
    ------
    ValueError
        If the number of parameters is not one of the supported cases.
    """

    n_param = len(param_list)

    if n_param not in [5, 7, 9, 12]:
        raise ValueError(
            f"Number of parameters in the 'param_list' is {n_param}, "
            "whereas there should be either 5 (single star), "
            "7 (single star + acceleration), 9 (single star + "
            "acceleration + derivative), or 12 (binary orbit)."
        )

    param_order = ["ra_offset", "dec_offset", "parallax", "pm_ra", "pm_dec"]

    if n_param in [7, 9]:
        param_order += ["pm_dot_ra", "pm_dot_dec"]

    if n_param == 9:
        param_order += ["pm_dotdot_ra", "pm_dotdot_dec"]

    if n_param == 12:
        param_order += ["per", "ecc", "tau", "sma", "inc", "aop", "pan"]

    return dict(zip(param_order, param_list))


@beartype
def binary_bias(
    delta_eta_rel: np.ndarray,
    mass_ratio: Real,
    flux_ratio: Real,
    verbose: bool,
) -> np.ndarray:
    """
    Compute the along-scan astrometric bias caused by binarity.

    The along-scan bias is defined as the difference between the measured
    along-scan position and the position of the binary mass center. The
    calculation follows the approximation described by L. Lindegren for
    Gaia observations and distinguishes unresolved, marginally resolved,
    and resolved binary configurations.

    Parameters
    ----------
    delta_eta_rel : np.ndarray
        Projected along-scan separation between the two components (mas).
    mass_ratio : float
        Binary mass ratio, defined as M2 / M1.
    flux_ratio : float
        Binary flux ratio, defined as F2 / F1.
    verbose : bool
        Print information about the number of observations in each
        resolution regime.

    Returns
    -------
    np.ndarray
        Along-scan astrometric bias (mas) relative to the binary
        mass center.

    Notes
    -----
    The calculation uses a Gaia along-scan resolution unit of 90 mas and
    distinguishes three regimes based on the projected separation:

    1. Unresolved:
       ``abs(delta_eta_rel / 90) <= 0.1``

    2. Marginally resolved:
       ``0.1 < abs(delta_eta_rel / 90) <= 3 - flux_ratio``

    3. Resolved:
       ``abs(delta_eta_rel / 90) > 3 - flux_ratio``

    The marginally resolved regime uses the centroid-bias function
    described by Lindegren.
    """

    if mass_ratio < 0.0:
        raise ValueError("'mass_ratio' should be nonnegative")

    if not 0.0 <= flux_ratio <= 1.0:
        raise ValueError("'flux_ratio' should be between 0 and 1")

    # Gaia angular resolution (mas)

    res_unit = 90.0

    def bias_func(p_param: Real, f_param: Real) -> Real:
        """
        Compute the astrometric centroid bias for a marginally
        resolved binary assuming a Gaussian line-spread function.

        The model assumes:
        (i) both components have identical Gaussian LSFs,
        (ii) the measured centroid is given by the mode of
        the superposed profiles.

        In units where the along-scan coordinate x is expressed
        in Gaussian standard deviations (u), and with origin at
        the primary, the combined profile is (see Eq. 64):

            g(x) = exp(-x^2 / 2) + f * exp(-(x - p)^2 / 2),

        where:
            f = F_companion / F_primary  (0 ≤ f ≤ 1)
            p = Δη / u                   (projected separation in units of u)

        Setting dg/dx = 0 yields (see Eq. 66):

            x = f p / (f + exp(p^2/2 - p x)),

        which is solved here by successive substitution.

        Parameters
        ----------
        p_param : float
            Projected angular separation in units of the
            Gaussian width u (p = Δη / u).

        f_param : float
            Flux ratio of the companion relative to the
            primary (f = F_companion / F_primary, 0 ≤ f ≤ 1).

        Returns
        -------
        float
            The centroid shift x (in units of u), i.e. the
            bias function B(f, p).

        Notes
        -----
        - The iteration starts from x = 0 and proceeds until successive
          estimates differ by less than 1e-6.
        - For f = 1, x = p/2 is always a solution. For sufficiently large |p|
          (|p| ≳ 1.89), this corresponds to a minimum of the double-peaked
          profile, while the iteration converges to the maximum closer to
          the origin.
        - For small f and small p, the solution approaches the
          photocenter at:

                x = f p / (1 + f).
        """

        max_iter = 1000
        abs_tol = 1e-6

        b = 0.0

        for _ in range(max_iter):
            b_next = (
                f_param * p_param / (f_param + np.exp(0.5 * p_param**2 - p_param * b))
            )

            if abs(b_next - b) < abs_tol:
                return b_next

            b = b_next

        raise RuntimeError("Centroid-bias iteration did not converge")

    if verbose:
        print("\nApplying AL bias from binarity:")

    obs_al_bias = np.zeros(delta_eta_rel.size)

    abs_p = np.abs(delta_eta_rel / res_unit)

    mask1 = abs_p <= 0.1

    if verbose:
        print(f"   - Unresolved epochs = {np.sum(mask1)} / {len(delta_eta_rel)}")

    obs_al_bias[mask1] = (
        flux_ratio / (1.0 + flux_ratio) - mass_ratio / (1.0 + mass_ratio)
    ) * delta_eta_rel[mask1]

    mask2 = (abs_p > 0.1) & (abs_p <= 3.0 - flux_ratio)

    if verbose:
        print(
            f"   - Marginally resolved epochs = {np.sum(mask2)} / {len(delta_eta_rel)}"
        )

    for i in np.where(mask2)[0]:
        bias = bias_func(p_param=delta_eta_rel[i] / res_unit, f_param=flux_ratio)

        obs_al_bias[i] = (
            res_unit * bias - mass_ratio / (1.0 + mass_ratio) * delta_eta_rel[i]
        )

    mask3 = abs_p > 3.0 - flux_ratio

    if verbose:
        print(f"   - Resolved epochs = {np.sum(mask3)} / {len(delta_eta_rel)}")

    obs_al_bias[mask3] = -mass_ratio / (1.0 + mass_ratio) * delta_eta_rel[mask3]

    return obs_al_bias


@beartype
def read_hipparcos_header(file_name: Path) -> dict[str, int | float]:
    """
    Read the astrometric solution stored in the header
    of a Hipparcos-2 IAD file.

    Parameters
    ----------
    file_name : Path
        Hipparcos IAD file.

    Returns
    -------
    dict
        Dictionary with the astrometric solution
        and fit statistics.
    """

    with open(file_name, encoding="utf-8") as open_file:
        lines = open_file.readlines()

        if len(lines) < 11:
            raise ValueError(
                f"Hipparcos IAD header in '{file_name}' "
                f"contains only {len(lines)} lines."
            )

        lines = lines[:11]

    # --------------------------------------------------------------------------------
    # Line 7 (first header line, excluding comments/labels in the count)
    #
    # The same fields and format as the header in Hip2-DVD Table G.8. Two columns
    # have been renamed to better match the data they contain: NRES instead of NOB,
    # F1 instead of NR. Data taken from the (binary) epoch astrometry files
    # provided with the Java tool.
    # --------------------------------------------------------------------------------
    #    Bytes Format Units   Label    Explanations
    # --------------------------------------------------------------------------------
    #   3 -  8  I6                 HIP      Hipparcos identifier
    #  10 - 15  I6                 MCE      Main-catalogue entry (1)
    #  17 - 19  I3                 NRES     Number of residual records (2)
    #  22 - 22  I1                 NC       Number of components
    #  25 - 27  I3                 isol_n   Solution type (3)
    #  32 - 35  I4                 SCE      Supplement-catalogue entry
    #  37 - 42  F6.2               F2       Goodness of fit
    #  44 - 45  I2                 F1       Percentage rejected (4)
    # --------------------------------------------------------------------------------
    # Note (1): The MCE field in the Hip2-DVD data internally used an unsigned short
    # integer, which led to an overrun from index 32767 to -32768 when read with a
    # signed short. This was corrected here.
    #
    # Note (2): NRES corresponds to the number of residual records available for this
    # source. The residual record file of a given source is therefore always
    # (13 + NRES) lines long: 13 header lines including comments/labels, plus the
    # actual residual records.
    #
    # Note (3): See van Leeuwen (2007), Section 3.5, for a discussion of the
    # different solution types.
    #
    # Note (4): F1 was stored as an integer in the epoch astrometry headers. That
    # means the number given is the actual percentage rounded down to the nearest
    # integer.
    # --------------------------------------------------------------------------------
    #
    #
    # --------------------------------------------------------------------------------
    # Line 9 (second header line, excluding comments/labels in the count)
    #
    # Contains auxiliary information. Data taken from the main astrometric
    # catalogue files provided with the Java tool (binary files).
    # --------------------------------------------------------------------------------
    #   3 - 9   F7.4   mag         Hp       Hp magnitude, see ESA (1997), Field H44
    #  11 - 16  F6.3   mag         B-V      B-V colour index, see ESA (1997), Field H37
    #  18 - 18  I1                 VarAnn   Reference to variability annex,
    #                                       see ESA (1997), Field H53
    #  25 - 27  I3                 NOB      Number of observations (1)
    #  29 - 31  I3                 NR       Number of rejected observations (2)
    # --------------------------------------------------------------------------------
    # Note (1): The number of observations processed in the astrometric solution of
    # this source, including the NR rejected observations. For most sources NOB is
    # identical to the number of residuals available (first header line, field NRES).
    # For 6617 sources the two numbers differ. This indicates some data corruption in
    # the residual records of these sources. See Brandt et al. (2021), Section 4,
    # for a detailed discussion. These authors also offer an ad-hoc correction to the
    # residual records for the 6617 sources affected.
    #
    # Note (2): The number of observations rejected in the astrometric solution of
    # this source. These are marked with negative/zero sigma abscissa residuals
    # (SRES) in the residual records. Note that there are currently 89 sources where
    # NR does not equal the number of records with negative/zero sigmas. Since the
    # origin of this issue is not understood, these should be treated with extra care.
    # --------------------------------------------------------------------------------
    #
    #
    # --------------------------------------------------------------------------------
    # Line 11 (third header line, excluding comments/labels in the count)
    #
    # Contains the reference astrometric parameters, against which the residuals are
    # expressed, and their corresponding uncertainties. Data taken from the main
    # astrometric catalogue files provided with the Java tool (binary files).
    #
    # All sources list the five main astrometric parameters (and their uncertainties)
    # first. Sources with 7/9 parameter or VIM solutions additionally list the higher
    # order terms of their astrometric solution (and the corresponding
    # uncertainties). Sources with stochastic solutions additionally list the
    # cosmic dispersion parameter. The solution type is given in the first header
    # line, field isol_n modulo 10, i.e. by the least significant digit of isol_n.
    # Additional fields that are not applicable are marked with "---".
    #
    # Note: For sources with a 7 parameter, 9 parameter, or VIM solution, the
    # residuals are relative to the full 7 parameter, 9 parameter, or VIM solutions.
    # This is in contrast to the original Hipparcos reduction (ESA, 1997), where the
    # residuals are always defined with respect to the skypath described by only the
    # first five parameters, regardless of solution type.
    # --------------------------------------------------------------------------------
    #   3 - 14  F12.8 deg         RAdeg    Right Ascension
    #  16 - 27  F12.8 deg         DEdeg    Declination
    #  29 - 36  F8.2  mas         Plx      Parallax
    #  38 - 45  F8.2  mas/yr      pmRA     Proper motion in Right Ascension
    #  47 - 54  F8.2  mas/yr      pmDE     Proper motion in Declination
    #  56 - 61  F6.2  mas         e_RA     Formal error on RAdeg
    #  63 - 68  F6.2  mas         e_DE     Formal error on DEdeg
    #  70 - 75  F6.2  mas         e_Plx    Formal error on Plx
    #  77 - 82  F6.2  mas/yr      e_pmRA   Formal error on pmRA
    #  84 - 89  F6.2  mas/yr      e_pmDE   Formal error on pmDE
    #  91 - 96  F6.2  mas/yr2     dpmRA    Acceleration in Right Ascension (7p, 9p)
    #  98 - 103 F6.2  mas/yr2     dpmDE    Acceleration in Declination (7p, 9p)
    # 105 - 110 F6.2  mas/yr2     e_dpmRA  Formal error on dpmRA (7p, 9p)
    # 114 - 119 F6.2  mas/yr2     e_dpmDE  Formal error on dpmDE (7p, 9p)
    # 123 - 128 F6.2  mas/yr3     ddpmRA   Acceleration change in Right Ascension (9p)
    # 131 - 136 F6.2  mas/yr3     ddpmDE   Acceleration change in Declination (9p)
    # 139 - 144 F6.2  mas/yr3     e_ddpmRA Formal error on ddpmRA (9p)
    # 149 - 154 F6.2  mas/yr3     e_ddpmDE Formal error on ddpmDE (9p)
    # 159 - 164 F6.2  mas         upsRA    VIM in Right Ascension (VIM)
    # 167 - 172 F6.2  mas         upsDE    VIM in Declination (VIM)
    # 175 - 180 F6.2  mas         e_upsRA  Formal error on upsRA (VIM)
    # 184 - 189 F6.2  mas         e_upsDE  Formal error on upsDE (VIM)
    # 193 - 198 F6.2  mas         var      Cosmic dispersion added (stochastic)
    # --------------------------------------------------------------------------------
    # Note (7p, 9p): Applicable to 7p and 9p solutions only; isol_n ending in 7 or 9.
    # "---" for all other solution types.
    #
    # Note (9p): Applicable to 9p solutions only; isol_n ending in 9. "---" for all
    # other solution types.
    #
    # Note (VIM): Applicable to VIM solutions only; isol_n ending in 3. "---" for all
    # other solution types.
    #
    # Note (stochastic): Applicable to stochastic solutions only; isol_n ending in 1.
    # "---" for all other solution types.
    # --------------------------------------------------------------------------------

    solution_names = lines[5].lstrip("# ").split()
    solution_values = lines[6].lstrip("# ").split()
    solution = dict(zip(solution_names, solution_values))

    photometry_names = lines[7].lstrip("# ").split()
    photometry_values = lines[8].lstrip("# ").split()
    photometry = dict(zip(photometry_names, photometry_values))

    astrometric_names = lines[9].lstrip("# ").split()
    astrometric_values = lines[10].lstrip("# ").split()
    astrometric = dict(zip(astrometric_names, astrometric_values))

    solution_type = int(solution["isol_n"]) % 10

    header_out = {
        "hip_id": int(solution["HIP"]),
        "solution_type": solution_type,
        "f2": float(solution["F2"]),
        "ra_deg": float(astrometric["RAdeg"]),
        "dec_deg": float(astrometric["DEdeg"]),
        "parallax": float(astrometric["Plx"]),
        "pm_ra": float(astrometric["pm_RA"]),
        "pm_dec": float(astrometric["pm_DE"]),
        "ra_error": float(astrometric["e_RA"]),
        "dec_error": float(astrometric["e_DE"]),
        "parallax_error": float(astrometric["e_Plx"]),
        "pm_ra_error": float(astrometric["e_pmRA"]),
        "pm_dec_error": float(astrometric["e_pmDE"]),
        "hp_mag": float(photometry["Hp"]),
    }

    if solution_type == 1:
        header_out["var"] = float(astrometric["var"])

    else:
        header_out["var"] = 0.0

    if solution_type in (7, 9):
        header_out["dpmRA"] = float(astrometric["dpmRA"])
        header_out["dpmDE"] = float(astrometric["dpmDE"])
        header_out["e_dpmRA"] = float(astrometric["e_dpmRA"])
        header_out["e_dpmDE"] = float(astrometric["e_dpmDE"])

        if solution_type == 9:
            header_out["ddpmRA"] = float(astrometric["ddpmRA"])
            header_out["ddpmDE"] = float(astrometric["ddpmDE"])
            header_out["e_ddpmRA"] = float(astrometric["e_ddpmRA"])
            header_out["e_ddpmDE"] = float(astrometric["e_ddpmDE"])

    return header_out


@beartype
def fit_5param(
    obs_pos: np.ndarray,
    obs_err: np.ndarray,
    rel_yr: np.ndarray,
    sin_scan_ang: np.ndarray,
    cos_scan_ang: np.ndarray,
    parallax_factor_al: np.ndarray,
) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit a 5-parameter astrometric model to 1D along-scan data.

    Parameters
    ----------
    obs_pos : np.ndarray
        Along-scan positions (mas).
    obs_err : np.ndarray
        Along-scan uncertainties (mas).
    rel_yr : np.ndarray
        Observation times relative to the reference epoch in years.
    sin_scan_ang : np.ndarray
        Sine of the scan angle.
    cos_scan_ang : np.ndarray
        Cosine of the scan angle.
    parallax_factor_al : np.ndarray
        Along-scan parallax factors.

    Returns
    -------
    np.ndarray
        Best-fit parameters, ordered as RA offset (mas),
        Dec offset (mas), parallax (mas), RA proper
        motion (mas/yr), and Dec proper motion (mas/yr).
    np.ndarray
        Parameter covariance matrix.
    np.ndarray
        Best-fit along-scan model in mas.
    """

    if not np.all(np.isfinite(obs_err) & (obs_err > 0.0)):
        raise ValueError("Along-scan uncertainties must be finite and positive.")

    # Design matrix for the linear regression
    design = np.column_stack(
        [
            sin_scan_ang,
            cos_scan_ang,
            parallax_factor_al,
            rel_yr * sin_scan_ang,
            rel_yr * cos_scan_ang,
        ]
    )

    # Inverse covariance matrix
    # Assume independent AL measurements
    inv_cov = np.diag(1.0 / obs_err**2)

    # Generalized least-squares normal equations:
    # theta = (A^T C^-1 A)^-1 A^T C^-1 y
    normal_matrix = design.T @ inv_cov @ design
    normal_vector = design.T @ inv_cov @ obs_pos

    cho_fac = cho_factor(normal_matrix, lower=True)

    fit_param = cho_solve(cho_fac, normal_vector)

    fit_cov = cho_solve(
        cho_fac,
        np.eye(design.shape[1]),
    )

    best_model = design @ fit_param

    return fit_param, fit_cov, best_model


@beartype
def print_section(
    title: str,
    bound_char: str = "-",
    extra_line: bool = True,
    upper_bound: bool = True,
) -> None:
    """
    Print a formatted section heading.

    Parameters
    ----------
    title : str
        Section title.
    bound_char : str
        Character used to draw the horizontal boundaries.
    extra_line : bool
        Print an empty line before the section heading.
    upper_bound : bool
        Whether to print the upper boundary.
    """

    if len(bound_char) != 1:
        raise ValueError("'bound_char' should be a single character.")

    boundary = bound_char * len(title)

    if extra_line:
        print()

    if upper_bound:
        print(boundary)

    print(title)
    print(boundary)
    print()


@beartype
def check_dr3_dr4_match(
    source_id: int,
    gaia_release: str,
    verbose: bool = True,
    login_esa: bool = False,
) -> typing.Optional[int]:
    """
    Find the counterpart of a Gaia DR3 or DR4 source in the other release.

    Rank candidates in the following order:

    1. Probable matches with proper-motion propagation.
    2. Other probable matches.
    3. Matches with proper-motion propagation and a finite angular distance.
    4. Matches with an identical source ID.

    Proper-motion propagation indicates that Gaia propagated the DR4 position
    to the DR3 reference epoch (J2016.0). Within each priority, prefer the
    smallest angular distance, with missing distances ranked last. Break any
    remaining ties by choosing the smallest counterpart source ID. The last
    two categories are provisional matches.

    Parameters
    ----------
    source_id : int
        Gaia source ID in the input release.
    gaia_release : {'DR3', 'DR4'}
        Release of the input source ID.
    verbose : bool, default True
        Print the counterpart ID, match type, probable-match flag, and
        proper-motion propagation flag.
    login_esa : bool, default False
        Log in to the Gaia ESA Archive before querying. Use credentials
        from ``~/.gaia_credentials`` if the file exists. Otherwise,
        prompt for credentials.

    Returns
    -------
    int or None
        Source ID of the selected counterpart, or ``None`` if no usable
        counterpart was found.
    """

    if gaia_release == "DR3":
        input_column = "dr3_source_id"
        counterpart_column = "source_id"
        counterpart_release = "DR4"

    elif gaia_release == "DR4":
        input_column = "source_id"
        counterpart_column = "dr3_source_id"
        counterpart_release = "DR3"

    else:
        raise ValueError("The gaia_release must be 'DR3' or 'DR4'")

    if login_esa:
        if verbose:
            print()

        credentials_file = Path.home() / ".gaia_credentials"
        if credentials_file.is_file():
            Gaia.login(credentials_file=credentials_file)
        else:
            Gaia.login()

    query = f"""
    SELECT {counterpart_column}, angular_distance, probable_match,
           proper_motion_propagation
    FROM gaiadr4.dr3_neighbourhood
    WHERE {input_column} = {source_id}
    """
    results = Gaia.launch_job(query, dump_to_file=False, verbose=False).get_results()

    best_rank = None
    best_match = None

    for row in results:
        if np.ma.is_masked(row[counterpart_column]):
            continue

        counterpart_id = int(row[counterpart_column])
        distance = row["angular_distance"]

        if np.ma.is_masked(distance) or not np.isfinite(distance) or distance < 0:
            distance = np.inf

        probable_flag = row["probable_match"]
        pm_flag = row["proper_motion_propagation"]

        probable = not np.ma.is_masked(probable_flag) and bool(probable_flag)
        pm_propagated = not np.ma.is_masked(pm_flag) and bool(pm_flag)

        finite_distance = (
            distance is not None
            and not np.ma.is_masked(distance)
            and np.isfinite(distance)
        )

        if probable and pm_propagated:
            priority = 0
        elif probable:
            priority = 1
        elif pm_propagated and finite_distance:
            priority = 2
        elif counterpart_id == source_id:
            priority = 3
        else:
            continue

        # Compare tuples from left to right, preferring smaller values.
        # Match priority comes first. Within the same priority, prefer the
        # smallest angular distance and treat missing or non-finite distances
        # as infinity. Use the smaller counterpart ID to break remaining ties.
        # For example, (0, np.inf, 123) ranks ahead of (1, 0.01, 456)
        # because priority 0 wins before the distances are compared.

        rank = (
            priority,
            distance if finite_distance else np.inf,
            counterpart_id,
        )

        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_match = row

    if best_rank is None:
        warnings.warn(
            f"No usable Gaia {counterpart_release} counterpart "
            f"found for Gaia {gaia_release} source {source_id}.",
        )

        return None

    priority, _, counterpart_id = best_rank

    if verbose:
        match_types = (
            "Probable match with proper-motion propagation",
            "Probable match",
            "Provisional nearest neighbor with proper-motion propagation",
            "Provisional identical-ID neighbor",
        )

        probable_flag = best_match["probable_match"]
        probable = "unknown" if np.ma.is_masked(probable_flag) else bool(probable_flag)

        pm_flag = best_match["proper_motion_propagation"]
        pm_propagated = "unknown" if np.ma.is_masked(pm_flag) else bool(pm_flag)

        print(f"\nGaia {counterpart_release} counterpart: {counterpart_id}")
        print(f"Match type: {match_types[priority]}")
        print(f"Gaia probable-match flag: {probable}")
        print(f"DR4 position propagated to J2016.0: {pm_propagated}")

    return counterpart_id
