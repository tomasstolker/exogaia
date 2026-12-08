"""
Module with the ``StarModel`` and ``KeplerModel`` classes.
"""

from numbers import Real

import kepler
import matplotlib.pyplot as plt
import numpy as np

from astropy import constants as c
from astropy import units as u
from astropy.coordinates import get_body_barycentric
from astropy.coordinates.representation.cartesian import CartesianRepresentation
from astropy.time import Time
from beartype import beartype, typing
from matplotlib.figure import Figure
from scipy.linalg import cho_factor, cho_solve

from exogaia.utils import fit_5param, param_dict_to_list, print_section


class StarModel:
    """
    Astrometric model of a stellar path on the sky.
    """

    @beartype
    def __init__(self, epoch_astrometry, verbose: bool = True) -> None:
        """
        Parameters
        ----------
        epoch_astrometry : EpochAstrometry
            ``EpochAstrometry`` object that contains the data.
        verbose : bool
            Print information.

        Returns
        -------
        NoneType
            None
        """

        self.epoch_astrometry = epoch_astrometry
        self.data_table = epoch_astrometry.data_table
        self.ref_epoch = epoch_astrometry.ref_epoch
        self.ra_ref = epoch_astrometry.ra_ref
        self.dec_ref = epoch_astrometry.dec_ref
        self.verbose = verbose

        if self.verbose:
            print_section("Star model", bound_char="=")
            print(f"Epoch astrometry: {self.epoch_astrometry.__class__.__name__}")

    @beartype
    def barycentric_position(
        self,
        sat_loc: typing.Literal["Earth", "L2"],
        obs_time: typing.Optional[np.ndarray] = None,
    ) -> CartesianRepresentation:
        """
        Calculate the barycentric position of an observer.

        The observer can be placed either at the geocenter or at the
        approximate Sun-Earth L2 point. The L2 position is calculated
        along the Sun-Earth direction using the leading-order restricted
        three-body approximation. The Lissajous orbit of Gaia around L2
        is not included.

        Parameters
        ----------
        sat_loc : str
            Observer location. Supported values are ``"L2"`` and
            ``"Earth"``.
        obs_time : np.ndarray, optional
            Observing epochs expressed as Julian years on the TCB
            scale. If ``None``, the epochs are read from
            ``self.data_table["obs_time_tcb"]``.

        Returns
        -------
        CartesianRepresentation
            Barycentric ICRS Cartesian coordinates of the observer
            at ``obs_time``.
        """

        if obs_time is None:
            obs_time = self.data_table["obs_time_tcb"].to_numpy()

        time_tcb = Time(obs_time, format="jyear", scale="tcb")

        earth_pos = get_body_barycentric(body="earth", time=time_tcb)

        if sat_loc == "L2":
            # sat_loc = "L2"
            sun_pos = get_body_barycentric(body="sun", time=time_tcb)

            # Vector from the Sun to Earth
            sun_earth = earth_pos - sun_pos
            sun_earth_dist = sun_earth.norm()
            sun_earth_unit = sun_earth / sun_earth_dist

            # Leading-order distance from Earth to the Sun-Earth L2 point
            mu = (c.M_earth / (c.M_sun + c.M_earth)).decompose().value

            l2_dist = sun_earth_dist * (mu / 3.0) ** (1.0 / 3.0)

            return earth_pos + l2_dist * sun_earth_unit

        # sat_loc = "Earth"
        return earth_pos

    @beartype
    def calc_2d_model(
        self,
        model_param: typing.Dict[str, Real],
        obs_time: typing.Optional[np.ndarray] = None,
    ) -> typing.Tuple[np.ndarray, np.ndarray, typing.Optional[np.ndarray]]:
        """
        Method for calculating the stellar track, returning separately
        the RA and Dec components. This function calculates the motion
        due to parallax, which might be less precise than using the
        parallax factors, but these are not provided for RA and Dec
        separately. Typically these are not needed, but for creating
        a 2D plot of the stellar track, we need to calculate the
        effect in RA and Dec separately.

        Parameters
        ----------
        model_param : dict
            Dictionary with the model parameters. The mandatory
            parameters are ``ra_offset`` (mas), ``dec_offset`` (mas),
            ``parallax`` (mas), ``pm_ra`` (mas/yr), and ``pm_dec``
            (mas/yr). The optional parameters are the acceleration
            parameters ``pm_dot_ra`` (mas/yr^2) and ``pm_dot_dec``
            (mas/yr^2). In that case, also the derivative on the
            acceleration, ``pm_dotdot_ra`` (mas/yr^3) and
            ``pm_dotdot_dec`` (mas/yr^3), can be included.
        obs_time : np.ndarray, None
            Array with the observing epochs in Julian years on the TCB
            scale. The epochs are selected from the ``EpochAstrometry``
            if the argument is set to ``None``.

        Returns
        -------
        np.ndarray
            Array with the RA coordinates (mas) relative to
            the RA coordinate at ``ref_epoch``.
        np.ndarray
            Array with the Dec coordinates (mas) relative to
            the Dec coordinate at ``ref_epoch``.
        np.ndarray
            Array with the 1D projected positions (mas).
            Returned only when ``obs_time`` is ``None``.
            Otherwise ``None`` is returned.
        """

        if self.verbose:
            print_section("Calculate stellar track")

        if self.verbose:
            print("Stellar parameters:")
            print(f"   - RA offset (mas) = {model_param['ra_offset']:.3f}")
            print(f"   - Dec offset (mas) = {model_param['dec_offset']:.3f}")
            print(f"   - Parallax (mas) = {model_param['parallax']:.3f}")
            print(f"   - Proper motion in RA (mas/yr) = {model_param['pm_ra']:.3f}")
            print(f"   - Proper motion in Dec (mas/yr) = {model_param['pm_dec']:.3f}")

        if obs_time is None:
            obs_time = self.data_table["obs_time_tcb"].to_numpy()
            sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
            cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()

        else:
            sin_scan_ang = None
            cos_scan_ang = None

        rel_year = obs_time - self.ref_epoch.tcb.jyear

        # Position of the satellite relative to the Solar System
        # barycenter at each observation time.
        # TODO See Wright & Howard (2009)

        data_type = self.epoch_astrometry.__class__.__name__

        if data_type == "GaiaAstrometry":
            sat_pos = self.barycentric_position("L2", obs_time)

        elif data_type == "HipparcosAstrometry":
            sat_pos = self.barycentric_position("Earth", obs_time)

        else:
            raise ValueError(
                f"The data type of epoch astrometry is not supported: {data_type}"
            )

        sat_pos = sat_pos.xyz.to_value(u.au)

        # Tangent plane unit vectors on the sky
        # Local directions of increasing RA and Dec
        # at the source position, projected onto the sky

        alpha_hat = np.array(
            [-np.sin(np.radians(self.ra_ref)), np.cos(np.radians(self.ra_ref)), 0.0]
        )

        delta_hat = np.array(
            [
                -np.cos(np.radians(self.ra_ref)) * np.sin(np.radians(self.dec_ref)),
                -np.sin(np.radians(self.ra_ref)) * np.sin(np.radians(self.dec_ref)),
                np.cos(np.radians(self.dec_ref)),
            ]
        )

        # Design matrix for RA and Dec offsets

        design_ra = np.column_stack(
            [
                np.full(obs_time.size, 1.0),
                -(alpha_hat @ sat_pos),
                rel_year,
            ]
        )

        design_dec = np.column_stack(
            [
                np.full(obs_time.size, 1.0),
                -(delta_hat @ sat_pos),
                rel_year,
            ]
        )

        # RA and Dec parameter vectors

        params_ra = [
            model_param["ra_offset"],
            model_param["parallax"],
            model_param["pm_ra"],
        ]
        params_dec = [
            model_param["dec_offset"],
            model_param["parallax"],
            model_param["pm_dec"],
        ]

        # RA and Dec offsets

        delta_ra = design_ra @ params_ra
        delta_dec = design_dec @ params_dec

        # Add accelerations components

        if "pm_dot_ra" in model_param and "pm_dot_dec" in model_param:
            if self.verbose:
                print(
                    f"   - PM acceleration in RA (mas/yr^2) = {model_param['pm_dot_ra']:.3f}"
                )
                print(
                    f"   - PM acceleration in Dec (mas/yr^2) = {model_param['pm_dot_dec']:.3f}"
                )

            delta_ra += 0.5 * rel_year**2 * model_param["pm_dot_ra"]
            delta_dec += 0.5 * rel_year**2 * model_param["pm_dot_dec"]

        if "pm_dotdot_ra" in model_param and "pm_dotdot_dec" in model_param:
            if self.verbose:
                print(
                    "   - PM acceleration derivative in RA "
                    f"(mas/yr^3) = {model_param['pm_dotdot_ra']:.3f}"
                )
                print(
                    "   - PM acceleration derivative in Dec "
                    f"(mas/yr^3) = {model_param['pm_dotdot_dec']:.3f}"
                )

            delta_ra += (1.0 / 6.0) * rel_year**3 * model_param["pm_dotdot_ra"]
            delta_dec += (1.0 / 6.0) * rel_year**3 * model_param["pm_dotdot_dec"]

        # Calculate 1D projected positions

        if sin_scan_ang is not None and cos_scan_ang is not None:
            delta_pos = delta_ra * sin_scan_ang + delta_dec * cos_scan_ang
        else:
            delta_pos = None

        return delta_ra, delta_dec, delta_pos

    @beartype
    def calc_1d_model(
        self,
        model_param: typing.Dict[str, Real],
        calc_parallax: bool = False,
    ) -> np.ndarray:
        """
        Method for calculating the 1D stellar track, including the
        effect from proper motion and parallax. The function
        will use the observation epochs and scan angles that are
        stored in the ``data_table`` of ``epoch_astrometry``,
        so it can't be used for calculating epoch astrometry
        of arbitrary observation epochs. For that purpose,
        the :class:`~exogaia.models.StarModel.calc_2d_model`
        method should be used.

        Parameters
        ----------
        model_param : dict
            Dictionary with the model parameters. The mandatory
            parameters are ``ra_offset`` (mas), ``dec_offset`` (mas),
            ``parallax`` (mas), ``pm_ra`` (mas/yr), and ``pm_dec``
            (mas/yr). The optional parameters are the acceleration
            parameters ``pm_dot_ra`` (mas/yr^2) and ``pm_dot_dec``
            (mas/yr^2). The acceleration derivatives ``pm_dotdot_ra``
            (mas/yr^3) and ``pm_dotdot_dec`` (mas/yr^3) can also be
            included.
        calc_parallax : bool
            Calculate the parallax effect or use the parallax
            factors from Gaia/Hipparcos (default: False). The latter
            will be somewhat more accurate. This parameter was mainly
            included for testing purposes.

        Returns
        -------
        np.ndarray
            Array with the 1D projected positions (mas).
        """

        if self.verbose:
            print_section("Calculate stellar track")

        param_list = param_dict_to_list(model_param)

        if self.verbose:
            print("Stellar parameters:")
            print(f"   - RA offset (mas) = {model_param['ra_offset']:.3f}")
            print(f"   - Dec offset (mas) = {model_param['dec_offset']:.3f}")
            print(f"   - Parallax (mas) = {model_param['parallax']:.3f}")
            print(f"   - Proper motion in RA (mas/yr) = {model_param['pm_ra']:.3f}")
            print(f"   - Proper motion in Dec (mas/yr) = {model_param['pm_dec']:.3f}")

        rel_year = self.data_table["relative_time_year"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()
        par_fac = self.data_table["parallax_factor_al"].to_numpy()

        # Model parameters

        if calc_parallax:
            # This function calculates the effect from the
            # parallax, but ignores higher order effects.

            _, _, delta_pos = self.calc_2d_model(model_param, obs_time=None)

        else:
            # Design matrix for 5-param linear projection

            design = np.column_stack(
                [
                    sin_scan_ang,
                    cos_scan_ang,
                    par_fac,
                    rel_year * sin_scan_ang,
                    rel_year * cos_scan_ang,
                ]
            )

            delta_pos = design @ param_list[0:5]

            # Add accelerations components

            if "pm_dot_ra" in model_param and "pm_dot_dec" in model_param:
                delta_pos += (
                    0.5
                    * rel_year**2
                    * (
                        model_param["pm_dot_ra"] * sin_scan_ang
                        + model_param["pm_dot_dec"] * cos_scan_ang
                    )
                )

                if self.verbose:
                    print(
                        f"   - PM acceleration in RA (mas/yr^2) = {model_param['pm_dot_ra']:.3f}"
                    )
                    print(
                        f"   - PM acceleration in Dec (mas/yr^2) = {model_param['pm_dot_dec']:.3f}"
                    )

            if "pm_dotdot_ra" in model_param and "pm_dotdot_dec" in model_param:
                delta_pos += (
                    (1.0 / 6.0)
                    * rel_year**3
                    * (
                        model_param["pm_dotdot_ra"] * sin_scan_ang
                        + model_param["pm_dotdot_dec"] * cos_scan_ang
                    )
                )

                if self.verbose:
                    print(
                        "   - PM acceleration derivative in RA "
                        f"(mas/yr^3) = {model_param['pm_dotdot_ra']:.3f}"
                    )
                    print(
                        "   - PM acceleration derivative in Dec "
                        f"(mas/yr^3) = {model_param['pm_dotdot_dec']:.3f}"
                    )

        return delta_pos


class KeplerModel:
    """
    Astrometric model of a Keplerian orbit model.
    """

    @beartype
    def __init__(
        self,
        epoch_astrometry,
        ref_epoch: typing.Optional[Real] = None,
        verbose: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        epoch_astrometry : EpochAstrometry
            Object containing the epoch astrometry.
        ref_epoch : float, None
            Reference epoch for the Keplerian orbit (Julian year).
            This epoch defines the orbital phase parameter ``tau``
            and must be the same when modeling the same orbit with
            different astrometric datasets. If ``None``, use the
            reference epoch of the epoch astrometry.
        verbose : bool
            Print information.
        """

        self.epoch_astrometry = epoch_astrometry
        self.data_table = epoch_astrometry.data_table
        self.verbose = verbose

        if ref_epoch is None:
            self.ref_epoch = epoch_astrometry.ref_epoch
        else:
            self.ref_epoch = Time(ref_epoch, format="jyear", scale="tcb")

        if self.verbose:
            print_section("Kepler model", bound_char="=")
            print(f"Epoch astrometry: {epoch_astrometry.__class__.__name__}")
            print(f"Orbit reference epoch: {self.ref_epoch.tcb.jyear:.4f}")

    @beartype
    def solve_kepler(
        self,
        per: Real,
        ecc: Real,
        tau: Real,
        obs_time: typing.Optional[np.ndarray] = None,
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        """
        Method for solving the Kepler equation.

        Parameters
        ----------
        per : float
            Orbital period (days).
        ecc : float
            Eccentricity.
        tau : float
            Time of periastron passage relative to ``ref_epoch``, expressed as
            a fraction of the orbital period. Thus ``tau=0`` means periastron
            occurs at ``ref_epoch``, ``tau=0.5`` means periastron occurs half
            a period after ``ref_epoch``.
        obs_time : np.ndarray, None
            Array with the observing epochs in Julian years on the TCB
            scale. The epochs are selected from the ``EpochAstrometry``
            if the argument is set to ``None``.

        Returns
        -------
        np.ndarray
            Array with :math:`x` coordinates in the orbital plane,
            in units of the semi-major axis.
        np.ndarray
            Array with :math:`y` coordinates in the orbital plane,
            in units of the semi-major axis.
        """

        if per <= 0.0:
            raise ValueError("The period parameter, 'per', should be positive.")

        if ecc < 0.0 or ecc >= 1.0:
            raise ValueError(
                "The eccentricity parameter, 'ecc', should satisfy 0 <= ecc < 1."
            )

        if obs_time is None:
            obs_time = self.data_table["obs_time_tcb"].to_numpy()

        rel_time_year = obs_time - self.ref_epoch.tcb.jyear
        rel_time_day = rel_time_year * u.year.to(u.day)

        # t_per: time of periastron, relative to ref_epoch (days)
        # tau: fractional time of periastron, relative to ref_epoch
        t_per = per * tau

        # rel_time_day: observation times in days relative to ref_epoch
        # delta_t: observation times relative to time of periastron
        delta_t = rel_time_day - t_per

        # Mean anomaly at observation epochs
        mean_anom_obs = delta_t * 2.0 * np.pi / per

        # Solve Kepler's equation
        ecc_anom, _, _ = kepler.kepler(mean_anom_obs, ecc)

        # (x, y) position in the orbital plane
        # in units of the semi-major axis.
        x_orb = np.cos(ecc_anom) - ecc
        y_orb = np.sqrt(1.0 - ecc**2) * np.sin(ecc_anom)

        return x_orb, y_orb

    @beartype
    def thiele_innes(
        self, sma: Real, inc: Real, aop: Real, pan: Real
    ) -> typing.Tuple[Real, Real, Real, Real]:
        """
        Method for calculating the Thiele-Innes elements.

        Parameters
        ----------
        sma : float
            Semi-major axis (mas).
        inc : float
            Inclination (rad).
        aop : float
            Argument of periastron (rad).
        pan : float
            Position angle of the ascending node (rad).

        Returns
        -------
        float
            Thiele-Innes A element (mas).
        float
            Thiele-Innes B element (mas).
        float
            Thiele-Innes F element (mas).
        float
            Thiele-Innes G element (mas).
        """

        thiele_innes_a = sma * (
            np.cos(aop) * np.cos(pan) - np.sin(aop) * np.sin(pan) * np.cos(inc)
        )

        thiele_innes_b = sma * (
            np.cos(aop) * np.sin(pan) + np.sin(aop) * np.cos(pan) * np.cos(inc)
        )

        thiele_innes_f = -sma * (
            np.sin(aop) * np.cos(pan) + np.cos(aop) * np.sin(pan) * np.cos(inc)
        )

        thiele_innes_g = -sma * (
            np.sin(aop) * np.sin(pan) - np.cos(aop) * np.cos(pan) * np.cos(inc)
        )

        return thiele_innes_a, thiele_innes_b, thiele_innes_f, thiele_innes_g

    @beartype
    def calc_orbit(
        self,
        model_param: typing.Dict[str, Real],
        obs_time: typing.Optional[np.ndarray] = None,
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        """
        Method for calculating the astrometric orbit on the sky.

        Parameters
        ----------
        model_param : dict
            Dictionary with the model parameters. The mandatory
            parameters are the period (days), ``per``, eccentricity,
            ``ecc``, relative time of periastron, ``tau``, semi-major
            axis (mas), ``sma``, inclination (rad), ``inc``,
            argument of periastron (rad), ``aop``, and position angle
            of ascending node (rad), ``pan``. Optionally, the
            dictionary may also include ``ra_offset`` (mas),
            ``dec_offset`` (mas), ``parallax`` (mas), ``pm_ra``
            (mas/yr), and ``pm_dec`` (mas/yr), but these parameters
            are not used.
        obs_time : np.ndarray, None
            Array with the observing epochs in Julian years on the TCB
            scale. The epochs are selected from the ``EpochAstrometry``
            if the argument is set to ``None``.

        Returns
        -------
        np.ndarray
            Array with the RA coordinates (mas) relative
            to the system's barycenter.
        np.ndarray
            Array with the Dec coordinates (mas) relative
            to the system's barycenter.
        """

        if self.verbose:
            print_section("Calculate orbit model")

        if self.verbose:
            print("Orbit parameters:")
            print(f"   - Period (days) = {model_param['per']:.3f}")
            print(f"   - Eccentricity = {model_param['ecc']:.3f}")
            print(f"   - Relative time of periastron = {model_param['tau']:.3f}")
            print(f"   - Semi-major axis (mas) = {model_param['sma']:.3f}")

            inc_deg = np.degrees(model_param["inc"])
            aop_deg = np.degrees(model_param["aop"])
            pan_deg = np.degrees(model_param["pan"])

            print(f"   - Inclination (deg) = {inc_deg:.3f}")
            print(f"   - Argument of periastron (deg) = {aop_deg:.3f}")
            print(f"   - PA of ascending node (deg) = {pan_deg:.3f}")

        # Calculate the Thiele-Innes elements
        # sma is in mas, so the TI elements are also in mas

        thiele_innes_a, thiele_innes_b, thiele_innes_f, thiele_innes_g = (
            self.thiele_innes(
                model_param["sma"],
                model_param["inc"],
                model_param["aop"],
                model_param["pan"],
            )
        )

        # Solve the Kepler equation
        # x_orb and y_orb are a dimensionless ellipse
        # so should be scaled by the semi-major axis

        x_orb, y_orb = self.solve_kepler(
            model_param["per"],
            model_param["ecc"],
            model_param["tau"],
            obs_time,
        )

        # Rotate (x_orb, y_orb) into sky plane (x_sky, y_sky)
        # See Eq. 9 in Holl et al. (2023)
        # The units of x_sky and y_sky are mas
        # because the units of sma in thiele_innes are mas

        x_sky = thiele_innes_b * x_orb + thiele_innes_g * y_orb
        y_sky = thiele_innes_a * x_orb + thiele_innes_f * y_orb

        # if apply_bias:
        #     if self.flux_ratio is None or self.mass_ratio is None:
        #         warnings.warn(
        #             "The binary bias can't be applied because "
        #             "the arguments of  'flux_ratio' and/or "
        #             "'mass_ratio' have not been set."
        #         )
        #
        #     else:
        #         pos_scaling = (self.flux_ratio - self.mass_ratio) / (
        #             (1.0 + self.flux_ratio) * (1.0 + self.mass_ratio)
        #         )
        #
        #         x_sky *= pos_scaling
        #         y_sky *= pos_scaling

        # if mas_units:
        #     # Convert by default from (au) to (mas)
        #     # unless parallax is not part of model_param
        #     if "parallax" in model_param:
        #         x_sky *= model_param["parallax"]
        #         y_sky *= model_param["parallax"]
        #
        #     else:
        #         raise ValueError(
        #             "To return the orbit in mas, 'parallax' "
        #             "should be part of 'model_param'. You can "
        #             "set 'mas_units=False' to return the orbit "
        #             "astrometry in au."
        #         )

        return x_sky, y_sky

    @beartype
    def calc_2d_model(
        self,
        model_param: typing.Dict[str, Real],
        obs_time: typing.Optional[np.ndarray] = None,
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        """
        Method for calculating the astrometry of the combined
        stellar track and Kepler orbit.

        Parameters
        ----------
        model_param : dict
            Dictionary with the model parameters: The dictionary
            should include the stellar parameters ``ra_offset`` (mas),
            ``dec_offset`` (mas), ``parallax`` (mas), ``pm_ra``
            (mas/yr), and ``pm_dec`` (mas/yr), and also the
            orbital parameters, so period (days), ``per``, eccentricity,
            ``ecc``, relative time of periastron, ``tau``, semi-major
            axis (mas), ``sma``, inclination (rad), ``inc``, argument of
            periastron (rad), ``aop``, and position angle of ascending
            node (rad), ``pan``.
        obs_time : np.ndarray, None
            Array with the observing epochs in Julian years on the TCB
            scale. The epochs are selected from the ``EpochAstrometry``
            if the argument is set to ``None``.

        Returns
        -------
        np.ndarray
            Array with the RA coordinates (mas) relative to the
            RA coordinate at ``ref_epoch``.
        np.ndarray
            Array with the Dec coordinates (mas) relative to the
            Dec coordinate at ``ref_epoch``.
        """

        # Stellar track

        star_model = StarModel(self.epoch_astrometry, verbose=self.verbose)

        delta_ra_star, delta_dec_star, _ = star_model.calc_2d_model(
            model_param, obs_time
        )

        # Orbit

        delta_ra_orbit, delta_dec_orbit = self.calc_orbit(
            model_param,
            obs_time,
        )

        # Total RA/Dec offset

        delta_ra = delta_ra_star + delta_ra_orbit
        delta_dec = delta_dec_star + delta_dec_orbit

        return delta_ra, delta_dec

    @beartype
    def calc_1d_model(
        self,
        model_param: typing.Dict[str, Real],
    ) -> np.ndarray:
        """
        Calculate the astrometry of the combined stellar track and
        Kepler orbit. The observation epochs and scan angles stored in
        the ``data_table`` of ``epoch_astrometry`` are used, so this
        method cannot calculate astrometry at arbitrary observation
        epochs. For that purpose, use
        :class:`~exogaia.models.KeplerModel.calc_2d_model`.

        Parameters
        ----------
        model_param : dict
            Dictionary with the model parameters: The dictionary
            should include the stellar parameters ``ra_offset`` (mas),
            ``dec_offset`` (mas), ``parallax`` (mas), ``pm_ra``
            (mas/yr), and ``pm_dec`` (mas/yr), and also the
            orbital parameters, so period (days), ``per``, eccentricity,
            ``ecc``, relative time of periastron, ``tau``, semi-major
            axis (mas), ``sma``, inclination (rad), ``inc``, argument of
            periastron (rad), ``aop``, and position angle of ascending
            node (rad), ``pan``.

        Returns
        -------
        np.ndarray
            Array with the 1D projected astrometry at the
            observation epoch of ``EpochAstrometry``.
        """

        # Epoch astrometry data

        rel_year = self.data_table["relative_time_year"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()
        par_fac = self.data_table["parallax_factor_al"].to_numpy()

        # Design matrix for 5-param linear projection

        design = np.column_stack(
            [
                sin_scan_ang,
                cos_scan_ang,
                par_fac,
                rel_year * sin_scan_ang,
                rel_year * cos_scan_ang,
            ]
        )

        # 1D stellar track from linear projection on design matrix

        if self.verbose:
            print_section("Calculate stellar track")

        param_list = param_dict_to_list(model_param)

        if self.verbose:
            print("Stellar parameters:")
            print(f"   - RA offset (mas) = {model_param['ra_offset']:.3f}")
            print(f"   - Dec offset (mas) = {model_param['dec_offset']:.3f}")
            print(f"   - Parallax (mas) = {model_param['parallax']:.3f}")
            print(f"   - Proper motion in RA (mas/yr) = {model_param['pm_ra']:.3f}")
            print(f"   - Proper motion in Dec (mas/yr) = {model_param['pm_dec']:.3f}")

        star_model = design @ param_list[0:5]

        # Orbit component

        delta_ra, delta_dec = self.calc_orbit(
            model_param,
            obs_time=None,
        )

        # Calculate 1D projected positions of orbit model

        orbit_model = delta_ra * sin_scan_ang + delta_dec * cos_scan_ang

        return star_model + orbit_model

    @beartype
    def calc_residuals(
        self,
        model_param: typing.Dict[str, Real],
    ) -> np.ndarray:
        """
        Calculate the residuals of the 1D model astrometry
        with respect to the observed epoch astrometry.

        Parameters
        ----------
        model_param : dict
            Dictionary with the model parameters: The dictionary
            should include the stellar parameters ``ra_offset`` (mas),
            ``dec_offset`` (mas), ``parallax`` (mas), ``pm_ra``
            (mas/yr), and ``pm_dec`` (mas/yr), and also the
            orbital parameters, so period (days), ``per``, eccentricity,
            ``ecc``, relative time of periastron, ``tau``, semi-major
            axis (mas), ``sma``, inclination (rad), ``inc``, argument of
            periastron (rad), ``aop``, and position angle of ascending
            node (rad), ``pan``.

        Returns
        -------
        np.ndarray
            Array with the residuals, as data minus model.
        """

        # Epoch astrometry data

        obs_pos = self.data_table["centroid_pos_al"].to_numpy()
        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()

        # Calculate 1D residuals

        residuals = obs_pos - self.calc_1d_model(model_param)

        if self.verbose:
            print_section("Calculate residuals")

            print(f"Residual range: {residuals.min():.3f} to {residuals.max():.3f} mas")
            print(f"Residual RMS: {np.sqrt(np.mean(residuals**2)):.3f} mas")
            print(f"Normalized RMS: {np.sqrt(np.mean((residuals / obs_err) ** 2)):.3f}")

        # Number of data points
        n_obs = len(obs_pos)

        # Number of model parameters
        n_param = len(model_param)

        if self.verbose:
            print(f"\nNumber of epochs = {n_obs}")
            print(f"Number of parameters = {n_param}")

        # Number of degrees of freedom
        n_dof = n_obs - n_param

        # Reduced chi^2
        chi2_red = np.sum(residuals**2 / obs_err**2) / n_dof

        # Unit weight error and renormalized unit weight error

        uwe = np.sqrt(chi2_red)
        u0_norm = self.epoch_astrometry.u0_norm

        if self.epoch_astrometry.sim_data:
            ruwe = uwe

        elif u0_norm is not None:
            ruwe = uwe / u0_norm

        else:
            ruwe = np.nan

        if self.verbose:
            print(f"\nReduced chi^2 = {chi2_red:.3f}")
            print(f"UWE = {uwe:.3f}")

            if np.isfinite(ruwe):
                print(f"RUWE = {ruwe:.3f}")
            else:
                print("RUWE = unavailable")

        return residuals

    @staticmethod
    @beartype
    def calc_orbit_batch(
        param: typing.Dict[str, np.ndarray],
        sma: np.ndarray,
        aop: np.ndarray,
        times: np.ndarray,
        ref_epoch: Real,
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate a batch of Keplerian orbits projected onto the sky.

        Parameters
        ----------
        param : dict
            Dictionary with arrays that contain the orbital elements.
            One value per orbit for ``per`` (days), ``ecc``, ``tau``
            (periastron time in orbital periods from ``ref_epoch``),
            ``inc`` (rad), and ``pan`` (rad).
        sma : np.ndarray
            Semimajor axis of each orbit (mas).
        aop : np.ndarray
            Argument of periastron of each orbit (rad).
        times : np.ndarray
            Evaluation times shared by all orbits (TCB Julian years).
        ref_epoch : float
            Common orbital reference epoch (TCB Julian year).

        Returns
        -------
        ra, dec : np.ndarray
            Tangent-plane RA* and Dec offsets in mas, each with
            shape ``(n_orbits, n_times)``.
        """

        per = param["per"][:, None]
        ecc = param["ecc"][:, None]
        tau = param["tau"][:, None]
        inc = param["inc"]
        pan = param["pan"]

        if np.any(~np.isfinite(per) | (per <= 0.0)):
            raise ValueError("Orbital periods must be finite and positive")

        if np.any(~np.isfinite(ecc) | (ecc < 0.0) | (ecc >= 1.0)):
            raise ValueError("Eccentricities must be finite and satisfy 0 <= ecc < 1")

        # Broadcast one period and phase per orbit over the shared time grid

        rel_time_day = (times[None, :] - ref_epoch) * 365.25
        mean_anom = (rel_time_day - per * tau) * (2.0 * np.pi / per)
        ecc_anom = kepler.solve(mean_anom, ecc)

        # Dimensionless coordinates in the orbital plane

        x_orb = np.cos(ecc_anom) - ecc
        y_orb = np.sqrt(1.0 - ecc**2) * np.sin(ecc_anom)

        # Thiele-Innes coefficients, using the same convention as calc_orbit()

        cos_inc = np.cos(inc)

        cos_aop, sin_aop = np.cos(aop), np.sin(aop)
        cos_pan, sin_pan = np.cos(pan), np.sin(pan)

        thiele_a = sma * (cos_aop * cos_pan - sin_aop * sin_pan * cos_inc)
        thiele_b = sma * (cos_aop * sin_pan + sin_aop * cos_pan * cos_inc)
        thiele_f = -sma * (sin_aop * cos_pan + cos_aop * sin_pan * cos_inc)
        thiele_g = -sma * (sin_aop * sin_pan - cos_aop * cos_pan * cos_inc)

        ra = thiele_b[:, None] * x_orb + thiele_g[:, None] * y_orb
        dec = thiele_a[:, None] * x_orb + thiele_f[:, None] * y_orb

        return ra, dec

    @beartype
    def plot_orbit(
        self,
        model_param: typing.Dict[str, Real],
        plot_file: typing.Optional[str] = None,
    ) -> Figure:
        """
        Method for plotting the on-sky orbit.

        Parameters
        ----------
        model_param : dict
            Dictionary with the stellar and orbital model parameters:
            ``ra_offset`` (mas), ``dec_offset`` (mas), ``parallax`` (mas),
            ``pm_ra`` (mas/yr), ``pm_dec`` (mas/yr), ``per`` (days),
            ``ecc``, ``tau``, ``sma`` (mas), ``inc`` (rad), ``aop`` (rad),
            and ``pan`` (rad).
        plot_file : str, None
            File name for the output plot. The plot is shown instead of
            saved if the argument is set to ``None``.

        Returns
        -------
        Figure
            The Matplotlib ``Figure`` object that can be used
            for further adjustments of the plot.
        """

        # Epoch astrometry data

        obs_err = self.data_table["centroid_pos_error_al"].to_numpy()
        sin_scan_ang = self.data_table["sin_scan_ang"].to_numpy()
        cos_scan_ang = self.data_table["cos_scan_ang"].to_numpy()

        # Do not print output with calc_orbit

        verbose_check = bool(self.verbose)

        if verbose_check:
            self.verbose = False

        # Full orbit model with 1000 steps

        yr_start = self.ref_epoch.tcb.jyear
        yr_end = (self.ref_epoch + model_param["per"] * u.day).tcb.jyear

        obs_time_full = np.linspace(yr_start, yr_end, 1000)

        # 2D orbit of the photocenter

        delta_ra_full, delta_dec_full = self.calc_orbit(
            model_param,
            obs_time=obs_time_full,
        )

        # Position at time of periastron (in Julian years)

        t_per = (
            self.ref_epoch.tcb.jyear
            + (model_param["per"] * model_param["tau"]) / 365.25
        )

        delta_ra_per, delta_dec_per = self.calc_orbit(
            model_param,
            obs_time=np.array([t_per]),
        )

        # Position at time of apastron (in Julian years)

        period_years = model_param["per"] / 365.25

        delta_ra_ap, delta_dec_ap = self.calc_orbit(
            model_param,
            obs_time=np.array([t_per + 0.5 * period_years]),
        )

        # Orbit model at observation epochs

        delta_ra, delta_dec = self.calc_orbit(
            model_param,
            obs_time=None,
        )

        # Activate verbose again

        if verbose_check:
            self.verbose = True

        # Calculate residuals

        residuals = self.calc_residuals(model_param)

        res_ra = sin_scan_ang * residuals
        res_dec = cos_scan_ang * residuals

        fig = plt.figure(figsize=(4, 4))
        ax = plt.gca()

        plt.plot(
            delta_ra_full,
            delta_dec_full,
            ls="-",
            lw=1.0,
            marker="none",
            color="black",
            zorder=1,
            label="Photocenter",
        )

        for i, res_item in enumerate(residuals):
            x1 = delta_ra[i] + sin_scan_ang[i] * (res_item + obs_err[i])
            x2 = delta_ra[i] + sin_scan_ang[i] * (res_item - obs_err[i])
            y1 = delta_dec[i] + cos_scan_ang[i] * (res_item + obs_err[i])
            y2 = delta_dec[i] + cos_scan_ang[i] * (res_item - obs_err[i])

            plt.plot([x1, x2], [y1, y2], "-", lw=1, color="black")

        plt.plot(
            delta_ra[0] + res_ra[0],
            delta_dec[0] + res_dec[0],
            "o",
            ms=4.0,
            mew=1,
            mfc="tab:green",
            mec="black",
            zorder=3,
        )

        plt.plot(
            delta_ra[1:-1] + res_ra[1:-1],
            delta_dec[1:-1] + res_dec[1:-1],
            "o",
            ms=4.0,
            mew=1,
            mfc="tab:purple",
            mec="black",
            zorder=2,
        )

        plt.plot(
            delta_ra[-1] + res_ra[-1],
            delta_dec[-1] + res_dec[-1],
            "o",
            ms=4.0,
            mew=1,
            mfc="tab:red",
            mec="black",
            zorder=3,
        )

        plt.plot(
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

        # Plot periastron and line of apsides

        plt.plot(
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

        plt.plot(
            [delta_ra_per, delta_ra_ap],
            [delta_dec_per, delta_dec_ap],
            ls=":",
            lw=1,
            marker="none",
            color="tab:gray",
            label="Line of apsides",
        )

        ax.set_xlabel(r"$\Delta \alpha^*$ (mas)")
        ax.set_ylabel(r"$\Delta \delta$ (mas)")

        x_lim = ax.get_xlim()
        y_lim = ax.get_ylim()

        lim_list = np.array([x_lim[0], x_lim[1], y_lim[0], y_lim[1]])
        lim_max = np.amax(np.abs(lim_list))

        plt.xlim(lim_max, -lim_max)
        plt.ylim(-lim_max, lim_max)

        plt.legend(loc="lower left", frameon=False, fontsize=8)

        if plot_file is None:
            plt.show()
        else:
            plt.savefig(plot_file)

        if self.verbose:
            print_section("Plot orbit")

            print(f"Output file: {plot_file}")

        return fig


class HipparcosGaiaPMAnomaly:
    """
    Astrometric model of the HGCA proper-motion anomalies.

    Orbital photocenter offsets are projected onto the Hipparcos and Gaia
    scan directions and fitted with independent five-parameter astrometric
    solutions. The Gaia astrometric reference epoch defines orbital ``tau``
    for *both* missions. HGCA coordinate-specific central epochs define
    the epochs of the fitted position offsets.
    """

    @beartype
    def __init__(
        self,
        gaia_astrometry,
        hipparcos_astrometry,
        verbose: bool = True,
        orbit_ref_epoch: typing.Optional[Real] = None,
    ) -> None:
        """
        Parameters
        ----------
        gaia_astrometry : GaiaAstrometry
            Gaia epoch astrometry.
        hipparcos_astrometry : HipparcosAstrometry
            Hipparcos epoch astrometry, including the HGCA data
            after calling ``add_hgca()``).
        verbose : bool
            Print information.
        orbit_ref_epoch : float, None
            TCB Julian year defining orbital ``tau``. Defaults to
            the Gaia astrometry reference epoch.
        """

        if verbose:
            print_section("Hipparcos-Gaia proper-motion anomaly", bound_char="=")

        self.gaia_astrometry = gaia_astrometry
        self.hipparcos_astrometry = hipparcos_astrometry
        self.verbose = verbose

        # HGCA vEDR3 uses the Gaia DR3/EDR3 astrometric solution

        if self.gaia_astrometry.gaia_release != "DR3":
            raise ValueError(
                "HGCA vEDR3 requires Gaia DR3 astrometry, while "
                f"Gaia {self.gaia_astrometry.gaia_release} data "
                "was provided."
            )

        # Common orbital reference epoch (Julian year, TCB).
        # This defines tau which is the time of periastron
        # relative to the period and relative to the reference
        # epoch. It is important to not use the Hipparcos
        # reference epoch for it.

        if orbit_ref_epoch is None:
            self.orbit_ref_epoch = gaia_astrometry.ref_epoch.tcb.jyear
        else:
            self.orbit_ref_epoch = orbit_ref_epoch

        if (
            hipparcos_astrometry.hgca_epoch_gaia is None
            or hipparcos_astrometry.hgca_epoch_hip is None
        ):
            raise ValueError(
                "HGCA epochs are not available. Run the "
                "add_hgca() method to set the attributes."
            )

        self.hgca_epoch_gaia = hipparcos_astrometry.hgca_epoch_gaia
        self.hgca_epoch_hip = hipparcos_astrometry.hgca_epoch_hip
        self.hgca_baseline = self.hgca_epoch_gaia - self.hgca_epoch_hip

        if self.verbose:
            hip = self.hipparcos_astrometry

            print(f"Gaia input source ID: {gaia_astrometry.source_id}")
            print(f"Hipparcos ID: {hip.hip_id}")

            print(f"\nHGCA Gaia DR3 ID: {hip.gaia_dr3_id}")
            print(f"HGCA catalog chi2: {hip.hgca_chisq}")

            print("\nHGCA central epochs (RA, Dec) in Julian years:")
            print(
                f"   - Hipparcos: {np.array2string(self.hgca_epoch_hip, precision=4)}"
            )
            print(f"   - Gaia: {np.array2string(self.hgca_epoch_gaia, precision=4)}")
            print(f"   - Baseline: {np.array2string(self.hgca_baseline, precision=4)}")

            print("\nHGCA proper motions (mu_alpha*, mu_dec) in mas/yr:")
            print(f"   - Hipparcos: {hip.hgca_pm_hip}")
            print(f"   - HG: {hip.hgca_pm_hg}")
            print(f"   - Gaia: {hip.hgca_pm_gaia}")
            print(f"   - Gaia - HG: {hip.hgca_dpm_gaia_hg}")

            print(f"\nOrbital reference epoch (TCB): {self.orbit_ref_epoch:.2f}")

        # Initiate attributes populated by calc_pm_anomaly

        self.hip_fit_param = None
        self.gaia_fit_param = None
        self.hip_fit_cov = None
        self.gaia_fit_cov = None
        self.pm_hip = None
        self.pm_gaia = None
        self.pm_hg = None
        self.dpm_hip_hg = None
        self.dpm_gaia_hg = None
        self.dpm_hip_hg_amp = None
        self.dpm_gaia_hg_amp = None
        self.dpm_model = None
        self.chi2_null = None
        self.chi2_orbit = None
        self.delta_chi2 = None
        self.chi2_hip_null = None
        self.chi2_hip_orbit = None
        self.delta_chi2_hip = None
        self.chi2_gaia_null = None
        self.chi2_gaia_orbit = None
        self.delta_chi2_gaia = None

    @staticmethod
    @beartype
    def mission_projection(epoch_astrometry, hgca_epoch: np.ndarray) -> np.ndarray:
        """
        Project along-scan offsets onto the five astrometric parameters.

        The RA and Dec offsets are at their respective HGCA central epochs.

        Parameters
        ----------
        epoch_astrometry : GaiaAstrometry
            Gaia epoch astrometry with observation times, along-scan
            uncertainties, scan-angle sine and cosine, and parallax factors.
        hgca_epoch : np.ndarray
            Central epochs for RA and Dec. Use the same time scale and
            year convention as ``obs_time_tcb``.

        Returns
        -------
        np.ndarray
            Projection matrix of shape ``(5, n_obs)``. Multiplying it by
            a vector of along-scan offsets in observation order gives the
            fitted offsets in RA, Dec, parallax, and the two corresponding
            proper-motion components.
        """

        table = epoch_astrometry.data_table
        obs_err = table["centroid_pos_error_al"].to_numpy()

        if not np.all(np.isfinite(obs_err) & (obs_err > 0.0)):
            raise ValueError("Along-scan uncertainties must be finite and positive")

        sin_ang = table["sin_scan_ang"].to_numpy()
        cos_ang = table["cos_scan_ang"].to_numpy()
        year = table["obs_time_tcb"].to_numpy()

        # Project each parameter onto the scan direction. Use the
        # HGCA central epoch of each coordinate as the time origin.

        design = np.column_stack(
            [
                sin_ang,
                cos_ang,
                table["parallax_factor_al"].to_numpy(),
                (year - hgca_epoch[0]) * sin_ang,
                (year - hgca_epoch[1]) * cos_ang,
            ]
        )

        # Weight each observation by its inverse variance

        weighted_design = design / obs_err[:, None] ** 2

        # The projection P maps along-scan offsets y to fitted parameter
        # offsets: beta = P @ y. The weighted least-squares equations give
        # (A.T @ W @ A) @ P = A.T @ W, where A is the design matrix and
        # W contains the inverse along-scan variances on its diagonal.
        #
        # Factor the 5 × 5 normal matrix once, then reuse the factorization
        # to solve for all columns of P without forming the matrix inverse.

        factor = cho_factor(design.T @ weighted_design, lower=True)

        return cho_solve(factor, weighted_design.T)

    @staticmethod
    @beartype
    def anomaly_observation(
        hipparcos_astrometry,
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        """
        Construct the Hipparcos and Gaia proper-motion anomalies.

        Each anomaly is the mission proper motion minus the
        long-baseline Hipparcos–Gaia proper motion. The covariance
        assumes that the three input proper-motion estimates have
        independent uncertainties.

        Parameters
        ----------
        hipparcos_astrometry : HipparcosAstrometry
            Astrometry with the three HGCA proper-motion vectors
            and their covariance matrices loaded by ``add_hgca()``.

        Returns
        -------
        observed : np.ndarray
            Four-element vector with the Hipparcos anomaly followed
            by the Gaia anomaly, preserving the input coordinate
            order within each.
        covariance : np.ndarray
            Joint covariance matrix of shape ``(4, 4)``, in the same
            order as ``observed``.
        """

        hip = hipparcos_astrometry

        pm_values = (hip.hgca_pm_hip, hip.hgca_pm_gaia, hip.hgca_pm_hg)
        cov_values = (hip.hgca_cov_hip, hip.hgca_cov_gaia, hip.hgca_cov_hg)

        if any(value is None for value in (*pm_values, *cov_values)):
            raise ValueError("HGCA data are missing. Run add_hgca() first.")

        pm_hip, pm_gaia, pm_hg = (np.array(value) for value in pm_values)
        cov_hip, cov_gaia, cov_hg = (np.array(value) for value in cov_values)

        # Subtract the long-baseline proper motion from both missions

        observed = np.concatenate((pm_hip - pm_hg, pm_gaia - pm_hg))

        # The four components are ordered as Hipparcos (RA*, Dec) followed
        # by Gaia (RA*, Dec). Assemble their 4 × 4 covariance from 2 × 2 blocks.
        # Assuming independent input errors, each diagonal block adds the
        # mission and long-baseline covariances. Both anomalies subtract the
        # same long-baseline proper motion, so their cross-covariance is +cov_hg.

        covariance = np.block([[cov_hip + cov_hg, cov_hg], [cov_hg, cov_gaia + cov_hg]])

        return observed, covariance

    @beartype
    def projected_anomaly(
        self,
        model_param: dict,
        projections: typing.Tuple[np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """
        Predict the HGCA proper-motion anomalies.

        Calculate the orbit at each mission's observation times and use
        the precomputed five-parameter projections to predict how the
        orbital motion affects the fitted positions and proper motions.

        Parameters
        ----------
        model_param : dict
            Model parameters passed to ``KeplerModel.calc_orbit``.
        projections : tuple(np.ndarray)
            Hipparcos and Gaia projection matrices, in that order.
            Each has shape ``(5, n_obs)`` and uses the observation
            order of the corresponding astrometry table.

        Returns
        -------
        np.ndarray
            Four proper-motion anomaly components in the order
            Hipparcos RA*, Hipparcos Dec, Gaia RA*, Gaia Dec.
        """

        fits = []
        for astrometry, projection in zip(
            (self.hipparcos_astrometry, self.gaia_astrometry), projections
        ):
            table = astrometry.data_table

            orbit = KeplerModel(
                astrometry, ref_epoch=self.orbit_ref_epoch, verbose=False
            )

            ra, dec = orbit.calc_orbit(model_param)

            # Project the orbital sky offsets onto each measured scan direction

            along_scan = (
                ra * table["sin_scan_ang"].to_numpy()
                + dec * table["cos_scan_ang"].to_numpy()
            )

            # Recover the offsets absorbed by the mission's five-parameter
            # fit, in the order RA*, Dec, parallax, pmRA*, pmDec

            fits.append(projection @ along_scan)

        hip_fit, gaia_fit = fits

        # Convert the fitted position difference into the orbital
        # contribution to the long-baseline proper motion

        pm_hg = (gaia_fit[:2] - hip_fit[:2]) / self.hgca_baseline

        # Subtract the same long-baseline contribution from both mission
        # proper motions, matching the order used by anomaly_observation().

        return np.concatenate((hip_fit[3:5] - pm_hg, gaia_fit[3:5] - pm_hg))

    @staticmethod
    @beartype
    def calc_hip_pm(
        hipparcos_astrometry,
        model_param: dict,
        orbit_ref_epoch: Real,
        projection: typing.Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Calculate the orbital contribution to the Hipparcos proper motion.

        Fit the orbital photocenter motion to the Hipparcos scan data using
        the same five-parameter projection as the full HGCA anomaly model.
        ``orbit_ref_epoch`` is the TCB Julian year defining ``tau``.
        ``projection`` may be precomputed using the proper-motion rows of
        ``mission_projection``.

        Returns
        -------
        np.ndarray
            Orbital proper motion in (RA*, Dec), in mas/yr.
        """

        if projection is None:
            if hipparcos_astrometry.hgca_epoch_hip is None:
                raise ValueError("HGCA epochs are not available. Run add_hgca() first.")

            projection = HipparcosGaiaPMAnomaly.mission_projection(
                hipparcos_astrometry, hipparcos_astrometry.hgca_epoch_hip
            )[3:5]

        table = hipparcos_astrometry.data_table

        orbit = KeplerModel(
            hipparcos_astrometry, ref_epoch=orbit_ref_epoch, verbose=False
        )

        ra, dec = orbit.calc_orbit(model_param)

        along_scan = (
            ra * table["sin_scan_ang"].to_numpy()
            + dec * table["cos_scan_ang"].to_numpy()
        )

        return projection @ along_scan

    @beartype
    def calc_pm_anomaly(
        self,
        model_param: dict,
        add_noise: bool = False,
    ) -> None:
        """
        Calculate the Hipparcos-Gaia proper-motion anomalies.

        Fit a weighted five-parameter model to the synthetic along-scan
        photocenter motion for each mission. Derive the long-term proper
        motion from the fitted positions at the RA and Dec HGCA central
        epochs, then subtract it from each mission's fitted proper motion.

        Parameters
        ----------
        model_param : dict
            Keplerian parameters: ``per`` (days), ``ecc``, ``tau`` (time of
            periastron in orbital periods relative to ``self.orbit_ref_epoch``),
            ``sma`` (photocenter semimajor axis in mas), and ``inc``, ``aop``,
            and ``pan`` (radians).
        add_noise : bool, optional
            If ``True``, add independent Gaussian noise to the synthetic
            along-scan positions using their measurement uncertainties.
            Default is ``False``. The fits are weighted in either case.

        Notes
        -----
        Stores the fitted parameters and covariances, proper motions, and
        anomalies on the instance. ``dpm_model`` contains the signed anomaly
        components in mas/yr of Hipparcos (RA*, Dec) and Gaia (RA*, Dec).
        """

        if self.verbose:
            print_section("Calculate Hipparcos-Gaia proper motion")

            print("Model parameters:")
            for param_name, param_value in model_param.items():
                print(f"   - {param_name} = {param_value:.2f}")

        rng = np.random.default_rng()

        fit_results = {}

        # Fit each mission separately using its own
        # observing times and scan geometry.

        for mission, epoch_astrometry, hgca_epoch in (
            ("hip", self.hipparcos_astrometry, self.hgca_epoch_hip),
            ("gaia", self.gaia_astrometry, self.hgca_epoch_gaia),
        ):
            data_table = epoch_astrometry.data_table
            obs_err = data_table["centroid_pos_error_al"].to_numpy()
            sin_scan_ang = data_table["sin_scan_ang"].to_numpy()
            cos_scan_ang = data_table["cos_scan_ang"].to_numpy()
            parallax_factor_al = data_table["parallax_factor_al"].to_numpy()

            # Use absolute TCB Julian years for the orbit and times relative
            # to the mission reference epoch for the linear astrometric fit.

            obs_year = data_table["obs_time_tcb"].to_numpy()
            rel_yr = data_table["relative_time_year"].to_numpy()

            # Use the same orbital reference epoch for both missions so
            # that tau represents the same periastron passage in both fits.

            kepler_model = KeplerModel(
                epoch_astrometry=epoch_astrometry,
                ref_epoch=self.orbit_ref_epoch,
                verbose=False,
            )

            # Project the photocenter offsets onto the scan direction.

            delta_ra, delta_dec = kepler_model.calc_orbit(
                model_param, obs_time=obs_year
            )

            obs_pos_orbit = delta_ra * sin_scan_ang + delta_dec * cos_scan_ang

            # Optionally simulate measurement noise

            if add_noise:
                obs_pos_orbit = obs_pos_orbit + rng.normal(0.0, obs_err)

            # Recover the part of the orbital signal absorbed into
            # the RA/Dec offset, parallax, and proper motion.

            fit_param, fit_cov, _ = fit_5param(
                obs_pos=obs_pos_orbit,
                obs_err=obs_err,
                rel_yr=rel_yr,
                sin_scan_ang=sin_scan_ang,
                cos_scan_ang=cos_scan_ang,
                parallax_factor_al=parallax_factor_al,
            )

            # Propagate the fitted linear positions, so not the
            # Keplerian orbit, to the HGCA central epochs for RA and Dec.

            epoch_offset = hgca_epoch - epoch_astrometry.ref_epoch.tcb.jyear

            transform = np.eye(5)
            transform[0, 3] = epoch_offset[0]
            transform[1, 4] = epoch_offset[1]

            # Apply the same change of reference epoch to the covariance.
            # The fitted parallax and proper-motion slopes are unchanged.

            fit_param = transform @ fit_param
            fit_cov = transform @ fit_cov @ transform.T

            fit_results[mission] = (fit_param, fit_cov)

        self.hip_fit_param, self.hip_fit_cov = fit_results["hip"]
        self.gaia_fit_param, self.gaia_fit_cov = fit_results["gaia"]

        # The last two fit parameters are the mission proper motions
        # in (RA*, Dec) order, in mas/yr.

        self.pm_hip = self.hip_fit_param[3:5].copy()
        self.pm_gaia = self.gaia_fit_param[3:5].copy()

        # Divide the fitted position difference by the HG baseline.
        # RA and Dec each use their own baseline.

        self.pm_hg = (
            self.gaia_fit_param[:2] - self.hip_fit_param[:2]
        ) / self.hgca_baseline

        # Subtract the shared long-term proper motion from each mission's fit.

        self.dpm_hip_hg = self.pm_hip - self.pm_hg
        self.dpm_gaia_hg = self.pm_gaia - self.pm_hg
        self.dpm_hip_hg_amp = np.linalg.norm(self.dpm_hip_hg)
        self.dpm_gaia_hg_amp = np.linalg.norm(self.dpm_gaia_hg)

        # Keep the signed components in the order used by the joint chi-square.

        self.dpm_model = np.concatenate((self.dpm_hip_hg, self.dpm_gaia_hg))

        if self.verbose:
            print(
                "\nHipparcos orbital PM:"
                f"\n   RA  = {self.pm_hip[0]:.3f} mas/yr"
                f"\n   Dec = {self.pm_hip[1]:.3f} mas/yr"
            )

            print(
                "\nGaia orbital PM:"
                f"\n   RA  = {self.pm_gaia[0]:.3f} mas/yr"
                f"\n   Dec = {self.pm_gaia[1]:.3f} mas/yr"
            )

            print(
                "\nHipparcos-Gaia long-term PM:"
                f"\n   RA  = {self.pm_hg[0]:.3f} mas/yr"
                f"\n   Dec = {self.pm_hg[1]:.3f} mas/yr"
            )

            print(
                "\nHipparcos-HG PM anomaly:"
                f"\n   RA  = {self.dpm_hip_hg[0]:.3f} mas/yr"
                f"\n   Dec = {self.dpm_hip_hg[1]:.3f} mas/yr"
                f"\n   Amplitude = {self.dpm_hip_hg_amp:.3f} mas/yr"
            )

            print(
                "\nGaia-HG PM anomaly:"
                f"\n   RA  = {self.dpm_gaia_hg[0]:.4f} mas/yr"
                f"\n   Dec = {self.dpm_gaia_hg[1]:.4f} mas/yr"
                f"\n   Amplitude = {self.dpm_gaia_hg_amp:.4f} mas/yr"
            )

    @beartype
    def calc_chi2(self, model_param: dict) -> float:
        """
        Evaluate a photocenter orbit against the HGCA proper-motion anomalies.

        Parameters
        ----------
        model_param : dict
            Keplerian parameters passed to ``calc_pm_anomaly``.

        Returns
        -------
        float
            Joint chi-squared for the Hipparcos-HG and Gaia-HG anomalies.

        Notes
        -----
        Stores the individual and joint chi-squared values for the orbit
        and for a null model with zero anomaly. Delta chi-squared is
        defined as null minus orbit, so positive values favor the orbit.
        """

        verbose_check = self.verbose
        self.verbose = False
        self.calc_pm_anomaly(model_param, add_noise=False)
        self.verbose = verbose_check

        if self.verbose:
            print_section("Calculate HGCA chi-squared")

            print("Model parameters:")
            for param_name, param_value in model_param.items():
                print(f"   - {param_name} = {param_value:.2f}")

        hip = self.hipparcos_astrometry

        obs_joint, cov_joint = self.anomaly_observation(hip)
        obs_hip, obs_gaia = obs_joint[:2], obs_joint[2:]

        # Treat the three catalog proper motion estimates
        # as independent before differencing.
        # The shared HG term contributes +C_HG to both
        # anomaly covariances and to their cross-covariance.

        cov_hip, cov_gaia = cov_joint[:2, :2], cov_joint[2:, 2:]

        def chi2_values(
            obs: np.ndarray,
            model: np.ndarray,
            cov: np.ndarray,
        ) -> typing.Tuple[Real, Real, Real]:
            # Store the null and orbital residuals as separate columns.
            # The null model predicts zero proper-motion anomaly.
            residuals = np.column_stack((obs, obs - model))

            # Reuse one Cholesky factorization to solve C x = r for both
            # residual vectors, without explicitly inverting C.
            factor = cho_factor(cov, lower=True)
            solved = cho_solve(factor, residuals)

            # Take the dot product r.T @ (C^-1 @ r) for each column.
            chi2_null, chi2_orbit = np.sum(residuals * solved, axis=0)

            # A positive delta chi-squared means the orbit fits better.
            return chi2_null, chi2_orbit, chi2_null - chi2_orbit

        # Evaluate each mission's anomaly separately for diagnostics.
        hip_result = chi2_values(obs_hip, self.dpm_hip_hg, cov_hip)
        gaia_result = chi2_values(obs_gaia, self.dpm_gaia_hg, cov_gaia)

        # Evaluate both anomalies together, accounting for their covariance
        # from the shared HG proper motion. The joint chi-squared is not
        # the sum of the two individual values.
        joint_result = chi2_values(obs_joint, self.dpm_model, cov_joint)

        # Store the chi-squared for zero anomaly, the chi-squared for the
        # predicted orbital anomaly, and the improvement (null minus orbit).
        self.chi2_hip_null, self.chi2_hip_orbit, self.delta_chi2_hip = hip_result
        self.chi2_gaia_null, self.chi2_gaia_orbit, self.delta_chi2_gaia = gaia_result
        self.chi2_null, self.chi2_orbit, self.delta_chi2 = joint_result

        if self.verbose:

            for label, (chi2_null, chi2_orbit, delta_chi2) in (
                ("Hipparcos-HG anomaly", hip_result),
                ("Gaia-HG anomaly", gaia_result),
                ("Joint anomalies", joint_result),
            ):
                print(
                    f"\n{label}:"
                    f"\n   - Null-model chi2 = {chi2_null:.2f}"
                    f"\n   - Orbital-model chi2 = {chi2_orbit:.2f}"
                    f"\n   - Delta chi2 = {delta_chi2:.2f}"
                )

        return self.chi2_orbit

    @beartype
    def plot_orbit(
        self,
        model_param: dict,
        vector_years: float = 5.0,
        plot_file: str | None = None,
    ) -> Figure:
        """
        Plot the photocenter orbit, Hipparcos and Gaia model
        positions, and fitted orbital proper-motion vectors.

        Parameters
        ----------
        model_param : dict
            Keplerian orbital parameters.
        vector_years : float
            Time interval used to scale the proper-motion vectors (yr).
        plot_file : str, None
            Output filename. Show the plot if None.

        Returns
        -------
        Figure
            Matplotlib figure with the orbit and proper-motion vectors.
        """

        if not np.isfinite(vector_years) or vector_years <= 0.0:
            raise ValueError("'vector_years' must be positive and finite.")

        # Calculate the orbital contributions to the HGCA proper motions

        verbose_check = self.verbose
        self.verbose = False
        self.calc_pm_anomaly(model_param, add_noise=False)
        self.verbose = verbose_check

        if self.verbose:
            print_section("Plot Hipparcos-Gaia orbit")

            print("Model parameters:")
            for param_name, param_value in model_param.items():
                print(f"   - {param_name} = {param_value:.2f}")

        hip_time = self.hipparcos_astrometry.data_table["obs_time_tcb"].to_numpy()

        gaia_time = self.gaia_astrometry.data_table["obs_time_tcb"].to_numpy()

        # Use the Gaia reference epoch for the orbital phase parameter tau

        orbit_model = KeplerModel(
            epoch_astrometry=self.hipparcos_astrometry,
            ref_epoch=self.orbit_ref_epoch,
            verbose=False,
        )

        # Plot one complete photocenter orbit

        period_years = model_param["per"] / 365.25

        time_full = np.linspace(
            self.orbit_ref_epoch,
            self.orbit_ref_epoch + period_years,
            1000,
        )

        ra_full, dec_full = orbit_model.calc_orbit(
            model_param,
            obs_time=time_full,
        )

        # Orbital positions at the Hipparcos and Gaia observing epochs

        ra_hip, dec_hip = orbit_model.calc_orbit(
            model_param,
            obs_time=hip_time,
        )

        ra_gaia, dec_gaia = orbit_model.calc_orbit(
            model_param,
            obs_time=gaia_time,
        )

        # Fitted orbital positions at the coordinate-specific HGCA epochs

        hip_pos = self.hip_fit_param[:2]
        gaia_pos = self.gaia_fit_param[:2]

        # Create figure

        fig, ax = plt.subplots(figsize=(4, 4))

        ax.plot(
            ra_full,
            dec_full,
            color="0.65",
            lw=1.2,
            label="Photocenter orbit",
            zorder=1,
        )

        ax.scatter(
            ra_hip,
            dec_hip,
            s=12,
            color="cornflowerblue",
            alpha=0.6,
            label="Hipparcos model epochs",
            zorder=2,
        )

        ax.scatter(
            ra_gaia,
            dec_gaia,
            s=12,
            color="sandybrown",
            alpha=0.6,
            label="Gaia model epochs",
            zorder=2,
        )

        # Barycenter

        ax.scatter(
            0.0,
            0.0,
            marker="+",
            s=70,
            color="black",
            label="Barycenter",
            zorder=4,
        )

        # Fitted positions

        ax.plot(
            hip_pos[0],
            hip_pos[1],
            marker="s",
            ms=5,
            mew=1.2,
            ls="none",
            color="cornflowerblue",
            mec="dimgray",
            label="Hipparcos fitted position",
            zorder=5,
        )

        ax.plot(
            gaia_pos[0],
            gaia_pos[1],
            marker="s",
            ms=5,
            mew=1.2,
            ls="none",
            color="sandybrown",
            mec="dimgray",
            label="Gaia fitted position",
            zorder=5,
        )

        # Connect the fitted Hipparcos and Gaia positions

        ax.plot(
            [hip_pos[0], gaia_pos[0]],
            [hip_pos[1], gaia_pos[1]],
            ls="--",
            lw=1.0,
            color="0.5",
            alpha=0.7,
            zorder=3,
        )

        # Proper-motion arrows, scaled from mas/yr to mas

        def add_pm_arrow(position, pm, color, label, label_offset=(5, 4)):
            dx, dy = vector_years * pm
            x, y = position

            ax.quiver(
                x,
                y,
                dx,
                dy,
                angles="xy",
                scale_units="xy",
                scale=1,
                color=color,
                width=0.005,
                headwidth=4,
                headlength=5,
                headaxislength=4,
                zorder=3,
            )

            ax.annotate(
                label,
                xy=(x + dx, y + dy),
                xytext=label_offset,
                textcoords="offset points",
                ha="left" if label_offset[0] >= 0 else "right",
                va="center",
                color=color,
                fontsize=9,
                zorder=4,
            )

        add_pm_arrow(hip_pos, self.pm_hip, "cornflowerblue", r"$\mu_{\rm Hip}$")

        add_pm_arrow(gaia_pos, self.pm_gaia, "sandybrown", r"$\mu_{\rm Gaia}$")

        add_pm_arrow(
            hip_pos,
            self.pm_hg,
            "mediumseagreen",
            r"$\mu_{\rm HG}$",
            label_offset=(5, -6),
        )

        # Include the proper-motion arrow endpoints in the axis limits

        positions = np.array(
            [
                hip_pos,
                gaia_pos,
                hip_pos,
            ]
        )

        vectors = np.array(
            [
                self.pm_hip,
                self.pm_gaia,
                self.pm_hg,
            ]
        )

        endpoints = positions + vector_years * vectors

        all_points = np.vstack(
            [
                np.column_stack((ra_full, dec_full)),
                positions,
                endpoints,
            ]
        )

        padding = 0.1 * np.ptp(all_points, axis=0)

        ax.set_xlim(
            all_points[:, 0].max() + padding[0],
            all_points[:, 0].min() - padding[0],
        )

        ax.set_ylim(
            all_points[:, 1].min() - padding[1],
            all_points[:, 1].max() + padding[1],
        )

        ax.set_xlabel(r"$\Delta \alpha^*$ (mas)")
        ax.set_ylabel(r"$\Delta \delta$ (mas)")

        ax.set_aspect("equal", adjustable="box")

        ax.legend(
            loc="best",
            frameon=False,
            fontsize=8,
        )

        if self.verbose:
            print(f"\nOutput file: {plot_file}")

        if plot_file is None:
            plt.show()
        else:
            fig.savefig(plot_file)

        return fig
