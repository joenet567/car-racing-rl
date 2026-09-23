"""Vehicle dynamics for car_racing: a kinematic bicycle wrapped in a friction circle.

The model is deliberately simple enough to run at tens of thousands of steps per
second (it is stepped by 8 RL workers in parallel) but rich enough that the
physical knobs in ``config.yaml`` behave the way a driver expects:

* power (``bhp``) sets top speed and high-speed acceleration,
* ``max_acceleration`` stands in for the off-the-line torque/traction limit,
* ``friction_coefficient`` and the aero coefficients set the cornering limit,
* downforce (negative ``lift_coefficient``) makes the car grip harder the faster
  it goes, which is what makes a fast sweeper different from a hairpin.

Per :mod:`car_racing` contract the step is nine stages:

1. steering actuator (rate limited road-wheel angle),
2. aerodynamics -> drag, downforce, normal load (clamped positive),
3. grip budget ``mu * N`` (the friction circle radius),
4. longitudinal demand (engine, brakes, rolling resistance, drag),
5. lateral demand from the kinematic bicycle,
6. friction circle (allocation selectable, see below),
7. yaw rate first-order lag toward the rate the tyres can sustain,
8. RK4 (or semi-implicit Euler) integration over ``substeps``, with the lagged
   yaw rate clamped back inside the friction circle after every substep,
9. heading wrap.

Three things are easy to get wrong and are called out in the code below:
drag and rolling resistance sit **outside** the friction circle (they are not
tyre-generated, so they cannot use up grip); the normal load is clamped to a
positive floor so a positive lift coefficient at 300 km/h cannot invert grip;
and the yaw lag is a *delay*, not a source of grip.  Left alone, the lag keeps
``v * yaw_rate`` at its old value for ~``yaw_time_constant`` after the
allocation has already handed the brakes (or the throttle) their share of the
circle, so the car briefly gets both: braking in a limit corner measured
19-27 % outside the circle, flooring it while unwinding the wheel on corner
exit ~27 %.  That was farmable: pulsing the brake at the policy's 30 Hz in a
limit corner turned the car 42 % further (17.8 vs 12.5 deg in 2 s) for the same
speed loss.  So after every substep ``|v * yaw_rate|`` is clamped to
``sqrt(grip^2 - F_tyre_long^2) / m`` (see :meth:`Car._cap_yaw`); a smooth
driver barely notices (pure-pursuit lap times move < 0.01 s).

Nothing non-finite may escape :meth:`Car.step` for any finite input; the final
guard restores the previous state rather than letting a NaN reach the policy.

How the friction circle shares grip is selectable (``sim.grip_allocation``).
Numbers below are measured on the shipped car, full brake from 50 m/s:

* ``"proportional"`` (the config default) scales the combined
  (longitudinal, lateral) demand vector back onto the circle when it overshoots,
  so the delivered force keeps the *direction* of the demand.  Throttle or brake
  mid-corner therefore steals lateral force directly and the car runs wide -
  power-on understeer, and trail-braking that costs turn-in grip.  Braking with
  the wheel turned past the limit still gets its share along the demand
  direction: tyre braking 42 % of grip at steer 0.10, 4 % at full lock (where
  the lateral demand is ~40x the grip); 50 -> 20 m/s takes 2.5 s straight,
  3.6 s at steer 0.10, 17 s at full lock.
* ``"lateral_priority"`` serves lateral demand first and gives longitudinal
  whatever is left.  At the limit the throttle simply stops doing anything
  ("will not accelerate out of the corner"), and so do the **brakes**: steering
  even slightly past the grip limit at speed leaves NO tyre braking force at
  all, only drag and rolling resistance (50 -> 20 m/s: 2.5 s straight, 22 s at
  steer 0.05, ~58 s at steer >= 0.25).  The grip-limit steer is only ~0.04 of
  full lock at 40 m/s, so a little steering noise at speed is enough to lose
  the brakes.  This mode is *not* the forgiving one; it is kept for comparison
  and as the constructor's backwards-compatible default.

Either way, a car carrying too much speed for its steering angle runs wide at
the grip-limited radius ``m*v^2 / (mu*N)``.  The model is kinematic and has no
tyre scrub - the lateral force stays perpendicular to the heading - so a car
past the limit does **not** shed speed by sliding; only drag, rolling
resistance and whatever brake force the allocation leaves slow it down.  The
:class:`Car` constructor's own default is ``"lateral_priority"``;
:meth:`Car.from_config` uses the config value.

Telemetry note: ``lat_g`` is the car's *actual* lateral acceleration
``v * yaw_rate / g`` (positive = turning left/CCW, same sign as ``yaw_rate``);
the tyre's target lateral force is ``lateral_force`` and ``lat_g_target``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from dataclasses import replace as _dataclass_replace
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..config import BHP_TO_WATT, G

__all__ = ["CarParams", "CarState", "Car"]

_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0

# Steering is clamped below 80 deg internally: tan(delta) is the yaw gain and it
# runs away to infinity at 90 deg.  No real car steers anywhere near this.
_MAX_DELTA_RAD = 1.40

# Normal load floor, as a fraction of the static weight.  A strongly positive Cl
# (a lifting body) at max speed would otherwise drive N negative and flip the
# sign of the whole grip budget.
_N_FLOOR_FRAC = 1e-3

# Below this speed the brakes and rolling resistance are tapered out.  Both
# forces oppose motion, so applying them at a standstill would drive the car
# backwards; the taper also keeps the RK4 stages well behaved around v = 0.
_V_STOP = 0.5


def _finite(value: Any, fallback: float = 0.0) -> float:
    """``float(value)`` unless it is NaN/inf/garbage, in which case ``fallback``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return fallback
    return out if math.isfinite(out) else fallback


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp a *finite* float (sanitise with :func:`_finite` first)."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def _aero(
    params: "CarParams", speed: float
) -> Tuple[float, float, float, float, float]:
    """Aerodynamic and load state at ``speed``.

    Single source of truth for stages 2 and 3 so the public helpers on
    :class:`CarParams` and the hot path in :meth:`Car._solve` cannot drift apart.

    Returns ``(dynamic_pressure_term, drag, downforce, normal_force, grip)``
    where ``dynamic_pressure_term`` is ``0.5 * rho * A * v^2`` (so
    ``drag = Cd * q`` and ``downforce = -Cl * q``).
    """
    mass = max(params.mass, 1e-6)
    v = _clamp(max(speed, 0.0), 0.0, max(params.max_speed, 0.0))
    q = 0.5 * max(params.air_density, 0.0) * max(params.frontal_area, 0.0) * v * v
    drag = max(params.drag_coefficient, 0.0) * q
    downforce = -params.lift_coefficient * q  # negative Cl == downforce
    normal = mass * G + downforce
    floor = _N_FLOOR_FRAC * mass * G
    if not normal > floor:  # also catches NaN
        normal = floor
    grip = max(params.friction_coefficient, 0.0) * normal
    return q, drag, downforce, normal, grip


@dataclass
class CarParams:
    """Physical parameters of the car.

    Defaults mirror ``car_racing/config.yaml`` so a partially specified dict
    still produces a drivable car; :meth:`from_config` is the normal entry point.
    """

    mass: float = 1150.0
    bhp: float = 400.0
    max_acceleration: float = 10.0
    drag_coefficient: float = 0.34
    lift_coefficient: float = -0.60
    friction_coefficient: float = 1.10
    frontal_area: float = 1.90
    air_density: float = 1.225
    wheelbase: float = 2.60
    max_steer_angle_deg: float = 28.0
    steer_rate_deg_s: float = 360.0
    max_brake_decel: float = 22.0
    rolling_resistance: float = 0.014
    drivetrain_efficiency: float = 0.90
    max_speed: float = 110.0
    yaw_time_constant: float = 0.12

    # ---------------------------------------------------------------- build
    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "CarParams":
        """Build from the full config dict, or from just its ``car`` sub-dict."""
        if not isinstance(cfg, dict):
            raise TypeError(f"CarParams.from_config expects a dict, got {type(cfg)!r}")
        car = cfg.get("car", cfg)
        if not isinstance(car, dict):
            raise TypeError("cfg['car'] must be a mapping of parameter -> number")
        names = {f.name for f in fields(cls)}
        kwargs: Dict[str, float] = {}
        for key, value in car.items():
            if key in names:
                try:
                    kwargs[key] = float(value)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"car.{key} must be a number, got {value!r}"
                    ) from None
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, float]:
        """Plain ``{name: float}`` dict (goes into ``info['params']``)."""
        return {k: float(v) for k, v in asdict(self).items()}

    def replace(self, **kw: float) -> "CarParams":
        """Copy with some fields replaced (used by domain randomisation)."""
        return _dataclass_replace(self, **kw)

    # ----------------------------------------------------------- properties
    @property
    def power_watts(self) -> float:
        """Crank power in watts."""
        return self.bhp * BHP_TO_WATT

    @property
    def max_steer_rad(self) -> float:
        """Road-wheel angle at full lock, radians."""
        return self.max_steer_angle_deg * _DEG2RAD

    # -------------------------------------------------------------- helpers
    # Cheap read-only queries used by the env/viz for sanity limits.
    def drag_at(self, speed: float) -> float:
        """Aerodynamic drag force (N) at ``speed`` m/s."""
        return _aero(self, speed)[1]

    def downforce_at(self, speed: float) -> float:
        """Downforce (N, positive downwards) at ``speed`` m/s."""
        return _aero(self, speed)[2]

    def normal_force_at(self, speed: float) -> float:
        """Total vertical tyre load (N) at ``speed`` m/s."""
        return _aero(self, speed)[3]

    def grip_at(self, speed: float) -> float:
        """Friction circle radius ``mu * N`` (N) at ``speed`` m/s."""
        return _aero(self, speed)[4]

    def max_lateral_accel_at(self, speed: float) -> float:
        """Peak lateral acceleration (m/s^2) available at ``speed`` m/s."""
        return _aero(self, speed)[4] / max(self.mass, 1e-6)


@dataclass
class CarState:
    """Rigid-body state of the car in world coordinates."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0  # radians, 0 = +x axis, CCW positive
    speed: float = 0.0  # m/s along heading (>= 0; reverse is not modelled)
    yaw_rate: float = 0.0  # rad/s, CCW positive

    def as_array(self) -> np.ndarray:
        """``[x, y, heading, speed, yaw_rate]`` as float64."""
        return np.array(
            [self.x, self.y, self.heading, self.speed, self.yaw_rate],
            dtype=np.float64,
        )

    def copy(self) -> "CarState":
        """An independent snapshot."""
        return CarState(self.x, self.y, self.heading, self.speed, self.yaw_rate)


class Car:
    """Stateful car simulator.

    ``step()`` advances the state by ``dt`` using ``substeps`` integration
    substeps.  The state object returned is the car's **live** state; call
    :meth:`CarState.copy` if a snapshot is needed.
    """

    def __init__(
        self,
        params: CarParams,
        state: Optional[CarState] = None,
        dt: float = 1.0 / 60.0,
        substeps: int = 2,
        integrator: str = "rk4",
        v_eps: float = 1.0,
        grip_allocation: str = "lateral_priority",
    ) -> None:
        """
        Args:
            params: physical parameters.
            state: initial state (copied); a fresh :class:`CarState` if None.
            dt: default control timestep in seconds.
            substeps: physics substeps per :meth:`step` call.
            integrator: ``"rk4"`` or ``"euler"`` (semi-implicit).
            v_eps: speed floor (m/s) used for ``P/v`` and for the yaw-rate
                conversion, so a standing start stays finite.
            grip_allocation: ``"lateral_priority"`` (contract default: lateral
                demand is served first, longitudinal gets what is left, so
                steering past the limit leaves no braking at all) or
                ``"proportional"`` (the combined demand vector is scaled onto
                the circle, so throttle or brake steals lateral force directly;
                what ``config.yaml`` ships).
        """
        self.p = params
        self._state = state.copy() if state is not None else CarState()
        self.dt = max(_finite(dt, 1.0 / 60.0), 0.0)
        self.substeps = max(1, int(substeps))
        self.integrator = str(integrator).lower().strip()
        if self.integrator not in ("rk4", "euler"):
            raise ValueError(f"integrator must be 'rk4' or 'euler', got {integrator!r}")
        self.v_eps = max(_finite(v_eps, 1.0), 1e-3)
        if grip_allocation not in ("lateral_priority", "proportional"):
            raise ValueError(
                "grip_allocation must be 'lateral_priority' or 'proportional'"
            )
        self.grip_allocation = grip_allocation

        self.steer_angle = 0.0  # current road-wheel angle, rad
        self.time = 0.0  # seconds of simulated time since reset
        self.numeric_fallbacks = 0  # times the isfinite guard had to fire

        self._cache_params()
        self._state.speed = _clamp(_finite(self._state.speed), 0.0, self._vmax)
        self._telemetry: Dict[str, Any] = {}
        self._update_telemetry(0.0, 0.0, 0.0, False)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "Car":
        """Build from the full config dict (reads ``cfg['car']`` and ``cfg['sim']``)."""
        params = CarParams.from_config(cfg)
        sim = cfg.get("sim", {}) if isinstance(cfg, dict) else {}
        if not isinstance(sim, dict):
            sim = {}
        return cls(
            params,
            dt=_finite(sim.get("dt", 1.0 / 60.0), 1.0 / 60.0),
            substeps=int(sim.get("substeps", 2) or 1),
            integrator=str(sim.get("integrator", "rk4")),
            grip_allocation=str(sim.get("grip_allocation", "lateral_priority")),
        )

    def _cache_params(self) -> None:
        """Pre-compute the derived constants used on the hot path."""
        p = self.p
        self._mass = max(_finite(p.mass, 1.0), 1e-6)
        self._vmax = max(_finite(p.max_speed, 110.0), 0.0)
        self._power_eta = max(p.power_watts * p.drivetrain_efficiency, 0.0)
        self._accel_cap = self._mass * max(_finite(p.max_acceleration), 0.0)
        self._brake_cap = self._mass * max(_finite(p.max_brake_decel), 0.0)
        self._wheelbase = max(_finite(p.wheelbase, 2.6), 1e-3)
        self._max_steer = _clamp(abs(_finite(p.max_steer_angle_deg) * _DEG2RAD),
                                 0.0, _MAX_DELTA_RAD)
        self._steer_rate = max(_finite(p.steer_rate_deg_s) * _DEG2RAD, 0.0)
        self._tau = max(_finite(p.yaw_time_constant, 0.12), 1e-4)
        self._c_rr = max(_finite(p.rolling_resistance), 0.0)

    def set_params(self, params: CarParams) -> None:
        """Hot-swap the physics parameters, keeping the current state."""
        self.p = params
        self._cache_params()
        self.steer_angle = _clamp(self.steer_angle, -self._max_steer, self._max_steer)
        self._state.speed = _clamp(_finite(self._state.speed), 0.0, self._vmax)

    def reset(
        self,
        x: float = 0.0,
        y: float = 0.0,
        heading: float = 0.0,
        speed: float = 0.0,
    ) -> CarState:
        """Teleport the car to a pose and zero its rates."""
        st = self._state
        st.x = _finite(x)
        st.y = _finite(y)
        st.heading = _wrap_pi(_finite(heading))
        st.speed = _clamp(_finite(speed), 0.0, self._vmax)
        st.yaw_rate = 0.0
        self.steer_angle = 0.0
        self.time = 0.0
        self._update_telemetry(0.0, 0.0, 0.0, False)
        return st

    # ------------------------------------------------------------- properties
    @property
    def state(self) -> CarState:
        """The live state object (mutated in place by :meth:`step`)."""
        return self._state

    @property
    def params(self) -> CarParams:
        """The parameters currently in effect."""
        return self.p

    @property
    def telemetry(self) -> Dict[str, Any]:
        """Per-step diagnostics (a fresh dict each access, safe to store)."""
        return dict(self._telemetry)

    # ------------------------------------------------------------------ model
    def _solve(
        self, speed: float, delta: float, throttle: float, brake: float
    ) -> Tuple[float, ...]:
        """Stages 2-7 at one operating point.

        Returns
            ``(accel, omega_max, f_engine, f_engine_applied, f_brake, f_roll,
            f_drag, downforce, normal, grip, f_lat, f_tyre_long, f_lat_demand,
            f_long_demand, budget, power_w, slipping)``
        """
        p = self.p
        m = self._mass
        v = _clamp(max(speed, 0.0), 0.0, self._vmax)

        # --- 2/3. aero + normal load + grip budget -------------------------
        _q, f_drag, downforce, normal, grip = _aero(p, v)

        # --- 4. longitudinal demand ---------------------------------------
        # P/v explodes off the line, so the engine is also torque-capped.
        f_engine = throttle * min(self._power_eta / max(v, self.v_eps), self._accel_cap)
        # Brakes and rolling resistance oppose motion; taper them out at rest so
        # they can never push the car backwards.
        motion = v / _V_STOP if v < _V_STOP else 1.0
        f_brake = brake * self._brake_cap * motion
        f_roll = self._c_rr * normal * motion

        # --- 5. lateral demand (kinematic bicycle) ------------------------
        omega_des = v * math.tan(delta) / self._wheelbase
        f_lat_demand = m * v * omega_des
        f_long_demand = f_engine - f_brake

        # --- 6. friction circle -------------------------------------------
        # Only tyre forces are budgeted: drag and rolling resistance are applied
        # afterwards, outside the circle.
        if self.grip_allocation == "proportional":
            mag = math.hypot(f_lat_demand, f_long_demand)
            if mag > grip and mag > 0.0:
                scale = grip / mag
                f_lat = f_lat_demand * scale
                f_tyre_long = f_long_demand * scale
                slipping = True
            else:
                f_lat = f_lat_demand
                f_tyre_long = f_long_demand
                slipping = False
            budget = math.sqrt(max(grip * grip - f_lat * f_lat, 0.0))
        else:
            # Lateral priority: a car that cannot turn leaves the track, a car
            # that cannot accelerate merely goes slower.  The flip side: with
            # lateral saturated the budget is zero, so the *brakes* get nothing
            # either (see the module docstring for measured numbers).
            f_lat = _clamp(f_lat_demand, -grip, grip)
            slipping = f_lat != f_lat_demand
            budget = math.sqrt(max(grip * grip - f_lat * f_lat, 0.0))
            f_tyre_long = _clamp(f_long_demand, -budget, budget)
            slipping = slipping or (f_tyre_long != f_long_demand)

        # How much of the *engine's* share survived the circle (for power out).
        if abs(f_long_demand) > 1e-9:
            share = _clamp(f_tyre_long / f_long_demand, 0.0, 1.0)
        else:
            share = 1.0
        f_engine_applied = f_engine * share
        power_w = f_engine_applied * v

        # --- 8a. longitudinal acceleration --------------------------------
        accel = (f_tyre_long - f_drag - f_roll) / m

        # --- 7. yaw rate the tyres can actually sustain --------------------
        omega_max = f_lat / (m * max(v, self.v_eps))

        return (
            accel,
            omega_max,
            f_engine,
            f_engine_applied,
            f_brake,
            f_roll,
            f_drag,
            downforce,
            normal,
            grip,
            f_lat,
            f_tyre_long,
            f_lat_demand,
            f_long_demand,
            budget,
            power_w,
            slipping,
        )

    def _derivs(
        self,
        st: Tuple[float, float, float, float, float],
        delta: float,
        throttle: float,
        brake: float,
        tau: float,
        res: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[Tuple[float, float, float, float, float], bool]:
        """State derivative ``[x', y', h', v', r']`` plus the slip flag.

        ``res`` is an already computed ``_solve`` at this state's speed with
        these controls (``_solve`` does not depend on pose or yaw rate), which
        spares the RK4 ``k1`` stage a duplicate solve.
        """
        _x, _y, heading, v, r = st
        if res is None:
            res = self._solve(v, delta, throttle, brake)
        accel = res[0]
        omega_max = res[1]
        slipping = bool(res[-1])
        v_eff = _clamp(max(v, 0.0), 0.0, self._vmax)
        return (
            v_eff * math.cos(heading),
            v_eff * math.sin(heading),
            r,
            accel,
            (omega_max - r) / tau,  # first-order yaw lag
        ), slipping

    def _cap_yaw(
        self, v: float, r: float, delta: float, throttle: float, brake: float
    ) -> Tuple[float, bool, Tuple[float, ...]]:
        """Clamp a lagged yaw rate back inside the friction circle.

        The first-order lag delays how fast yaw *builds*, but it must not keep
        delivering lateral acceleration the tyres no longer have: once the
        allocation has given the brakes/throttle ``F_tyre_long``, the lateral
        room left is ``sqrt(grip^2 - F_tyre_long^2)``, and ``v * r`` may not
        exceed that divided by the mass.  Evaluated at the post-substep speed
        with this step's controls, i.e. exactly the operating point the next
        substep (and the telemetry) will see.  ``max(v, v_eps)`` keeps the
        division finite; at standstill the bound is loose and the lag itself
        (``omega_max == 0`` there) decays the yaw rate to zero.

        Returns ``(clamped_r, clamp_bit, res)`` where ``res`` is the
        ``_solve`` it used, handed on so the next substep's ``k1`` and the
        telemetry reuse it instead of solving the same point again (without
        the reuse the cap costs ~+20 % per step, with it ~+5 %).  NaN passes
        through untouched so the isfinite guard in :meth:`step` still sees it.
        """
        res = self._solve(v, delta, throttle, brake)
        grip = res[9]
        f_long = res[11]
        room = math.sqrt(max(grip * grip - f_long * f_long, 0.0))
        r_cap = room / (self._mass * max(v, self.v_eps))
        if r > r_cap:
            return r_cap, True, res
        if r < -r_cap:
            return -r_cap, True, res
        return r, False, res

    # -------------------------------------------------------------------- run
    def step(
        self,
        throttle: float,
        brake: float,
        steer: float,
        dt: Optional[float] = None,
    ) -> CarState:
        """Advance the simulation one control tick.

        Args:
            throttle: 0..1 (clipped).
            brake: 0..1 (clipped).
            steer: -1..1 fraction of full lock, positive = left/CCW (clipped).
            dt: timestep in seconds; ``None`` uses ``self.dt``.

        Returns:
            The car's live :class:`CarState`.
        """
        throttle = _clamp(_finite(throttle), 0.0, 1.0)
        brake = _clamp(_finite(brake), 0.0, 1.0)
        steer = _clamp(_finite(steer), -1.0, 1.0)
        dt = self.dt if dt is None else _finite(dt, self.dt)
        dt = _clamp(dt, 0.0, 1.0)  # a 1 s control tick is already absurd

        # --- 1. steering actuator (rate limited) ---------------------------
        target = steer * self._max_steer
        travel = self._steer_rate * dt
        delta = self.steer_angle
        if target > delta + travel:
            delta += travel
        elif target < delta - travel:
            delta -= travel
        else:
            delta = target
        delta = _clamp(delta, -self._max_steer, self._max_steer)
        self.steer_angle = delta

        st0 = (
            self._state.x,
            self._state.y,
            self._state.heading,
            self._state.speed,
            self._state.yaw_rate,
        )
        st = st0
        h = dt / self.substeps
        # The explicit yaw lag is only stable for h/tau below ~2.8 (RK4) and 2
        # (Euler); a user is free to set an absurdly small time constant, so
        # floor tau at h/2 for RK4 and at h for Euler (h/tau <= 1 there keeps
        # the relaxation monotone instead of ringing on the stability edge).
        tau = max(self._tau, 0.5 * h if self.integrator == "rk4" else h)
        slipping = False
        # _solve at the current state's speed, carried from each substep's yaw
        # cap into the next substep and finally into the telemetry.
        res: Optional[Tuple[float, ...]] = None

        if self.integrator == "rk4":
            for _ in range(self.substeps):
                st, slip, res = self._rk4(st, h, delta, throttle, brake, tau, res)
                slipping = slipping or slip
        else:
            for _ in range(self.substeps):
                st, slip, res = self._euler(st, h, delta, throttle, brake, tau, res)
                slipping = slipping or slip

        # --- numerical safety net: never let NaN/inf escape ----------------
        # The scalar pre-check is the fast path: packing a 5-tuple into a numpy
        # array costs more than the entire RK4 substep loop, and this runs on
        # every step of every worker.  The np.isfinite guard still decides.
        x, y, heading, v, r = st
        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(heading)
            and math.isfinite(v)
            and math.isfinite(r)
        ):
            if not np.all(np.isfinite(np.array(st, dtype=np.float64))):
                st = st0
                res = None  # it described the discarded state
                self.numeric_fallbacks += 1
            x, y, heading, v, r = st
        self._state.x = x
        self._state.y = y
        self._state.heading = _wrap_pi(heading)  # 9. heading wrap
        self._state.speed = _clamp(v, 0.0, self._vmax)
        self._state.yaw_rate = r
        self.time += dt

        self._update_telemetry(throttle, brake, steer, slipping, res)
        return self._state

    def _rk4(
        self,
        st: Tuple[float, float, float, float, float],
        h: float,
        delta: float,
        throttle: float,
        brake: float,
        tau: float,
        res0: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[Tuple[float, float, float, float, float], bool, Tuple[float, ...]]:
        """One classical RK4 substep.

        ``res0`` is ``_solve`` at ``st`` (or None); returns
        ``(state, slipping, _solve at the new state)``.
        """
        k1, s1 = self._derivs(st, delta, throttle, brake, tau, res=res0)
        k2, s2 = self._derivs(_axpy(st, k1, 0.5 * h), delta, throttle, brake, tau)
        k3, s3 = self._derivs(_axpy(st, k2, 0.5 * h), delta, throttle, brake, tau)
        k4, s4 = self._derivs(_axpy(st, k3, h), delta, throttle, brake, tau)
        out = tuple(
            st[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            for i in range(5)
        )
        # Clamp inside the substep loop so a violent decel cannot carry a
        # negative speed (and a wrong-signed drag) into the next substep.
        v_new = _clamp(out[3], 0.0, self._vmax)
        # ...and the yaw lag cannot carry more lateral g than the circle allows.
        r_new, capped, res = self._cap_yaw(v_new, out[4], delta, throttle, brake)
        out = (out[0], out[1], out[2], v_new, r_new)
        return out, (s1 or s2 or s3 or s4 or capped), res

    def _euler(
        self,
        st: Tuple[float, float, float, float, float],
        h: float,
        delta: float,
        throttle: float,
        brake: float,
        tau: float,
        res0: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[Tuple[float, float, float, float, float], bool, Tuple[float, ...]]:
        """One semi-implicit (symplectic) Euler substep: rates first, then pose.

        ``res0``/return value as in :meth:`_rk4`.
        """
        x, y, heading, v, r = st
        k, slip = self._derivs(st, delta, throttle, brake, tau, res=res0)
        v_new = _clamp(v + h * k[3], 0.0, self._vmax)
        # Rates first: cap the new yaw rate before the pose integrates with it.
        r_new, capped, res = self._cap_yaw(v_new, r + h * k[4], delta, throttle, brake)
        slip = slip or capped
        h_new = heading + h * r_new
        x_new = x + h * v_new * math.cos(h_new)
        y_new = y + h * v_new * math.sin(h_new)
        return (x_new, y_new, h_new, v_new, r_new), slip, res

    # ------------------------------------------------------------- telemetry
    def _update_telemetry(
        self,
        throttle: float,
        brake: float,
        steer: float,
        slipping: bool,
        res: Optional[Tuple[float, ...]] = None,
    ) -> None:
        """Recompute the telemetry dict at the current (post-step) state.

        ``res`` may be a ``_solve`` already made at exactly this speed and
        these controls (the last substep's yaw cap); otherwise it is computed.
        """
        st = self._state
        m = self._mass
        if res is None:
            res = self._solve(st.speed, self.steer_angle, throttle, brake)
        (
            accel,
            _omega_max,
            f_engine,
            f_engine_applied,
            f_brake,
            f_roll,
            f_drag,
            downforce,
            normal,
            grip,
            f_lat,
            f_tyre_long,
            f_lat_demand,
            f_long_demand,
            budget,
            power_w,
            slip_now,
        ) = res

        demand = math.hypot(f_lat_demand, f_long_demand)
        usage = min(demand / max(grip, 1e-9), 1e6)
        long_force = f_tyre_long - f_drag - f_roll  # == m * accel
        weight = m * G
        # What the car is actually doing, not what the tyre is aiming for: the
        # yaw lag means v * r trails f_lat / m by ~tau after any input change,
        # and the g-g plot must show the real path curvature.
        lat_accel = st.speed * st.yaw_rate

        tel = {
            # pose / rates
            "speed": st.speed,
            "speed_kmh": st.speed * 3.6,
            "heading_deg": st.heading * _RAD2DEG,
            "yaw_rate_deg_s": st.yaw_rate * _RAD2DEG,
            "steer_angle_deg": self.steer_angle * _RAD2DEG,
            # inputs actually applied
            "throttle": throttle,
            "brake": brake,
            "steer": steer,
            # forces (N)
            "engine_force": f_engine,
            "drag_force": f_drag,
            "downforce": downforce,
            "normal_force": normal,
            "rolling_force": f_roll,
            "brake_force": f_brake,
            "lateral_force": f_lat,
            "longitudinal_force": long_force,
            # grip
            "grip_limit": grip,
            "grip_usage": usage,
            "long_g": accel / G,  # includes drag + rolling (outside the circle)
            "lat_g": lat_accel / G,  # actual v * r / g, + = left/CCW
            "lat_g_target": f_lat / weight,  # tyre's target, before the yaw lag
            # power
            "power_w": power_w,
            "power_bhp": power_w / BHP_TO_WATT,
            # extras (beyond the contract, handy for tuning/plots)
            "engine_force_applied": f_engine_applied,
            "tyre_long_force": f_tyre_long,
            "lateral_force_demand": f_lat_demand,
            "longitudinal_force_demand": f_long_demand,
            "long_force_budget": budget,
            "grip_limit_g": grip / weight,
            "yaw_rate": st.yaw_rate,
            "sim_time": self.time,
        }
        # Nothing non-finite may reach the renderer or a logger either.
        for key, value in tel.items():
            if not math.isfinite(value):
                tel[key] = 0.0
        tel["slipping"] = bool(slipping or slip_now)
        self._telemetry = tel

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        st = self._state
        return (
            f"Car(x={st.x:.1f}, y={st.y:.1f}, heading={st.heading * _RAD2DEG:.1f}deg, "
            f"speed={st.speed:.1f}m/s, yaw_rate={st.yaw_rate:.2f}rad/s)"
        )


def _axpy(
    st: Tuple[float, float, float, float, float],
    d: Tuple[float, float, float, float, float],
    h: float,
) -> Tuple[float, float, float, float, float]:
    """``st + h * d`` for the 5-element state tuple."""
    return (
        st[0] + h * d[0],
        st[1] + h * d[1],
        st[2] + h * d[2],
        st[3] + h * d[3],
        st[4] + h * d[4],
    )


def _wrap_pi(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    if not math.isfinite(angle):
        return 0.0
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
