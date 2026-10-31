"""
Scientific and Physics Simulation Engine for ACI.
Simulates Newtonian mechanics, projectile motion with aerodynamic drag,
harmonic oscillators, and ecological population dynamics using SciPy RK45 ODE solvers.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import scipy.integrate as integrate
from app.computation.validator import ComputationValidator
from app.computation.result_formatter import ComputationResult

class PhysicsSimulationEngine:
    """
    Executes numerical physical simulations using SciPy Runge-Kutta (RK45) integration.
    """

    @staticmethod
    def projectile_motion(
        initial_velocity: float = 25.0,
        launch_angle_deg: float = 45.0,
        initial_height: float = 0.0,
        gravity: float = 9.80665,
        drag_coefficient: float = 0.0, # 0.0 for vacuum, >0 for air drag
        mass: float = 1.0,
        **kwargs
    ) -> ComputationResult:
        """
        Simulates 2D ballistic projectile trajectory with optional aerodynamic drag.
        Equations of motion:
        m * dvx/dt = -0.5 * rho * Cd * A * v * vx
        m * dvy/dt = -m * g - 0.5 * rho * Cd * A * v * vy
        """
        v0 = max(0.1, float(initial_velocity))
        theta_rad = np.radians(float(launch_angle_deg))
        y0 = max(0.0, float(initial_height))
        g = float(gravity)
        m = max(0.01, float(mass))
        k_drag = max(0.0, float(drag_coefficient)) # drag factor: 0.5 * rho * Cd * A

        # Initial state vector: [x, y, vx, vy]
        vx0 = v0 * np.cos(theta_rad)
        vy0 = v0 * np.sin(theta_rad)
        state0 = [0.0, y0, vx0, vy0]

        def ode_system(t, state):
            x, y, vx, vy = state
            speed = np.sqrt(vx**2 + vy**2)
            drag_force = k_drag * speed
            ax = -(drag_force / m) * vx
            ay = -g - (drag_force / m) * vy
            return [vx, vy, ax, ay]

        # Event: Ground impact (y <= 0)
        def ground_hit(t, state):
            return state[1] # y = 0
        ground_hit.terminal = True
        ground_hit.direction = -1

        # Max simulation time budget
        t_span = (0.0, 120.0)
        sol = integrate.solve_ivp(
            ode_system,
            t_span,
            state0,
            events=ground_hit,
            method='RK45',
            max_step=0.05
        )

        impact_time = float(sol.t[-1])
        x_dist = float(sol.y[0, -1])
        y_max = float(np.max(sol.y[1]))
        vx_final = float(sol.y[2, -1])
        vy_final = float(sol.y[3, -1])
        final_speed = float(np.sqrt(vx_final**2 + vy_final**2))

        # Sample 10 points along trajectory for visual mapping
        idx_samples = np.linspace(0, len(sol.t)-1, 8, dtype=int)
        trajectory = [
            {"time_s": round(float(sol.t[i]), 2), "x_m": round(float(sol.y[0, i]), 2), "y_m": round(float(sol.y[1, i]), 2)}
            for i in idx_samples
        ]

        results = {
            "launch_velocity_mps": v0,
            "launch_angle_degrees": launch_angle_deg,
            "flight_time_seconds": round(impact_time, 2),
            "horizontal_range_meters": round(x_dist, 2),
            "maximum_height_meters": round(y_max, 2),
            "impact_speed_mps": round(final_speed, 2),
            "trajectory_samples": trajectory
        }

        assumptions = [
            f"Constant gravitational acceleration g = {g:.2f} m/s^2.",
            "Flat ground terrain at y = 0.",
            f"Aerodynamic drag model: {'Included (k=' + str(k_drag) + ')' if k_drag > 0 else 'Vacuum / Negligible drag'}."
        ]

        summary = (
            f"Ballistic Projectile Motion (v0={v0} m/s, angle={launch_angle_deg}°):\n"
            f"• Maximum Apogee Height: {y_max:,.2f} m\n"
            f"• Total Horizontal Range: {x_dist:,.2f} m\n"
            f"• Time of Flight: {impact_time:.2f} s\n"
            f"• Terminal Velocity on Impact: {final_speed:.2f} m/s"
        )

        return ComputationResult(
            computation_type="physics_simulation",
            method="Runge-Kutta (RK45) Ballistic Dynamics",
            modules_used=["scipy.integrate.solve_ivp", "numpy"],
            inputs={"initial_velocity": v0, "angle": launch_angle_deg, "drag": k_drag, "gravity": g},
            results=results,
            assumptions=assumptions,
            summary=summary
        )

    @staticmethod
    def harmonic_oscillator(
        mass: float = 1.0,
        spring_constant: float = 10.0,
        damping_coefficient: float = 0.5,
        initial_displacement: float = 1.0,
        initial_velocity: float = 0.0,
        duration_sec: float = 10.0,
        **kwargs
    ) -> ComputationResult:
        """
        Simulates a damped harmonic oscillator:
        m * d2x/dt2 + c * dx/dt + k * x = 0
        """
        m = max(1e-3, float(mass))
        k = max(1e-3, float(spring_constant))
        c = max(0.0, float(damping_coefficient))
        x0 = float(initial_displacement)
        v0 = float(initial_velocity)
        t_end = min(100.0, max(1.0, float(duration_sec)))

        # Natural frequency and damping ratio
        omega_0 = np.sqrt(k / m)
        zeta = c / (2 * np.sqrt(m * k)) # damping ratio

        def ode(t, state):
            x, v = state
            dxdt = v
            dvdt = -(c/m)*v - (k/m)*x
            return [dxdt, dvdt]

        t_eval = np.linspace(0, t_end, 200)
        sol = integrate.solve_ivp(ode, (0, t_end), [x0, v0], t_eval=t_eval, method='RK45')

        # Damping classification
        if zeta < 1.0 - 1e-4:
            damp_type = "Underdamped (oscillates with decaying amplitude)"
        elif abs(zeta - 1.0) <= 1e-4:
            damp_type = "Critically Damped (fastest return to equilibrium without oscillation)"
        else:
            damp_type = "Overdamped (slow return to equilibrium without oscillation)"

        results = {
            "natural_frequency_rad_s": round(float(omega_0), 3),
            "damping_ratio_zeta": round(float(zeta), 3),
            "damping_classification": damp_type,
            "final_displacement": round(float(sol.y[0, -1]), 4),
            "max_displacement_observed": round(float(np.max(np.abs(sol.y[0]))), 4)
        }

        summary = (
            f"Harmonic Oscillator Simulation ({damp_type}):\n"
            f"• Mass: {m} kg | Spring Constant k: {k} N/m | Damping c: {c} Ns/m\n"
            f"• Natural Frequency ω0: {omega_0:.2f} rad/s\n"
            f"• Damping Ratio ζ: {zeta:.3f}\n"
            f"• Final Position after {t_end}s: {sol.y[0, -1]:.4f} m"
        )

        return ComputationResult(
            computation_type="physics_simulation",
            method="Damped Harmonic Dynamics (RK45)",
            modules_used=["scipy.integrate.solve_ivp"],
            inputs={"mass": m, "spring_k": k, "damping_c": c, "initial_x": x0},
            results=results,
            summary=summary
        )

    def solve(self, **kwargs) -> ComputationResult:
        if "launch_angle_deg" in kwargs or "initial_velocity" in kwargs:
            return self.projectile_motion(**kwargs)
        elif "spring_constant" in kwargs or "damping_coefficient" in kwargs:
            return self.harmonic_oscillator(**kwargs)
        return self.projectile_motion(**kwargs)
