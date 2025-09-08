import jax
import jax.numpy as jnp
import diffrax
from diffrax import RESULTS

jax.config.update("jax_enable_x64", True)

@jax.jit
def unscale_value(val, min_val, max_val, is_logscale):
    lin_unscaled = ((val + 1.0) / 2.0) * (max_val - min_val) + min_val
    unscaled = jnp.where(is_logscale, 10.0**lin_unscaled, lin_unscaled)
    return unscaled

@jax.jit
def scale_value(unscaled_val, min_val, max_val, is_logscale):
    lin_val = jnp.where(is_logscale, jnp.log10(unscaled_val), unscaled_val)
    scaled = 2.0 * (lin_val - min_val) / (max_val - min_val) - 1.0
    return scaled

@jax.jit
def user_defined_system(t, y, other_args):
    # Unpack arguments and trainable variables in correct order:
    trainable_variables = other_args["trainable_variables"]
    constants = other_args["constants"]
    dataset = constants["dataset"]
    t_eval = constants["t_eval"]
    fixed_parameters = constants["fixed_parameters"]
    min_val = constants["min_limits"]
    max_val = constants["max_limits"]
    is_logscale = constants["is_logscale"]

    # Ordering: ['alpha', 'beta', 'gamma', 'cp', 'kp', 'de']
    alpha, beta, gamma, cp, kp, de = unscale_value(trainable_variables, min_val, max_val, is_logscale)

    # Only one fixed parameter (mp):
    mp = fixed_parameters['mp']

    # State ordering: ['xp', 'vp', 'h']
    xp = y[0]
    vp = y[1]
    h  = y[2]

    # Make JAX-compatible V and V_dot calculation
    V = 24.0 + 24.0 * jnp.sin(16.0 * jnp.pi * t)
    V_dot = 24.0 * 16.0 * jnp.pi * jnp.cos(16.0 * jnp.pi * t)

    dxp_dt = vp
    dvp_dt = (kp * (de * V - h) - cp * vp - kp * xp) / mp
    dh_dt = alpha * de * V_dot - beta * jnp.abs(V_dot) * jnp.abs(h) - gamma * V_dot * jnp.abs(h)

    return jnp.array([dxp_dt, dvp_dt, dh_dt])


@jax.jit
def _integrate_system(constants, trainable_variables):
    term = diffrax.ODETerm(user_defined_system)
    solver = diffrax.Kvaerno5()
    t_eval = constants["t_eval"]
    init_cond = constants["init_cond"]
    init_time = constants["init_time"]
    dataset = constants["dataset"]
    saveat = diffrax.SaveAt(ts=t_eval)
    other_args = {"constants": constants, "trainable_variables": trainable_variables}
    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0=init_time,
        t1=t_eval[-1],
        max_steps=10000,
        dt0=constants['init_timestep'],
        y0=init_cond,
        args=other_args,
        saveat=saveat,
        throw=False,
        stepsize_controller=diffrax.PIDController(rtol=constants['stepsize_rtol'], atol=constants['stepsize_atol']),
    )
    return sol.ts, sol.ys, sol.result

@jax.jit
def _compute_loss_problem(constants, trainable_variables):
    dataset = constants["dataset"]
    solution_time, solution, result = _integrate_system(constants, trainable_variables)
    failed = jnp.logical_or(result == RESULTS.max_steps_reached, result == RESULTS.singular)
    # exp_disp is first column of dataset, sim_disp is first state variable ["xp"]
    exp_disp = dataset[:, 0]
    sim_disp = solution[:, 0]
    scale_factor = jnp.max(jnp.abs(exp_disp))
    loss_value = jnp.sqrt(jnp.mean(jnp.square((exp_disp - sim_disp) / scale_factor)))
    loss = jnp.where(failed, constants["error_loss"], loss_value)
    return loss

def _write_problem_result(constants, trainable_variables):
    import numpy as np
    dataset = constants["dataset"]
    solution_time, solution, result = _integrate_system(constants, trainable_variables)

    # Unscale parameters in correct order
    min_val = constants["min_limits"]
    max_val = constants["max_limits"]
    is_logscale = constants["is_logscale"]
    fixed_parameters = constants["fixed_parameters"]
    alpha, beta, gamma, cp, kp, de = unscale_value(trainable_variables, min_val, max_val, is_logscale)
    mp = fixed_parameters['mp']
    xp = np.asarray(solution[:, 0])
    vp = np.asarray(solution[:, 1])
    h = np.asarray(solution[:, 2])

    def V_func(t):
        return 24.0 + 24.0 * np.sin(16.0 * np.pi * t)

    Nts = solution_time.shape[0]
    writeout_array = np.zeros([Nts, 6])
    V_applied = np.zeros(Nts)
    for i in range(Nts):
        V_applied[i] = V_func(solution_time[i])
    writeout_array[:, 0] = solution_time
    writeout_array[:, 1] = dataset[:, 0]
    writeout_array[:, 2] = xp
    writeout_array[:, 3] = h
    writeout_array[:, 4] = V_applied
    writeout_array[:, 5] = vp
    return writeout_array
