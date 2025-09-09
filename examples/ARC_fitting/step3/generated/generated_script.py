import jax
import jax.numpy as jnp
import diffrax
from diffrax import RESULTS

jax.config.update("jax_enable_x64", True)

@jax.jit
def scale_value(unscaled_val, min_val, max_val, is_logscale):
    lin_val = jnp.where(is_logscale, jnp.log10(unscaled_val), unscaled_val)
    scaled = 2.0 * (lin_val - min_val) / (max_val - min_val) - 1.0
    return scaled

@jax.jit
def unscale_value(val, min_val, max_val, is_logscale):
    lin_unscaled = ((val + 1.0) / 2.0) * (max_val - min_val) + min_val
    unscaled = jnp.where(is_logscale, 10.0**lin_unscaled, lin_unscaled)
    return unscaled

@jax.jit
def user_defined_system(t, y, other_args):
    trainable_variables = other_args["trainable_variables"]
    constants = other_args["constants"]
    dataset = constants["dataset"]
    t_eval = constants["t_eval"]
    fixed_parameters = constants["fixed_parameters"]
    min_val = constants["min_limits"]
    max_val = constants["max_limits"]
    is_logscale = constants["is_logscale"]

    # Unpack parameters in the order specified in user_input.xml
    # [A1, Ea1, h1, A2, Ea2, h2, m2, n2]
    A1, Ea1, h1, A2, Ea2, h2, m2, n2 = unscale_value(trainable_variables, min_val, max_val, is_logscale)
    kb = fixed_parameters['kb']

    c1 = y[0]
    c2 = y[1]
    T = y[2]

    dc1_dt = -A1 * jnp.exp(-Ea1 / (kb * T)) * c1
    dc2_dt = A2 * jnp.exp(-Ea2 / (kb * T)) * c2**n2 * (1.0 - c2)**m2
    dT_dt = jnp.abs(h1 * dc1_dt) + jnp.abs(h2 * dc2_dt)
    return jnp.array([dc1_dt, dc2_dt, dT_dt])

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

    # [A1, Ea1, h1, A2, Ea2, h2, m2, n2]
    min_val = constants["min_limits"]
    max_val = constants["max_limits"]
    is_logscale = constants["is_logscale"]
    A1, Ea1, h1, A2, Ea2, h2, m2, n2 = unscale_value(trainable_variables, min_val, max_val, is_logscale)
    kb = constants["fixed_parameters"]["kb"]

    Nts = solution_time.shape[0]

    def compute_heat_rate_pred(t, y):
        dc1_dt = -A1 * jnp.exp(-Ea1 / (kb * y[2])) * y[0]
        dc2_dt = A2 * jnp.exp(-Ea2 / (kb * y[2])) * y[1]**n2 * (1.0 - y[1])**m2
        return jnp.abs(h1 * dc1_dt) + jnp.abs(h2 * dc2_dt)

    heat_rate_pred = jax.vmap(compute_heat_rate_pred)(solution_time, solution)

    # Get the relevant targets from the dataset
    data_heat_rate = dataset[:, -1]
    data_T = dataset[:, 0]

    loss1 = jnp.sqrt(jnp.mean(jnp.square((jnp.log10(heat_rate_pred) - jnp.log10(data_heat_rate)) / jnp.log10(jnp.max(data_heat_rate)))))
    loss2 = jnp.mean(jnp.abs((data_T - solution[:, 2]) / jnp.max(jnp.abs(data_T))))
    T_final_sim = solution[-1, -1]
    T_final_data = data_T[-1]

    cond = jnp.logical_or(solution[-1, 0] > 0.02, jnp.logical_or(solution[-1, 1] < 0.98, jnp.abs(T_final_sim - T_final_data) > 50.0))
    loss3 = jnp.where(cond, 500.0, 0.0)

    loss_value = loss1 + loss2 + loss3
    loss = jnp.where(failed, constants["error_loss"], loss_value)
    return loss

def _write_problem_result(constants, trainable_variables):
    dataset = constants["dataset"]
    solution_time, solution, result = _integrate_system(constants, trainable_variables)

    # [A1, Ea1, h1, A2, Ea2, h2, m2, n2]
    min_val = constants["min_limits"]
    max_val = constants["max_limits"]
    is_logscale = constants["is_logscale"]
    A1, Ea1, h1, A2, Ea2, h2, m2, n2 = unscale_value(trainable_variables, min_val, max_val, is_logscale)
    kb = constants["fixed_parameters"]["kb"]

    Nts = solution_time.shape[0]
    T = solution[:, 2]
    writeout_array = jnp.zeros([Nts, 5])

    writeout_array = writeout_array.at[:, 0].set(solution_time)
    writeout_array = writeout_array.at[:, 1].set(dataset[:, 0])
    writeout_array = writeout_array.at[:, 2].set(dataset[:, 1])
    writeout_array = writeout_array.at[:, 3].set(T)

    def compute_heat_rate_pred(t, y):
        dc1_dt = -A1 * jnp.exp(-Ea1 / (kb * y[2])) * y[0]
        dc2_dt = A2 * jnp.exp(-Ea2 / (kb * y[2])) * y[1]**n2 * (1.0 - y[1])**m2
        return jnp.abs(h1 * dc1_dt) + jnp.abs(h2 * dc2_dt)

    heat_rate_pred = jax.vmap(compute_heat_rate_pred)(solution_time, solution)
    writeout_array = writeout_array.at[:, 4].set(heat_rate_pred)

    return writeout_array
