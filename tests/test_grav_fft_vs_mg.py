# tests/test_gravity_fft_vs_mg.py

import numpy as np
import jax
import jax.numpy as jnp

import diffhydro as dh
from diffhydro.physics.gravity import MGSelfGravityForce, FFTSelfGravityForce  # :contentReference[oaicite:12]{index=12}
from diffhydro.prob_gen.blobs import make_gaussian_blob_rho  # :contentReference[oaicite:13]{index=13}


def _accelerations_from_update(eq, U0, U1, dt):
    """Return vector acceleration field (3, nx, ny, nz) from Δmomentum."""
    rho = np.asarray(U0[eq.mass_ids])
    dU = np.asarray(U1 - U0)
    mom = dU[eq.vel_ids]  # momentum components in conservative vector
    return mom / (rho * dt)


def test_fft_selfgravity_uses_physical_cell_spacing():
    n = 16
    eq = dh.equationmanager.EquationManager()
    eq.mesh_shape = [n, n, 1]

    x = jnp.arange(n, dtype=jnp.float32)[:, None, None]
    rho = 1.0 + 0.1 * jnp.cos(2.0 * jnp.pi * x / n)
    rho = jnp.broadcast_to(rho, (n, n, 1))
    W = jnp.stack([rho, jnp.zeros_like(rho), jnp.zeros_like(rho),
                   jnp.zeros_like(rho), jnp.ones_like(rho)])
    U = eq.get_conservatives_from_primitives(W)

    coarse = FFTSelfGravityForce(eq, dx=1.0)
    fine = FFTSelfGravityForce(eq, dx=0.5)
    dt = 1e-3
    U_coarse, _ = coarse.force(0, U, {}, dt)
    U_fine, _ = fine.force(0, U, {}, dt)
    a_coarse = _accelerations_from_update(eq, U, U_coarse, dt)
    a_fine = _accelerations_from_update(eq, U, U_fine, dt)

    np.testing.assert_allclose(a_fine, 0.5 * a_coarse, rtol=1e-5, atol=1e-7)


def test_fft_and_mg_selfgravity_agree_on_small_blob():
    shape = (32, 32, 32)
    eq = dh.equationmanager.EquationManager()
    eq.mesh_shape = list(shape)

    U = make_gaussian_blob_rho(eq, shape, peak_rho=10.0, background_rho=0.01, sigma=4.0)

    mg = MGSelfGravityForce(eq)
    fft = FFTSelfGravityForce(eq)

    dt = 1e-3
    #force functions now return params as well...
    U_mg,_ = mg.force(0.0, U, {}, dt)
    U_fft,_ = fft.force(0.0, U, {}, dt)

    a_mg = _accelerations_from_update(eq, U, U_mg, dt)
    a_fft = _accelerations_from_update(eq, U, U_fft, dt)

    rho = np.asarray(U[eq.mass_ids])
    mask = rho > 0.1 * rho.max()  # focus where the signal is non-trivial

    # L2 norm of difference / L2 norm of reference
    diff = (a_mg - a_fft)[mask]
    ref = a_fft[mask]

    num = np.sqrt((diff**2).sum()) + 1e-12
    den = np.sqrt((ref**2).sum()) + 1e-12
    rel_err = num / den

    assert rel_err < 0.1, f"MG vs FFT disagreement too large: rel_err={rel_err}"
