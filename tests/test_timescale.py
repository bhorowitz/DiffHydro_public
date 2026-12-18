import numpy as np
import jax
import jax.numpy as jnp

import diffhydro as dh
from diffhydro.physics.gravity import MGSelfGravityForce, FFTSelfGravityForce 
from diffhydro.prob_gen.blobs import make_gaussian_blob_rho 


def test_hydro_uses_and_preserves_flux_spacing():
    eq = dh.equationmanager.EquationManager()
    eq.mesh_shape = [8, 1, 1]
    solver = dh.HLLC(equation_manager=eq, signal_speed=dh.signal_speed_Rusanov)
    flux = dh.ConvectiveFlux(eq, solver, dh.WENO1())
    flux.dx_o = 0.125

    sim = dh.hydro(fluxes=[flux], forces=[])
    assert sim.dx_o == 0.125

    children, aux_data = sim.tree_flatten()
    restored = dh.hydro.tree_unflatten(aux_data, children)
    assert restored.dx_o == 0.125

    explicit_spacing = dh.hydro(fluxes=[flux], forces=[], dx_o=0.25)
    assert explicit_spacing.dx_o == 0.25

    ct_sim = dh.hydro_ct(fluxes=[flux], forces=[])
    assert ct_sim.dx_o == 0.125


def test_selfgravity_timestep_decreases_with_peak_density():
    shape = (16, 16, 16)
    eq = dh.equationmanager.EquationManager()
    eq.mesh_shape = list(shape)

    # Two blobs with different peak density
    U_low = make_gaussian_blob_rho(eq, shape, peak_rho=10.0, background_rho=0.01, sigma=3.0)
    U_high = make_gaussian_blob_rho(eq, shape, peak_rho=40.0, background_rho=0.01, sigma=3.0)

    grav = MGSelfGravityForce(eq)

    dt_low = float(np.asarray(grav.timestep(U_low)))
    dt_high = float(np.asarray(grav.timestep(U_high)))

    # Higher peak density → smaller timestep
    assert dt_high < dt_low, f"dt_high={dt_high} should be < dt_low={dt_low}"
    # And "noticeably" smaller (guard against regressions in the formula)
    assert dt_high < 0.8 * dt_low
    
    grav = FFTSelfGravityForce(eq)


    dt_low_fft = float(np.asarray(grav.timestep(U_low)))
    dt_high_fft = float(np.asarray(grav.timestep(U_high)))

    # Higher peak density → smaller timestep
    assert dt_high_fft < dt_low_fft, f"dt_high={dt_high_fft} should be < dt_low={dt_low_fft}"
    # And "noticeably" smaller (guard against regressions in the formula)
    assert dt_high_fft < 0.8 * dt_low_fft