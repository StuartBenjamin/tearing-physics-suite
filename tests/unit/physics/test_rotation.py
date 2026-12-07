"""omega_ExB and the diamagnetic signs from the signed midplane R B_theta E_r was formed with (user 12-04)."""
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import PchipInterpolator

from tearing_physics_suite.physics.rotation import add_drift_rotation


def test_exb_from_midplane_RBtheta():
    psi = np.linspace(0, 1, 21)
    peaked = 1 - 0.9*psi**2
    ds = xr.Dataset({k: ('psi_n', v*peaked) for k, v in (('ne_m3', 1e19), ('ni_m3', 1e19), ('te_keV', 2.0), ('ti_keV', 2.0))},
                    coords={'psi_n': psi, 'psi_n_rational': ('r', [0.5])}).assign(psio=0.25)
    er = PchipInterpolator(psi, 1e4*psi)
    for s in (1.0, -1.0):
        out = add_drift_rotation(ds, Er_spline=er, RBtheta_spline=PchipInterpolator(psi, s*(0.1 + psi)))
        np.testing.assert_allclose(out.omega_ExB, 1e4*psi/(s*(0.1 + psi)))
        assert np.sign(out.omega_i.sel(psi_n=0.5)) == s and np.sign(out.omega_e.sel(psi_n=0.5)) == -s
    flipped_axis = PchipInterpolator(psi, np.r_[-0.01, 0.1 + psi[1:]])              # IDA's axis B_Z of the wrong sign,
    er_axis = PchipInterpolator(psi, np.r_[-100.0, 1e4*(0.1 + psi[1:])])           # and its E_r formed with it
    assert np.all(add_drift_rotation(ds, Er_spline=er_axis, RBtheta_spline=flipped_axis).omega_ExB > 0)
    with pytest.warns(UserWarning, match='omega_ExB not computed'):
        out = add_drift_rotation(ds, Er_spline=er)
    assert 'omega_ExB' not in out and 'Er_surf' in out
