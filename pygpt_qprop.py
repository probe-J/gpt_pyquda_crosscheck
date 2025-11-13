import gpt as g
import numpy as np
from pyquda_utils import core, io, source, gamma
from opt_einsum import contract
from pyquda_utils.gpt import LatticeInfoGPT,LatticeGaugeGPT,LatticePropagatorGPT
# Configuration

conf_path = f"./"
Ls = 8
Lt = 12
L = [Ls, Ls, Ls, Lt]
# Common parameters
mass = -0.01
kappa = 0.12623
csw_r = 1.0336
csw_t = 1.0336
xi_0, nu = 1.0, 1.0
eps = 1e-14
maxiter = 10000
# ! GPT
g.message(f"gpt part -----------------------------------------------------------------")
grid = g.grid(L, g.double) # create grid, double precision
U_test = g.qcd.gauge.unit(grid) # create unit gauge field/QCD free configuration

plaq = g.qcd.gauge.plaquette(U_test)
g.message(f"plaq = {plaq}")
# Create a wilson clover fermion action
w = g.qcd.fermion.wilson_clover(
    U_test,
    {
        "mass": mass,
        "csw_r": csw_r,
        "csw_t": csw_t,
        "xi_0": xi_0,
        "nu": nu,
        "isAnisotropic": False,
        "boundary_phases": [1.0, 1.0, 1.0, -1.0],
    },
)
# Initialize inverter and preconditioner
inv = g.algorithms.inverter
pc = g.qcd.fermion.preconditioner
# Set up the CG inverter with desired parameters: precision and max iterations
cg = inv.cg({"eps": eps, "maxiter": maxiter})
# Set up the even-odd preconditioned propagator
propagator = w.propagator(inv.preconditioned(pc.eo2_ne(), cg))
# Source positions
# initialize source spin-color fields
src = g.mspincolor(grid)
# point source at origin
g.create.point(src, [0, 0, 0, 0])
# initialize destination spin-color fields
dst = g.mspincolor(grid)
# compute the propagator
dst @= propagator * src
# calculate a meson 2pt correlator, scalar
correlator_gpt = g.slice(g.trace( g.adj(dst) * dst), 3)
 
# ! PyQUDA
g.message(f"PyQUDA part -------------------------------------------------------------------")

# pyquda parameters
# set up inverter parameters
multigrid = None  # [[4, 4, 4, 4], [2, 2, 2, 8]]
# initialize pyquda
core.init([1, 1, 1, 1], resource_path=".cache")
# create lattice info and boundary conditions
latt_info = core.LatticeInfo([Ls, Ls, Ls, Lt], -1, xi_0 / nu)
# set up the gauge field
gauge = core.LatticeGauge(latt_info)
g.message("Show gauge plaquette:")
g.message(gauge.plaquette())
# set up the fermion action by specifying the dirac operator, using clover improved wilson fermons
dirac = core.getClover(latt_info, mass, eps, maxiter, xi_0, csw_r, csw_t, multigrid)
dirac.loadGauge(gauge)
point_source = source.propagator(latt_info, "point", [0, 0, 0, 0])
point_propag = core.invertPropagator(dirac, point_source)
# compute the meson 2pt correlator, scalar
correlator_pyquda = contract("wtzyxjiba,wtzyxjiba->t", point_propag.data.conj(), point_propag.data).real.get()

# ! COMPARISON TESTS

# test indexing of propagators
# if point_propag.data.ndim != 9:
#     raise ValueError("Propagator indexing test failed: incorrect number of dimensions. It should be 9 (t,z,y,x,spin,spin,color,color).")
# x_idx, y_idx, z_idx, t_idx ,i_idx ,j_idx ,a_idx ,b_idx = 4, 5, 6, 7, 1, 0, 1, 2
# t, z, y, j, i, b, a = t_idx, z_idx, y_idx, j_idx, i_idx, b_idx, a_idx
# w = x_idx // (Ls/2) 
# x = x_idx % (Ls/2)
# dst_select = dst[x_idx, y_idx, z_idx, t_idx, i_idx ,j_idx ,a_idx ,b_idx]
# prop_shape = np.array(point_propag.data.get()).shape
# print(prop_shape)
# prop_select = point_propag.data[w, t, z, y, x, j, i, b, a]
# g.message(f"The difference between selected propagator elements is: {abs(dst_select - prop_select)}, with GPT value {dst_select} and PyQUDA value {prop_select}")
# test propagator conversion
propagator_gptToPyquda = LatticePropagatorGPT(dst,64)
propagator_gptToPyquda.toDevice() 
# test full propagator norm2
g.message(f"L2 Norm of 'Propagator_gpt - Propagator_pyquda':",(propagator_gptToPyquda - point_propag).norm2()**0.5) 
# test contracted correlator
g.message("GPT correlator:------------------------")
g.message(np.real(correlator_gpt))
g.message("PyQDA correlator:----------------------")
g.message(np.real(correlator_pyquda))
g.message("correlator_gpt - correlator_pyquda:----------------------")
g.message(np.real(correlator_gpt)-np.real(correlator_pyquda))