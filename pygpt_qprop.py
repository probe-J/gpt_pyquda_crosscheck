import gpt as g
import numpy as np
from pyquda_utils import core, io, source, gamma
from opt_einsum import contract
from pyquda_utils.gpt import LatticeInfoGPT,LatticeGaugeGPT,LatticePropagatorGPT
# Configuration

conf_path = f"./"
Ls = 8
Lt = 8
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
# # 打印dst[]的一个元素  假设dst的shape是 "xyztijab"
# x_idx, y_idx, z_idx, t_idx ,i_idx ,j_idx ,a_idx ,b_idx = 7, 1, 1, 0, 2, 2, 1, 1
# x_idx_0, y_idx_0, z_idx_0, t_idx_0 ,i_idx_0 ,j_idx_0 ,a_idx_0 ,b_idx_0 = 0, 0, 0, 0, 0, 0, 0, 0
# 
# dst_select = dst[x_idx, y_idx, z_idx, t_idx, i_idx ,j_idx ,a_idx ,b_idx]
# dst_0 = dst[x_idx_0, y_idx_0, z_idx_0, t_idx_0 ,i_idx_0 ,j_idx_0 ,a_idx_0 ,b_idx_0]
# g.message(f"GPT dst 在 [x={x_idx},y={y_idx},z={z_idx},t={t_idx},i={i_idx},j={j_idx},a={a_idx},b={b_idx}]的值: {dst_select}")
# g.message(f"GPT dst 在 [x={x_idx_0},y={y_idx_0},z={z_idx_0},t={t_idx_0},i={i_idx_0},j={j_idx_0},a={a_idx_0},b={b_idx_0}]的值: {dst_0}")
# 
# # gpt 尝试转为 numpy：
# try:
#     spinor_np = g.asnumpy(dst_select)  # 或 g.eval(spinor_color)，视 gpt 版本而定
#     g.message(f"成功转为 numpy, shape: {spinor_np.shape}")
#     g.message("实部(前12个值):")
#     g.message(np.real(spinor_np.flatten())[:12])
#     g.message("虚部(前12个值:")
#     g.message(np.imag(spinor_np.flatten())[:12])
# except Exception as e:
#     g.message(f" 无法转为 numpy,原因: {e}")
# 
# #correlator_gpt = g.slice(g.trace(g.gamma[5] * g.adj(dst) * g.gamma[5] * dst), 3)
# correlator_gpt = g.slice(g.trace( g.adj(dst) * dst), 3)
# print("correlator_gpt type:",type(correlator_gpt))
# 
# 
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

# # 打印point_propag.data[]的一个元素 point_propag.data的shape是 "wtzyxjiba"
# print("point_propag.data  shape:", point_propag.data.shape)
# if point_propag.data.ndim == 9:
#     w, t, z, y, x, j, i, b, a = 1, 0, 1, 1, 3, 2, 2, 1, 1
#     w_0, t_0, z_0, y_0, x_0, j_0, i_0, b_0, a_0 = 0, 0, 0, 0, 0, 0, 0, 0, 0
#     val = point_propag.data[w, t, z, y, x, j, i, b, a]
#     val_0 = point_propag.data[w_0, t_0, z_0, y_0, x_0, j_0, i_0, b_0, a_0]
#     g.message(f"PyQUDA data 在 [w={w},t={t},z={z},y={y},x={x},j={j},i={i},b={b},a={a}] 的值: {val}")
#     g.message(f"PyQUDA data 在 [w={w_0},t={t_0},z={z_0},y={y_0},x={x_0},j={j_0},i={i_0},b={b_0},a={a_0}] 的值: {val_0}")
# else:
#     g.message(f"point_propag.data 是 {point_propag.data.ndim} 维,shape={point_propag.data.shape}，无法按上述方式索引")
# 
# correlator_pyquda = contract("wtzyxjiba,wtzyxjiba->t", point_propag.data.conj(), point_propag.data).real.get()
# #correlator_pyquda = core.gatherLattice(core.evenodd(correlator_pyquda, [0, 1, 2, 3, 4]), [0, 1, 2, 3])[0, :, 0, 0]  # t, z, y, x
# #correlator_pyquda = core.gatherLattice(core.evenodd(correlator_pyquda, [0, 1, 2, 3]), [0, 1, 2, 3])[0, :, 0, 0]  # t, z, y, x
# #correlator_pyquda = core.gatherLattice(correlator_pyquda, [0, -1, -1, -1])
# 
# propagator_gptToPyquda = LatticePropagatorGPT(dst,64)
# propagator_gptToPyquda.toDevice()
# g.message(f"L2 Norm of 'Propagator_gpt - Propagator_pyquda':",(propagator_gptToPyquda - point_propag).norm2()**0.5)
# 
# # gauge_gptToPyquda = LatticeGaugeGPT(U_fixed,64)
# # gauge_gptToPyquda.toDevice()
# # g.message(f"L2 Norm of 'gauge_gpt - gauge_pyquda':",(gauge_gptToPyquda - gauge).norm2()**0.5)
# 
# g.message("GPT correlator:------------------------")
# g.message(np.real(correlator_gpt))
# g.message("PyQDA correlator:----------------------")
# g.message(np.real(correlator_pyquda))
# g.message("correlator_gpt - correlator_pyquda:----------------------")
# g.message(np.real(correlator_gpt)-np.real(correlator_pyquda))
# 
# 
# # %%
