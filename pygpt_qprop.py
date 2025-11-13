import gpt as g
import numpy as np
from pyquda_utils import core, io, source, gamma
from opt_einsum import contract
from pyquda_utils.gpt import LatticeInfoGPT,LatticeGaugeGPT,LatticePropagatorGPT
# Configuration

conf_path = f"/home/jyg/test_gpt_pyquda/"
Ls = 8
Lt = 8
core.init([1, 1, 1, 1], resource_path=".cache")
xi_0, nu = 1.0, 1.0
# mass = -0.038888
mass = -0.01
kappa = 0.12623
csw_r = 1.0336
csw_t = 1.0336

# mass = 0
# kappa = 0
# csw_r = 0.00000001
# csw_t = 0.00000001

multigrid = None  # [[4, 4, 4, 4], [2, 2, 2, 8]]

latt_info = core.LatticeInfo([Ls, Ls, Ls, Lt], -1, xi_0 / nu)
dirac = core.getClover(latt_info, mass, 1e-14, 10000, xi_0, csw_r, csw_t, multigrid)

# ! GPT
g.message(f"gpt part -----------------------------------------------------------------")
#U_fixed = io.readKYUGauge("/home/jyg/test_gpt_pyquda/gs8t8iwa165_052", latt_info.global_size)
#U_fixed.smearHYP(1, 0.75, 0.6, 0.3, 4, compute_plaquette=True)
#g.message(gauge.plaquette())
U_fixed = g.convert(g.load(f"{conf_path}/NERSC_conf_8888_000052.01_hyp"), g.double)
plaq = g.qcd.gauge.plaquette(U_fixed)
g.message(f"plaq = {plaq}")
grid = U_fixed[0].grid
L = np.array(grid.fdimensions)
w = g.qcd.fermion.wilson_clover(
    U_fixed,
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
inv = g.algorithms.inverter
pc = g.qcd.fermion.preconditioner
cg = inv.cg({"eps": 1e-14, "maxiter": 10000})
propagator = w.propagator(inv.preconditioned(pc.eo2_ne(), cg))
# Source positions
src = g.mspincolor(grid)
g.create.point(src, [0, 0, 0, 0])
dst = g.mspincolor(grid)
dst @= propagator * src

# 打印dst[]的一个元素  假设dst的shape是 "xyztijab"
x_idx, y_idx, z_idx, t_idx ,i_idx ,j_idx ,a_idx ,b_idx = 7, 1, 1, 0, 2, 2, 1, 1
x_idx_0, y_idx_0, z_idx_0, t_idx_0 ,i_idx_0 ,j_idx_0 ,a_idx_0 ,b_idx_0 = 0, 0, 0, 0, 0, 0, 0, 0

dst_select = dst[x_idx, y_idx, z_idx, t_idx, i_idx ,j_idx ,a_idx ,b_idx]
dst_0 = dst[x_idx_0, y_idx_0, z_idx_0, t_idx_0 ,i_idx_0 ,j_idx_0 ,a_idx_0 ,b_idx_0]
g.message(f"GPT dst 在 [x={x_idx},y={y_idx},z={z_idx},t={t_idx},i={i_idx},j={j_idx},a={a_idx},b={b_idx}]的值: {dst_select}")
g.message(f"GPT dst 在 [x={x_idx_0},y={y_idx_0},z={z_idx_0},t={t_idx_0},i={i_idx_0},j={j_idx_0},a={a_idx_0},b={b_idx_0}]的值: {dst_0}")

# gpt 尝试转为 numpy：
try:
    spinor_np = g.asnumpy(dst_select)  # 或 g.eval(spinor_color)，视 gpt 版本而定
    g.message(f"成功转为 numpy, shape: {spinor_np.shape}")
    g.message("实部(前12个值):")
    g.message(np.real(spinor_np.flatten())[:12])
    g.message("虚部(前12个值:")
    g.message(np.imag(spinor_np.flatten())[:12])
except Exception as e:
    g.message(f" 无法转为 numpy,原因: {e}")

#correlator_gpt = g.slice(g.trace(g.gamma[5] * g.adj(dst) * g.gamma[5] * dst), 3)
correlator_gpt = g.slice(g.trace( g.adj(dst) * dst), 3)
print("correlator_gpt type:",type(correlator_gpt))


# ! PyQUDA
g.message(f"PyQUDA part -------------------------------------------------------------------")

gauge = io.readNERSCGauge(f"{conf_path}/NERSC_conf_8888_000052.01_hyp")
#gauge = io.readKYUGauge("/home/jyg/test_gpt_pyquda/gs8t8iwa165_052", latt_info.global_size)
g.message(f"smearHYP......................................")
# gauge.smearHYP(0, 0.75, 0.6, 0.3, 4, compute_plaquette=True)
g.message(gauge.plaquette())
dirac.loadGauge(gauge)
point_source = source.propagator(latt_info, "point", [0, 0, 0, 0])
point_propag = core.invertPropagator(dirac, point_source)


# 打印point_propag.data[]的一个元素 point_propag.data的shape是 "wtzyxjiba"
print("point_propag.data  shape:", point_propag.data.shape)
if point_propag.data.ndim == 9:
    w, t, z, y, x, j, i, b, a = 1, 0, 1, 1, 3, 2, 2, 1, 1
    w_0, t_0, z_0, y_0, x_0, j_0, i_0, b_0, a_0 = 0, 0, 0, 0, 0, 0, 0, 0, 0
    val = point_propag.data[w, t, z, y, x, j, i, b, a]
    val_0 = point_propag.data[w_0, t_0, z_0, y_0, x_0, j_0, i_0, b_0, a_0]
    g.message(f"PyQUDA data 在 [w={w},t={t},z={z},y={y},x={x},j={j},i={i},b={b},a={a}] 的值: {val}")
    g.message(f"PyQUDA data 在 [w={w_0},t={t_0},z={z_0},y={y_0},x={x_0},j={j_0},i={i_0},b={b_0},a={a_0}] 的值: {val_0}")
else:
    g.message(f"point_propag.data 是 {point_propag.data.ndim} 维,shape={point_propag.data.shape}，无法按上述方式索引")

correlator_pyquda = contract("wtzyxjiba,wtzyxjiba->t", point_propag.data.conj(), point_propag.data).real.get()
#correlator_pyquda = core.gatherLattice(core.evenodd(correlator_pyquda, [0, 1, 2, 3, 4]), [0, 1, 2, 3])[0, :, 0, 0]  # t, z, y, x
#correlator_pyquda = core.gatherLattice(core.evenodd(correlator_pyquda, [0, 1, 2, 3]), [0, 1, 2, 3])[0, :, 0, 0]  # t, z, y, x
#correlator_pyquda = core.gatherLattice(correlator_pyquda, [0, -1, -1, -1])

propagator_gptToPyquda = LatticePropagatorGPT(dst,64)
propagator_gptToPyquda.toDevice()
g.message(f"L2 Norm of 'Propagator_gpt - Propagator_pyquda':",(propagator_gptToPyquda - point_propag).norm2()**0.5)

# gauge_gptToPyquda = LatticeGaugeGPT(U_fixed,64)
# gauge_gptToPyquda.toDevice()
# g.message(f"L2 Norm of 'gauge_gpt - gauge_pyquda':",(gauge_gptToPyquda - gauge).norm2()**0.5)

g.message("GPT correlator:------------------------")
g.message(np.real(correlator_gpt))
g.message("PyQDA correlator:----------------------")
g.message(np.real(correlator_pyquda))
g.message("correlator_gpt - correlator_pyquda:----------------------")
g.message(np.real(correlator_gpt)-np.real(correlator_pyquda))


# %%
