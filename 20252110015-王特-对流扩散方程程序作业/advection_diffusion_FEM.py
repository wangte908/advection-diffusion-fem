import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import det

# ====================== 作业规定标准函数 ======================
def alpha_supg(Pe):
    """SUPG 理论最优稳定参数 α_opt = coth(Pe) - 1/Pe"""
    if np.abs(Pe) < 1e-8:
        return 0.0
    coth_pe = 1 / np.tanh(Pe)
    alpha_opt = coth_pe - 1 / Pe
    return alpha_opt


def element_matrix(kappa, v, le, alpha):
    """
    两节点线性单元 2×2 对流扩散单元刚度矩阵
    :param kappa: 物理扩散系数
    :param v: 对流速度
    :param le: 单元长度
    :param alpha: 稳定化参数
    """
    # 等效扩散系数
    kappa_bar = kappa + alpha * v * le / 2
    # 扩散单元矩阵
    K_diff = kappa_bar / le * np.array([[1, -1],
                                        [-1, 1]])
    # 对流单元矩阵
    K_adv = v / 2 * np.array([[-1, 1],
                              [-1, 1]])
    # 单元总刚度矩阵
    Ke = K_diff + K_adv
    return Ke


def mat_sym_err(mat):
    """计算矩阵对称误差，判断矩阵对称性"""
    err = np.max(np.abs(mat - mat.T))
    return err


def solve_convection_diffusion(n_el, Pe_target):
    """
    组装全局矩阵、施加Dirichlet边界、求解三种格式的标量场
    :param n_el: 单元数量
    :param Pe_target: 目标单元Peclet数
    :return: x坐标、Galerkin解、迎风格式解、SUPG解、解析解
    """
    L = 1.0
    v = 1.0
    le = L / n_el
    # 由Pe反推扩散系数 κ
    kappa = v * le / (2 * Pe_target)
    n_node = n_el + 1
    x = np.linspace(0, L, n_node)

    # 三种稳定参数
    alpha_gal = 0.0
    alpha_upw = 1.0
    alpha_spg = alpha_supg(Pe_target)

    def assemble(alpha):
        K_global = np.zeros((n_node, n_node))
        F = np.zeros(n_node)
        for e in range(n_el):
            Ke = element_matrix(kappa, v, le, alpha)
            idx = [e, e+1]
            for i in range(2):
                for j in range(2):
                    K_global[idx[i], idx[j]] += Ke[i, j]
        # 边界条件 θ(0)=0, θ(1)=1
        K_global[0, :] = 0
        K_global[0, 0] = 1
        F[0] = 0.0
        K_global[-1, :] = 0
        K_global[-1, -1] = 1
        F[-1] = 1.0
        sol = np.linalg.solve(K_global, F)
        sym_error = mat_sym_err(K_global)
        return sol, sym_error

    theta_gal, err_sym_gal = assemble(alpha_gal)
    theta_upw, err_sym_upw = assemble(alpha_upw)
    theta_spg, err_sym_spg = assemble(alpha_spg)

    # 解析解（使用np.expm1提升大指数下数值稳定性）
    theta_exact = np.expm1(v * x / kappa) / np.expm1(v * L / kappa)
    return x, theta_gal, theta_upw, theta_spg, theta_exact


# ---------------------- 主计算与绘图入口 ----------------------
if __name__ == "__main__":
    plt.rcParams["font.family"] = ["SimHei", "Times New Roman"]
    plt.rcParams["axes.unicode_minus"] = False

    # 工况1：Pe=0.1，单元数20
    x1, th_gal1, th_upw1, th_spg1, th_ex1 = solve_convection_diffusion(n_el=20, Pe_target=0.1)
    err_gal1 = np.max(np.abs(th_gal1 - th_ex1))
    err_upw1 = np.max(np.abs(th_upw1 - th_ex1))
    err_spg1 = np.max(np.abs(th_spg1 - th_ex1))
    # 工况2：Pe=3.0，单元数20
    x2, th_gal2, th_upw2, th_spg2, th_ex2 = solve_convection_diffusion(n_el=20, Pe_target=3.0)
    err_gal2 = np.max(np.abs(th_gal2 - th_ex2))
    err_upw2 = np.max(np.abs(th_upw2 - th_ex2))
    err_spg2 = np.max(np.abs(th_spg2 - th_ex2))

    # 网格收敛循环 nel = [10,20,40,80]
    nel_list = [10, 20, 40, 80]
    err_gal_conv = []
    err_spg_conv = []
    for nel in nel_list:
        x, th_g, th_u, th_s, th_e = solve_convection_diffusion(nel, 3.0)
        err_gal_conv.append(np.max(np.abs(th_g - th_e)))
        err_spg_conv.append(np.max(np.abs(th_s - th_e)))

    # ====== 绘图1：Pe=0.1 多格式对比 ======
    plt.figure(figsize=(10,4))
    plt.plot(x1, th_ex1, 'k-', label='Exact Solution')
    plt.plot(x1, th_gal1, 'r--', label=f'Galerkin, Max Err={err_gal1:.3e}')
    plt.plot(x1, th_upw1, 'g-.', label=f'Upwind, Max Err={err_upw1:.3e}')
    plt.plot(x1, th_spg1, 'b:', label=f'SUPG α={alpha_supg(0.1):.3f}, Max Err={err_spg1:.3e}')
    plt.xlabel('x')
    plt.ylabel(r'$\theta(x)$')
    plt.title(r'1D Advection-Diffusion Solution Comparison (Pe = 0.1, nel = 20)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('Pe0p1_compare.png', dpi=300, bbox_inches='tight')

    # ====== 绘图2：Pe=3.0 多格式对比 ======
    plt.figure(figsize=(10,4))
    plt.plot(x2, th_ex2, 'k-', label='Exact Solution')
    plt.plot(x2, th_gal2, 'r--', label=f'Galerkin, Max Err={err_gal2:.3e}')
    plt.plot(x2, th_upw2, 'g-.', label=f'Upwind, Max Err={err_upw2:.3e}')
    plt.plot(x2, th_spg2, 'b:', label=f'SUPG α={alpha_supg(3.0):.3f}, Max Err={err_spg2:.3e}')
    plt.xlabel('x')
    plt.ylabel(r'$\theta(x)$')
    plt.title(r'1D Advection-Diffusion Solution Comparison (Pe = 3.0, nel = 20)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('Pe3p0_compare.png', dpi=300, bbox_inches='tight')

    # ====== 绘图3：网格收敛误差曲线 ======
    plt.figure(figsize=(8,4))
    plt.loglog(nel_list, err_gal_conv, 'ro-', label='Galerkin Error')
    plt.loglog(nel_list, err_spg_conv, 'bs-', label='SUPG Error')
    plt.xlabel('Number of Elements (nel)')
    plt.ylabel('Maximum Node Error (log scale)')
    plt.title('Mesh Convergence Study (Pe = 3.0)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('convergence_curve.png', dpi=300, bbox_inches='tight')

    plt.show()

    # 输出误差表格打印
    print("======= 全局最大节点误差汇总 =======")
    print("工况 Pe=0.1, n_el=20")
    print(f"标准Galerkin误差: {err_gal1:.4e}")
    print(f"迎风格式误差:     {err_upw1:.4e}")
    print(f"SUPG稳定格式误差: {err_spg1:.4e}")
    print("-"*30)
    print("工况 Pe=3.0, n_el=20")
    print(f"标准Galerkin误差: {err_gal2:.4e}")
    print(f"迎风格式误差:     {err_upw2:.4e}")
    print(f"SUPG稳定格式误差: {err_spg2:.4e}")
    print("-"*30)
    print("网格收敛误差(Pe=3.0)")
    for n, eg, es in zip(nel_list, err_gal_conv, err_spg_conv):
        print(f"n_el={n:2d} | Galerkin:{eg:.4e} | SUPG:{es:.4e}")