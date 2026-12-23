"""小体系径向模型验证。DeepMD 的多体描述符应使用 deepmd_bridge.DeepU 完整 VJP。"""
import numpy as np

if __package__:
    from . import ucorr
else:
    import ucorr


class _JacobianAdapter:
    def force(self, R, box, X):
        """完整坐标导数的参考收缩，保留角向分量。"""
        return -np.einsum("i,iak->ak", X, self.jacobian(R, box))

    def pair_slopes(self, R, box, cutoff=None):
        """仅供径向模型使用。非径向梯度或截断丢失贡献时显式报错。"""
        i, j, r, rhat = ucorr.pair_geometry(R, box, cutoff)
        J = self.jacobian(R, box)
        gi = np.einsum("pa,pa->p", J[i, j], rhat)
        gj = -np.einsum("pa,pa->p", J[j, i], rhat)
        reconstructed = ucorr.jacobian_from_pairs(len(R), i, j, rhat, gi, gj)
        if not np.allclose(J, reconstructed, atol=1e-7, rtol=1e-5):
            raise ValueError("径向投影会丢失梯度，请使用 force() 或 DeepU 的完整 VJP")
        return i, j, r, rhat, gi, gj


class CartesianFDUMap(_JacobianAdapter):
    """职责：把任意 “R → U” 的函数包成六元组，用笛卡尔有限差分求导。

    用法：只要你的模型能写成 predict_U(R, box) -> (N,) 就行。
    代价：每帧 6N 次前向（16 原子 ≈ 96 次）—— 只适合跑通流程和验收，别拿它跑 MD。
    """

    def __init__(self, predict_U, step=1e-4):
        if step <= 0:
            raise ValueError("step 必须为正")
        self.predict_U = predict_U          # 你的模型：(N,3), (3,3) -> (N,)
        self.step = step                    # Å；太大有截断误差，太小有舍入误差，1e-4 是常用折中

    def jacobian(self, R, box):
        """职责：逐个坐标分量做中心差分，挤出完整的 ∂U_i/∂R_a,β。"""
        R = np.asarray(R, dtype=float)
        N = len(R)                          # 原子数
        J = np.zeros((N, N, 3))             # J[i, a, β]：第 i 个 U 对第 a 个原子 β 分量的偏导
        for a in range(N):                  # 遍历“被移动的原子”
            for b in range(3):              # 遍历三个方向
                Rp, Rm = R.copy(), R.copy() # 复制两份，分别往正、负方向推
                Rp[a, b] += self.step       # 正扰动
                Rm[a, b] -= self.step       # 负扰动
                # 中心差分：一次算出“所有 U 对这个分量的敏感度”，比前向差分准一个量级
                up = np.asarray(self.predict_U(Rp, box)).reshape(N)
                um = np.asarray(self.predict_U(Rm, box)).reshape(N)
                J[:, a, b] = (up - um) / (2 * self.step)
        return J


class TorchUMap(_JacobianAdapter):
    """职责：torch 模型 —— 用 autograd 拿 Jacobian，再投影成六元组。

    要求：net(R, box) 接受 (N,3) 和 (3,3) 的 float64 张量，返回 (N,) 的逐原子 U。
    提示：如果你的 net 返回 (N,1)，会统一转换为 (N,)。
    """

    def __init__(self, net):
        self.net = net                      # 你的 torch 模型

    def jacobian(self, R, box):
        """职责：让 autograd 一次算出 (N,N,3) 的 Jacobian。"""
        import torch                        # 延迟导入：没装 torch 也能 import 本文件

        # 坐标必须是 requires_grad 的 float64；float32 的差分误差会盖过物理信号
        Rt = torch.tensor(np.asarray(R, float), dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(np.asarray(box, float), dtype=torch.float64)

        def f(x):
            # 包装一层：把可能的 (N,1) 压成 (N,)，jacobian 要按“标量场逐分量”来求
            return self.net(x, bt).reshape(len(x))

        J = torch.autograd.functional.jacobian(f, Rt)   # (N, N, 3)：输出 N 个 × 输入 N×3
        return J.detach().cpu().numpy()                 # 断开计算图，转回 numpy


class ShellLinearUMap(ucorr.DensityUMap):
    """兼容已有的高斯壳层模型调用。直接复用解析斜率。"""


if __name__ == "__main__":
    if __package__:
        from .run_tests import example_frame
    else:
        from run_tests import example_frame

    R, box, U, X = example_frame()

    # 标准答案：一个已知的 U 模型（只为验证“接线”，数值本身没有意义）
    truth = ucorr.DensityUMap().fit([dict(R=R, box=box, U=U)])

    print("用已知模型验证两种适配器（应看到 ~1e-9 级的一致）\n")

    # ── A. 有限差分适配器 ────────────────────────────────────────────
    fd_adapter = CartesianFDUMap(truth.predict, step=1e-4)   # 把 predict 包成六元组
    pa = fd_adapter.pair_slopes(R, box, cutoff=4.0)          # 适配器算的 g
    pb = truth.pair_slopes(R, box)                           # 解析的 g（标准答案）
    print(f"[A] 有限差分  g 最大差 = {np.abs(pa[4] - pb[4]).max():.2e} / Å")
    Fa = ucorr.force_correction(16, X, pa[0], pa[1], pa[3], pa[4], pa[5])   # 适配器的力
    Fb = ucorr.force_correction(16, X, pb[0], pb[1], pb[3], pb[4], pb[5])   # 解析的力
    print(f"[A] 有限差分  力最大差 = {np.abs(Fa - Fb).max():.2e} eV/Å"
          f"（力本身 {np.sqrt((Fb**2).sum(1).mean()):.4f} eV/Å）")

    # ── B. torch 适配器（没装 torch 就跳过） ─────────────────────────
    try:
        import torch

        class ToyNet(torch.nn.Module):
            """仅用于演示：把 DensityUMap 的线性壳层模型写成 torch，喂给 TorchUMap。"""
            def __init__(self, coef, intercept, sigmas, rcut):
                super().__init__()
                self.c = torch.nn.Parameter(torch.tensor(coef, dtype=torch.float64))  # 6 个系数
                self.b = torch.tensor(intercept, dtype=torch.float64)                  # 截距
                self.sig = [float(s) for s in sigmas]                                  # 6 个 σ
                self.rcut = rcut                                                       # 截断

            def forward(self, R, box):
                # 最小像：和 ucorr.minimum_image_vectors 同一个公式
                d = R[None, :, :] - R[:, None, :]
                d = d - torch.round(d @ torch.linalg.inv(box)) @ box
                r = torch.linalg.norm(d, dim=-1)              # (N,N) 距离矩阵
                eye = torch.eye(len(R), dtype=torch.bool)     # 排除自己到自己
                mask = (r < self.rcut) & (~eye)               # 只留截断内的对
                feat = 0.0                                    # 特征累加器
                for k, s in enumerate(self.sig):
                    feat = feat + self.c[k] * (torch.exp(-(r / s) ** 2) * mask).sum(1)
                return feat + self.b                          # (N,) 逐原子 U

        net = ToyNet(truth.coef_, truth.intercept_, truth.sigmas, truth.rcut)
        pt = TorchUMap(net).pair_slopes(R, box, cutoff=4.0)   # autograd 算的 g
        print(f"[B] autograd  g 最大差 = {np.abs(pt[4] - pb[4]).max():.2e} / Å")
        Ft = ucorr.force_correction(16, X, pt[0], pt[1], pt[3], pt[4], pt[5])
        print(f"[B] autograd  力最大差 = {np.abs(Ft - Fb).max():.2e} eV/Å")
    except ImportError:
        print("[B] 没装 torch，跳过（适配器代码不受影响）")

    # ── 量一下“换模型之后力有多大” —— 这就是你要填进汇报的数 ──────────
    J = ucorr.jacobian_from_pairs(16, pb[0], pb[1], pb[3], pb[4], pb[5])   # 组装 Jacobian
    sigma_u = float(np.sqrt((J ** 2).mean()))                             # σ_U' = RMS(J)
    print(f"\nσ_U' = {sigma_u:.4f} eV/Å  ⇒  |ΔF| ≈ {1.72 * sigma_u:.4f} eV/Å"
          f"（乘 1.72 的经验系数）")
    print("注：上面这个 σ_U' 来自“单帧拟合”的玩具模型，只用于演示流程；")
    print("    真实数值要用你自己的模型 + 全部 156 帧来量。")
