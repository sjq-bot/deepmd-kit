"""逐原子 U 的力和 virial 修正。长度用 Å，能量与 U 用 eV，应力用 eV/Å³。"""
from __future__ import annotations

import numpy as np

# Ry → eV 的换算常数。QE 的 Hubbard energy 用 Ry，U 用 eV，这一项最容易漏
RY_TO_EV = 13.605693122994


# ══════════════════════════════════════════════════════════════════════
# ① 几何层：坐标 → 对列表
# ══════════════════════════════════════════════════════════════════════
def minimum_image_vectors(R, box):
    """职责：给出每对原子的最小像矢量 d[i, j] = R_j − R_i。

    做法：把差值换成分数坐标 f = d·box⁻¹，取整后减掉整格。
          正交晶胞时这等价于逐分量取整 —— 这里统一走一条路径，
          少一个分支就少一类“两个分支结果不一致”的 bug。
    输出：(N, N, 3)，单位 Å。
    """
    R = np.asarray(R, float)                  # 统一 float，避免 int 数组被悄悄截断
    box = np.asarray(box, float)              # box 的三行就是三个晶格矢量（行向量约定）
    d = R[None, :, :] - R[:, None, :]         # (N,N,3)：d[i,j] = R_j − R_i，此时还没管周期
    # 换成分数坐标再取整：round(f) 就是“要减掉几个晶格矢量”，n @ box 把整数格换回 Å
    n = np.round(d @ np.linalg.inv(box))
    return d - n @ box                        # 减掉整格 ⇒ 每个 d[i,j] 都落回最小像


def pair_geometry(R, box, cutoff=None):
    """职责：把坐标变成“对列表”——谁和谁是邻居、多远、朝哪个方向。

    输入：R (N,3)，box (3,3)，cutoff（Å；None = 全部保留）
    输出：i, j (P,)，r (P,)，rhat (P,3)
    为什么：后面所有修正都是逐对求和，这是唯一的入口。
    小晶胞建议 cutoff=None：16 原子 bcc 的第三近邻在 4.05 Å，卡在截断上会跳变。
    """
    d = minimum_image_vectors(R, box)         # (N,N,3) 全部对的最小像矢量
    i, j = np.triu_indices(len(d), k=1)       # 只取上三角 i<j，否则 A-B 会被数两次
    vec = d[i, j]                             # (P,3) 每对的实际矢量
    r = np.linalg.norm(vec, axis=1)           # (P,)  每对的长度，Å
    if cutoff is not None:                    # 需要截断时…
        keep = r < cutoff                     # …先算布尔掩码
        i, j, vec, r = i[keep], j[keep], vec[keep], r[keep]   # 四个数组一起筛，保证仍对齐
    return i, j, r, vec / r[:, None]          # 最后一行把矢量归一成单位方向 r̂


# ══════════════════════════════════════════════════════════════════════
# ② 系数层：E_Hub, U → X
# ══════════════════════════════════════════════════════════════════════
def hubbard_slope(ehub_ry, U_eV, per_atom=None):
    """按位点返回 X_i = ∂E/∂U_i。缺少位点响应时，每个原子共用 U 加权平均值。"""
    U = np.asarray(U_eV, float)
    if per_atom is not None:
        x = np.asarray(per_atom, float)
        if x.shape != U.shape:
            raise ValueError("位点响应与 U 的形状不一致")
        return x
    if np.isclose(U.sum(), 0):
        raise ValueError("ΣU 接近零，不能估计平均响应")
    # E_Hub = Σ U_i X_i 只约束一个加权和，无法唯一求出每个 X_i。
    return np.full_like(U, ehub_ry * RY_TO_EV / U.sum())


class DensityUMap:
    """高斯局域密度参考模型。导数只描述所拟合的局域响应，不构成物理上下界。"""

    def __init__(self, sigmas=(1.2, 1.6, 2.0, 2.5, 3.0, 3.5), rcut=4.0,
                 ridge=1e-8, fixed_effects=True):
        self.sigmas = tuple(float(s) for s in sigmas)   # 6 个高斯壳层的宽度，Å
        self.rcut = rcut                                # 建对时的截断，Å（None = 不截断）
        self.ridge = ridge                              # 岭回归强度（相对量，见 fit）
        self.fixed_effects = fixed_effects              # 是否用逐帧截距（见 fit 的说明）
        self.coef_ = None                               # 6 个待拟合系数 c_k
        self.intercept_ = 0.0                           # 常数项 c0（对梯度无影响）

    def featurize(self, R, box):
        """职责：把坐标变成 6 个密度特征（每个原子一行，(N, 6)）。

        每个特征 = 一个尺度上的邻域密度：Σ_j exp(-(r_ij/σ_k)²)。
        近邻贡献≈1，远的按 σ_k 衰减到 0。
        为什么用 bincount：按原子号累加，比 np.add.at 快一个量级，
        而且累加顺序固定 —— 同样的输入永远给同样的输出（最小二乘很怕浮点噪声）。
        """
        i, j, r, _ = pair_geometry(R, box, self.rcut)   # 只要对索引和距离，不要方向
        n = len(R)                                      # 原子数
        feat = np.zeros((n, len(self.sigmas)))          # (N, K) 特征矩阵，先清零
        for k, s in enumerate(self.sigmas):             # 一把尺子一把尺子地量
            g = np.exp(-(r / s) ** 2)                   # (P,) 每个对在这个尺度上的权重
            feat[:, k] = np.bincount(i, weights=g, minlength=n) + \
                         np.bincount(j, weights=g, minlength=n)   # 对的两端都要加上
        return feat                                     # (N, K)：每行是一个原子的环境

    def training_terms(self, R, box, U):
        """逐帧缓存正规方程，交叉验证时可直接减去被留出的那一帧。"""
        feat = self.featurize(R, box)
        y = np.asarray(U, float)
        # 去均值后只拟合帧内差异，不能据此推断整帧 U 的漂移。
        x, target = (feat - feat.mean(0), y - y.mean()) if self.fixed_effects else (feat, y)
        return feat, y, x.T @ x, x.T @ target

    def solve(self, A, b):
        scale = np.trace(A) / len(b)
        return np.linalg.solve(A + self.ridge * (scale or 1.0) * np.eye(len(b)), b)

    def fit(self, frames, *, leave_one_out=False):
        terms = [self.training_terms(f["R"], f["box"], f["U"]) for f in frames]
        A = sum(t[2] for t in terms)
        b = sum(t[3] for t in terms)
        self.coef_ = self.solve(A, b)
        self.intercept_ = float(np.mean([(y - x @ self.coef_).mean() for x, y, _, _ in terms]))
        if leave_one_out:
            # 拟合与评价都在帧内进行，截距在中心化后消失。
            pred = [x @ self.solve(A - a, b - v) for x, _, a, v in terms]
            self.loo_centered_ = np.concatenate([p - p.mean() for p in pred])
        return self

    def predict(self, R, box):
        """职责：给定结构，预测每个原子的 U（第四层的自检会用到它）。"""
        return self.featurize(R, box) @ self.coef_ + self.intercept_   # 线性模型：特征·系数 + 截距

    def pair_slopes(self, R, box):
        """职责：给出第四层要的六元组，其中 g 是解析梯度 ∂U_i/∂r_ij。

        输出：i, j, r, rhat, g_i, g_j
        为什么解析：U 是高斯壳层的和，对 r 求导有闭式，不必数值差分。
        导数：d/dr exp(-(r/σ)²) = (-2r/σ²)·exp(-(r/σ)²)
        """
        i, j, r, rhat = pair_geometry(R, box, self.rcut)    # 几何（和 featurize 用同一个 rcut）
        g = np.zeros_like(r)                                # (P,) 逐对的斜率累加器
        for c, s in zip(self.coef_, self.sigmas):           # 6 个壳层分别求导再相加
            g += c * (-2.0 * r / s ** 2) * np.exp(-(r / s) ** 2)
        return i, j, r, rhat, g, g.copy()                   # g_i 与 g_j 相同，但要分成两个数组返回


# ══════════════════════════════════════════════════════════════════════
# ④ 修正层：六元组 + X → 力 / virial / 应力
# ══════════════════════════════════════════════════════════════════════
def force_correction(n_atoms, X, i, j, rhat, g_i, g_j):
    """职责：算 ∂U/∂R 带来的那部分力（QE 打印的力里没有的那一项）。

    公式：ΔF_a = −Σ_i X_i ∂U_i/∂R_a
          逐对合并后  ΔF_a = Σ_j (X_a·g_a + X_j·g_j) · r̂_aj
    为什么写成逐对：这样内力自动抵消 —— ΣF = 0 是结构上保证的，不是数值凑出来的。
    """
    w = X[i] * g_i + X[j] * g_j      # (P,) 每对的权重：i 端出 X_i·g_i，j 端出 X_j·g_j
    F = np.zeros((n_atoms, 3))       # 力的累加器
    fpair = w[:, None] * rhat        # (P,3) 每个对贡献的力矢量，方向沿键
    # 必须用 np.add.at：同一个原子会出现在很多对里，普通 F[i] += 只加一次，会漏
    np.add.at(F, i, fpair)           # 作用在 i 上：+w·r̂
    np.add.at(F, j, -fpair)          # 作用在 j 上：−w·r̂（反向，保证 ΣF=0）
    return F


def virial_correction(i, j, r, rhat, g_i, g_j, X):
    """职责：算 U 耦合对 virial 的修正（数据集约定：virial = −σV）。

    公式：virial^U_ab = −Σ_pairs (X_i·g_i + X_j·g_j) · r_ij · r̂_a·r̂_b
    注意那个 r_ij：应变导数里带长度，漏了会差 2–6 倍
    （这个 bug 就是被下面的应变差分检查抓出来的）。
    """
    w = (X[i] * g_i + X[j] * g_j) * r        # 每对的权重；乘 r 后量纲变成 eV（力 × 长度）
    # 外积 r̂⊗r̂ 再按对求和 ⇒ 3×3 张量；einsum 比手写三重循环快，也比 outer 好读
    return -np.einsum("p,pa,pb->ab", w, rhat, rhat)


def stress_correction(i, j, r, rhat, g_i, g_j, X, volume):
    """职责：virial 换成应力：σ = −virial / V（单位 eV/Å³，乘 1602 得 kbar）。"""
    return -virial_correction(i, j, r, rhat, g_i, g_j, X) / volume   # 就是除以体积，符号已在上面处理


def jacobian_from_pairs(n_atoms, i, j, rhat, g_i, g_j):
    """职责：把逐对斜率拼成完整的 Jacobian  J[i, a, β] = ∂U_i/∂R_{a,β}。

    用途：① 量 σ_U' = RMS(J)，估计力修正的量级；② 走通用路径 F = −Σ_i X_i J[i]。
    为什么需要它：逐对实现只对“距离驱动”的模型成立；有了 J，任何模型都能算。
    """
    J = np.zeros((n_atoms, n_atoms, 3))      # (i, 原子 a, 分量 β)
    # 移动 R_j 会增大 r_ij ⇒ ∂U_i/∂R_j = +g_i·r̂；移动 R_i 则相反
    np.add.at(J, (i, i), -g_i[:, None] * rhat)     # ∂U_i/∂R_i = −g_i r̂
    np.add.at(J, (i, j), g_i[:, None] * rhat)      # ∂U_i/∂R_j = +g_i r̂
    # 对 U_j 来说，r_ij 增大同样是“把 j 推远”，所以 ∂U_j/∂R_j = +g_j·r̂
    np.add.at(J, (j, j), g_j[:, None] * rhat)      # ∂U_j/∂R_j = +g_j r̂
    np.add.at(J, (j, i), -g_j[:, None] * rhat)     # ∂U_j/∂R_i = −g_j r̂
    return J


def energy_u(U, X):
    """职责：算 U 耦合能量 Φ = Σ_i X_i U_i（不给任何修正，只是把它算出来）。"""
    return float(np.dot(X, np.asarray(U, float)))    # 点积：Σ X_i·U_i，返回标量


# ══════════════════════════════════════════════════════════════════════
# ⑤ 自检层：用数值斜率检验解析斜率，用对称性检验实现
# ══════════════════════════════════════════════════════════════════════
def finite_difference_check(R, box, X, u_model, delta=1e-4, seed=0, n_dirs=3):
    """职责：用数值差分检验解析力（抓符号错、漏项）。

    做法：沿随机方向走一小步，解析力做的功 F·δ 应等于 −[Φ(R+δ)−Φ(R−δ)]/2。
    返回：(最大相对误差, 各方向误差列表)；合格线 1e-6。
    """
    rng = np.random.default_rng(seed)                    # 固定种子：结果可复现
    i, j, r, rhat, gi, gj = u_model.pair_slopes(R, box)  # 解析梯度
    F = force_correction(len(R), X, i, j, rhat, gi, gj)  # 解析力
    errs = []                                            # 每个方向的相对误差
    for _ in range(n_dirs):
        d = rng.normal(size=R.shape)                     # 随机方向（48 维）
        d -= d.mean(0)                                   # 去掉整体平移：平移不改变能量，会污染差分
        d *= delta / np.linalg.norm(d)                   # 归一化，使位移长度 = delta
        # 中心差分：Φ 在 +d 和 −d 处的差，除以 2δ 就是能量沿 d 的斜率
        fd = (energy_u(u_model.predict(R + d, box), X)
              - energy_u(u_model.predict(R - d, box), X)) / 2.0
        ana = -float((F * d).sum())                      # 解析力做的功：−F·d 应等于上面的斜率
        errs.append(abs(fd - ana) / max(abs(fd), abs(ana), 1e-12))   # 相对误差（防除零）
    return max(errs), errs                               # 取最差的那个方向报出来


def strain_fd_check(R, box, X, u_model, delta=1e-5):
    """职责：用应变差分检验 virial（专门抓“漏长度因子 r_ij”这类错）。

    做法：给一个对称应变 ε，解析的 virial 应等于 −[Φ(ε+δ)−Φ(ε−δ)]/2δ。
    返回：(最大相对误差, 解析矩阵, 差分矩阵)；合格线 1e-6。
    """
    i, j, r, rhat, gi, gj = u_model.pair_slopes(R, box)  # 解析梯度
    W = virial_correction(i, j, r, rhat, gi, gj, X)      # 解析 virial（3×3）
    fd = np.zeros((3, 3))                                # 差分得到的 virial
    I = np.eye(3)                                        # 单位阵，用来拼应变
    for a in range(3):
        for b in range(a, 3):                            # 只算上三角（张量对称），再对称补齐
            # 对称应变：ε = δ/2 · (e_a e_bᵀ + e_b e_aᵀ)
            d = 0.5 * delta * (np.outer(I[a], I[b]) + np.outer(I[b], I[a]))
            # 应变作用在坐标和晶胞上：R → R(I+ε)、box → box(I+ε)
            phi_p = energy_u(u_model.predict(R @ (I + d), box @ (I + d)), X)
            phi_m = energy_u(u_model.predict(R @ (I - d), box @ (I - d)), X)
            fd[a, b] = fd[b, a] = -(phi_p - phi_m) / (2.0 * delta)   # 中心差分 + 负号（virial = −∂Φ/∂ε）
    scale = max(np.abs(W).max(), np.abs(fd).max(), 1e-12)            # 归一化尺度
    return float(np.abs(W - fd).max() / scale), W, fd                # 最大相对误差 + 两个矩阵


def rotate_check(R, box, X, u_model, seed=1):
    """职责：整体旋转后，修正力应该跟着旋转（抓“用了绝对坐标”这类错）。

    返回：旋转前后力的最大偏差；合格线 1e-10 eV/Å。
    """
    rng = np.random.default_rng(seed)                    # 固定种子
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))         # QR 分解拿到一个随机正交阵
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1                                    # 行列式为负是镜像，翻一列改成纯旋转

    i, j, r, rhat, gi, gj = u_model.pair_slopes(R, box)  # 旋转前的几何
    F1 = force_correction(len(R), X, i, j, rhat, gi, gj) # 旋转前的力

    i2, j2, r2, rhat2, gi2, gj2 = u_model.pair_slopes(R @ q.T, box @ q.T)  # 整体转过去
    F2 = force_correction(len(R), X, i2, j2, rhat2, gi2, gj2)              # 旋转后的力
    return float(np.abs(F2 - F1 @ q.T).max())            # 力是极矢量，应该满足 F2 = F1·qᵀ


def check_translation(F):
    """职责：净力应为零（抓“逐对累加写错”）。返回 |ΣF|，合格线 1e-12。"""
    return float(np.abs(F.sum(axis=0)).max())            # 把所有原子的力加起来，看最大值


def check_torque(R, F, box=None):
    """职责：力矩应为零 —— 但只对非周期团簇有意义。

    周期体系里不存在全局一致的展开坐标，“绕原点力矩”没有定义，
    所以这里直接抛错，而不是返回一个看起来正常的假数字。周期体系请用 rotate_check。
    """
    if box is not None:                                  # 传了晶胞 = 周期体系
        raise ValueError("力矩检查不适用于周期体系，请用 rotate_check()")
    Rc = np.asarray(R, float) - np.mean(R, axis=0)       # 先平移到质心为原点（力矩与原点无关，但这样稳）
    return float(np.abs(np.cross(Rc, F).sum(axis=0)).max())   # Σ r×F，取最大分量
