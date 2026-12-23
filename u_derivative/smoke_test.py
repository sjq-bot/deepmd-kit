"""单帧自检，验证逐对实现、完整 Jacobian、有限差分及对称性。"""
import numpy as np

if __package__:
    from . import ucorr
    from .run_tests import example_frame
else:
    import ucorr
    from run_tests import example_frame


def main():
    R, box, U, X = example_frame()
    model = ucorr.DensityUMap().fit([dict(R=R, box=box, U=U)])
    i, j, r, rhat, gi, gj = model.pair_slopes(R, box)    # 六元组：对索引/距离/方向/两端斜率
    dF = ucorr.force_correction(len(R), X, i, j, rhat, gi, gj)  # 修正力（逐对实现）
    W = ucorr.virial_correction(i, j, r, rhat, gi, gj, X)       # virial 修正（3×3，eV）
    sig = ucorr.stress_correction(i, j, r, rhat, gi, gj, X, abs(np.linalg.det(box)))  # 应力 = −W/V
    J = ucorr.jacobian_from_pairs(len(R), i, j, rhat, gi, gj)   # 把逐对斜率拼成完整 Jacobian

    # 用 Jacobian 走通用式 F = −Σ_i X_i J[i]，它必须和逐对实现给出同一个答案
    dF_generic = -np.einsum("i,iax->ax", X, J)           # i=原子，a=原子，x=分量

    np.testing.assert_allclose(dF, dF_generic, atol=1e-12)
    np.testing.assert_allclose(sig, -W / abs(np.linalg.det(box)), atol=1e-12)
    fd, _ = ucorr.finite_difference_check(R, box, X, model)
    sfd, _, _ = ucorr.strain_fd_check(R, box, X, model)
    net = ucorr.check_translation(dF)
    rotation = ucorr.rotate_check(R, box, X, model)
    print(f"力差分 {fd:.2e}，应变差分 {sfd:.2e}，净力 {net:.2e}，旋转误差 {rotation:.2e}")
    if not (fd < 1e-6 and sfd < 1e-6 and net < 1e-12 and rotation < 1e-10):
        raise AssertionError("单帧自检未通过")


if __name__ == "__main__":
    main()
