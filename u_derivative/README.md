# 将 MLU 与条件能量模型接入 DeepU

适配目标为 [wccc-phys/deepmd-kit 的 dp+u-dev 分支，提交 4063e36a](https://github.com/wccc-phys/deepmd-kit/tree/4063e36a885d4fddd157acf3784b50a728657d39)。本目录提供 Python 层的 PyTorch eager 适配器，直接使用该分支的两个原生模型对象。核心代码在 [deepmd_bridge.py](deepmd_bridge.py)，仅依赖 PyTorch。原有 NumPy 参考算法见 [REPORT.md](REPORT.md)。

## 快速开始

在项目根目录运行。GitHub 代码补丁不含研究数据、权重或本地结果。单元测试只依赖 NumPy。其余验证需要本地 Fe 数据，DeepMD 部分还需安装指定分支和匹配的 PyTorch。

```powershell
python -m unittest u_derivative.test_response -v
# 在单独的 DeepMD 源码目录中使用时，把下一行改为本地 Fe 数据根目录。
# $env:U_DERIV_ROOT = 'D:\research\Fe'
python -m u_derivative.qe_response
python -m u_derivative.verify_deepmd
```

数据根目录包含 `analysis_summary.json`、`atomic_data/atomic_data/<体系>/set.000/hp_calc/frame_XXXX/Fe.scf_new.out` 和 `atomic_data/atomic_data_relabeled/<体系>/set.000/*.npy`。仅覆盖 `U_DERIV_DATASET` 时需自行确保 QE 输出与替代数组来自相同数据集。

## 占据矩阵监督

[qe_response.py](qe_response.py) 仅支持共线、自旋极化、atomic 投影的 Dudarev Fe-3d 数据。只读取最后一个自洽结束标志后的双自旋矩阵，按原始编号、U 和 Hubbard 能量核对。每个原子的响应为 Xᵢ = ½ Σσ Tr[nᵢσ − (nᵢσ)²]。这里的平方是矩阵乘法。该公式要求电子态自洽、投影定义固定，采用对应的变分自由能，且参考能无额外 U 依赖。

标签在 `results/qe/<体系>/set.000/` 下。逐原子 `dedu.npy` 形状为 [帧数,N]，`occupation.npy` 为 [帧数,N,2,5,5]，`source_frame.npy` 保存原始帧号。以重标注数组行号取样，U、响应与坐标必须共用所有帧和原子的打乱索引。1000 K 下原始帧 0075 未收敛，重标注数组不含该帧。

`results/qe/reconstruction.csv` 记录 ΣUᵢXᵢ 与 QE Hubbard 能量的差值。0.05% 是本项目选取的复核提示值，超出后仍保留原标签，不重新归一化。文本矩阵只有三位小数。独立 0.05% 阈值不代表物理精度保证。该目录下的力表使用原有高斯参考模型配合占据矩阵响应。旧的 `run_tests.py` 分析仍使用同帧平均响应，便于对照。

## 1. 对接现有模型

在装有该分支 PyTorch 后端的环境中，从项目根目录导入。下例的 `mlu` 和 `ener` 分别为已加载权重的 PropertyModel 与 EnergyModel，需使用相同的元素顺序、设备和精度。

```python
from u_derivative.deepmd_bridge import DeepU
from u_derivative.run_tests import evaluate_fe

model = DeepU(mlu, ener).eval()
pred = model(coord, atype, box=box, fparam=temperature)
force = pred["force"]              # 已含附加力，禁止再次累加
delta = pred["force_u"]
virial = pred["virial"]            # 全局，按分支约定展平为 9 个元素
metrics = evaluate_fe(model)       # 可选，仅供本项目的逐原子 Fe 数据
```

传入 `coord` 形状为 [B,N,3] 或 [B,3N]，`atype` 为 [B,N] 的整数张量，`box` 为 [B,3,3] 或 [B,9]。本项目的 `fparam.npy` 提供 [B,1] 的温度。正式评估按模型训练时的单位传参，归一化交由各自网络处理。

| 模式 | MLU 配置 | 选取 MLU 输出 | 能量 fitting 配置示例 |
|---|---|---|---|
| 逐原子 Fe | `intensive=False` | `atom_uparam` [B,N,1] | `uparam_mode="atomic", default_uparam=3.4` |
| 每帧单个 U | `intensive=True` | `uparam` [B,1] | `uparam_mode="frame", default_uparam=3.4` |

**先确认 `ener.get_dim_uparam() == 1`。** 该提交在 [fitting.py](https://github.com/wccc-phys/deepmd-kit/blob/4063e36a885d4fddd157acf3784b50a728657d39/deepmd/pt/model/task/fitting.py#L621-L629) 通过 `default_uparam` 是否为空来启用 U 输入。只设置 `numb_uparam=1` 会导致该维度仍为 0。表中的 3.4 仅作构造示例，适配器每次调用都显式传入实际 U。已按无 U 架构训练的模型不能靠修改属性补出该输入列。

## 2. 力、Virial 与标签

分支的 [PropertyModel](https://github.com/wccc-phys/deepmd-kit/blob/4063e36a885d4fddd157acf3784b50a728657d39/deepmd/pt/model/model/property_model.py#L52-L85) 和 [EnergyModel](https://github.com/wccc-phys/deepmd-kit/blob/4063e36a885d4fddd157acf3784b50a728657d39/deepmd/pt/model/model/ener_model.py#L70-L105) 各自建立扩展坐标。能量模型只对它自己的扩展坐标求导，因此其原生力是固定 U 的偏导。适配器保留该结果，再对 MLU 的坐标与虚拟应变计算一次向量与 Jacobian 的乘积。

| 动态输出 | 定义 |
|---|---|
| `uparam`、`dE_dU` | 能量模型实际接收的 U 及整胞能量对它的偏导，二者形状相同 |
| `force_fixed_u`、`force_u`、`force` | 固定预测 U 的力、附加力及其和，单位 eV/Å |
| `virial_fixed_u`、`virial_u`、`virial` | 固定预测 U 的 Virial、附加项及其和，单位 eV |

**用 QE 标签训练或比较时显式传入 U。** 这样会跳过 MLU，并切断外部 U 的坐标依赖。固定模式保留 `dE_dU`，省略 `force_u` 和 `virial_u`。动态模式的 `force_fixed_u` 使用预测 U，通常与标签 U 不同。

```python
model.train()
fixed = model(coord, atype, box=box, fparam=temperature, uparam=u_label)
loss_f = (fixed["force"] - qe_force).square().mean()
loss_f.backward()  # 固定 U 的监督只经过条件能量网络
```

在逐原子模式下，可以用以下代码替代上面的固定 U 训练示例。调用方提供已对齐的浮点张量 `x_label` 和 `u_label`，形状均为 [B,N] 或 [B,N,1]。可用 `mask` 指定有效位点。权重由训练脚本选择，固定 U 模式不会训练独立的 MLU，MLU 仍须单独监督。

```python
model.train()
fixed, loss_x = model.response_loss(
    coord, atype, box, fparam=temperature,
    u_label=u_label, dedu_label=x_label,
)
loss_f = (fixed["force"] - qe_force).square().mean()
loss = weight_f * loss_f + weight_x * loss_x
loss.backward()
```

这是 Python 训练循环接口。仅放入 `dedu.npy` 不会使原生 `dp train` 自动加载响应标签。验证脚本直接从 QE 重新提取标签，检查 dE/dU 的损失能回传至条件能量网络。

本项目的 `evaluate_fe` 默认写入 `results/deepmd/`。其中 `per_atom.csv` 和 `per_frame.csv` 使用预测 U 下的模型力，`metrics.json` 分别统计 U 误差、标签 U 下的能量、力和 dE/dU 误差，以及动态 U 的修正幅度。缺少完整力参考时不报告动态力 RMSE。原始 `results/` 中的分析和图继续对应高斯参考模型。

## 3. 运行验证

在项目根目录执行。第一条需要已安装的目标分支与 PyTorch，后两条可以独立运行。

```powershell
python -m u_derivative.verify_deepmd
python -m u_derivative.smoke_test
python -m u_derivative.adapters
```

[verify_deepmd.py](verify_deepmd.py) 使用固定种子的微型 se_e2_a 模型和真实 Fe 结构。验证程序仅为防止未训练网络的 tanh 饱和，将温度除以 1000，不改变数据文件。两种模式分别验证全部 156 帧的力与复合能量梯度。每个温度取首帧，检查首个原子三个力分量、九个应变分量、首个 U 响应、周期镜像归并及两个网络的反向传播。结果为 [deepmd_validation.json](results/deepmd_validation.json)，记录的是最大绝对偏差，不能作为训练精度。

本次在 Windows CPU、PyTorch 2.11.0 下使用指定提交的 Python 源码和临时运行配置验证，无需加载编译算子。验证脚本面向 CPU 双精度环境。适配器支持原生 `forward`，以及两模型邻居表规格相同的单进程 `forward_lower`。后者输出 `extended_force`，各力分量保留扩展原子顺序，调用方按 mapping 归并一次。动态模式只返回全局 Virial。暂不支持 orbital、MLUV 多通道、跨进程通信、TorchScript 导出和 LAMMPS。请使用 `.eval()`，不要用 `torch.inference_mode()` 关闭求导。
