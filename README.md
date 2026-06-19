# Data Shapley Reproduction

复现 Ghorbani & Zou, *Data Shapley: Equitable Valuation of Data for Machine Learning* (ICML 2019, [arXiv:1904.02868](https://arxiv.org/abs/1904.02868))。

完整实验记录与结果分析见 [`REPORT.md`](./REPORT.md)。

## Project Structure

```
├── datashapley/
│   ├── __init__.py
│   ├── tmc_shapley.py            # TMC-Shapley 主算法（截断蒙特卡洛）
│   ├── gradient_shapley.py       # 梯度近似版本（需 PyTorch，可选）
│   └── utils.py                  # 数据移除 + 绘图工具
├── experiments/
│   ├── run.py                    # 最小可复现脚本（digits 子采样）
│   └── mnist_lr.py               # 完整实验（digits / MNIST）
├── outputs/
│   ├── shapley_values.npy        # 每个训练样本的 Shapley 值
│   ├── shapley_histogram.png     # Shapley 值分布
│   └── removal_experiment.png    # 论文 Figure 2 复现
├── Data Shapley, Equitable Valuation of Data for Machine Learning.pdf  # 原论文
├── CLAUDE.md
├── REPORT.md                     # 详细实验报告
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

两个入口脚本，均接受 `--samples` / `--iterations` / `--seed`（默认 42）。

```bash
# 1. 快速跑一遍（sklearn digits，离线，几分钟）
python experiments/run.py --samples 200 --iterations 300

# 2. 中等规模（离线）
python experiments/mnist_lr.py --dataset digits --samples 500 --iterations 200

# 3. 完整实验（离线，约 15–20 分钟，对应 REPORT.md 结果）
python experiments/mnist_lr.py --dataset digits --samples 1500 --iterations 1000 --seed 42

# 4. MNIST 版本（需要联网，从 OpenML 下载）
python experiments/mnist_lr.py --dataset mnist --samples 1000 --iterations 300
```

产出写入 `outputs/`：`shapley_values.npy`、`shapley_histogram.png`、`removal_experiment.png`。

### Gradient Shapley（PyTorch，可选）

`datashapley/gradient_shapley.py` 是论文 §3.2 的梯度近似版本，跑神经网络比 TMC 重训快得多。**没有配套 CLI**，作为库函数调用：

```bash
pip install torch torchvision      # 额外依赖
```

```python
from datashapley.gradient_shapley import gradient_shapley
# train_loader / val_loader 必须用 torch.utils.data.TensorDataset 包装
sv = gradient_shapley(model, train_loader, val_loader, n_epochs=3, lr=0.01)
```

注意：当前实现是简化版，完整复现请参考[官方代码](https://github.com/amiratag/DataShapley)。
