# 翼型检索与条件强化学习优化

本项目在固定工况下，根据目标升力、面积区间、厚度约束和目标权重筛选起始翼型，再用 FiLM-PPO 调整 14 个 CST 系数。训练与评估共享可行性判断和设计评分，初始翼型也参与最终选择。

## 先试一次离线检索

在仓库根目录运行以下命令。只需 Python 3.10–3.12 和 NumPy。

```powershell
python -m pip install "numpy>=1.24,<3"
python -m scripts.demo_retrieval --task cruise --target-cl 0.8
```

示例用拟合的翼型几何和模拟气动系数演示筛选过程。把目标改成 `1.5` 可以观察没有可行候选时的行为。示例不会调用求解器或付费接口。

## 运行测试

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
```

默认测试使用临时生成的数据。正式训练需要另外准备冻结协议、候选库和 XFOIL。加载已训练策略还需要对应种子的模型与训练记录。具体目录见[实验说明](experiments.md)。

## 如何理解计算成本

提出一次几何修改算一次设计尝试。几何不合格时可在运行 XFOIL 前拒绝该修改。已经启动但未收敛的求解也计入调用数。比较在线细化成本时，起点验证单独计量，提前结束的轨迹沿用已选翼型。

[返回项目主页](../README.md)
