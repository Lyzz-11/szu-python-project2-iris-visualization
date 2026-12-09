# Project 2：Iris 分类器可视化

本项目使用 Matplotlib 展示 Iris 数据集上已拟合分类器的决策区域、类别概率、三维决策平面和三维概率场，并用课程提供的保存状态完成学习过程回放。项目对应课程 Project 2 的 Task 1--4。

## 1. 项目结构

```text
project2-visualization-student/
├── main.py                 # 课程提供的训练/预测主流程
├── tasks.py                # Task 1--3 的绘图函数，以及 Task 4 的绘图钩子
├── extension.py            # Task 4：保存状态回放与准确率曲线
├── check_submission.py     # 提交前检查：输出文件、图片尺寸、报告存在性
├── requirements.txt        # 依赖范围
├── requirements-lock.txt   # 本次实际验证的精确版本
├── data/
│   ├── learning_states.npz     # 课程提供：301 个三分类模型状态
│   └── learning_history.csv   # 课程提供：301 个 epoch 的训练/验证准确率
├── task-sources/           # 课程提供的 Task 1--4 说明页
├── report_assets/          # 报告用组合图
├── outputs/                # 6 张核心图 + 2 张扩展图
└── Project2_Report_李云舟.pdf
```

## 2. 数据、输入与输出

- **Iris 数据**：`sklearn.datasets.load_iris()` 内置数据，150 个样本、3 个类别、4 个特征，不需要联网下载。
- **二维任务**：输入为 `X[:, 2:4]`，即花瓣长度 $x_3$ 和花瓣宽度 $x_4$（cm）；输出为每个探针的类别、三类概率和观测样本的叠加图。
- **三维任务**：输入为 100 个非 setosa 样本的 `[x2, x3, x4]`，即花萼宽度、花瓣长度、花瓣宽度（cm）；输出为 $P(\text{virginica})=0.5$ 平面和三维概率场。
- **Task 4 数据**：`data/learning_states.npz` 和 `data/learning_history.csv` 由课程提供；`weights` 形状为 `(301, 2, 3)`，`biases` 形状为 `(301, 3)`，输入为标准化后的花瓣长度/宽度。

## 3. 环境

本项目在以下环境验证：

- Windows 11
- Python 3.12.14
- NumPy 2.5.5
- Matplotlib 3.11.2
- scikit-learn 1.9.1
- Pillow 12.3.0

如果使用 Python 3.12，安装：

```bash
python -m pip install -r requirements.txt
# 或复现实验的精确版本：
python -m pip install -r requirements-lock.txt
```

`requirements.txt` 给出兼容范围；`requirements-lock.txt` 给出实际验证版本。两者任选其一即可。

## 4. 运行

在项目根目录执行：

```bash
python main.py --completed
python extension.py
python check_submission.py
```

- `main.py --completed` 生成 Task 1--3 的 6 张核心图；如果仍有未实现函数，会以非零状态退出。
- `extension.py` 生成 Task 4 的 `learning_replay.png` 和 `learning_accuracy.png`。
- `check_submission.py` 检查 8 张输出图、图片尺寸和报告是否存在，并打印结果。

## 5. 代码结构与任务对应

| 文件/函数 | 对应任务 | 说明 |
|---|---|---|
| `tasks.plot_regions` | Task 1 | 二维预测区域 + 观测样本 |
| `tasks.plot_probabilities` | Task 1 | 三类概率面板，固定 0--1 色标 |
| `tasks.plot_boundary_3d` | Task 2 | 解 $w_2x_2+w_3x_3+w_4x_4+b=0$，画 0.5 平面 |
| `tasks.plot_probability_3d` | Task 3 | 11×15×11 探针上的 virginica 概率 |
| `tasks.draw_frame` | Task 4 | 用保存的 $(W,b)$ 画单帧预测区域 |
| `extension.py` | Task 4 | 回放 epoch 0/15/300，绘制准确率曲线 |
| `main.py` | 全流程 | 课程提供的划分、标准化、拟合和调度 |

关键设计：

- `main.py` 只负责拟合和预测，`tasks.py` 只负责绘图，二者分离。
- 标准化器只在 105 个训练样本上拟合，验证集和探针共用该标准化器。
- 二维比较固定 `random_state=42`、同一网格和同一坐标范围。
- 三维模型用全部 100 个非 setosa 样本拟合，是描述性几何展示，不是留出集评估。
- 二分类模型的 `classes_` 是 `[1, 2]`，代码按类别 ID 查找 virginica 列，而不是假定列号。

## 6. 输出

`outputs/` 中包含：

```text
logistic_regions.png
logistic_probabilities.png
forest_regions.png
forest_probabilities.png
boundary_3d.png
probability_3d.png
learning_replay.png
learning_accuracy.png
```

## 7. 结果摘要

- 二维留出集：逻辑回归 **41/45 = 91.1%**；随机森林 **43/45 = 95.6%**。
- 随机森林边界呈轴对齐台阶，逻辑回归边界平滑、线性，更容易解释。
- 三维二分类模型在 100 个非 setosa 样本上的训练准确率为 **97%**（描述性，无留出评估）。
- Task 4 回放：Epoch 0/15/300 的验证准确率为 **26.7% / 68.9% / 91.1%**。

## 8. 可复现性说明

- 随机种子固定为 42；二维划分为分层 70/30。
- 二维探针网格为 160×120；三维探针网格为 11×15×11。
- 所有图由 `main.py` 和 `extension.py` 直接生成，报告中的数值来自实际运行结果。
- 报告中的三维探针是合成模型输入，不是新的观测数据。

## 9. 已知限制

- 单次 45 样本验证使准确率估计有噪声，未做重复交叉验证。
- 二维只使用花瓣长度和宽度，丢弃了花萼信息。
- 随机森林概率未做校准。
- 三维模型没有留出评估，仅用于解释几何形状。
- Task 4 只展示 3 个保存状态，不是完整动画。

## 10. 提交信息

- 作者：李云舟（2025681110）
- 报告：`Project2_Report_李云舟.pdf`（7 页，中文）
- GitHub 仓库：<https://github.com/Lyzz-11/szu-python-project2-iris-visualization>
- 仓库为 Public，助教和老师可直接访问

推送步骤见 `GITHUB_SETUP.md`。
