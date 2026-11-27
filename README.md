# MNIST NumPy Lab

从零实现 MNIST 分类：经典机器学习、MLP、CNN、模型集成和手工特征。核心学习过程、梯度、卷积、批归一化及优化器均使用 NumPy 手写；Pillow 用于图像读写，Matplotlib 用于绘图。

本 README 是项目唯一的说明文档，合并了原实验记录、方案设计、提交说明和复盘。原始冗长日志、邮件、课程材料、报告草稿、数据缓存和重复压缩包未收入仓库。结构化实验结果和模型文件保留在各方案目录中。

## 1. 快速使用

推荐 Python 3.11。以下命令均在仓库根目录执行，路径含中文时保留引号。

```bash
python -m pip install -r requirements.txt
python data/mnist/fetch_mnist.py
python tools/predict.py --model cnn --images data/mnist/png/test --output predictions_cnn.csv
python tools/predict.py --model mlp --images data/mnist/png/test --output predictions_mlp.csv
```

数据下载会校验压缩文件大小、MD5、IDX 头和数组形状；`--no-png` 可跳过公开测试图片导出。训练数据和公开测试数据不随仓库分发。

两套推理包均有 `load_model(model_dir)` 和 `predict(model, image_dir, output_csv)` 接口，可独立使用。输出列为 `filename,predicted_label`，文件按名称排序。输入约定为 28×28 灰度 PNG、黑底白字；CNN 另有尺寸与极性容错，MLP 对尺寸严格检查。

```python
# 在 inference/cnn 或 inference/mlp 目录内运行
from submission import load_model, predict
model = load_model("model")
predict(model, "path/to/images", "predictions.csv")
```

## 2. 目录与保留范围

| 目录 | 内容 |
| --- | --- |
| `experiments/01_classical_ml/` | 增强 kNN、Softmax、线性 SVM：实现、预处理、模型和调参 CSV |
| `experiments/02_mlp/` | BN 深层 MLP、普通浅层 MLP：训练、梯度检查、模型、多种子/早停实验 |
| `experiments/03_cnn/` | Modern-LeNet、Ciresan-MC、NIN-Micro：卷积层、增强、训练、TTA、模型及消融结果 |
| `experiments/04_ensemble_tree/` | 已实现的五 CNN 硬投票；目录名称沿用原研究路线，未包含树模型实现 |
| `experiments/05_feature_aug/` | HOG-SVM、特征流水线、自检、超参网格与消融结果 |
| `inference/cnn/` | 原 `submit` 的独立 CNN 训练与预测代码、权重和预处理参数 |
| `inference/mlp/` | 原 `new_submit` 的独立简化 MLP；是另一套交付方案，不覆盖 CNN |
| `data/mnist/fetch_mnist.py` | 数据下载、完整性校验、NPY 解码与 PNG 导出 |
| `assets/` | 已有学习曲线、类别表现和错误样例图 |
| `results/analysis/` | 错误对、类别、形变探针等数值分析 |
| `results/source_map.json` | 保留文件与原项目的对应关系 |
| `tools/` | 统一预测入口、kNN 大模型还原工具与项目检查 |

各实验目录自包含，保留同名模块以兼容原训练脚本；请单独运行脚本，不要将不同方案的 `cnn`、`layers`、`common` 等模块混用。集成代码已处理成员间的模块隔离。

## 3. 已实现方案与实测结果

大多数研究实验使用官方 60,000 张训练图像内部的 **48,000/12,000 分层划分**，种子 `20241005`。表内指标来自已有 CSV/JSON/README，**不是本次重新训练的结果**。精度仅在相同数据划分、同一评估流程内比较。

| 方案 | 主要方法 | 已有验证准确率 | 错误数 / 12,000 | 证据与状态 |
| --- | --- | ---: | ---: | --- |
| 增强 kNN | 水平去斜、居中、PCA-64、9 倍原型、k=9 距离加权 | 98.8917%¹ | 133¹ | `01_classical_ml/方案A_增强kNN/results.csv` 定档记录；原存盘错集另为 136 错 |
| Softmax | 像素 /255、自实现交叉熵和 Adam；定档无增强、无标准化 | 92.45% | 906 | `方案B_Softmax/results.csv`，EXP-01-B-03 |
| 线性 SVM | Crammer–Singer 多类间隔、投影约束、逐像素标准化 | 92.05% | 954 | `方案C_线性SVM/results.csv`，C-13 定档；另一批大小试验为 92.23% |
| BN-Deep-MLP | 784→512→256→128→10、BN、ReLU、Dropout、Adam | 98.65% | 162 | `02_mlp/方案A_BN-Deep-MLP/run_summary.json` |
| Shallow-Plain | 784→512→256→10、ReLU、Dropout、Adam | 98.5333% | 176 | `02_mlp/方案B_Shallow-Plain/run_summary.json` |
| Modern-LeNet | 两段卷积/BN/ReLU/池化、FC128；水平去斜、仿射副本×2 | 99.5333% | 56 | `03_cnn/方案A_Modern-LeNet/runs/EXP-03-A-04/`，epoch 18 |
| Ciresan-MC | 20C5→40C5→FC150；弹性形变、32×32 输入 | 99.45% | 66 | `03_cnn/方案B_Ciresan-MC/runs/EXP-03-B-03/` |
| NIN-Micro | mlpconv、1×1 卷积、全局平均池化，30,474 参数 | 99.2083% | 95 | `03_cnn/方案C_NIN-Micro/runs/EXP-03-C-01/` |
| CNN 投票集成 | 五成员等权硬投票；主成员 9 视平移 TTA | **99.6667%** | **40** | `04_ensemble_tree/方案A_CNN投票集成/runs/EXP-04-A-01/` |
| HOG-SVM | HOG324+投影112+zoning69+矩10，515 维，不做 PCA | 98.8167% | 142 | `05_feature_aug/方案A_HOG-SVM/runs/EXP-05-A-08/` |

¹ kNN CSV 只记录四位小数 `0.9889`；133 错来自原实验总结，不能从该四位小数唯一反推。发布时保留了 CSV、模型、PCA 和原错集，没有将 133 错宣称为现存模型已重验的结果。该模型后来被限幅消融覆盖的可能性需要通过完整验证重新确认。

独立交付包的口径另列：

| 推理包 | 已有验证结果 | 已有公开测试结果 | 来源 |
| --- | --- | --- | --- |
| `inference/cnn` | 99.5333%，56 / 12k | 99.45%，55 / 10k | 原 CNN 提交说明，定档后公开测试；本次检查另记录于 `results/verification.json` |
| `inference/mlp` | 98.4833%，182 / 12k | 98.55%，145 / 10k | 原较晚 MLP 提交说明；训练 46 epoch、选 epoch 38，按验证交叉熵选模型 |

`inference/mlp` 与研究版 Shallow-Plain 的权重、训练随机流和选点流程不同；不要把 176 错与 182 错混为一项。集成目前只有同一研究验证集上的结果，未宣称公开测试准确率。反复用于调参的验证集成绩也不能替代新的独立测试。

## 4. 复现主要方案

先下载 NPY 数据；为避免覆盖历史结果，支持输出目录的脚本使用 `local_runs/`。不支持输出重定向的研究脚本会在自身目录写入结果，建议另开工作副本运行。

```bash
# 独立 CNN：定档配置已是默认参数，完整训练约数小时
python inference/cnn/train.py --data data/mnist/npy --out local_runs/cnn

# 独立 MLP：默认最多 50 epoch，按验证损失早停
python inference/mlp/train.py --data data/mnist/npy --out local_runs/mlp

# kNN：先恢复随仓库保存的大模型；从零训练时使用定档参数
python tools/restore_knn.py
python "experiments/01_classical_ml/方案A_增强kNN/train.py" --outdir local_runs/knn --k 9 --deskew_mode horizontal --aug 9 --pca_dim 64

# 两个线性基线
python "experiments/01_classical_ml/方案B_Softmax/train.py" --outdir local_runs/softmax --aug 1 --std_mode none
python "experiments/01_classical_ml/方案C_线性SVM/train.py" --outdir local_runs/svm --aug 1 --loss cs --lr 0.003 --batch_size 256 --std_mode per_pixel

# 研究版 MLP：各方案保存自己的结果
python "experiments/02_mlp/方案A_BN-Deep-MLP/train.py" --monitor val_acc --patience 10
python "experiments/02_mlp/方案B_Shallow-Plain/train.py"

# 三个 CNN 架构与 Modern-LeNet 弹性增强消融
python "experiments/03_cnn/方案A_Modern-LeNet/train.py" --aug 2 --out local_runs/modern_lenet
python "experiments/03_cnn/方案A_Modern-LeNet/train.py" --aug 2 --aug-mode elastic --elastic-sigma 6 --elastic-alpha 1 --out local_runs/lenet_elastic
python "experiments/03_cnn/方案B_Ciresan-MC/train.py" --out local_runs/ciresan
python "experiments/03_cnn/方案C_NIN-Micro/train.py" --out local_runs/nin

# HOG-SVM：使用不同实验编号，保护已归档模型
python "experiments/05_feature_aug/方案A_HOG-SVM/train.py" --exp-id LOCAL-HOG --no-pca --lam 1e-5 --aug-mult 4

# 五 CNN 集成：使用仓库内已有成员模型，无需重新训练
python "experiments/04_ensemble_tree/方案A_CNN投票集成/eval_val.py" --exp-id LOCAL-ENSEMBLE
```

部分脚本默认值是初始实验配置，而非最终定档配置；例如研究版 Modern-LeNet 默认 `--aug 0`，重现 A-04 需显式 `--aug 2`。`inference/cnn/train.py` 则已经将定档参数设为默认值。研究脚本支持 `--smoke`，其中 CNN 的参数是样本数量，MLP 和经典模型的是开关；详见各自 `--help`。

kNN 原型包原始大小 112,752,762 字节，超过 GitHub 单文件限额，因此在 `model/knn_protos.npz.parts/` 中按 16 MiB 分块。还原工具逐块校验 SHA-256，再校验整文件；训练数据缓存和优化器恢复状态无需上传。所有其他权重可以直接加载。不同 BLAS、线程数或平台可能产生浮点差异，不保证逐字节重训相同。

## 5. 实验结论与失败经验

- **预处理必须随模型保存。** 水平去斜、居中、标准化的顺序和拟合数据会影响结果；CNN 的 BN 运行均值/方差也属于模型。任何参数都只能用训练子集拟合。
- **CNN 的优势主要由任务结构与增强共同形成。** Modern-LeNet 无增强为 82 错，仿射增强后为 56 错；增加弹性增强为 58 错，没有在该验证集上优于仿射方案。不能由此断言弹性形变普遍无效。
- **更小的网络未必更快或更准。** NIN-Micro 将参数压至约 3 万，但本次记录训练约 5.25 h，验证错误 95，体现容量与算子效率的共同限制。
- **集成保留了互补错误的信息。** 无 TTA 的五成员硬投票为 42 错，主成员加入 9 视 TTA 后为 40 错。当前结果支持该固定组合的价值；额外推理成本需单独权衡。
- **手工特征的主贡献来自 HOG。** 原特征阶梯中 HOG 约贡献 4.94 个百分点，其余投影、zoning 和矩合计约 0.35 点；该数字适用于该消融基线。
- **PCA 的问题是保留维数和判别信息。** HOG-SVM 中取消 PCA-200 后由 162 错降至 142 错；k=320 与不降维的差异较小，不能总结为“PCA 一律有害”。
- **增强对不同模型的收益不同。** Softmax 的定档选择关闭增强和标准化；不能把 CNN 的增强配置直接移植给线性分类器。
- **冒烟测试必须跨数据块。** HOG 初版出现特征与标签行布局错位，验证仅约 14.59%；这是代码缺陷，已从有效实验产物中排除。应同时检查布局版本、缓存键与类别一致性。
- **区分历史最优与已锁定模型。** 线性 SVM 批大小试验与 HOG 去斜不限幅试验有更高的单点成绩，但原实验未将其设为定档；总结不自动将最高一行替换为最终方案。

原文件内的 McNemar 检验和多次验证比较属于探索分析；多重比较、验证集复用和样本依赖使其不应被解释为新的独立确认。

![Modern-LeNet 仿射增强训练曲线](assets/EXP-03-A-04_curves.png)

## 6. 尚未实现但有价值的扩展

以下保留为设计提要，没有对应可运行实现或实测成绩，不与上表混列。原设计里的预测准确率与工时属于估算，未作为实验结果保留。

| 方向 | 可执行的下一步 | 核心判别问题 |
| --- | --- | --- |
| Softmax 二次特征 | PCA-40 后加入显式二次交互项，再训练线性模型 | 提升是否来自非线性表示，且是否值得新增内存 |
| RFF 核近似 | PCA-64→随机 Fourier 特征 1024–4096→Softmax/SVM | 在相同划分下能否超过 kNN/HOG；必须只用训练数据拟合 |
| 宽 MLP + 几何增强 | 784→1024→512→10，去斜与仿射增强 | 架构容量与增强各自带来多少收益 |
| Extra-Trees | 像素、投影、zoning 特征，自行实现随机树与投票 | 与现有 CNN 相比是否有独立的解释或效率价值 |
| TreeBoost | 多类对数损失、分箱、Newton 叶更新 | 自实现复杂度与验证收益是否匹配 |
| 异构 Stacking | 不同基础模型生成五折 OOF 预测，再训练元分类器 | 必须避免用同一验证集既训练元模型又评估 |
| HOG+RFF+Softmax | 手工特征→PCA-128→RFF-4096→Softmax | 核近似是否补足线性 HOG 的分类边界 |
| 全特征+MLP | 扩展到约 1063 维→PCA-320→MLP | 是否保留 HOG 优势，又避免损失空间结构 |

## 7. 检查与数据来源

```bash
python tools/check_project.py
```

检查包含 Python 语法、全部训练入口 `--help`、结构化结果与分块校验、跨方案划分一致性、独立推理接口、模型加载与 CNN 集成的小样本推理；若本地有 MNIST 训练数组，还可做完整验证。具体执行结果写入 `results/verification.json`，与原历史指标分开记录。

MNIST 数据来自 [MNIST 原始介绍](https://yann.lecun.com/exdb/mnist/) 所述数据集，下载使用 [OSSci 镜像](https://ossci-datasets.s3.amazonaws.com/mnist/) 或 [CVDF 镜像](https://storage.googleapis.com/cvdf-datasets/mnist/)。校验摘要对照了 [Torchvision 的 MNIST 数据源清单](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)，修正了原下载脚本中训练标签的错误 MD5；这不引入 Torchvision 运行依赖。本仓库上传项目实现及其训练产物，不附带课程讲义、私人邮件、学号和原课程报告。未另外指定开源许可证。
