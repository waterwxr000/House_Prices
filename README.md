# 🏠 House Prices：Stacking 房价预测

> **Kaggle House Prices - Advanced Regression Techniques** 房价预测项目

本项目基于 Ames Housing 数据集，完成从探索性数据分析、特征工程、单模型基线，到多模型 Out-of-Fold（OOF）预测与 Ridge 元学习器 Stacking 的完整建模流程。项目通过组合 XGBoost、LightGBM、Ridge 与 Lasso 等模型，提升房价回归预测的稳定性与泛化能力。

---

## 🧰 核心技术栈

| 类别 | 技术 / 工具 | 主要用途 |
| :--- | :--- | :--- |
| 编程语言 | Python | 数据处理、建模与流程编排 |
| 数据处理 | Pandas、NumPy | 数据清洗、缺失值分析与特征变换 |
| 机器学习 | Scikit-learn | 预处理、交叉验证、线性模型与评估 |
| 梯度提升 | XGBoost、LightGBM | 非线性基础模型与特征交互学习 |
| 交互开发 | Jupyter Notebook | 分析、实验与结果可视化 |

## 📁 项目结构

```text
House_Prices/
├── data/
│   ├── raw/                  # Kaggle 原始数据（train.csv、test.csv 等，不提交至 Git）
│   └── processed/            # 特征工程与建模生成的中间数据
├── notebooks/
│   ├── 0000_eda.ipynb        # 探索性数据分析与数据质量检查
│   ├── 0100_baseline.ipynb   # 基线模型与交叉验证
│   ├── 0201_xgboost_fe.ipynb # 特征工程与 XGBoost 实验
│   ├── 0300_stacking.ipynb   # 多模型 OOF 预测与 Stacking
│   ├── 0400_submit_compare.ipynb # 提交结果比较与检查
│   ├── constants.py          # 路径、列名和全局常量
│   └── utils/                # 可复用的特征工程工具
├── models/                   # 训练产物、OOF 与测试集预测（不提交至 Git）
├── submissions/              # 最终提交文件（不提交至 Git）
├── .gitignore                # Git 忽略规则
└── README.md                 # 项目说明与使用指南
```

> 📌 `data/processed/`、`models/` 与 `submissions/` 主要由 Notebook 运行后生成；原始数据、模型产物和提交文件均已通过 `.gitignore` 排除。

## 📥 数据说明

项目遵守数据与仓库分离规范，**未将 Kaggle 原始数据上传至 GitHub**。由于竞赛规则限制，使用者需要自行前往 Kaggle 下载数据。

1. 打开 [Kaggle House Prices 数据页面](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)。
2. 登录 Kaggle 并下载竞赛数据。
3. 将数据文件放入项目根目录下的 `data/raw/`。

| 文件 | 必需性 | 说明 |
| :--- | :---: | :--- |
| `train.csv` | ✅ | 训练集，包含特征与目标变量 `SalePrice` |
| `test.csv` | ✅ | 测试集，用于生成最终预测 |
| `sample_submission.csv` | ✅ | 提交格式样例 |
| `data_description.txt` | 💡 | 字段说明，建议下载以辅助特征理解 |

正确的数据目录示例：

```text
data/raw/
├── train.csv
├── test.csv
├── sample_submission.csv
└── data_description.txt
```

## ⚙️ 环境与依赖

建议使用 Python 虚拟环境，避免不同项目之间的依赖冲突。

### 1. 创建虚拟环境

```bash
python -m venv .venv
```

### 2. 激活虚拟环境

**Linux / macOS：**

```bash
source .venv/bin/activate
```

**Windows PowerShell：**

```powershell
.venv\Scripts\Activate.ps1
```

### 3. 安装项目依赖

```bash
pip install -r requirements.txt
```

### 4. 启动 Jupyter Notebook

```bash
jupyter notebook
```

然后从 `notebooks/` 目录依次打开并运行以下 Notebook。

## 🧠 模型方案与运行步骤

### 1. 特征工程

模型流程包含以下特征处理步骤：

- **语义化缺失值填补**：根据字段含义区分“真正缺失”和“不存在该设施”，例如用 `0` 或 `None` 表示无地下室、无车库、无泳池等状态。
- **复合特征构造**：构造 `TotalSF`、`TotalBath` 等聚合特征，综合反映房屋面积与卫浴配置。
- **偏态特征变换**：对右偏连续变量执行 `log1p` 变换，降低极端值影响并改善线性模型表现。
- **类别编码**：对有序类别保留其顺序信息，对无序类别进行编码，使其能够进入树模型和线性模型。

### 2. 集成策略

项目采用 **OOF + Ridge Meta-Learner** 的两层 Stacking 方案：

| 层级 | 模型 / 方法 | 作用 |
| :--- | :--- | :--- |
| 基础层 | XGBoost | 捕捉非线性关系与特征交互 |
| 基础层 | LightGBM | 高效拟合复杂结构化数据 |
| 基础层 | Ridge | 提供稳定的线性预测信号 |
| 基础层 | Lasso | 利用稀疏正则化控制过拟合 |
| 元学习层 | Ridge | 学习各基础模型 OOF 预测的最优组合权重 |

训练阶段通过交叉验证生成基础模型的 OOF 预测，避免元学习器直接使用基础模型在训练集上的拟合结果；随后使用基础模型对测试集进行预测，并由 Ridge 元学习器生成最终房价预测。

### 3. 推荐运行顺序

请在完成数据准备和环境安装后，依次运行：

```text
notebooks/0000_eda.ipynb
        ↓
notebooks/0100_baseline.ipynb
        ↓
notebooks/0201_xgboost_fe.ipynb
        ↓
notebooks/0300_stacking.ipynb
```

| 步骤 | Notebook | 主要产出 |
| :---: | :--- | :--- |
| 1️⃣ | `0000_eda.ipynb` | 数据概览、缺失情况、目标变量与特征关系 |
| 2️⃣ | `0100_baseline.ipynb` | 基线模型与交叉验证结果 |
| 3️⃣ | `0201_xgboost_fe.ipynb` | 特征工程结果与 XGBoost 实验 |
| 4️⃣ | `0300_stacking.ipynb` | 多模型 OOF 预测与 Stacking 结果 |

## 📤 最终提交

运行完整的 Stacking 流程后，最优提交文件保存在：

```text
submissions/stacking_ridge.csv
```

该文件采用 Kaggle 要求的提交格式，包含 `Id` 与 `SalePrice` 两列，可直接上传至竞赛页面。`submissions/` 已加入 `.gitignore`，因此提交结果仅保存在本地仓库中。

---

如果这个项目对你有帮助，欢迎为仓库点一个 ⭐。
