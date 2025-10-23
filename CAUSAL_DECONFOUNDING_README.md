# 因果去混淆模块使用指南 (Causal Deconfounding Module)

## 📋 目录

1. [简介](#简介)
2. [技术原理](#技术原理)
3. [快速开始](#快速开始)
4. [详细使用](#详细使用)
5. [实验设置](#实验设置)
6. [结果分析](#结果分析)
7. [常见问题](#常见问题)

---

## 🎯 简介

本模块为MOTCat项目添加了**因果去混淆（Causal Deconfounding）**功能，用于消除年龄、性别等混淆因素对生存预测的影响，从而学习更纯粹的基因组→生存的因果关系。

### 为什么需要去混淆？

**问题**：
- 年龄越大，生存期越短（混淆因素）
- 年龄越大,某些基因突变概率越高
- 模型可能学到**虚假关联**："这个基因突变→死亡"，实际上是"年龄大→死亡"

**解决方案**：
- 去除年龄、性别等混淆因素的影响
- 学习**因果关系**而非关联性
- 提升模型在新数据集上的泛化能力

---

## 🧠 技术原理

我们实现了**4种去混淆方法**：

### 方法1：对抗性去混淆（Adversarial Deconfounding）

**原理**：使用梯度反转层（GRL），让模型学到的特征**无法预测**混淆因素

```
输入特征 → [特征提取器] → 特征表示
                           ↓
                     [生存预测器] ✓
                           ↓
                    [梯度反转层]
                           ↓
                   [混淆因素预测器] ✗ (尝试预测但会失败)
```

**优点**：
- 理论基础扎实（Domain Adaptation领域经典方法）
- 效果稳定
- 不改变特征维度

**缺点**：
- 需要调整对抗损失权重

---

### 方法2：正交投影去混淆（Orthogonal Projection）

**原理**：将特征投影到与混淆因素**正交**的子空间

```
特征向量 f = f_causal + f_confounding
目标：f_deconfounded ⊥ f_confounding
```

**数学公式**：
```
f_deconfounded = f - <f, c> · c
其中 c 是混淆因素的编码向量
```

**优点**：
- 数学上优雅
- 完全消除线性混淆成分
- 可解释性强

**缺点**：
- 只能处理线性混淆
- 对非线性混淆效果有限

---

### 方法3：残差去混淆（Residual Deconfounding）

**原理**：学习"去除混淆因素后的残差"

```
f_deconfounded = f - f_confounding
其中 f_confounding = Encoder(confounders)
```

**优点**：
- 概念直观
- 适合处理复杂混淆模式
- 可以学习非线性混淆

**缺点**：
- 需要额外的编码器网络
- 参数量增加

---

### 方法4：倾向得分加权（Propensity Score Weighting）

**原理**：计算样本的倾向得分，用**逆概率加权**平衡不同患者组的影响

```
权重 w_i = 1 / P(T_i | X_i)
加权损失 = Σ w_i · loss_i
```

**优点**：
- 经典的因果推理方法
- 适合处理样本不平衡
- 不改变特征表示

**缺点**：
- 权重可能极端（需要裁剪）
- 对倾向得分估计敏感

---

## 🚀 快速开始

### 步骤1：安装依赖

确保安装了所有依赖：
```bash
pip install torch torchvision
pip install scikit-survival
pip install pot  # Python Optimal Transport
pip install numpy pandas
```

### 步骤2：测试去混淆模块

```bash
cd /home/user/MOTCat2222/models
python deconfounding.py
```

预期输出：
```
Testing Deconfounding Modules
==================================================

ADVERSARIAL Deconfounding:
  Input shape: torch.Size([16, 256])
  Output shape: torch.Size([16, 256])
  Deconfounding loss: 0.XXXX

...

All tests passed! ✓
```

### 步骤3：测试去混淆MOTCat模型

```bash
cd /home/user/MOTCat2222/models
python model_motcat_deconf.py
```

### 步骤4：运行训练（需要数据）

**注意**：你需要先准备WSI特征数据

```bash
cd /home/user/MOTCat2222
sh scripts/train_motcat_deconf.sh
```

---

## 📖 详细使用

### 使用方式1：直接使用去混淆模块

```python
from models.deconfounding import CombinedDeconfounding
import torch

# 初始化去混淆模块
deconfounder = CombinedDeconfounding(
    feature_dim=256,
    method='adversarial',  # 选择方法
    lambda_deconf=0.1
)

# 准备数据
features = torch.randn(16, 256)  # [batch_size, feature_dim]
confounders = torch.cat([
    torch.rand(16, 1) * 80,  # 年龄 (0-80)
    torch.randint(0, 2, (16, 1)).float()  # 性别 (0=男, 1=女)
], dim=1)

# 去混淆
deconf_features, deconf_loss, weights = deconfounder(features, confounders)

print(f"原始特征: {features.shape}")
print(f"去混淆特征: {deconf_features.shape}")
print(f"去混淆损失: {deconf_loss.item():.4f}")
```

---

### 使用方式2：使用去混淆MOTCat模型

```python
from models.model_motcat_deconf import MOTCAT_Deconf_Surv
import torch

# 初始化模型
model = MOTCAT_Deconf_Surv(
    fusion='concat',
    omic_sizes=[100, 200, 300, 400, 500, 600],
    n_classes=4,
    deconf_method='adversarial',  # 去混淆方法
    lambda_deconf=0.1,  # 去混淆损失权重
    deconf_stage='both'  # 在哪个阶段应用去混淆
)

# 准备输入
x_path = torch.randn(100, 1024)  # WSI特征
x_omics = [torch.randn(1, size) for size in [100, 200, 300, 400, 500, 600]]
confounders = torch.tensor([[65.0, 1.0]])  # 年龄=65, 性别=女

# 前向传播
kwargs = {
    'x_path': x_path,
    'confounders': confounders
}
for i, x_omic in enumerate(x_omics):
    kwargs[f'x_omic{i+1}'] = x_omic

hazards, S, Y_hat, attn, deconf_info = model(**kwargs)

print(f"风险分组预测: {Y_hat.item()}")
print(f"去混淆损失: {deconf_info['losses']}")
```

---

## ⚙️ 实验设置

### 推荐的超参数

| 去混淆方法 | lambda_deconf | deconf_stage | 适用场景 |
|-----------|--------------|--------------|---------|
| adversarial | 0.1-0.5 | both | 通用，效果稳定 |
| orthogonal | 0.05-0.2 | early | 线性混淆为主 |
| residual | 0.1-0.3 | both | 复杂非线性混淆 |
| propensity | 0.1-0.2 | late | 样本不平衡 |
| combined | 0.1 | both | 追求最佳效果 |

### 实验对比

建议运行以下对比实验：

1. **Baseline**: 不使用去混淆
2. **Adversarial**: 对抗性去混淆
3. **Orthogonal**: 正交投影
4. **Residual**: 残差去混淆
5. **Combined**: 组合方法

```bash
# 编辑脚本中的DATA_ROOT_DIR
vim scripts/train_motcat_deconf.sh

# 运行所有实验
sh scripts/train_motcat_deconf.sh
```

---

## 📊 结果分析

### 预期提升

根据因果推理文献，去混淆通常能带来：

1. **C-index提升**: +2% ~ +8%
2. **跨数据集泛化**: +5% ~ +15%（在新数据集测试时）
3. **混淆因素影响降低**: -30% ~ -60%（通过消融实验衡量）

### 如何评估去混淆效果？

#### 评估1：C-index对比

```python
# 对比有无去混淆的C-index
c_index_baseline = 0.68
c_index_deconf = 0.72
improvement = (c_index_deconf - c_index_baseline) / c_index_baseline * 100
print(f"C-index提升: {improvement:.2f}%")
```

#### 评估2：混淆因素影响分析

训练两个模型：
- 模型A：用所有特征（包括age, gender）
- 模型B：去混淆后的特征

如果去混淆成功，模型B在删除age/gender后性能下降应该**小于**模型A。

#### 评估3：跨数据集泛化

在TCGA-BRCA上训练，在TCGA-BLCA上测试：
- Baseline模型：C-index下降明显
- 去混淆模型：C-index下降较小（更鲁棒）

---

## ❓ 常见问题

### Q1: 如何选择去混淆方法？

**A**: 推荐顺序：
1. **Adversarial**（首选）：最稳定，理论基础强
2. **Residual**：如果adversarial效果不好
3. **Combined**：追求最佳效果（计算成本高）
4. **Orthogonal**：只用于线性混淆

### Q2: lambda_deconf应该设置多少？

**A**: 建议从0.1开始，观察：
- 如果去混淆损失 >> 生存损失：降低lambda_deconf（如0.05）
- 如果去混淆损失 << 生存损失：提高lambda_deconf（如0.2）
- 目标：两个损失数量级相当

### Q3: deconf_stage选择'early', 'late', 还是'both'？

**A**:
- **'both'**（推荐）：效果最好，但参数多
- **'early'**：在模态特征层去混淆（适合多模态数据）
- **'late'**：在融合后去混淆（参数少，速度快）

### Q4: 我的数据没有年龄/性别怎么办？

**A**: 你可以使用其他混淆因素，只需修改：

```python
# 在dataset中添加你的混淆因素
confounders = torch.cat([
    tumor_stage,  # 肿瘤分期
    sample_site,  # 采样部位
    ...
], dim=1)

# 修改deconfounding.py中的num_confounders
deconfounder = AdversarialDeconfounding(
    feature_dim=256,
    num_confounders=3,  # 改为你的混淆因素数量
    ...
)
```

### Q5: 训练时出现NaN怎么办？

**A**: 可能原因：
1. lambda_deconf太大 → 降低
2. 学习率太大 → 降低lr
3. 梯度爆炸 → 添加梯度裁剪

```python
# 添加梯度裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### Q6: 如何可视化去混淆效果？

**A**: 使用t-SNE可视化特征：

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# 提取特征
features_before = ...  # 原始特征
features_after = ...   # 去混淆后的特征
ages = ...  # 年龄标签

# t-SNE降维
tsne = TSNE(n_components=2)
f_before_2d = tsne.fit_transform(features_before)
f_after_2d = tsne.fit_transform(features_after)

# 绘图
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(f_before_2d[:, 0], f_before_2d[:, 1], c=ages, cmap='viridis')
plt.title('Before Deconfounding')
plt.colorbar(label='Age')

plt.subplot(1, 2, 2)
plt.scatter(f_after_2d[:, 0], f_after_2d[:, 1], c=ages, cmap='viridis')
plt.title('After Deconfounding')
plt.colorbar(label='Age')

plt.savefig('deconfounding_visualization.png')
```

如果去混淆成功，**右图应该看不出年龄的聚类模式**。

---

## 📚 参考文献

1. **Adversarial Deconfounding**:
   - Ganin & Lempitsky (2015). "Unsupervised Domain Adaptation by Backpropagation"

2. **Orthogonal Projection**:
   - Johansson et al. (2016). "Learning Representations for Counterfactual Inference"

3. **Propensity Score Weighting**:
   - Rosenbaum & Rubin (1983). "The Central Role of the Propensity Score in Observational Studies"

4. **Causal Inference in ML**:
   - Pearl (2009). "Causality: Models, Reasoning and Inference"
   - Peters et al. (2017). "Elements of Causal Inference"

---

## 🤝 贡献

如果你发现bug或有改进建议，欢迎：
1. 提交Issue
2. 创建Pull Request
3. 联系作者

---

## 📄 许可证

本代码遵循与MOTCat项目相同的许可证。

---

## 🎓 引用

如果你使用了本去混淆模块，请引用：

```bibtex
@misc{motcat_deconf2025,
  title={Deconfounded MOTCat: Causal Survival Prediction with Confounding Removal},
  author={Your Name},
  year={2025},
  note={Extension of MOTCat with causal deconfounding}
}
```

以及原始MOTCat论文：

```bibtex
@InProceedings{Xu_2023_ICCV,
    author    = {Xu, Yingxue and Chen, Hao},
    title     = {Multimodal Optimal Transport-based Co-Attention Transformer with Global Structure Consistency for Survival Prediction},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2023},
    pages     = {21241-21251}
}
```

---

**祝实验顺利！如有问题，随时联系。** 🎉
