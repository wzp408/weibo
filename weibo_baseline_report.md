# 新浪微博互动预测 - Baseline 解题报告

> 比赛地址：https://tianchi.aliyun.com/competition/entrance/231574

## 一、解题思路

```mermaid
graph LR
    A[原始数据] --> B[数据探索]
    B --> C[特征工程]
    C --> D[模型训练]
    D --> E[模型评估]
    E --> F[生成提交文件]
```

### 核心发现
- 训练集：**1,225,088** 条微博（2015-02 ~ 2015-07）
- 测试集：**177,923** 条微博（2015-08）
- 目标变量极度偏态：中位数均为 0，75% 分位数也接近 0
- 使用 `log1p` 变换缓解偏态，预测后 `expm1` 还原

---

## 二、官方评估公式

比赛采用**加权 Precision 指标**：

```
deviation_f = |pred_forward - real_forward| / (real_forward + 1)
deviation_c = |pred_comment - real_comment| / (real_comment + 1)
deviation_l = |pred_like    - real_like   | / (real_like    + 1)

precision_i = 1 - 0.5 * dev_f - 0.25 * dev_c - 0.25 * dev_l
precision_i = clip(precision_i, 0, 1)

score = mean(precision_i)
```

> [!IMPORTANT]
> **转发数权重 50%**，评论和点赞各 25%。优化重点应放在转发数预测上！

---

## 三、运行结果

### 线下验证分数对比（官方指标）

| 方法 | forward | comment | like | **总分 (official)** |
|------|---------|---------|------|-------------------|
| 全局 0 Baseline | 0.8639 | 0.8511 | 0.8139 | **0.8482** |
| uid 中位数 Baseline | 0.8532 | 0.8343 | 0.8096 | **0.8247** |
| ML Baseline (LightGBM) | 0.8337 | 0.7995 | 0.8018 | **0.8059** |

> [!WARNING]
> **全局预测 0 竟然是最高分！** 这是因为：
> 1. 75% 的微博互动量为 0，预测 0 时 deviation = 0
> 2. 官方分母是 `real + 1`（而不是 +5），对非零真实值的惩罚更重
> 3. ML 模型对大量零互动微博产生了小的正预测，导致整体偏差增大

### 验证集 MAE/RMSE

| 目标 | MAE | RMSE |
|------|-----|------|
| forward_count | 3.47 | 85.24 |
| comment_count | 1.12 | 16.23 |
| like_count | 1.83 | 26.95 |

---

## 四、文件目录

```
weibo/
├── weibo_train_data.txt       # 训练数据 (~313MB)
├── weibo_predict_data.txt     # 预测数据 (~45MB)
├── main.py                    # 完整方案脚本
├── submission.txt             # ML Baseline 提交文件
└── submission_simple.txt      # uid中位数 提交文件
```

---

## 五、如何运行

```bash
cd c:\Users\Toby\Desktop\weibo
python main.py
```

- 运行时间约 **1-2 分钟**
- 自动输出验证集评分
- 自动生成 `submission.txt` 和 `submission_simple.txt`

---

## 六、下一步优化建议（按收益排序）

> [!IMPORTANT]
> 核心矛盾：全局 0 得分最高，说明 ML 模型在「不该预测」的地方产生了噪音。
> **核心策略：先分类（是否有互动），再回归（有多少互动）。**

### 1. 两阶段建模（最高收益）
- **第一阶段**：二分类模型，预测该微博是否有互动（>0）
- **第二阶段**：仅对预测「有互动」的样本做回归
- 保证大量零互动微博不被错误预测为非零值
- 分类阈值调优：偏保守（宁可漏判，不要误判为非零）

### 2. 针对转发数重点优化（高收益）
- 转发数占官方指标的 **50% 权重**
- 可以为 forward_count 单独做更精细的特征和模型
- 转发行为与内容中 @、话题 # 强相关

### 3. 增强用户特征
- 用户历史互动的**分位数特征**（p10, p25, p75, p90）
- 用户历史**零互动率**（非常重要！）
- 用户最近 N 条微博的统计（时间衰减加权）
- 用户活跃时段分布

### 4. 内容 NLP 特征
- TF-IDF + SVD 降维
- 是否为营销/红包/抽奖类（互动可能更高）
- 是否为分享/转发类（互动可能更低）

### 5. 后处理优化
- 将预测值小于阈值的直接置为 0（利用零互动占比大的先验）
- 模型融合：LightGBM + XGBoost 加权平均
- 5-fold 交叉验证取平均

### 6. 高级方法
- 自定义损失函数，直接优化官方指标
- 使用 Word2Vec/BERT 提取微博文本向量
- 图特征：用户间 @ 关系网络
