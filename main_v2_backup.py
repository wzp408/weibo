#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
新浪微博互动预测 - 挑战Baseline v2
阿里天池竞赛: https://tianchi.aliyun.com/competition/entrance/231574

修复问题:
1. 两阶段建模: 分类(是否>0) + 回归(预测具体值)，避免对零互动样本误预测正数
2. 验证集无泄漏: 用户统计特征仅从训练折构建
3. 目标对齐: 后处理与官方加权偏差指标对齐
4. 全量训练: 验证调参后用100%训练集重新训练生成提交
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================
# 0. 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_FILE = os.path.join(BASE_DIR, 'weibo_train_data.txt')
PREDICT_FILE = os.path.join(BASE_DIR, 'weibo_predict_data.txt')
SUBMISSION_FILE = os.path.join(BASE_DIR, 'submission.txt')

TARGETS = ['forward_count', 'comment_count', 'like_count']
# 官方权重: 转发50%, 评论25%, 点赞25%
WEIGHTS = {'forward_count': 0.5, 'comment_count': 0.25, 'like_count': 0.25}


# ============================================================
# 1. 数据读取与探索
# ============================================================
def load_data():
    """读取训练集和测试集"""
    print("=" * 60)
    print("Step 1: 读取数据")
    print("=" * 60)

    train_cols = ['uid', 'mid', 'time', 'forward_count', 'comment_count', 'like_count', 'content']
    test_cols = ['uid', 'mid', 'time', 'content']

    train = pd.read_csv(TRAIN_FILE, sep='\t', header=None, names=train_cols,
                        dtype={'uid': str, 'mid': str}, encoding='utf-8')
    test = pd.read_csv(PREDICT_FILE, sep='\t', header=None, names=test_cols,
                       dtype={'uid': str, 'mid': str}, encoding='utf-8')

    print(f"训练集 shape: {train.shape}")
    print(f"测试集 shape: {test.shape}")

    # 目标变量转数值
    for col in TARGETS:
        train[col] = pd.to_numeric(train[col], errors='coerce').fillna(0).astype(int)

    # 零互动占比分析
    print("\n零互动占比分析:")
    for t in TARGETS:
        zero_ratio = (train[t] == 0).mean()
        print(f"  {t}: {zero_ratio:.4f} ({zero_ratio*100:.1f}% 为0)")

    print(f"\n目标变量分布:\n{train[TARGETS].describe()}")

    train['content'] = train['content'].fillna('')
    test['content'] = test['content'].fillna('')

    return train, test


# ============================================================
# 2. 官方评估函数
# ============================================================
def count_deviation(y_true, y_pred):
    """
    官方偏差: deviation_i = |pred_i - real_i| / (real_i + 1)
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return np.abs(y_pred - y_true) / (y_true + 1.0)


def evaluate(y_true_dict, y_pred_dict):
    """
    官方加权评估:
    precision_i = 1 - 0.5*dev_f - 0.25*dev_c - 0.25*dev_l
    clip to [0, 1], then average
    """
    dev_f = count_deviation(y_true_dict['forward_count'], y_pred_dict['forward_count'])
    dev_c = count_deviation(y_true_dict['comment_count'], y_pred_dict['comment_count'])
    dev_l = count_deviation(y_true_dict['like_count'], y_pred_dict['like_count'])

    precision = 1.0 - 0.5 * dev_f - 0.25 * dev_c - 0.25 * dev_l
    precision = np.clip(precision, 0, 1)

    scores = {
        'forward_count': float(np.mean(np.clip(1.0 - dev_f, 0, 1))),
        'comment_count': float(np.mean(np.clip(1.0 - dev_c, 0, 1))),
        'like_count': float(np.mean(np.clip(1.0 - dev_l, 0, 1))),
        'total (official)': float(np.mean(precision)),
    }
    return scores


def print_scores(label, scores):
    print(f"\n--- {label} ---")
    for k, v in scores.items():
        print(f"  {k}: {v:.6f}")


# ============================================================
# 3. 特征工程
# ============================================================
def extract_time_features(df):
    """提取时间特征"""
    df['time_parsed'] = pd.to_datetime(df['time'], errors='coerce')
    df['month'] = df['time_parsed'].dt.month.fillna(0).astype(int)
    df['day'] = df['time_parsed'].dt.day.fillna(0).astype(int)
    df['weekday'] = df['time_parsed'].dt.weekday.fillna(0).astype(int)
    df['hour'] = df['time_parsed'].dt.hour.fillna(0).astype(int)
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)
    return df


def extract_content_features(df):
    """提取内容特征"""
    df['content_len'] = df['content'].str.len().fillna(0).astype(int)
    df['has_at'] = df['content'].str.contains('@', na=False).astype(int)
    df['has_hashtag'] = df['content'].str.contains('#', na=False).astype(int)
    df['has_url'] = df['content'].str.contains(r'http', na=False).astype(int)
    df['has_emoji'] = df['content'].str.contains(r'\[.+?\]', na=False, regex=True).astype(int)
    df['at_count'] = df['content'].apply(lambda x: len(re.findall(r'@\w+', str(x))))
    df['hashtag_count'] = df['content'].apply(lambda x: len(re.findall(r'#.+?#', str(x))))
    return df


def build_user_features(train_df, uid_col='uid'):
    """
    构建用户历史统计特征
    只能使用传入的 train_df，不能包含验证集数据
    """
    agg_funcs = {}
    for t in TARGETS:
        agg_funcs[t] = ['median', 'mean', 'max', 'std', 'count']

    user_stats = train_df.groupby(uid_col).agg(agg_funcs)
    user_stats.columns = [f'user_{t}_{s}' for t, s in user_stats.columns]
    user_stats = user_stats.reset_index()

    # 新增: 零互动率特征 (非常关键!)
    for t in TARGETS:
        zero_rate = train_df.groupby(uid_col)[t].apply(lambda x: (x == 0).mean())
        zero_rate = zero_rate.reset_index()
        zero_rate.columns = [uid_col, f'user_{t}_zero_rate']
        user_stats = user_stats.merge(zero_rate, on=uid_col, how='left')

    # 新增: 分位数特征
    for t in TARGETS:
        q75 = train_df.groupby(uid_col)[t].quantile(0.75).reset_index()
        q75.columns = [uid_col, f'user_{t}_q75']
        user_stats = user_stats.merge(q75, on=uid_col, how='left')

    user_stats = user_stats.fillna(0)
    return user_stats


def merge_user_features(df, user_stats, uid_col='uid'):
    """合并用户特征"""
    df = df.merge(user_stats, on=uid_col, how='left')
    for col in user_stats.columns:
        if col == uid_col:
            continue
        if 'zero_rate' in col:
            df[col] = df[col].fillna(1.0)  # 未知用户假设零互动率100%
        else:
            df[col] = df[col].fillna(0)  # 未知用户用0兜底(保守策略)
    return df


FEATURE_COLS = [
    'month', 'day', 'weekday', 'hour', 'is_weekend',
    'content_len', 'has_at', 'has_hashtag', 'has_url',
    'has_emoji', 'at_count', 'hashtag_count'
]


def get_all_feature_cols(df):
    """获取完整特征列表(基础+用户统计)"""
    user_feat_cols = [c for c in df.columns if c.startswith('user_')]
    return FEATURE_COLS + user_feat_cols


# ============================================================
# 4. 两阶段模型: 分类 + 回归
# ============================================================
def train_two_stage_model(X_tr, y_tr, X_val, y_val, target_name, USE_LGB):
    """
    两阶段模型:
    Stage 1: 二分类 - 预测是否 > 0
    Stage 2: 回归   - 仅对 >0 样本预测具体值
    """
    # ---- Stage 1: 分类 (是否 > 0) ----
    y_tr_cls = (y_tr > 0).astype(int)
    y_val_cls = (y_val > 0).astype(int)

    if USE_LGB:
        import lightgbm as lgb

        # 分类模型
        dtrain_cls = lgb.Dataset(X_tr, label=y_tr_cls)
        dval_cls = lgb.Dataset(X_val, label=y_val_cls, reference=dtrain_cls)

        cls_params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'learning_rate': 0.05,
            'num_leaves': 31,
            'max_depth': 6,
            'min_child_samples': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'verbose': -1,
            'n_jobs': -1,
            'seed': 42,
            'is_unbalance': True,  # 处理类别不平衡
        }
        cls_model = lgb.train(
            cls_params, dtrain_cls, num_boost_round=300,
            valid_sets=[dval_cls],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)]
        )

        # 回归模型 (仅在 >0 的样本上训练)
        pos_mask_tr = y_tr > 0
        pos_mask_val = y_val > 0

        X_tr_pos = X_tr[pos_mask_tr]
        y_tr_pos = np.log1p(y_tr[pos_mask_tr].astype(float))

        dtrain_reg = lgb.Dataset(X_tr_pos, label=y_tr_pos)

        # 如果有验证集正样本，用来做early stopping
        if pos_mask_val.sum() > 0:
            X_val_pos = X_val[pos_mask_val]
            y_val_pos = np.log1p(y_val[pos_mask_val].astype(float))
            dval_reg = lgb.Dataset(X_val_pos, label=y_val_pos, reference=dtrain_reg)
            valid_sets = [dval_reg]
        else:
            valid_sets = [dtrain_reg]

        reg_params = {
            'objective': 'regression',
            'metric': 'mae',
            'learning_rate': 0.05,
            'num_leaves': 63,
            'max_depth': 7,
            'min_child_samples': 50,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'verbose': -1,
            'n_jobs': -1,
            'seed': 42,
        }
        reg_model = lgb.train(
            reg_params, dtrain_reg, num_boost_round=500,
            valid_sets=valid_sets,
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
        )
    else:
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

        cls_model = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42
        )
        cls_model.fit(X_tr, y_tr_cls)

        pos_mask_tr = y_tr > 0
        X_tr_pos = X_tr[pos_mask_tr]
        y_tr_pos = np.log1p(y_tr[pos_mask_tr].astype(float))

        reg_model = GradientBoostingRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42
        )
        reg_model.fit(X_tr_pos, y_tr_pos)

    return cls_model, reg_model, USE_LGB


def predict_two_stage(cls_model, reg_model, X, USE_LGB, threshold=0.5):
    """
    两阶段预测:
    1. 分类模型预测概率
    2. 概率 > threshold 的样本用回归模型预测
    3. 其余预测为 0
    """
    if USE_LGB:
        cls_prob = cls_model.predict(X)
        reg_pred_log = reg_model.predict(X)
    else:
        cls_prob = cls_model.predict_proba(X)[:, 1]
        reg_pred_log = reg_model.predict(X)

    reg_pred = np.expm1(reg_pred_log).clip(0)
    final_pred = np.where(cls_prob > threshold, np.round(reg_pred).astype(int), 0)
    final_pred = np.clip(final_pred, 0, None)

    return final_pred, cls_prob


def find_best_threshold(cls_model, reg_model, X_val, y_val, USE_LGB, target_name):
    """
    在验证集上搜索最优分类阈值
    因为官方指标对false positive惩罚很大(真实为0却预测非0)，
    所以阈值通常偏高(保守预测非零)
    """
    if USE_LGB:
        cls_prob = cls_model.predict(X_val)
        reg_pred_log = reg_model.predict(X_val)
    else:
        cls_prob = cls_model.predict_proba(X_val)[:, 1]
        reg_pred_log = reg_model.predict(X_val)

    reg_pred = np.expm1(reg_pred_log).clip(0)

    best_threshold = 0.5
    best_score = -1

    # 搜索阈值: 偏高范围，因为保守更好
    for th in np.arange(0.3, 0.95, 0.05):
        pred = np.where(cls_prob > th, np.round(reg_pred).astype(int), 0)
        pred = np.clip(pred, 0, None)

        dev = count_deviation(y_val, pred)
        score = float(np.mean(np.clip(1.0 - dev, 0, 1)))

        if score > best_score:
            best_score = score
            best_threshold = th

    print(f"  {target_name}: 最优阈值={best_threshold:.2f}, 单目标分={best_score:.6f}")
    return best_threshold


# ============================================================
# 5. 主建模流程
# ============================================================
def ml_baseline_v2(train, test):
    """
    修复后的ML Baseline:
    - 无泄漏验证
    - 两阶段建模
    - 阈值搜索
    - 全量重训练
    """
    print("\n" + "=" * 60)
    print("Step 2: 两阶段ML Baseline (分类+回归)")
    print("=" * 60)

    # --- 特征工程 (不含用户统计，用户统计需要分开处理) ---
    train = extract_time_features(train.copy())
    test = extract_time_features(test.copy())
    train = extract_content_features(train)
    test = extract_content_features(test)

    # --- 时间切分: 无泄漏验证 ---
    cutoff = train['time_parsed'].quantile(0.8)
    val_mask = train['time_parsed'] >= cutoff
    train_mask = ~val_mask
    print(f"\n训练折: {train_mask.sum()}, 验证折: {val_mask.sum()}")

    # --- 关键修复: 用户统计仅从训练折构建 ---
    print("构建用户特征 (仅使用训练折，无泄漏)...")
    user_stats_fold = build_user_features(train.loc[train_mask])

    # 构建训练折和验证折的特征
    train_featured = merge_user_features(train.copy(), user_stats_fold)
    feature_cols = get_all_feature_cols(train_featured)
    print(f"特征数量: {len(feature_cols)}")

    X_tr = train_featured.loc[train_mask, feature_cols].values
    X_val = train_featured.loc[val_mask, feature_cols].values

    # --- 检测模型库 ---
    try:
        import lightgbm as lgb
        USE_LGB = True
        print("使用 LightGBM")
    except ImportError:
        USE_LGB = False
        print("使用 sklearn GradientBoosting")

    # --- 阶段1&2: 对每个目标训练两阶段模型 ---
    val_predictions = {}
    best_thresholds = {}

    for target in TARGETS:
        print(f"\n{'='*40}")
        print(f"训练目标: {target}")
        print(f"{'='*40}")

        y_tr = train.loc[train_mask, target].values
        y_val = train.loc[val_mask, target].values

        print(f"  训练折零互动率: {(y_tr == 0).mean():.4f}")
        print(f"  验证折零互动率: {(y_val == 0).mean():.4f}")

        # 训练两阶段模型
        cls_model, reg_model, _ = train_two_stage_model(
            X_tr, y_tr, X_val, y_val, target, USE_LGB
        )

        # 搜索最优阈值
        best_th = find_best_threshold(
            cls_model, reg_model, X_val, y_val, USE_LGB, target
        )
        best_thresholds[target] = best_th

        # 验证集预测
        pred, _ = predict_two_stage(cls_model, reg_model, X_val, USE_LGB, best_th)
        val_predictions[target] = pred

        # 打印预测分布
        print(f"  验证集预测0的比例: {(pred == 0).mean():.4f}")
        print(f"  验证集预测>0的比例: {(pred > 0).mean():.4f}")

    # --- 验证集评估 ---
    print("\n" + "=" * 60)
    print("Step 3: 验证集评估 (无泄漏)")
    print("=" * 60)

    val_true = {t: train.loc[val_mask, t].values for t in TARGETS}

    # 全局0 baseline
    zero_pred = {t: np.zeros(val_mask.sum()) for t in TARGETS}
    scores_zero = evaluate(val_true, zero_pred)
    print_scores("全局0 Baseline", scores_zero)

    # uid中位数 baseline (也是无泄漏的)
    user_median = train.loc[train_mask].groupby('uid')[TARGETS].median()
    val_uid_pred = {}
    for t in TARGETS:
        med_map = user_median[t].to_dict()
        global_med = train.loc[train_mask, t].median()
        val_uid_pred[t] = train.loc[val_mask, 'uid'].map(med_map).fillna(global_med)
        val_uid_pred[t] = np.round(val_uid_pred[t]).astype(int).clip(0).values
    scores_median = evaluate(val_true, val_uid_pred)
    print_scores("uid中位数 Baseline", scores_median)

    # 两阶段ML baseline
    scores_ml = evaluate(val_true, val_predictions)
    print_scores("两阶段ML Baseline", scores_ml)

    print(f"\n{'='*50}")
    print("对比汇总 (官方加权: forward*0.5 + comment*0.25 + like*0.25):")
    print(f"{'='*50}")
    print(f"  全局0:         {scores_zero['total (official)']:.6f}")
    print(f"  uid中位数:     {scores_median['total (official)']:.6f}")
    print(f"  两阶段ML:      {scores_ml['total (official)']:.6f}")

    # --- 全量重训练并预测测试集 ---
    print("\n" + "=" * 60)
    print("Step 4: 全量重训练 (100%训练集) 并预测")
    print("=" * 60)

    # 用全量训练集构建用户特征
    user_stats_full = build_user_features(train)
    train_full = merge_user_features(train.copy(), user_stats_full)
    test_featured = merge_user_features(test.copy(), user_stats_full)

    # 确保特征列一致
    for col in feature_cols:
        if col not in test_featured.columns:
            test_featured[col] = 0

    X_train_full = train_full[feature_cols].values
    X_test = test_featured[feature_cols].values

    predictions = {}
    for target in TARGETS:
        print(f"\n全量训练: {target}")
        y_full = train[target].values

        # 全量训练两阶段模型
        cls_model, reg_model, _ = train_two_stage_model(
            X_train_full, y_full, X_train_full, y_full, target, USE_LGB
        )

        # 用验证阶段选出的最优阈值预测测试集
        pred, cls_prob = predict_two_stage(
            cls_model, reg_model, X_test, USE_LGB, best_thresholds[target]
        )
        predictions[target] = pred

        print(f"  阈值: {best_thresholds[target]:.2f}")
        print(f"  测试集预测0的比例: {(pred == 0).mean():.4f}")
        print(f"  测试集预测>0的比例: {(pred > 0).mean():.4f}")
        if (pred > 0).sum() > 0:
            print(f"  非零预测均值: {pred[pred > 0].mean():.2f}")

    return predictions, test, scores_ml


# ============================================================
# 6. 生成提交文件
# ============================================================
def generate_submission(test, predictions, output_path=SUBMISSION_FILE):
    """
    生成提交文件
    格式: uid\tmid\tforward_count,comment_count,like_count
    """
    print("\n" + "=" * 60)
    print(f"生成提交文件: {os.path.basename(output_path)}")
    print("=" * 60)

    lines = []
    for i in range(len(test)):
        uid = test.iloc[i]['uid']
        mid = test.iloc[i]['mid']
        fwd = int(predictions['forward_count'][i])
        cmt = int(predictions['comment_count'][i])
        lk = int(predictions['like_count'][i])
        lines.append(f"{uid}\t{mid}\t{fwd},{cmt},{lk}")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f"已保存: {output_path}")
    print(f"共 {len(lines)} 条预测")

    # 统计预测分布
    for t in TARGETS:
        vals = predictions[t]
        print(f"  {t}: 全0比例={( vals==0).mean():.4f}, "
              f"均值={vals.mean():.2f}, 最大={vals.max()}")

    print(f"前5行预览:")
    for line in lines[:5]:
        print(f"  {line}")


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("新浪微博互动预测 - Baseline v2 (两阶段建模)")
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 1. 加载数据
    train, test = load_data()

    # 2. 两阶段ML baseline (含验证 + 全量重训练)
    ml_predictions, test_processed, scores = ml_baseline_v2(train, test)

    # 3. 生成ML提交文件
    generate_submission(test, ml_predictions)

    # 4. 同时生成全局0 baseline作为对照
    zero_sub = SUBMISSION_FILE.replace('.txt', '_zero.txt')
    zero_predictions = {t: np.zeros(len(test), dtype=int) for t in TARGETS}
    generate_submission(test, zero_predictions, zero_sub)

    # 5. uid中位数 baseline
    simple_sub = SUBMISSION_FILE.replace('.txt', '_simple.txt')
    user_median = train.groupby('uid')[TARGETS].median().reset_index()
    simple_pred = test[['uid', 'mid']].merge(user_median, on='uid', how='left')
    simple_predictions = {}
    for t in TARGETS:
        global_med = train[t].median()
        simple_predictions[t] = simple_pred[t].fillna(global_med).round().astype(int).clip(0).values
    generate_submission(test, simple_predictions, simple_sub)

    print("\n" + "=" * 60)
    print("全部完成!")
    print("=" * 60)
    print(f"\n提交文件:")
    print(f"  两阶段ML:    {SUBMISSION_FILE}")
    print(f"  全局0:       {zero_sub}")
    print(f"  uid中位数:   {simple_sub}")
    print(f"\n线下验证分 (两阶段ML): {scores['total (official)']:.6f}")
    print(f"\n建议: 优先提交 submission.txt (两阶段ML)")
    print(f"       如果线上分数低于0.85，尝试 submission_zero.txt")


if __name__ == '__main__':
    main()
