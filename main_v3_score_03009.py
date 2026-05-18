#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
新浪微博互动预测 - Baseline v3
一次训练，多策略后处理对比，只提交最优版本
"""
import os, re, warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_FILE = os.path.join(BASE_DIR, 'weibo_train_data.txt')
PREDICT_FILE = os.path.join(BASE_DIR, 'weibo_predict_data.txt')
SUBMISSION_FILE = os.path.join(BASE_DIR, 'submission.txt')
TARGETS = ['forward_count', 'comment_count', 'like_count']

# ============================================================
# 评估函数
# ============================================================
def count_deviation(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return np.abs(y_pred - y_true) / (y_true + 1.0)

def evaluate(y_true_dict, y_pred_dict):
    dev_f = count_deviation(y_true_dict['forward_count'], y_pred_dict['forward_count'])
    dev_c = count_deviation(y_true_dict['comment_count'], y_pred_dict['comment_count'])
    dev_l = count_deviation(y_true_dict['like_count'], y_pred_dict['like_count'])
    precision = np.clip(1.0 - 0.5*dev_f - 0.25*dev_c - 0.25*dev_l, 0, 1)
    return {
        'forward_count': float(np.mean(np.clip(1.0 - dev_f, 0, 1))),
        'comment_count': float(np.mean(np.clip(1.0 - dev_c, 0, 1))),
        'like_count': float(np.mean(np.clip(1.0 - dev_l, 0, 1))),
        'total (official)': float(np.mean(precision)),
    }

# ============================================================
# 特征工程
# ============================================================
def extract_time_features(df):
    df['time_parsed'] = pd.to_datetime(df['time'], errors='coerce')
    df['month'] = df['time_parsed'].dt.month.fillna(0).astype(int)
    df['day'] = df['time_parsed'].dt.day.fillna(0).astype(int)
    df['weekday'] = df['time_parsed'].dt.weekday.fillna(0).astype(int)
    df['hour'] = df['time_parsed'].dt.hour.fillna(0).astype(int)
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)
    return df

def extract_content_features(df):
    df['content_len'] = df['content'].str.len().fillna(0).astype(int)
    df['has_at'] = df['content'].str.contains('@', na=False).astype(int)
    df['has_hashtag'] = df['content'].str.contains('#', na=False).astype(int)
    df['has_url'] = df['content'].str.contains(r'http', na=False).astype(int)
    df['has_emoji'] = df['content'].str.contains(r'\[.+?\]', na=False, regex=True).astype(int)
    df['at_count'] = df['content'].apply(lambda x: len(re.findall(r'@\w+', str(x))))
    df['hashtag_count'] = df['content'].apply(lambda x: len(re.findall(r'#.+?#', str(x))))
    return df

def build_user_features(train_df, uid_col='uid'):
    agg_funcs = {t: ['median', 'mean', 'max', 'std', 'count'] for t in TARGETS}
    user_stats = train_df.groupby(uid_col).agg(agg_funcs)
    user_stats.columns = [f'user_{t}_{s}' for t, s in user_stats.columns]
    user_stats = user_stats.reset_index()
    for t in TARGETS:
        zero_rate = train_df.groupby(uid_col)[t].apply(lambda x: (x == 0).mean()).reset_index()
        zero_rate.columns = [uid_col, f'user_{t}_zero_rate']
        user_stats = user_stats.merge(zero_rate, on=uid_col, how='left')
        q75 = train_df.groupby(uid_col)[t].quantile(0.75).reset_index()
        q75.columns = [uid_col, f'user_{t}_q75']
        user_stats = user_stats.merge(q75, on=uid_col, how='left')
    return user_stats.fillna(0)

def merge_user_features(df, user_stats, uid_col='uid'):
    df = df.merge(user_stats, on=uid_col, how='left')
    for col in user_stats.columns:
        if col == uid_col: continue
        df[col] = df[col].fillna(1.0 if 'zero_rate' in col else 0)
    return df

FEATURE_COLS = ['month','day','weekday','hour','is_weekend',
                'content_len','has_at','has_hashtag','has_url',
                'has_emoji','at_count','hashtag_count']

def get_all_feature_cols(df):
    return FEATURE_COLS + [c for c in df.columns if c.startswith('user_')]

# ============================================================
# 两阶段模型
# ============================================================
def train_two_stage(X_tr, y_tr, X_val, y_val, target, USE_LGB):
    y_tr_cls = (y_tr > 0).astype(int)
    y_val_cls = (y_val > 0).astype(int)

    if USE_LGB:
        import lightgbm as lgb
        cls_params = {
            'objective':'binary','metric':'binary_logloss','learning_rate':0.05,
            'num_leaves':31,'max_depth':6,'min_child_samples':100,
            'subsample':0.8,'colsample_bytree':0.8,'verbose':-1,'n_jobs':-1,
            'seed':42,'is_unbalance':True,
        }
        cls_model = lgb.train(cls_params, lgb.Dataset(X_tr, y_tr_cls), 300,
            valid_sets=[lgb.Dataset(X_val, y_val_cls)],
            callbacks=[lgb.early_stopping(30,verbose=False),lgb.log_evaluation(0)])

        pos = y_tr > 0
        reg_params = {
            'objective':'regression','metric':'mae','learning_rate':0.05,
            'num_leaves':63,'max_depth':7,'min_child_samples':50,
            'subsample':0.8,'colsample_bytree':0.8,'verbose':-1,'n_jobs':-1,'seed':42,
        }
        pos_val = y_val > 0
        dtrain = lgb.Dataset(X_tr[pos], np.log1p(y_tr[pos].astype(float)))
        if pos_val.sum() > 0:
            dval = lgb.Dataset(X_val[pos_val], np.log1p(y_val[pos_val].astype(float)), reference=dtrain)
            vs = [dval]
        else:
            vs = [dtrain]
        reg_model = lgb.train(reg_params, dtrain, 500, valid_sets=vs,
            callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(0)])
    else:
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        cls_model = GradientBoostingClassifier(n_estimators=200,max_depth=5,learning_rate=0.05,subsample=0.8,random_state=42)
        cls_model.fit(X_tr, y_tr_cls)
        pos = y_tr > 0
        reg_model = GradientBoostingRegressor(n_estimators=200,max_depth=5,learning_rate=0.05,subsample=0.8,random_state=42)
        reg_model.fit(X_tr[pos], np.log1p(y_tr[pos].astype(float)))

    return cls_model, reg_model

def get_raw_predictions(cls_model, reg_model, X, USE_LGB):
    """获取原始概率和回归值(不做后处理)"""
    if USE_LGB:
        cls_prob = cls_model.predict(X)
        reg_pred = np.expm1(reg_model.predict(X)).clip(0)
    else:
        cls_prob = cls_model.predict_proba(X)[:, 1]
        reg_pred = np.expm1(reg_model.predict(X)).clip(0)
    return cls_prob, reg_pred

def apply_postprocess(cls_prob, reg_pred, threshold, round_mode='round',
                      pred_scale=1.0, min_positive_value=1):
    """对原始预测做后处理"""
    scaled = reg_pred * pred_scale
    if round_mode == 'floor':
        int_pred = np.floor(scaled).astype(int)
    elif round_mode == 'ceil':
        int_pred = np.ceil(scaled).astype(int)
    else:
        int_pred = np.round(scaled).astype(int)
    final = np.where(cls_prob > threshold, int_pred, 0)
    final = np.clip(final, 0, None)
    final = np.where(final < min_positive_value, 0, final)
    return final

def search_best_threshold(cls_prob, reg_pred, y_val, round_mode, pred_scale, min_pos):
    """搜索最优阈值"""
    best_th, best_score = 0.5, -1
    for th in np.arange(0.30, 0.96, 0.05):
        pred = apply_postprocess(cls_prob, reg_pred, th, round_mode, pred_scale, min_pos)
        dev = count_deviation(y_val, pred)
        score = float(np.mean(np.clip(1.0 - dev, 0, 1)))
        if score > best_score:
            best_score = score
            best_th = th
    return best_th, best_score

# ============================================================
# 后处理实验配置
# ============================================================
EXPERIMENTS = {
    'A: floor': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.0, 'comment_count':0.0, 'like_count':0.0}
    },
    'B: floor+th+0.05': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.05, 'comment_count':0.05, 'like_count':0.05}
    },
    'C: floor+fwd_th+0.10': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.10, 'comment_count':0.05, 'like_count':0.05}
    },
    'D: floor+scale0.9': {
        'round_mode': 'floor', 'pred_scale': 0.9, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.0, 'comment_count':0.0, 'like_count':0.0}
    },
    'E: floor+scale0.8': {
        'round_mode': 'floor', 'pred_scale': 0.8, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.0, 'comment_count':0.0, 'like_count':0.0}
    },
    'F: floor+min_pos2': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 2,
        'threshold_bonus': {'forward_count':0.0, 'comment_count':0.0, 'like_count':0.0}
    },
    'G: round(原版)': {
        'round_mode': 'round', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.0, 'comment_count':0.0, 'like_count':0.0}
    },
    # 细粒度阈值实验 (0.05太激进全变0了，试0.01~0.03)
    'H: floor+th+0.01': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.01, 'comment_count':0.01, 'like_count':0.01}
    },
    'I: floor+th+0.02': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.02, 'comment_count':0.02, 'like_count':0.02}
    },
    'J: floor+th+0.03': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.03, 'comment_count':0.03, 'like_count':0.03}
    },
    # forward单独更保守
    'K: floor+fwd_th+0.03': {
        'round_mode': 'floor', 'pred_scale': 1.0, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.03, 'comment_count':0.0, 'like_count':0.0}
    },
    # 缩放+阈值组合
    'L: floor+s0.9+th+0.01': {
        'round_mode': 'floor', 'pred_scale': 0.9, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.01, 'comment_count':0.01, 'like_count':0.01}
    },
    'M: floor+s0.8+th+0.01': {
        'round_mode': 'floor', 'pred_scale': 0.8, 'min_positive_value': 1,
        'threshold_bonus': {'forward_count':0.01, 'comment_count':0.01, 'like_count':0.01}
    },
}

# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("新浪微博互动预测 - v3 多策略后处理对比")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # --- 加载数据 ---
    train_cols = ['uid','mid','time','forward_count','comment_count','like_count','content']
    test_cols = ['uid','mid','time','content']
    train = pd.read_csv(TRAIN_FILE, sep='\t', header=None, names=train_cols,
                        dtype={'uid':str,'mid':str}, encoding='utf-8')
    test = pd.read_csv(PREDICT_FILE, sep='\t', header=None, names=test_cols,
                       dtype={'uid':str,'mid':str}, encoding='utf-8')
    for col in TARGETS:
        train[col] = pd.to_numeric(train[col], errors='coerce').fillna(0).astype(int)
    train['content'] = train['content'].fillna('')
    test['content'] = test['content'].fillna('')
    print(f"训练集: {train.shape}, 测试集: {test.shape}")
    for t in TARGETS:
        print(f"  {t}: 零比例={( train[t]==0).mean():.4f}")

    # --- 特征工程 ---
    train = extract_time_features(train)
    test = extract_time_features(test)
    train = extract_content_features(train)
    test = extract_content_features(test)

    # --- 时间切分 (无泄漏) ---
    cutoff = train['time_parsed'].quantile(0.8)
    val_mask = train['time_parsed'] >= cutoff
    train_mask = ~val_mask
    print(f"\n训练折: {train_mask.sum()}, 验证折: {val_mask.sum()}")

    # 用户特征仅从训练折构建
    user_stats_fold = build_user_features(train.loc[train_mask])
    train_feat = merge_user_features(train.copy(), user_stats_fold)
    feature_cols = get_all_feature_cols(train_feat)
    print(f"特征数: {len(feature_cols)}")

    X_tr = train_feat.loc[train_mask, feature_cols].values
    X_val = train_feat.loc[val_mask, feature_cols].values
    val_true = {t: train.loc[val_mask, t].values for t in TARGETS}

    # --- 检测模型库 ---
    try:
        import lightgbm as lgb
        USE_LGB = True
        print("使用 LightGBM")
    except ImportError:
        USE_LGB = False
        print("使用 sklearn")

    # --- 训练模型 (只训练一次) ---
    print("\n" + "=" * 60)
    print("训练两阶段模型 (只训练一次，后处理多次复用)")
    print("=" * 60)

    models = {}
    raw_val = {}  # 缓存验证集原始预测

    for target in TARGETS:
        y_tr = train.loc[train_mask, target].values
        y_val = train.loc[val_mask, target].values
        print(f"\n训练: {target} (零率: tr={( y_tr==0).mean():.3f}, val={(y_val==0).mean():.3f})")
        cls_m, reg_m = train_two_stage(X_tr, y_tr, X_val, y_val, target, USE_LGB)
        models[target] = (cls_m, reg_m)
        cls_prob, reg_pred = get_raw_predictions(cls_m, reg_m, X_val, USE_LGB)
        raw_val[target] = (cls_prob, reg_pred)

    # --- 基准: 全局0 ---
    zero_pred = {t: np.zeros(val_mask.sum()) for t in TARGETS}
    score_zero = evaluate(val_true, zero_pred)['total (official)']
    print(f"\n全局0 Baseline: {score_zero:.6f}")

    # --- 后处理实验对比 ---
    print("\n" + "=" * 60)
    print("后处理策略实验 (验证集)")
    print("=" * 60)

    results = []
    for exp_name, cfg in EXPERIMENTS.items():
        rm = cfg['round_mode']
        ps = cfg['pred_scale']
        mp = cfg['min_positive_value']
        tb = cfg['threshold_bonus']

        exp_pred = {}
        exp_thresholds = {}
        for target in TARGETS:
            cls_prob, reg_pred = raw_val[target]
            y_val = val_true[target]
            best_th, _ = search_best_threshold(cls_prob, reg_pred, y_val, rm, ps, mp)
            use_th = min(best_th + tb[target], 0.95)
            exp_thresholds[target] = use_th
            pred = apply_postprocess(cls_prob, reg_pred, use_th, rm, ps, mp)
            exp_pred[target] = pred

        scores = evaluate(val_true, exp_pred)
        zero_ratios = {t: (exp_pred[t]==0).mean() for t in TARGETS}
        results.append({
            'name': exp_name,
            'score': scores['total (official)'],
            'fwd_score': scores['forward_count'],
            'cmt_score': scores['comment_count'],
            'like_score': scores['like_count'],
            'fwd_zero': zero_ratios['forward_count'],
            'cmt_zero': zero_ratios['comment_count'],
            'like_zero': zero_ratios['like_count'],
            'config': cfg,
            'thresholds': exp_thresholds,
        })

    # --- 打印实验表 ---
    print(f"\n{'='*80}")
    print(f"{'实验名':<30} {'总分':>10} {'fwd':>8} {'cmt':>8} {'like':>8}  {'fwd_0%':>7} {'cmt_0%':>7} {'like_0%':>7}")
    print(f"{'-'*80}")
    print(f"{'全局0':<30} {score_zero:>10.6f} {'-':>8} {'-':>8} {'-':>8}  {'100%':>7} {'100%':>7} {'100%':>7}")
    for r in sorted(results, key=lambda x: -x['score']):
        print(f"{r['name']:<30} {r['score']:>10.6f} "
              f"{r['fwd_score']:>8.4f} {r['cmt_score']:>8.4f} {r['like_score']:>8.4f}  "
              f"{r['fwd_zero']:>6.1%} {r['cmt_zero']:>6.1%} {r['like_zero']:>6.1%}")
    print(f"{'='*80}")

    # --- 选出最优策略 ---
    best = max(results, key=lambda x: x['score'])
    print(f"\n最优策略: {best['name']}")
    print(f"  线下分: {best['score']:.6f}")
    print(f"  vs 全局0: {best['score'] - score_zero:+.6f}")
    for t in TARGETS:
        print(f"  {t} 阈值: {best['thresholds'][t]:.2f}")

    # --- 用最优策略全量重训练并生成提交 ---
    print("\n" + "=" * 60)
    print("全量重训练 (100% 训练集) + 最优后处理策略")
    print("=" * 60)

    best_cfg = best['config']
    rm = best_cfg['round_mode']
    ps = best_cfg['pred_scale']
    mp = best_cfg['min_positive_value']
    tb = best_cfg['threshold_bonus']

    user_stats_full = build_user_features(train)
    train_full = merge_user_features(train.copy(), user_stats_full)
    test_feat = merge_user_features(test.copy(), user_stats_full)
    for col in feature_cols:
        if col not in test_feat.columns:
            test_feat[col] = 0

    X_full = train_full[feature_cols].values
    X_test = test_feat[feature_cols].values

    predictions = {}
    for target in TARGETS:
        y_full = train[target].values
        print(f"\n全量训练: {target}")
        cls_m, reg_m = train_two_stage(X_full, y_full, X_full, y_full, target, USE_LGB)
        cls_prob, reg_pred = get_raw_predictions(cls_m, reg_m, X_test, USE_LGB)
        use_th = min(best['thresholds'][target] + 0, 0.95)  # 已含bonus
        pred = apply_postprocess(cls_prob, reg_pred, use_th, rm, ps, mp)
        predictions[target] = pred
        nz_mean = pred[pred>0].mean() if (pred>0).sum()>0 else 0
        print(f"  阈值={use_th:.2f}, 零比例={(pred==0).mean():.4f}, 非零均值={nz_mean:.2f}")

    # --- 生成提交 ---
    lines = []
    for i in range(len(test)):
        uid, mid = test.iloc[i]['uid'], test.iloc[i]['mid']
        f, c, l = int(predictions['forward_count'][i]), int(predictions['comment_count'][i]), int(predictions['like_count'][i])
        lines.append(f"{uid}\t{mid}\t{f},{c},{l}")
    with open(SUBMISSION_FILE, 'w', encoding='utf-8') as fout:
        fout.write('\n'.join(lines))
    print(f"\n提交文件: {SUBMISSION_FILE} ({len(lines)} 条)")
    for line in lines[:5]:
        print(f"  {line}")

    print(f"\n{'='*60}")
    print(f"最优策略: {best['name']}")
    print(f"线下验证分: {best['score']:.6f}")
    print(f"全局0基准: {score_zero:.6f}")
    print(f"vs全局0: {best['score']-score_zero:+.6f}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
