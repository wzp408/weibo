#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
新浪微博互动预测 - v4 多切分交叉验证
一次训练多个切分点，多策略后处理，选出跨切分最稳定的策略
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

# 多个验证切分点
SPLITS = [0.70, 0.75, 0.80, 0.85]

# ============================================================
# 评估函数
# ============================================================
def count_deviation(y_true, y_pred):
    return np.abs(np.array(y_pred,dtype=float) - np.array(y_true,dtype=float)) / (np.array(y_true,dtype=float) + 1.0)

def evaluate(y_true_dict, y_pred_dict):
    dev_f = count_deviation(y_true_dict['forward_count'], y_pred_dict['forward_count'])
    dev_c = count_deviation(y_true_dict['comment_count'], y_pred_dict['comment_count'])
    dev_l = count_deviation(y_true_dict['like_count'], y_pred_dict['like_count'])
    precision = np.clip(1.0 - 0.5*dev_f - 0.25*dev_c - 0.25*dev_l, 0, 1)
    return {'total': float(np.mean(precision))}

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
    us = train_df.groupby(uid_col).agg(agg_funcs)
    us.columns = [f'user_{t}_{s}' for t, s in us.columns]
    us = us.reset_index()
    for t in TARGETS:
        zr = train_df.groupby(uid_col)[t].apply(lambda x: (x==0).mean()).reset_index()
        zr.columns = [uid_col, f'user_{t}_zero_rate']
        us = us.merge(zr, on=uid_col, how='left')
        q75 = train_df.groupby(uid_col)[t].quantile(0.75).reset_index()
        q75.columns = [uid_col, f'user_{t}_q75']
        us = us.merge(q75, on=uid_col, how='left')
    return us.fillna(0)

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
def train_two_stage(X_tr, y_tr, X_val, y_val, USE_LGB):
    y_cls = (y_tr > 0).astype(int)
    y_val_cls = (y_val > 0).astype(int)
    if USE_LGB:
        import lightgbm as lgb
        cp = {'objective':'binary','metric':'binary_logloss','learning_rate':0.05,
              'num_leaves':31,'max_depth':6,'min_child_samples':100,
              'subsample':0.8,'colsample_bytree':0.8,'verbose':-1,'n_jobs':-1,
              'seed':42,'is_unbalance':True}
        cls_m = lgb.train(cp, lgb.Dataset(X_tr, y_cls), 300,
            valid_sets=[lgb.Dataset(X_val, y_val_cls)],
            callbacks=[lgb.early_stopping(30,verbose=False),lgb.log_evaluation(0)])
        pos = y_tr > 0
        rp = {'objective':'regression','metric':'mae','learning_rate':0.05,
              'num_leaves':63,'max_depth':7,'min_child_samples':50,
              'subsample':0.8,'colsample_bytree':0.8,'verbose':-1,'n_jobs':-1,'seed':42}
        dt = lgb.Dataset(X_tr[pos], np.log1p(y_tr[pos].astype(float)))
        pv = y_val > 0
        if pv.sum() > 0:
            dv = lgb.Dataset(X_val[pv], np.log1p(y_val[pv].astype(float)), reference=dt)
            vs = [dv]
        else:
            vs = [dt]
        reg_m = lgb.train(rp, dt, 500, valid_sets=vs,
            callbacks=[lgb.early_stopping(50,verbose=False),lgb.log_evaluation(0)])
    else:
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        cls_m = GradientBoostingClassifier(n_estimators=200,max_depth=5,learning_rate=0.05,subsample=0.8,random_state=42)
        cls_m.fit(X_tr, y_cls)
        pos = y_tr > 0
        reg_m = GradientBoostingRegressor(n_estimators=200,max_depth=5,learning_rate=0.05,subsample=0.8,random_state=42)
        reg_m.fit(X_tr[pos], np.log1p(y_tr[pos].astype(float)))
    return cls_m, reg_m

def get_raw_preds(cls_m, reg_m, X, USE_LGB):
    if USE_LGB:
        return cls_m.predict(X), np.expm1(reg_m.predict(X)).clip(0)
    else:
        return cls_m.predict_proba(X)[:,1], np.expm1(reg_m.predict(X)).clip(0)

def apply_pp(cls_prob, reg_pred, threshold, round_mode='round', pred_scale=1.0, min_pos=1):
    scaled = reg_pred * pred_scale
    if round_mode == 'floor':
        ip = np.floor(scaled).astype(int)
    else:
        ip = np.round(scaled).astype(int)
    final = np.where(cls_prob > threshold, ip, 0)
    final = np.clip(final, 0, None)
    return np.where(final < min_pos, 0, final)

def search_th(cls_prob, reg_pred, y_val, rm, ps, mp):
    best_th, best_s = 0.5, -1
    for th in np.arange(0.30, 0.96, 0.01):  # 更细粒度搜索
        pred = apply_pp(cls_prob, reg_pred, th, rm, ps, mp)
        dev = count_deviation(y_val, pred)
        s = float(np.mean(np.clip(1.0 - dev, 0, 1)))
        if s > best_s:
            best_s = s
            best_th = th
    return best_th

# ============================================================
# 后处理策略 (精简，含v3验证过的 + 新增细粒度)
# ============================================================
EXPERIMENTS = {
    'A: floor': {
        'round_mode':'floor','pred_scale':1.0,'min_pos':1,
        'th_bonus':{'forward_count':0,'comment_count':0,'like_count':0}},
    'B: floor+th+0.03': {
        'round_mode':'floor','pred_scale':1.0,'min_pos':1,
        'th_bonus':{'forward_count':0.03,'comment_count':0.03,'like_count':0.03}},
    'C: floor+th+0.02': {
        'round_mode':'floor','pred_scale':1.0,'min_pos':1,
        'th_bonus':{'forward_count':0.02,'comment_count':0.02,'like_count':0.02}},
    'D: floor+s0.9': {
        'round_mode':'floor','pred_scale':0.9,'min_pos':1,
        'th_bonus':{'forward_count':0,'comment_count':0,'like_count':0}},
    'E: floor+s0.8': {
        'round_mode':'floor','pred_scale':0.8,'min_pos':1,
        'th_bonus':{'forward_count':0,'comment_count':0,'like_count':0}},
    'F: floor+s0.95': {
        'round_mode':'floor','pred_scale':0.95,'min_pos':1,
        'th_bonus':{'forward_count':0,'comment_count':0,'like_count':0}},
    'G: floor+s0.85': {
        'round_mode':'floor','pred_scale':0.85,'min_pos':1,
        'th_bonus':{'forward_count':0,'comment_count':0,'like_count':0}},
    'H: floor+s0.8+th+0.01': {
        'round_mode':'floor','pred_scale':0.8,'min_pos':1,
        'th_bonus':{'forward_count':0.01,'comment_count':0.01,'like_count':0.01}},
    'I: floor+s0.9+th+0.01': {
        'round_mode':'floor','pred_scale':0.9,'min_pos':1,
        'th_bonus':{'forward_count':0.01,'comment_count':0.01,'like_count':0.01}},
    'J: floor+s0.95+th+0.01': {
        'round_mode':'floor','pred_scale':0.95,'min_pos':1,
        'th_bonus':{'forward_count':0.01,'comment_count':0.01,'like_count':0.01}},
    'K: floor+s0.85+th+0.01': {
        'round_mode':'floor','pred_scale':0.85,'min_pos':1,
        'th_bonus':{'forward_count':0.01,'comment_count':0.01,'like_count':0.01}},
    'L: floor+fwd_th+0.03': {
        'round_mode':'floor','pred_scale':1.0,'min_pos':1,
        'th_bonus':{'forward_count':0.03,'comment_count':0,'like_count':0}},
    'M: round(原版)': {
        'round_mode':'round','pred_scale':1.0,'min_pos':1,
        'th_bonus':{'forward_count':0,'comment_count':0,'like_count':0}},
}

# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 70)
    print("微博互动预测 v4 - 多切分交叉验证 + 多策略后处理")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"切分点: {SPLITS}")
    print("=" * 70)

    # --- 加载数据 ---
    tc = ['uid','mid','time','forward_count','comment_count','like_count','content']
    train = pd.read_csv(TRAIN_FILE, sep='\t', header=None, names=tc,
                        dtype={'uid':str,'mid':str}, encoding='utf-8')
    test = pd.read_csv(PREDICT_FILE, sep='\t', header=None, names=['uid','mid','time','content'],
                       dtype={'uid':str,'mid':str}, encoding='utf-8')
    for col in TARGETS:
        train[col] = pd.to_numeric(train[col], errors='coerce').fillna(0).astype(int)
    train['content'] = train['content'].fillna('')
    test['content'] = test['content'].fillna('')
    print(f"训练集: {train.shape}, 测试集: {test.shape}")

    train = extract_time_features(train)
    test = extract_time_features(test)
    train = extract_content_features(train)
    test = extract_content_features(test)

    try:
        import lightgbm
        USE_LGB = True
        print("使用 LightGBM")
    except ImportError:
        USE_LGB = False
        print("使用 sklearn")

    # --- 对每个切分点: 训练模型 + 评估所有策略 ---
    # all_scores[exp_name][split] = score
    all_scores = {name: {} for name in EXPERIMENTS}
    all_scores['全局0'] = {}
    # 记录每个切分的最优阈值 (用于后续分析)
    all_thresholds = {name: {} for name in EXPERIMENTS}

    for split_q in SPLITS:
        print(f"\n{'='*70}")
        print(f"切分点: {split_q} (训练前{split_q*100:.0f}%)")
        print(f"{'='*70}")

        cutoff = train['time_parsed'].quantile(split_q)
        val_mask = train['time_parsed'] >= cutoff
        train_mask = ~val_mask
        print(f"  训练折: {train_mask.sum()}, 验证折: {val_mask.sum()}")

        # 无泄漏用户特征
        us = build_user_features(train.loc[train_mask])
        tf = merge_user_features(train.copy(), us)
        fc = get_all_feature_cols(tf)
        X_tr = tf.loc[train_mask, fc].values
        X_val = tf.loc[val_mask, fc].values
        val_true = {t: train.loc[val_mask, t].values for t in TARGETS}

        # 全局0
        z = {t: np.zeros(val_mask.sum()) for t in TARGETS}
        all_scores['全局0'][split_q] = evaluate(val_true, z)['total']

        # 训练模型
        models = {}
        raw_val = {}
        for target in TARGETS:
            y_tr = train.loc[train_mask, target].values
            y_val = train.loc[val_mask, target].values
            cls_m, reg_m = train_two_stage(X_tr, y_tr, X_val, y_val, USE_LGB)
            models[target] = (cls_m, reg_m)
            raw_val[target] = get_raw_preds(cls_m, reg_m, X_val, USE_LGB)

        # 评估所有后处理策略
        for exp_name, cfg in EXPERIMENTS.items():
            rm = cfg['round_mode']
            ps = cfg['pred_scale']
            mp = cfg['min_pos']
            tb = cfg['th_bonus']

            exp_pred = {}
            exp_th = {}
            for target in TARGETS:
                cp, rp = raw_val[target]
                yv = val_true[target]
                best_th = search_th(cp, rp, yv, rm, ps, mp)
                use_th = min(best_th + tb[target], 0.95)
                exp_th[target] = use_th
                exp_pred[target] = apply_pp(cp, rp, use_th, rm, ps, mp)

            score = evaluate(val_true, exp_pred)['total']
            all_scores[exp_name][split_q] = score
            all_thresholds[exp_name][split_q] = exp_th

    # --- 打印多切分对比表 ---
    print(f"\n{'='*100}")
    print("多切分验证结果汇总")
    print(f"{'='*100}")

    header = f"{'策略':<30}"
    for sq in SPLITS:
        header += f" {'q='+str(sq):>10}"
    header += f" {'平均':>10} {'最小':>10} {'排名':>6}"
    print(header)
    print("-" * 100)

    # 计算每个策略的平均分和最小分
    summary = []
    for name in ['全局0'] + list(EXPERIMENTS.keys()):
        scores_list = [all_scores[name][sq] for sq in SPLITS]
        avg = np.mean(scores_list)
        mn = np.min(scores_list)
        summary.append((name, scores_list, avg, mn))

    # 按平均分排序
    summary.sort(key=lambda x: -x[2])
    for rank, (name, sl, avg, mn) in enumerate(summary, 1):
        row = f"{name:<30}"
        for s in sl:
            row += f" {s:>10.6f}"
        row += f" {avg:>10.6f} {mn:>10.6f} {rank:>6}"
        print(row)
    print(f"{'='*100}")

    # --- 选出最稳定的最优策略 ---
    # 排除全局0，找平均分最高的
    non_zero = [(n, sl, avg, mn) for n, sl, avg, mn in summary if n != '全局0']
    best_name, best_sl, best_avg, best_mn = non_zero[0]

    # 也记录全局0的平均
    zero_avg = np.mean([all_scores['全局0'][sq] for sq in SPLITS])

    print(f"\n最优策略: {best_name}")
    print(f"  平均线下分: {best_avg:.6f}")
    print(f"  最小线下分: {best_mn:.6f}")
    print(f"  vs 全局0平均: {best_avg - zero_avg:+.6f}")

    # 打印各切分下的阈值
    if best_name in all_thresholds:
        print(f"\n  各切分阈值:")
        for sq in SPLITS:
            th = all_thresholds[best_name][sq]
            print(f"    q={sq}: fwd={th['forward_count']:.2f} cmt={th['comment_count']:.2f} like={th['like_count']:.2f}")

    # --- 用最优策略全量重训练 ---
    print(f"\n{'='*70}")
    print(f"全量重训练 (100%) + 最优策略: {best_name}")
    print(f"{'='*70}")

    best_cfg = EXPERIMENTS[best_name]
    rm = best_cfg['round_mode']
    ps = best_cfg['pred_scale']
    mp = best_cfg['min_pos']
    tb = best_cfg['th_bonus']

    # 用 q=0.80 切分的阈值作为最终阈值 (最常用的切分)
    final_thresholds = all_thresholds[best_name][0.80]
    print(f"  使用 q=0.80 切分的阈值: {final_thresholds}")

    us_full = build_user_features(train)
    train_full = merge_user_features(train.copy(), us_full)
    test_feat = merge_user_features(test.copy(), us_full)
    # 确保所有特征列存在
    # 用最后一个切分的feature_cols (都一样)
    us_tmp = build_user_features(train)
    tf_tmp = merge_user_features(train.copy(), us_tmp)
    fc = get_all_feature_cols(tf_tmp)
    for col in fc:
        if col not in test_feat.columns:
            test_feat[col] = 0

    X_full = train_full[fc].values
    X_test = test_feat[fc].values

    predictions = {}
    for target in TARGETS:
        y_full = train[target].values
        cls_m, reg_m = train_two_stage(X_full, y_full, X_full, y_full, USE_LGB)
        cp, rp = get_raw_preds(cls_m, reg_m, X_test, USE_LGB)
        use_th = min(final_thresholds[target], 0.95)
        pred = apply_pp(cp, rp, use_th, rm, ps, mp)
        predictions[target] = pred
        nz = pred[pred>0].mean() if (pred>0).sum()>0 else 0
        print(f"  {target}: th={use_th:.2f} zero%={(pred==0).mean():.4f} nz_mean={nz:.2f}")

    # --- 生成提交 ---
    lines = []
    for i in range(len(test)):
        uid, mid = test.iloc[i]['uid'], test.iloc[i]['mid']
        f = int(predictions['forward_count'][i])
        c = int(predictions['comment_count'][i])
        l = int(predictions['like_count'][i])
        lines.append(f"{uid}\t{mid}\t{f},{c},{l}")
    with open(SUBMISSION_FILE, 'w', encoding='utf-8') as fout:
        fout.write('\n'.join(lines))

    print(f"\n提交文件: {SUBMISSION_FILE} ({len(lines)} 条)")
    for line in lines[:5]:
        print(f"  {line}")

    print(f"\n{'='*70}")
    print(f"最优策略: {best_name}")
    print(f"多切分平均: {best_avg:.6f} (vs 全局0: {best_avg-zero_avg:+.6f})")
    print(f"当前线上最好: 0.3009 (v3 J:floor+th+0.03)")
    print(f"{'='*70}")

if __name__ == '__main__':
    main()
