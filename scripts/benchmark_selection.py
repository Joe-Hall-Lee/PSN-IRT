# -*- coding: utf-8 -*-
import os
import random
import argparse
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.cluster import KMeans

MODEL_LIST = [
    '360GPT2-Pro', 'DeepSeek-V3', 'Doubao-Pro', 'Gemini-1.5', 'Gemma-2B',
    'Hunyuan-Turbo', 'Mistral-7B', 'Moonshot-v1', 'Qwen-Plus', 'Qwen2.5-3B',
    'Vicuna-7B', 'Yi-Lightning',
]
WEAK_MODELS = ['Mistral-7B', 'Qwen2.5-3B', 'Vicuna-7B', 'Gemma-2B']
LEADING_MODELS = [m for m in MODEL_LIST if m not in WEAK_MODELS]

MANUAL_REFERENCE_RANKING = {
    'DeepSeek-V3': 1,
    'Hunyuan-Turbo': 2,
    'Yi-Lightning': 3,
    'Qwen-Plus': 4,
    'Gemini-1.5': 5,
    '360GPT2-Pro': 6,
    'Doubao-Pro': None,
    'Moonshot-v1': 7,
    'Qwen2.5-3B': None,
    'Mistral-7B': 10,
    'Vicuna-7B': 11,
    'Gemma-2B': 12,
}


def calculate_icc(ability, difficulty, discrimination, guessing, feasibility):
    exponent = discrimination * (ability - difficulty)
    exp_val = np.exp(-exponent)
    if np.isinf(exp_val):
        return guessing
    return guessing + (feasibility - guessing) / (1 + exp_val)


def rank_item_parameters(item_df, ability=3.7716236, delta=0.001):
    df = item_df.copy()
    icc_high = [
        calculate_icc(ability, r.difficulty, r.discrimination, r.guessing, r.feasibility)
        for r in df.itertuples()
    ]
    icc_low = [
        calculate_icc(ability - delta, r.difficulty, r.discrimination, r.guessing, r.feasibility)
        for r in df.itertuples()
    ]
    leh = [(h - l) / delta for h, l in zip(icc_high, icc_low)]
    p_theta = np.array(icc_high)

    a = df['discrimination'].to_numpy()
    c = df['guessing'].to_numpy()
    d = df['feasibility'].to_numpy()
    valid = (p_theta > c) & (p_theta < d) & ((d - c) != 0) & (p_theta > 0) & (p_theta < 1)
    denom = (d - c) ** 2 * p_theta * (1 - p_theta)
    numer = (a ** 2) * ((p_theta - c) ** 2) * ((d - p_theta) ** 2)
    fisher = np.zeros(len(df))
    np.divide(numer, denom, out=fisher, where=valid & (denom != 0))

    df['Fisher_Info'] = fisher
    df['Discrimination_Rank'] = df['discrimination'].rank(ascending=False)
    df['Fisher_Info_Rank'] = pd.Series(fisher, index=df.index).rank(ascending=False)
    return df


def select_random(n_total, num_items, seed=42):
    random.seed(seed)
    return sorted(random.sample(range(n_total), num_items))


def select_by_rank(ranked_df, rank_column, num_items):
    return ranked_df.sort_values(by=rank_column, ascending=True).head(num_items).index.tolist()


def select_by_clustering(responses_df, num_items, seed=42, n_init=10):
    complete = responses_df.dropna(axis=1)
    keep = complete.columns.to_numpy()
    X = complete.to_numpy(dtype=np.float64).T
    kmeans = KMeans(n_clusters=num_items, random_state=seed, n_init=n_init)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_
    selected = []
    for c in range(num_items):
        cluster_indices = np.where(labels == c)[0]
        if len(cluster_indices) == 0:
            continue
        distances = np.linalg.norm(X[cluster_indices] - centers[c], axis=1)
        selected.append(int(keep[cluster_indices[np.argmin(distances)]]))
    return sorted(selected)


def evaluate_subset(responses_df, item_indices, models):
    idxs = [i for i in item_indices if i < responses_df.shape[1]]
    accs = {m: responses_df.iloc[i, idxs].mean().round(4)
            for i, m in enumerate(MODEL_LIST) if m in models}
    values = [v for v in accs.values() if not np.isnan(v)]
    var = float(np.var(values)) if len(values) > 1 else np.nan

    valid_sorted = sorted(
        [(m, v) for m, v in accs.items() if not np.isnan(v)],
        key=lambda x: x[1], reverse=True,
    )
    rank_of = {m: r for r, (m, _) in enumerate(valid_sorted, 1)}
    common = [m for m in models if m in rank_of and MANUAL_REFERENCE_RANKING.get(m) is not None]
    tau = kendalltau(
        pd.Series(rank_of).reindex(common),
        pd.Series(MANUAL_REFERENCE_RANKING).reindex(common),
    )[0] if len(common) >= 2 else np.nan
    return var, tau


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--responses', type=str, default='data/combine.csv')
    parser.add_argument('--item_params', type=str, default='results/item_parameters.csv')
    parser.add_argument('--sizes', type=int, nargs='+', default=[400, 1000])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_init', type=int, default=10)
    parser.add_argument('--output', type=str, default='')
    args = parser.parse_args()

    responses_df = pd.read_csv(args.responses, header=None)
    item_df = pd.read_csv(args.item_params)
    ranked_df = rank_item_parameters(item_df)
    n_total = responses_df.shape[1]

    rows = []

    def add_row(group, method, indices):
        v_all, t_all = evaluate_subset(responses_df, indices, MODEL_LIST)
        v_lead, t_lead = evaluate_subset(responses_df, indices, LEADING_MODELS)
        rows.append({
            'Group': group,
            'Method': method,
            'Variance (w/ weak)': f'{v_all:.4f}',
            'Kendall (w/ weak)': f'{t_all:.4f}',
            'Variance (w/o weak)': f'{v_lead:.4f}',
            'Kendall (w/o weak)': f'{t_lead:.4f}',
        })

    add_row('All', 'All', list(range(n_total)))

    for size in args.sizes:
        add_row(f'Top {size}', 'Random', select_random(n_total, size, args.seed))
        add_row(f'Top {size}', 'Clustering',
                select_by_clustering(responses_df, size, args.seed, args.n_init))
        add_row(f'Top {size}', 'Discrim.',
                select_by_rank(ranked_df, 'Discrimination_Rank', size))
        add_row(f'Top {size}', 'Fisher',
                select_by_rank(ranked_df, 'Fisher_Info_Rank', size))

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        result.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
