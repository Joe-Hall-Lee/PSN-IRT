# -*- coding: utf-8 -*-
import argparse
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.stats import kendalltau


def metrics_from_predictions(path):
    df = pd.read_csv(path)
    labels = df['ground_truth']
    preds = df['prediction']
    probs = df['probability']
    return (
        accuracy_score(labels, preds),
        f1_score(labels, preds, average='binary', zero_division=0),
        roc_auc_score(labels, probs),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--psn_predictions', type=str,
                        default='results/test_predictions_psn_irt.csv')
    parser.add_argument('--deep_predictions', type=str,
                        default='results/test_predictions_deep_irt.csv')
    parser.add_argument('--ability_part1', type=str, default='')
    parser.add_argument('--ability_part2', type=str, default='')
    args = parser.parse_args()

    print('Method     ACC     F1      AUC')
    for label, path in [('PSN-IRT ', args.psn_predictions),
                        ('Deep-IRT', args.deep_predictions)]:
        acc, f1, auc = metrics_from_predictions(path)
        print(f'{label}  {acc:.4f}  {f1:.4f}  {auc:.4f}')

    if args.ability_part1 and args.ability_part2:
        a1 = pd.read_csv(args.ability_part1)['ability'].to_numpy()
        a2 = pd.read_csv(args.ability_part2)['ability'].to_numpy()
        tau, p = kendalltau(a1, a2)
        print(f'\nKendall tau between the two half-sample ability estimates: {tau:.4f} (p={p:.4g})')


if __name__ == '__main__':
    main()
