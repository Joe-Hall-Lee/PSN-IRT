# -*- coding: utf-8 -*-
import os
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from tqdm import tqdm


class PSN_IRT(nn.Module):
    def __init__(self, num_students, num_items, hidden_dim=64, model_type='4PL'):
        super().__init__()
        self.model_type = model_type

        if model_type == '1PL':
            item_output_dim = 1
        elif model_type == '2PL':
            item_output_dim = 2
        elif model_type == '3PL':
            item_output_dim = 3
        elif model_type == '4PL':
            item_output_dim = 4
        else:
            raise ValueError(
                "model_type must be one of '1PL', '2PL', '3PL', or '4PL'")

        self.student_net = nn.Sequential(
            nn.Linear(num_students, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.item_net = nn.Sequential(
            nn.Linear(num_items, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, item_output_dim)
        )

    def forward(self, student, item):
        theta = self.student_net(student)
        params = self.item_net(item)

        b = torch.zeros_like(theta)
        a = torch.ones_like(theta)
        c = torch.zeros_like(theta)
        d = torch.ones_like(theta)

        if self.model_type == '1PL':
            b = params[:, 0].unsqueeze(1)
        elif self.model_type == '2PL':
            b = params[:, 0].unsqueeze(1)
            a = params[:, 1].unsqueeze(1)
        elif self.model_type == '3PL':
            b = params[:, 0].unsqueeze(1)
            a = params[:, 1].unsqueeze(1)
            c = torch.sigmoid(params[:, 2].unsqueeze(1))
        elif self.model_type == '4PL':
            b = params[:, 0].unsqueeze(1)
            a = params[:, 1].unsqueeze(1)
            c = torch.sigmoid(params[:, 2].unsqueeze(1))
            d = torch.sigmoid(params[:, 3].unsqueeze(1))

        exponent = a * (theta - b)
        prob = c + (d - c) * torch.sigmoid(exponent)
        return prob


class IRTDataset(Dataset):
    def __init__(self, df):
        self.num_students = len(df)
        self.num_items = len(df.columns)
        labels = df.to_numpy(dtype=np.float64)
        sids, qids = np.where(~np.isnan(labels))
        self.data = [(int(s), int(q), int(labels[s, q]))
                     for s, q in zip(sids, qids)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sid, qid, label = self.data[idx]
        student_vec = torch.zeros(self.num_students)
        student_vec[sid] = 1.0
        item_vec = torch.zeros(self.num_items)
        item_vec[qid] = 1.0
        return {
            "student": student_vec.float(),
            "item": item_vec.float(),
            "label": torch.tensor(label, dtype=torch.float),
        }


def evaluate(model, dataloader, device):
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            student = batch["student"].to(device)
            item = batch["item"].to(device)
            y_true = batch["label"]

            y_pred_probs = model(student, item)
            y_pred_probs = y_pred_probs.view(-1)
            y_pred_binary = (y_pred_probs > 0.5).float()

            all_probs.extend(y_pred_probs.cpu().numpy().tolist())
            all_preds.extend(y_pred_binary.cpu().numpy().tolist())
            all_labels.extend(y_true.numpy().tolist())

    try:
        auc_score = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc_score = 0.5

    metrics = {
        'acc': accuracy_score(all_labels, all_preds),
        'auc': auc_score,
        'f1': f1_score(all_labels, all_preds, average='binary', zero_division=0),
    }
    return metrics, all_labels, all_preds, all_probs


def report_metrics_from_predictions(prediction_path):
    predictions_df = pd.read_csv(prediction_path)
    test_labels = predictions_df['ground_truth']
    test_preds = predictions_df['prediction']
    test_probs = predictions_df['probability']
    try:
        auc = roc_auc_score(test_labels, test_probs)
    except ValueError:
        auc = 0.5
    acc = accuracy_score(test_labels, test_preds)
    f1 = f1_score(test_labels, test_preds, average='binary', zero_division=0)
    print("\nFinal Test Performance (from saved predictions):")
    print(f"ACC: {acc:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")


def save_parameters(model, train_df, device, ability_output, item_output):
    num_students, num_items = len(train_df), len(train_df.columns)
    model.eval()
    with torch.no_grad():
        student_eye = torch.eye(num_students, device=device)
        abilities = model.student_net(student_eye).cpu().view(-1).numpy()

    os.makedirs(os.path.dirname(os.path.abspath(ability_output)), exist_ok=True)
    pd.DataFrame({"student_id": range(num_students),
                  "ability": abilities}).to_csv(ability_output, index=False)

    records = []
    with torch.no_grad():
        batch_size = 2048
        for start in range(0, num_items, batch_size):
            end = min(start + batch_size, num_items)
            item_batch = torch.zeros((end - start, num_items), device=device)
            item_batch[range(end - start), range(start, end)] = 1.0
            raw = model.item_net(item_batch).cpu().numpy()
            for row in raw:
                rec = {}
                if model.model_type in ('1PL', '2PL', '3PL', '4PL'):
                    rec['difficulty'] = float(row[0])
                if model.model_type in ('2PL', '3PL', '4PL'):
                    rec['discrimination'] = float(row[1])
                if model.model_type in ('3PL', '4PL'):
                    rec['guessing'] = float(1 / (1 + np.exp(-row[2])))
                if model.model_type == '4PL':
                    rec['feasibility'] = float(1 / (1 + np.exp(-row[3])))
                records.append(rec)

    df = pd.DataFrame(records)
    cols = ['difficulty', 'discrimination', 'guessing', 'feasibility']
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
    os.makedirs(os.path.dirname(os.path.abspath(item_output)), exist_ok=True)
    df[cols].to_csv(item_output, index=False)
    print(f"Estimated parameters saved to {ability_output} and {item_output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='4PL',
                        choices=['1PL', '2PL', '3PL', '4PL'])
    parser.add_argument('--train_csv', type=str, default='./data/train.csv')
    parser.add_argument('--test_csv', type=str, default='./data/test.csv')
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--learning_rate', type=float, default=0.003)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint_path', type=str,
                        default='./models/best_model_psn_irt.pth')
    parser.add_argument('--prediction_output', type=str,
                        default='./results/test_predictions_psn_irt.csv')
    parser.add_argument('--ability_output', type=str,
                        default='./results/student_abilities_psn_irt.csv')
    parser.add_argument('--item_param_output', type=str,
                        default='./results/item_parameters_psn_irt.csv')
    parser.add_argument('--eval_only', action='store_true',
                        help='Skip training and evaluate a saved checkpoint')
    parser.add_argument('--from_predictions', action='store_true',
                        help='Only compute metrics from an existing prediction CSV')
    args = parser.parse_args()

    if args.from_predictions:
        report_metrics_from_predictions(args.prediction_output)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df = pd.read_csv(args.train_csv, header=None)
    test_df = pd.read_csv(args.test_csv, header=None)

    full_train_dataset = IRTDataset(train_df)
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size])
    test_dataset = IRTDataset(test_df)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = PSN_IRT(
        num_students=len(train_df),
        num_items=len(train_df.columns),
        hidden_dim=args.hidden_dim,
        model_type=args.model_type,
    ).to(device)

    ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint_path))
    os.makedirs(ckpt_dir, exist_ok=True)

    if args.eval_only:
        model.load_state_dict(torch.load(
            args.checkpoint_path, map_location=device, weights_only=True))
        print(f"Loaded checkpoint from '{args.checkpoint_path}'.")
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate,
                               weight_decay=args.weight_decay)
        criterion = nn.BCELoss()
        best_f1 = 0.0
        epochs_no_improve = 0

        for epoch in range(args.max_epochs):
            model.train()
            total_loss = 0.0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", unit="batch", leave=False):
                optimizer.zero_grad()
                student = batch["student"].to(device)
                item = batch["item"].to(device)
                labels = batch["label"].to(device)
                probs = model(student, item)
                loss = criterion(probs.view(-1), labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / max(len(train_loader), 1)
            val_metrics, _, _, _ = evaluate(model, val_loader, device)
            print(f"\nEpoch {epoch+1} | Train Loss: {avg_loss:.4f} | "
                  f"Val ACC: {val_metrics['acc']:.4f} | Val F1: {val_metrics['f1']:.4f} | "
                  f"Val AUC: {val_metrics['auc']:.4f}")

            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                epochs_no_improve = 0
                torch.save(model.state_dict(), args.checkpoint_path)
                print(f"New best model saved with Val F1: {best_f1:.4f}")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= args.patience:
                    print(f"\nEarly stopping triggered after {epoch+1} epochs.")
                    break

        model.load_state_dict(torch.load(
            args.checkpoint_path, map_location=device, weights_only=True))
        print("\nLoaded best model for final evaluation.")

    test_metrics, test_labels, test_preds, test_probs = evaluate(
        model, test_loader, device)
    print("\nFinal Test Performance:")
    print(f"ACC: {test_metrics['acc']:.4f}, F1: {test_metrics['f1']:.4f}, AUC: {test_metrics['auc']:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.prediction_output)), exist_ok=True)
    pd.DataFrame({
        'ground_truth': test_labels,
        'prediction': test_preds,
        'probability': test_probs,
    }).to_csv(args.prediction_output, index=False)
    print(f"Test predictions saved to {args.prediction_output}")

    save_parameters(model, train_df, device, args.ability_output, args.item_param_output)


if __name__ == "__main__":
    main()
