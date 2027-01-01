# -*- coding: utf-8 -*-
import os
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class IRT(nn.Module):
    def __init__(self, num_students, num_items, hidden_dim=64, embedding_dim=128):
        super().__init__()
        self.num_students = num_students
        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim

        self.student_net = nn.Sequential(
            nn.Linear(num_students, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.student_ability_out = nn.Linear(embedding_dim, 1)

        self.item_net = nn.Sequential(
            nn.Linear(num_items, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.item_param_out = nn.Linear(embedding_dim, 4)

    def forward(self, student, item):
        student_embedding = self.student_net(student)
        item_embedding = self.item_net(item)

        theta = self.student_ability_out(student_embedding)
        params = self.item_param_out(item_embedding)

        beta = params[:, 0].unsqueeze(1)
        a = params[:, 1].unsqueeze(1)
        c = torch.sigmoid(params[:, 2].unsqueeze(1))
        d = torch.sigmoid(params[:, 3].unsqueeze(1))

        logits = a * (theta - beta)
        prob = c + (d - c) * torch.sigmoid(logits)

        return prob, theta, params, student_embedding, item_embedding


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
        student_vec = torch.zeros(self.num_students).float()
        student_vec[sid] = 1.0
        item_vec = torch.zeros(self.num_items).float()
        item_vec[qid] = 1.0
        return {
            "student": student_vec,
            "item": item_vec,
            "label": torch.tensor(label, dtype=torch.float32),
        }


def save_params(model, train_df, student_output, item_output):
    num_students = len(train_df)
    num_items = len(train_df.columns)
    model.eval()

    with torch.no_grad():
        student_eye = torch.eye(num_students, device=device)
        student_abilities = model.student_ability_out(
            model.student_net(student_eye)).cpu().squeeze(1).numpy()

    os.makedirs(os.path.dirname(os.path.abspath(student_output)), exist_ok=True)
    pd.DataFrame({
        "student_id": range(num_students),
        "ability": student_abilities,
    }).to_csv(student_output, index=False)
    print(f"Student abilities saved to {student_output}")

    item_params = []
    with torch.no_grad():
        batch_size = 2048
        for start in range(0, num_items, batch_size):
            end = min(start + batch_size, num_items)
            item_batch = torch.zeros(
                (end - start, num_items), device=device)
            item_batch[range(end - start), range(start, end)] = 1.0
            params = model.item_param_out(
                model.item_net(item_batch)).cpu().numpy()
            item_params.append(params)
    item_params = np.concatenate(item_params, axis=0)
    c = 1 / (1 + np.exp(-item_params[:, 2]))
    d = 1 / (1 + np.exp(-item_params[:, 3]))
    item_param_df = pd.DataFrame({
        "difficulty": item_params[:, 0],
        "discrimination": item_params[:, 1],
        "guessing": c,
        "feasibility": d,
    })
    os.makedirs(os.path.dirname(os.path.abspath(item_output)), exist_ok=True)
    item_param_df.to_csv(item_output, index=False)
    print(f"Item parameters saved to {item_output}")


def main(learning_rate=0.003, weight_decay=0.0001, batch_size=512, max_epochs=30,
         hidden_dim=64, embedding_dim=128, data_path="./data/combine.csv",
         student_output="./results/student_abilities.csv",
         item_param_output="./results/item_parameters.csv", seed=3407):
    set_seed(seed)
    print(f"Using 4PL model with embeddings on device: {device}")

    train_df = pd.read_csv(data_path, header=None)
    num_students = len(train_df)
    num_items = len(train_df.columns)
    print(f"Number of students: {num_students}, Number of items: {num_items}")

    train_dataset = IRTDataset(train_df)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = IRT(num_students, num_items, hidden_dim, embedding_dim).to(device)
    optimizer = optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.BCELoss()

    print("Start training...")
    for epoch in range(max_epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epochs}", unit="batch"):
            optimizer.zero_grad()
            student = batch["student"].to(device)
            item = batch["item"].to(device)
            labels = batch["label"].to(device)
            prob, _, _, _, _ = model(student, item)
            loss = criterion(prob.view(-1), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch + 1}/{max_epochs}, Loss: {avg_loss:.4f}")

    save_params(model, train_df, student_output, item_param_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='./data/combine.csv',
                        help='Binary response matrix CSV (models x items)')
    parser.add_argument('--student_output', type=str,
                        default='./results/student_abilities.csv')
    parser.add_argument('--item_param_output', type=str,
                        default='./results/item_parameters.csv')
    parser.add_argument('--learning_rate', type=float, default=0.003)
    parser.add_argument('--weight_decay', type=float, default=0.0001)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--max_epochs', type=int, default=30)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--seed', type=int, default=3407)
    args = parser.parse_args()
    main(learning_rate=args.learning_rate, weight_decay=args.weight_decay,
         batch_size=args.batch_size, max_epochs=args.max_epochs,
         hidden_dim=args.hidden_dim, embedding_dim=args.embedding_dim,
         data_path=args.data_path, student_output=args.student_output,
         item_param_output=args.item_param_output, seed=args.seed)
