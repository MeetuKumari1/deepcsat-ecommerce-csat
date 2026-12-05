import torch
import torch.nn as nn
from torch.utils.data import Dataset


class DeepCSATDataset(Dataset):
    def __init__(self, data_dict, cat_cols, labels=None):
        self.tab = torch.tensor(data_dict["tabular_num_input"], dtype=torch.float32)
        self.txt = torch.tensor(data_dict["text_emb_input"], dtype=torch.float32)
        self.cats = {
            col: torch.tensor(data_dict[f"{col}_input"], dtype=torch.long)
            for col in cat_cols
        }
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self):
        return len(self.tab)

    def __getitem__(self, idx):
        item = {
            "tab": self.tab[idx],
            "txt": self.txt[idx],
            "cats": {col: tensor[idx] for col, tensor in self.cats.items()},
        }
        if self.labels is not None:
            return item, self.labels[idx]
        return item


class DeepCSATMultiModalANN(nn.Module):
    def __init__(self, num_tabular_features: int, cat_cardinalities: dict, text_emb_dim: int = 384, num_classes: int = 5):
        super().__init__()
        self.cat_cols = list(cat_cardinalities.keys())

        self.embeddings = nn.ModuleDict()
        total_emb_dim = 0
        for col, vocab_size in cat_cardinalities.items():
            emb_dim = min(32, max(4, (vocab_size + 1) // 2))
            self.embeddings[col] = nn.Embedding(num_embeddings=vocab_size + 1, embedding_dim=emb_dim)
            total_emb_dim += emb_dim

        # Branch A: Operational Tabular + Entity Embeddings
        self.branch_a = nn.Sequential(
            nn.Linear(num_tabular_features + total_emb_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # Branch B: Customer Remarks Semantic Embeddings
        self.branch_b = nn.Sequential(
            nn.Linear(text_emb_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # Fusion & Classification Head
        self.head = nn.Sequential(
            nn.Linear(96, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, tab, txt, cats):
        emb_outs = [self.embeddings[col](cats[col]) for col in self.cat_cols]
        tab_combined = torch.cat([tab] + emb_outs, dim=1) if emb_outs else tab
        out_a = self.branch_a(tab_combined)
        out_b = self.branch_b(txt)
        fused = torch.cat([out_a, out_b], dim=1)
        return self.head(fused)
        