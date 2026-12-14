import torch
from torch import nn
from torch.utils.data import Dataset
from prepare import tokens


def encode(text, vocab, length):
    ids = [vocab.get(word, 1) for word in tokens(text)[:length]] or [1]
    return ids + [0] * (length - len(ids))


class Reviews(Dataset):
    def __init__(self, rows, vocab, length):
        self.x = torch.tensor([encode(text, vocab, length) for text, _ in rows])
        self.y = torch.tensor([label for _, label in rows], dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


class Classifier(nn.Module):
    def __init__(self, size, kind, dropout):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding(size, 32, padding_idx=0)
        if kind == "CNN":
            self.conv = nn.Conv1d(32, 32, 3, padding=1)
        elif kind == "LSTM":
            self.lstm = nn.LSTM(32, 32, batch_first=True)
        elif kind == "Transformer":
            self.position = nn.Embedding(128, 32)
            self.encoder = nn.TransformerEncoderLayer(
                32, 4, dim_feedforward=64, dropout=dropout, batch_first=True
            )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, ids):
        mask = ids.ne(0)
        x = self.embedding(ids)
        if self.kind == "CNN":
            x = self.conv(x.transpose(1, 2)).relu().transpose(1, 2)
            pooled = x.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        elif self.kind == "LSTM":
            output, _ = self.lstm(x)
            pooled = output[torch.arange(len(x)), mask.sum(1) - 1]
        else:
            if self.kind == "Transformer":
                positions = torch.arange(ids.size(1), device=ids.device)
                x = self.encoder(x + self.position(positions), src_key_padding_mask=~mask)
            pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(pooled).squeeze(1)
