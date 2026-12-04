"""DCN search ranker with the dimensions in Qilin's published baseline."""

import torch
from torch import nn
from torch.nn import functional as F


class CrossNetwork(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.weights = nn.ParameterList(nn.Parameter(torch.randn(width)) for _ in range(layers))
        self.bias = nn.ParameterList(nn.Parameter(torch.zeros(width)) for _ in range(layers))
        self.batch_norms = nn.ModuleList(nn.BatchNorm1d(width) for _ in range(layers))

    def forward(self, features):
        crossed = features
        for weight, bias, normalize in zip(self.weights, self.bias, self.batch_norms, strict=True):
            interaction = (crossed * weight).sum(dim=-1, keepdim=True)
            crossed = normalize(features * interaction + bias + crossed)
        return crossed


class QilinSearchDCN(nn.Module):
    def __init__(self):
        super().__init__()
        users = {
            "gender": (3, 8),
            "platform": (4, 8),
            "age": (10, 16),
            "location": (1096, 32),
            "user_idx": (15483, 64),
        }
        notes = {
            "note_type": (8, 8),
            "taxonomy1_id": (43, 16),
            "taxonomy2_id": (311, 32),
            "taxonomy3_id": (548, 64),
            "note_idx": (1983940, 64),
        }
        self.user_embeddings = nn.ModuleDict(
            {name: nn.Embedding(*shape) for name, shape in users.items()}
        )
        self.note_embeddings = nn.ModuleDict(
            {name: nn.Embedding(*shape) for name, shape in notes.items()}
        )

        # Query and note vectors, query type, dense metadata, and averaged note history.
        width = 2 * 768 + 16 + 42 + 36 + 64 + sum(size for _, size in (*users.values(), *notes.values()))
        self.cross_network = CrossNetwork(width, 3)
        self.dnn = nn.Sequential(
            nn.Linear(width, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.output_layer = nn.Sequential(nn.Linear(512 + width, 1), nn.BatchNorm1d(1))

    def forward(self, query, user, note):
        query_type = F.one_hot(query["query_from_type"].long(), num_classes=16).float()
        user_ids = torch.cat(
            [embedding(user[name]) for name, embedding in self.user_embeddings.items()], dim=-1
        )
        note_ids = torch.cat(
            [embedding(note[name]) for name, embedding in self.note_embeddings.items()], dim=-1
        )
        history = self.note_embeddings["note_idx"](user["recent_clicked_note_idxs"]).mean(dim=1)
        features = torch.cat(
            [
                query["question_embedding"],
                query_type,
                user["dense"],
                user_ids,
                history,
                note["dense"],
                note_ids,
                note["note_embedding"],
            ],
            dim=-1,
        )
        combined = torch.cat([self.cross_network(features), self.dnn(features)], dim=-1)
        return self.output_layer(combined).squeeze(-1)
