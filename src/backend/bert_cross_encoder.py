"""Architecture and text format shared by Qilin BERT training and serving."""

from torch import nn
from transformers import AutoModel


class BertCrossEncoder(nn.Module):
    def __init__(self, encoder_dir):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_dir, local_files_only=True, attn_implementation="sdpa")
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, batch):
        return self.head(self.encoder(**batch).last_hidden_state[:, 0]).view(-1)


def phrase(query, passage):
    return f"{query or ''} [SEP] {passage}"
