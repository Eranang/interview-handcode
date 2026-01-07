import torch
import torch.nn.functional as F
from torch import nn

class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size # 嵌入维度
        self.heads = heads # 头的数量
        self.head_dim = self.embed_size // heads

        assert (
            self.head_dim * heads == self.embed_size
        ), "Embedding size must be divisible by heads"

        self.values = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.queries = nn.Linear(embed_size, embed_size, bias=False)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, input):
        batch_size, seq_len, embed_size = input.size()

        values = self.values(input)
        keys = self.keys(input)
        queries = self.queries(input)

        values = values.view(batch_size, seq_len, self.heads, self.head_dim)
        keys = keys.view(batch_size, seq_len, self.heads, self.head_dim)
        queries = queries.view(batch_size, seq_len, self.heads, self.head_dim)

        values = values.permute(0, 2, 1, 3) # (batch_size, heads, seq_len, head_dim)
        keys = keys.permute(0, 2, 1, 3)
        queries = queries.permute(0, 2, 1, 3)

        energy=torch.einsum("nqhd, nkhd -> nhqk", [queries, keys])
        attention = F.softmax(energy / (self.embed_size ** 0.5), dim=-1)

        output = torch.einsum("nhql, nlhd -> nqhd", [attention, values]).reshape(batch_size, seq_len, self.embed_size)

        return self.fc_out(output)


if __name__ == "__main__":
    embed_size = 256
    heads = 8
    input = torch.rand(64, 10, embed_size)
    self_attention = SelfAttention(embed_size, heads)
    output = self_attention(input)

    # print(output.size())
    print(f"预期正确形状：(64, 10, 256)")
    print(f"代码计算形状：{output.size()}")