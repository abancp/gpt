import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # [seq_len, dim/2]
        emb = torch.cat((freqs.sin(), freqs.cos()), dim=-1)  # [seq_len, dim]
        return emb

def apply_rotary_emb(x, rotary_emb):
    # x: [B, H, T, D]
    # rotary_emb: [T, D]
    sin, cos = rotary_emb[..., :x.size(-1)//2], rotary_emb[..., x.size(-1)//2:]
    sin, cos = sin.unsqueeze(0).unsqueeze(0), cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, D//2]
    x1, x2 = x[..., ::2], x[..., 1::2]
    x_rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return x_rotated


class LayerNormalization(nn.Module):
    def __init__(self, eps=10**-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))  # multiplier
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.alpha * ((x - mean) / (std + self.eps)) + self.bias


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        # fully connected NN -> input:d_model(512) inner:d_ff(2048) output:d_model(512)
        self.linear_1 = nn.Linear(d_model, d_ff * 2)  # w1 & b1
        self.linear_2 = nn.Linear(d_ff, d_model)  # w2 & b2

    def forward(self, x):
        x1, x2 = self.linear_1(x).chunk(2, dim=-1)
        x = F.silu(x1) * x2  # SwiGLU activation
        return self.linear_2(self.dropout(x))

        # (Batch,Seq_len,d_model) --> (Batch,Seq_len,d_ff) --> (Batch,Seq__len,d_model)
        # changed ReLU to SwiGLU
        # return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))
class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, hidden_dim, q_heads, kv_heads,dropout):
        super().__init__()
        assert q_heads % kv_heads == 0, "q_heads must be divisible by kv_heads"
        self.hidden_dim = hidden_dim
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = hidden_dim // q_heads
        self.kv_repeat = q_heads // kv_heads

        self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(hidden_dim, kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.rotary_emb = RotaryEmbedding(self.head_dim)

    def forward(self, x, mask=None):
        B, T, _ = x.size()

        # Linear projections
        q = self.w_q(x).view(B, T, self.q_heads, self.head_dim).transpose(1, 2)  # [B, qH, T, D]
        k = self.w_k(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)  # [B, kvH, T, D]
        v = self.w_v(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)  # [B, kvH, T, D]

        # Rotary embeddings
        rope = self.rotary_emb(T)  # [T, D]
        q = apply_rotary_emb(q, rope)
        k = apply_rotary_emb(k, rope)

        # Expand k/v to match q_heads
        k = k.repeat_interleave(self.kv_repeat, dim=1)  # [B, qH, T, D]
        v = v.repeat_interleave(self.kv_repeat, dim=1)  # [B, qH, T, D]

        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, qH, T, T]

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)  # [B, qH, T, D]

        # Merge heads
        out = out.transpose(1, 2).contiguous().view(B, T, self.hidden_dim)
        return self.w_o(out)


class PreNormResidualConnection(nn.Module):
    def __init__(self, dropout:float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()
        
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x))) #pre normalized
        
class DecoderBlock(nn.Module):
    def __init__(self, self_attention_block:MultiHeadAttentionBlock,feed_forward_block:FeedForwardBlock, dropout:float ):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList((PreNormResidualConnection(dropout) for _ in range(2)))
        
    def forward(self, x):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x))
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x
    
class Decoder(nn.Module):
    def __init__(self, layers:nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
    
class ProjectionLayer(nn.Module):
    def __init__(self, d_model:int, vocab_size :int ):
        super().__init__()
        self.proj = nn.Linear(d_model,vocab_size,bias=False)
    
    def forward(self, x):
        #(Batch, Seq_len, d_model) --> (Batch, Seq_len, vocab_size)
        return torch.log_softmax(self.proj(x),dim=-1)
    
class GPT(nn.Module):
    def __init__(self,decoder:Decoder,  tgt_embed:InputEmbeddings, projection_layer:ProjectionLayer):
        super().__init__()
        self.decoder = decoder
        self.tgt_embed = tgt_embed
        self.projection_layer = projection_layer
    
    def decode(self, tgt):
        tgt = self.tgt_embed(tgt)
        return self.decoder(tgt)
    
    def project(self, x):
        return self.projection_layer(x)
    
def build_gpt(vocab_size:int, seq_len:int, d_model:int = 512, N:int = 6, q_h:int = 8 ,kv_h:int=2 ,d_ff:int = 2048, dropout:float = 0.3) -> GPT:
    
    #create embedding layer
    tgt_embed = InputEmbeddings(d_model,vocab_size)

    #create positional encoding layer

    decoder_blocks = []
    for _ in range(N):
        decoder_self_attention_block = MultiHeadAttentionBlock(d_model, q_h,kv_h, dropout)
        decoder_feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(decoder_self_attention_block, decoder_feed_forward_block, dropout)               
        decoder_blocks.append(decoder_block)
        
    decoder = Decoder(nn.ModuleList(decoder_blocks))
    
    #create the projection layer
    projection_layer = ProjectionLayer(d_model,vocab_size)
    
    #create the transformer
    gpt = GPT(decoder,tgt_embed,projection_layer)
    
    for p in gpt.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
            
    gpt.projection_layer.proj.weight = gpt.tgt_embed.embedding.weight #tie weigthts
    return gpt

if __name__ == "__main__":
    gpt = build_gpt(10000, 350)
    print(gpt)