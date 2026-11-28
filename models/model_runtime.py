"""Exact STS model classes/inference helpers extracted from NLP Task3.ipynb.
Keep checkpoint architectures and tokenization unchanged.
"""
import os, json, math
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel
PAD_IDX = 0
UNK_IDX = 1
MAX_LEN = 40
MODEL_ID = "distilbert-base-uncased"
DISTIL_MAX_LENGTH = 128

def simple_tokenize(text):
    return str(text).lower().strip().split()

def encode_text(text, vocab, max_len=MAX_LEN):
    ids = [vocab.get(tok, UNK_IDX) for tok in simple_tokenize(text)]
    ids = ids[:max_len]
    ids += [PAD_IDX] * (max_len - len(ids))
    return ids


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=MAX_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

def scaled_dot_product_attention(q, k, v, mask=None):
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v)
    return output, weights

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        b, seq_len, _ = x.shape
        x = x.view(b, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def forward(self, x, mask=None):
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))

        attended, weights = scaled_dot_product_attention(q, k, v, mask)
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(x.size(0), x.size(1), -1)
        return self.out_proj(attended), weights

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)

class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        norm_x = self.norm1(x)
        attn_out, weights = self.attention(norm_x, mask)
        x = x + self.dropout(attn_out)

        ff_out = self.ffn(self.norm2(x))
        x = x + self.dropout(ff_out)
        return x, weights

class AttentionPooling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x, pad_mask):
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(~pad_mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)

class ScratchTransformerSTS(nn.Module):
    def __init__(
        self, vocab_size, d_model=64, num_heads=4,
        d_ff=128, num_layers=2, dropout=0.1
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.position = PositionalEncoding(d_model, MAX_LEN)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.pool = AttentionPooling(d_model)
        self.dropout = nn.Dropout(dropout)

        self.regressor = nn.Sequential(
            nn.Linear(d_model * 4, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[PAD_IDX].zero_()

    def encode_sentence(self, token_ids):
        pad_mask = token_ids != PAD_IDX
        x = self.embedding(token_ids) * math.sqrt(self.embedding.embedding_dim)
        x = self.position(x)

        attn_mask = pad_mask[:, None, None, :]
        for layer in self.layers:
            x, _ = layer(x, attn_mask)

        return self.pool(x, pad_mask)

    def forward(self, s1, s2):
        u = self.encode_sentence(s1)
        v = self.encode_sentence(s2)

        pair_features = torch.cat(
            [u, v, torch.abs(u - v), u * v],
            dim=1
        )
        return self.regressor(self.dropout(pair_features)).squeeze(1)

class DistilBERTSTS(nn.Module):
    def __init__(self, model_id=MODEL_ID, dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(hidden, 1)
    def forward(self, input_ids, attention_mask, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]
        return torch.sigmoid(self.regressor(self.dropout(pooled))).squeeze(-1)

def load_scratch_for_inference(output_dir=None, device_override=None):
    output_dir = output_dir or os.path.join(os.path.dirname(__file__), "scratch_transformer")
    target_device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    with open(os.path.join(output_dir, "vocab.json"), encoding="utf-8") as f:
        saved_vocab = json.load(f)
    scratch = ScratchTransformerSTS(vocab_size=len(saved_vocab)).to(target_device)
    scratch.load_state_dict(torch.load(os.path.join(output_dir, "scratch_transformer_sts.pt"),
                                       map_location=target_device, weights_only=True))
    return scratch.eval(), saved_vocab, target_device

def predict_scratch(sentence1, sentence2, model_obj=None, vocab_obj=None, target_device=None):
    if model_obj is None:
        model_obj, vocab_obj, target_device = load_scratch_for_inference()
    else:
        assert vocab_obj is not None, "Pass the matching scratch vocabulary"
        target_device = target_device or next(model_obj.parameters()).device
    ids1 = torch.tensor([encode_text(sentence1, vocab_obj)], dtype=torch.long, device=target_device)
    ids2 = torch.tensor([encode_text(sentence2, vocab_obj)], dtype=torch.long, device=target_device)
    model_obj.eval()
    with torch.inference_mode(): return float(model_obj(ids1, ids2).item())

def load_distilbert_for_inference(output_dir=None, device_override=None):
    output_dir = output_dir or os.path.join(os.path.dirname(__file__), "distilbert")
    target_device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))
    with open(os.path.join(output_dir, "settings_and_results.json")) as f:
        settings = json.load(f)
    tok = AutoTokenizer.from_pretrained(output_dir)
    # Offline-compatible loading: saved base config + checkpoint includes encoder weights.
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(output_dir)
    loaded = DistilBERTSTS.__new__(DistilBERTSTS)
    nn.Module.__init__(loaded)
    from transformers import AutoModel
    loaded.encoder = AutoModel.from_config(config)
    loaded.dropout = nn.Dropout(0.2)
    loaded.regressor = nn.Linear(config.hidden_size, 1)
    loaded.load_state_dict(torch.load(os.path.join(output_dir, "distilbert_sts_best.pt"),
                                      map_location="cpu", weights_only=True))
    return loaded.to(target_device).eval(), tok, settings, target_device

def predict_distilbert(sentence1, sentence2, model_obj=None, tokenizer_obj=None,
                       max_length=None, target_device=None):
    if model_obj is None:
        model_obj, tokenizer_obj, settings, target_device = load_distilbert_for_inference()
        max_length = max_length or settings["max_length"]
    else:
        assert tokenizer_obj is not None, "Pass the matching DistilBERT tokenizer"
        target_device = target_device or next(model_obj.parameters()).device
        max_length = max_length or DISTIL_MAX_LENGTH
    encoded = tokenizer_obj(str(sentence1), str(sentence2), truncation=True,
                            max_length=max_length, return_tensors="pt")
    model_obj.eval()
    with torch.inference_mode():
        return float(model_obj(input_ids=encoded["input_ids"].to(target_device),
                               attention_mask=encoded["attention_mask"].to(target_device)).item())
