"""GRU encoder-decoder with attention (Luong et al., 2015, "concat" score).

At each decoder step t, with decoder state h_t and encoder states h_s:

    score(h_t, h_s) = v^T tanh(W_a [h_t; h_s])
    a_t             = softmax over s of the scores
    c_t             = sum_s a_ts h_s                 (context vector)
    h~_t            = tanh(W_c [c_t; h_t])           (attentional state)
    p(y_t)          = softmax(W_s h~_t)

h~_t is also fed into the next step together with the next word ("input feeding").
The encoder's last hidden state starts the decoder.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .text import END_ID, PAD_ID, START_ID


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, src, src_lengths):
        embedded = self.dropout(self.embedding(src))
        # packing makes the GRU skip the padding at the end of shorter sentences
        packed = pack_padded_sequence(embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, hidden = self.gru(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=src.size(1))
        return outputs, hidden          # (N, S, H), (1, N, H)


class Attention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        # W_a [h_t; h_s] split into a part for h_t and a part for h_s, so the encoder part
        # is computed once per sentence instead of at every step
        self.W_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h_t, encoder_outputs, keys, src_mask):
        scores = self.v(torch.tanh(self.W_query(h_t).unsqueeze(1) + keys)).squeeze(2)     # (N, S)
        scores = scores.masked_fill(~src_mask, float("-inf"))                              # ignore padding
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)             # (N, H)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.attention = Attention(hidden_dim)
        self.W_c = nn.Linear(2 * hidden_dim, hidden_dim, bias=False)
        self.W_s = nn.Linear(hidden_dim, vocab_size)

    def step(self, y_prev, hidden, h_tilde_prev, encoder_outputs, keys, src_mask):
        x = torch.cat([self.dropout(self.embedding(y_prev)), h_tilde_prev], dim=1)      # input feeding
        output, hidden = self.gru(x.unsqueeze(1), hidden)
        h_t = output.squeeze(1)
        context, _ = self.attention(h_t, encoder_outputs, keys, src_mask)
        h_tilde = torch.tanh(self.W_c(torch.cat([context, h_t], dim=1)))
        return self.W_s(self.dropout(h_tilde)), hidden, h_tilde


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        self.hparams = {"src_vocab_size": src_vocab_size, "tgt_vocab_size": tgt_vocab_size,
                        "embed_dim": embed_dim, "hidden_dim": hidden_dim, "dropout": dropout}
        self.encoder = Encoder(src_vocab_size, embed_dim, hidden_dim, dropout)
        self.decoder = Decoder(tgt_vocab_size, embed_dim, hidden_dim, dropout)

    def _encode(self, src, src_lengths):
        encoder_outputs, hidden = self.encoder(src, src_lengths)
        keys = self.decoder.attention.W_key(encoder_outputs)
        h_tilde = encoder_outputs.new_zeros(src.size(0), encoder_outputs.size(2))
        return encoder_outputs, hidden, keys, src != PAD_ID, h_tilde

    def forward(self, src, src_lengths, tgt_in):
        """Training with teacher forcing: the true previous word is fed at every step.
        Returns logits (N, T, vocab)."""
        encoder_outputs, hidden, keys, src_mask, h_tilde = self._encode(src, src_lengths)
        outputs = []
        for t in range(tgt_in.size(1)):
            logits, hidden, h_tilde = self.decoder.step(tgt_in[:, t], hidden, h_tilde, encoder_outputs, keys,
                                                        src_mask)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def translate(self, src, src_lengths, max_len: int = 40):
        """Greedy decoding: feed back the most likely word until <end>. Returns ids (N, L)."""
        encoder_outputs, hidden, keys, src_mask, h_tilde = self._encode(src, src_lengths)
        y = torch.full((src.size(0),), START_ID, dtype=torch.long, device=src.device)
        tokens = []
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            logits, hidden, h_tilde = self.decoder.step(y, hidden, h_tilde, encoder_outputs, keys, src_mask)
            y = logits.argmax(dim=1)
            tokens.append(y)
            done |= y == END_ID
            if bool(done.all()):
                break
        return torch.stack(tokens, dim=1)
