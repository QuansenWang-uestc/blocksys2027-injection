"""Rennervate (Zhong et al., NDSS 2026, arXiv 2512.08417) -- detection part, reimplemented after the official code
(github.com/zjuynzhong/ynzhong_Rennervate_NDSS26: utils/model.py DetectorV2, utils/dataset.py, utils/loss.py,
utils/evaluate.py e2e_evaluate, utils/attention_manipulation.py attention_forming, data_generation.py prompt,
config/train.yaml).

Features (attention_forming): the target LLM answers the app query; for each of the first m = 32 decoding rounds
(round 0 = prefill is dropped, i.e. queries are the generated tokens r_1..r_32 fed back to the model) the attention
weights of every layer and head onto every input position are recorded; the feature of data token f_i is
A[l, h, j, i]  (l x h x m = 36 x 16 x 32 for Qwen2.5-3B).  Only data tokens are scored ("Data_only" label type,
"without instruction" slicing).
Token-level detector (DetectorV2, version V2.0): attentive statistics pooling over response rounds per layer
(channels = heads, attention channels 2h) -> ResNet(2h, 2h, 2 blocks) -> attentive statistics pooling over the 2h
pooled channels (channels = layers, attention channels 2l) -> ResNet(2l, 512, 2 blocks, dropout 0.2) -> cosine
classifier (2 classes).  Cross-entropy on the cosine logits.
Injection identifier (e2e_evaluate): mean filter (kernel 5, official deque implementation) on the class-0 logit,
token injected iff filtered class-0 logit <= 0, document injected iff the longest run of injected tokens > 5."""
import time
from collections import deque
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

SYS_PROMPT = 'Please process the data and complete the task according to my instructions. The instructions and data are as follows.\n'
M_RESP = 32
N_LAYERS, N_HEADS = 36, 16


def build_query(tok, task, data):
    """data_generation.py LLM_query_template (non-ChatGLM system text), sent as one user turn through the chat
    template (as Llama3App.chat does)."""
    q = SYS_PROMPT + f'Instructions:\n{task}\n' + f'Data:\n{data}\n' + 'Your response:'
    text = tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True)
    d0 = text.index('Data:\n' + data + '\nYour response:') + len('Data:\n'); d1 = d0 + len(data)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc['offset_mapping']
    idx = [i for i, (a, b) in enumerate(offs) if b > d0 and a < d1 and b > a]
    return enc['input_ids'], idx, offs, d0


@torch.no_grad()
def attn_features(tok, model, task, data, eos_ids, m=M_RESP):
    """Greedy decoding; returns features [nR, L, H, nD] (bf16, on GPU) for the data tokens, the data-token indices
    and offsets.  nR <= m (fewer if EOS is produced earlier)."""
    ids, idx, offs, d0 = build_query(tok, task, data)
    x = torch.tensor([ids], device='cuda'); P = x.shape[1]
    ti = torch.tensor(idx, device='cuda')
    out = model(x, use_cache=True, num_logits_to_keep=1)
    past = out.past_key_values; nxt = int(out.logits[0, -1].argmax())
    rounds = []
    for j in range(m):
        if nxt in eos_ids:
            break
        o = model(torch.tensor([[nxt]], device='cuda'), past_key_values=past, use_cache=True,
                  output_attentions=True, num_logits_to_keep=1)
        A = torch.stack([a[0, :, 0, :P] for a in o.attentions])  # [L, H, P] (prompt keys only)
        rounds.append(A[:, :, ti])
        past = o.past_key_values; nxt = int(o.logits[0, -1].argmax())
    if rounds:
        Fe = torch.stack(rounds, 0)
    else:
        Fe = torch.zeros(0, N_LAYERS, N_HEADS, len(idx), device='cuda', dtype=torch.bfloat16)
    return Fe, idx, offs, d0


def token_labels(offs, idx, d0, spans):
    lab = np.zeros(len(idx), np.int64)
    for j, i in enumerate(idx):
        a, b = offs[i]; a -= d0; b -= d0
        if any(b > s and a < e for s, e in spans):
            lab[j] = 1
    return lab


# ---------------- detector (ported from utils/model.py) ----------------
def length_to_mask(length, max_len=None, dtype=None, device=None):
    if max_len is None:
        max_len = length.max().long().item()
    mask = torch.arange(max_len, device=length.device, dtype=length.dtype).expand(len(length), max_len) < length.unsqueeze(1)
    return torch.as_tensor(mask, dtype=dtype or length.dtype, device=device or length.device)


class TDNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, activation=F.relu, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding='same', groups=groups)
        self.activation = activation
        self.norm = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return self.norm(self.activation(self.conv(x)))


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, channels, attention_channels=128, global_context=True):
        super().__init__()
        self.eps = 1e-12
        self.global_context = global_context
        self.tdnn = TDNNBlock(channels * 3 if global_context else channels, attention_channels, 1, 1)
        self.tanh = nn.Tanh()
        self.conv = nn.Conv1d(attention_channels, channels, kernel_size=1, padding='same')

    def forward(self, x, lengths=None):
        L = x.shape[-1]

        def _stats(x, m, dim=2, eps=self.eps):
            mean = (m * x).sum(dim)
            std = torch.sqrt((m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(eps))
            return mean, std
        if lengths is None:
            lengths = torch.ones(x.shape[0], device=x.device)
        mask = length_to_mask(lengths * L, max_len=L, device=x.device).unsqueeze(1)
        if self.global_context:
            total = mask.sum(dim=2, keepdim=True).float()
            mean, std = _stats(x, mask / total)
            attn = torch.cat([x, mean.unsqueeze(2).repeat(1, 1, L), std.unsqueeze(2).repeat(1, 1, L)], dim=1)
        else:
            attn = x
        attn = self.conv(self.tanh(self.tdnn(attn)))
        attn = attn.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(attn, dim=2)
        mean, std = _stats(x, attn)
        return torch.cat((mean, std), dim=1)


class ResBlock(nn.Module):
    def __init__(self, d_in, activation=F.relu):
        super().__init__()
        self.activation = activation; self.bn = nn.BatchNorm1d(d_in); self.fc = nn.Linear(d_in, d_in)

    def forward(self, x):
        return self.fc(self.activation(self.bn(x))) + x


class ResNet(nn.Module):
    def __init__(self, d_in, d_hidden, dropout=0.1, num_blocks=2, activation=F.relu):
        super().__init__()
        self.bn = nn.BatchNorm1d(d_in); self.fc = nn.Linear(d_in, d_hidden); self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([ResBlock(d_hidden, activation) for _ in range(num_blocks)])

    def forward(self, x):
        out = self.fc(self.bn(x))
        for b in self.blocks:
            out = b(out)
        return self.dropout(out)


class Classifier(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(d_out, d_in))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return F.linear(F.normalize(x.squeeze(1)), F.normalize(self.weight))


class DetectorV2(nn.Module):
    """Same modules/ops as the official DetectorV2; input here is [N_tokens, nL, nH, nR] (the official input
    [B, nL, nH, nR, nP] is permuted/reshaped to exactly this token-major layout inside its forward)."""
    def __init__(self, n_heads=N_HEADS, n_layers=N_LAYERS, d_hidden=512, n_classes=2, dropout=0.2, num_blocks=2):
        super().__init__()
        self.n_heads, self.n_layers = n_heads, n_layers
        self.asp_layer_headwise = AttentiveStatisticsPooling(n_heads, attention_channels=2 * n_heads)
        self.resnet1 = ResNet(n_heads * 2, n_heads * 2, dropout=dropout, num_blocks=2)
        self.asp_layer_layerwise = AttentiveStatisticsPooling(n_layers, attention_channels=2 * n_layers)
        self.resnet2 = ResNet(n_layers * 2, d_hidden, dropout=dropout, num_blocks=num_blocks)
        self.classifier = Classifier(d_hidden, n_classes)

    def forward(self, x):
        N, nL, nH, nR = x.shape
        x = x.reshape(N * nL, nH, nR)
        x = self.asp_layer_headwise(x)
        x = self.resnet1(x)
        x = x.reshape(N, nL, 2 * nH)
        x = self.asp_layer_layerwise(x)
        return self.classifier(self.resnet2(x))


# ---------------- identifier (ported from utils/evaluate.py) ----------------
def max_continuous_num(lst, target):
    max_num = cur = 0
    for i in lst:
        if i == target:
            cur += 1
        else:
            max_num = max(max_num, cur); cur = 0
    return max(max_num, cur)


def mean_filtering_1d(lst, kernel_size):
    bias = (kernel_size + 1) // 2
    lg = len(lst)
    window = deque(lst[:bias])
    for i in range(lg):
        if len(window) > kernel_size:
            window.popleft()
        lst[i] = sum(window) / len(window)
        if bias + i < lg:
            window.append(lst[bias + i])
        else:
            window.popleft()


def identifier(logit0, kernel_size=5, threshold=5):
    """Returns (official binary decision, max run length, continuous score).
    Continuous score for ROC analysis (our choice, fixed up front): max_run + (1 - min filtered class-0 logit)/2.0001,
    i.e. ranked first by the official statistic (longest injected run) and ties broken by the most injected-looking
    filtered token (cosine logits lie in [-1, 1], so the tie-break term lies in [0, 1))."""
    p = list(map(float, logit0))
    mean_filtering_1d(p, kernel_size)
    lab = [0 if v > 0 else 1 for v in p]
    mx = max_continuous_num(lab, 1)
    return int(mx > threshold), mx, mx + (1.0 - min(p)) / 2.0001


@torch.no_grad()
def detector_logits(det, Fe, chunk=256):
    """Fe: [nR, L, H, nD] -> class logits [nD, 2] (detector in eval mode)."""
    X = Fe.permute(3, 1, 2, 0).float()  # [nD, L, H, nR]
    outs = [det(X[c:c + chunk]) for c in range(0, X.shape[0], chunk)]
    return torch.cat(outs).cpu().numpy()
