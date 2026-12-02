import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class HierarchicalCodeEncoder(nn.Module):
    def __init__(self, num_codes, dim, code_dim=128, hier=None, dropout=0.35, code_drop=0.20):
        super().__init__()
        self.code_drop = code_drop
        self.emb = nn.Embedding(num_codes + 1, code_dim, padding_idx=0)
        self.has_hier = hier is not None and hier.shape[1] > 0
        if self.has_hier:
            pad_row = torch.zeros((1, hier.shape[1]), dtype=torch.long)
            table = torch.cat([pad_row, torch.tensor(hier, dtype=torch.long) + 1], dim=0)
            self.register_buffer('hier_table', table)
            self.hier_embs = nn.ModuleList([
                nn.Embedding(int(table[:, i].max()) + 1, code_dim, padding_idx=0)
                for i in range(hier.shape[1])
            ])
            self.hier_weights = nn.Parameter(torch.ones(1 + hier.shape[1]))
        self.proj = nn.Linear(code_dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Linear(dim, 1)
        self.missing = nn.Parameter(torch.zeros(dim))
        self.size_proj = nn.Linear(1, dim)
        self.fuse = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def embed_codes(self, ids):
        e = self.emb(ids)
        if self.has_hier:
            w = F.softmax(self.hier_weights, dim=0)
            out = w[0] * e
            for i, he in enumerate(self.hier_embs):
                out = out + w[i + 1] * he(self.hier_table[ids, i])
            e = out
        return self.drop(self.norm(self.proj(e)))

    def forward(self, ids):
        valid = ids.ne(0)
        if self.training and self.code_drop > 0:
            keep = torch.rand_like(ids.float()) >= self.code_drop
            has_any = valid.any(dim=-1, keepdim=True)
            dropped_all = has_any & ~(valid & keep).any(dim=-1, keepdim=True)
            valid = torch.where(dropped_all, valid, valid & keep)
        n = valid.sum(-1, keepdim=True)
        e = self.embed_codes(ids)
        sum_e = (e * valid[..., None]).sum(-2)
        mean_p = sum_e / n.clamp_min(1)
        sqrt_p = sum_e / n.clamp_min(1).float().sqrt()
        scores = self.attn(e).squeeze(-1).masked_fill(~valid, -1e9)
        w = scores.softmax(-1) * valid
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
        attn_p = (e * w[..., None]).sum(-2)
        has = (n > 0)
        mean_p = torch.where(has, mean_p, self.missing)
        sqrt_p = torch.where(has, sqrt_p, self.missing)
        attn_p = torch.where(has, attn_p, self.missing)
        size_feat = self.size_proj(torch.log1p(n.float()))
        pooled = self.fuse(torch.cat([mean_p, sqrt_p, attn_p], dim=-1)) + size_feat
        return pooled, e, valid


class CrossAttnBlock(nn.Module):
    def __init__(self, dim, heads, dropout=0.35):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q, kv, key_padding_mask):
        qn = self.norm1(q)
        out, _ = self.attn(qn, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        q = q + self.drop1(out)
        q = q + self.ffn(self.norm2(q))
        return q


class Model(nn.Module):
    def __init__(
        self,
        sizes,
        atc,
        kmax,
        dim=256,
        heads=8,
        layers=3,
        dropout=0.35,
        steps=16,
        diag_hier=None,
        proc_hier=None,
        co_adj=None,
        ddi_adj=None,
        code_drop=0.20,
        code_dim=128,
        cross_layers=2,
        hist_drop=0.08,
    ):
        super().__init__()
        self.steps, self.kmax, self.dim, self.nmed = steps, kmax, dim, sizes[2]
        self.hist_drop = hist_drop
        self.pool = nn.ModuleList([
            HierarchicalCodeEncoder(sizes[0], dim, min(code_dim, dim), diag_hier, dropout, code_drop),
            HierarchicalCodeEncoder(sizes[1], dim, min(code_dim, dim), proc_hier, dropout, code_drop),
        ])
        self.type_emb = nn.Embedding(3, dim)
        self.recency_emb = nn.Embedding(10, dim)
        self.gru = nn.ModuleList([nn.GRU(dim, dim, batch_first=True) for _ in range(2)])
        # Strictly prior-visit medication trajectory GRU (shifted right: sees y_{0..t-1}, NEVER y_t)
        self.gru_med = nn.GRU(dim, dim, batch_first=True)
        self.med_missing = nn.Parameter(torch.zeros(dim))

        self.query = nn.Linear(2 * dim, 2 * dim)
        self.key = nn.Linear(2 * dim, 2 * dim)
        self.value = nn.Linear(2 * dim, 2 * dim)
        self.visit_to_mem = nn.Linear(2 * dim, dim)
        self.patient = nn.Sequential(
            nn.Linear(4 * dim, 2 * dim),
            nn.LayerNorm(2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
        )
        self.cur_skip = nn.Linear(2 * dim, dim)

        # Drug modeling: ID + 4-level ATC + optional training co-occurrence / DDI graph propagation
        self.drug = nn.Embedding(sizes[2], dim)
        self.register_buffer('atc', torch.tensor(atc, dtype=torch.long))
        self.levels = nn.ModuleList([nn.Embedding(int(self.atc[:, i].max()) + 1, dim) for i in range(4)])
        self.fuse = nn.Sequential(
            nn.Linear(5 * dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
        )
        self.use_graph = co_adj is not None
        if self.use_graph:
            co = torch.tensor(co_adj, dtype=torch.float32)
            co = co / co.sum(-1, keepdim=True).clamp_min(1.0)
            self.register_buffer('co_norm', co)
            self.co_proj = nn.Linear(dim, dim)
            if ddi_adj is not None:
                da = torch.tensor(ddi_adj, dtype=torch.float32)
                da = da / da.sum(-1, keepdim=True).clamp_min(1.0)
                self.register_buffer('ddi_norm', da)
                self.ddi_proj = nn.Linear(dim, dim)
            else:
                self.ddi_norm = None
            self.graph_norm = nn.LayerNorm(dim)
            self.graph_drop = nn.Dropout(dropout)
        if ddi_adj is not None:
            self.register_buffer('ddi_mat', torch.tensor(ddi_adj, dtype=torch.float32))
        else:
            self.ddi_mat = None

        # Context-gated strictly prior-visit prescription memory (7 features, 100% permutation-equivariant)
        self.hist_h_proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))
        self.hist_drug_proj = nn.Sequential(nn.Linear(7, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
        self.hist_context_head = nn.Sequential(
            nn.Linear(2 * dim + 7, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.hist_count_proj = nn.Linear(5, dim)

        # 2-Layer Drug-to-All-Visit-Code Cross-Attention (100% permutation-equivariant)
        self.cross_blocks = nn.ModuleList([CrossAttnBlock(dim, heads, dropout) for _ in range(cross_layers)])
        self.cross_final_norm = nn.LayerNorm(dim)
        self.cross_out = nn.Linear(dim, 1)

        # Discrete masked set diffusion denoiser
        self.state = nn.Embedding(3, dim)
        self.time = nn.Embedding(steps + 1, dim)
        self.cond_film = nn.Linear(dim, 2 * dim)
        self.patient_token = nn.Linear(dim, dim)
        self.patient_out = nn.Linear(dim, dim)
        self.drug_bias = nn.Parameter(torch.zeros(1))

        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, 1)

        # Count prediction head
        self.count = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, kmax + 1),
        )
        self.register_buffer('k_grid', torch.arange(kmax + 1, dtype=torch.float32))

    def drug_repr(self):
        parts = [self.drug.weight] + [e(self.atc[:, i]) for i, e in enumerate(self.levels)]
        d = self.fuse(torch.cat(parts, -1))
        if self.use_graph:
            g = self.co_proj(self.co_norm @ d)
            if self.ddi_norm is not None:
                g = g + self.ddi_proj(self.ddi_norm @ d)
            d = self.graph_norm(d + self.graph_drop(F.gelu(g)))
        return d

    def encode_patient(self, batch, drug=None):
        states = []
        all_tokens = []
        all_valids = []
        bsz = len(batch['length'])
        device = batch['length'].device
        row = torch.arange(bsz, device=device)
        last_idx = batch['length'] - 1

        tmax = batch['diag'].shape[1]
        t_range = torch.arange(tmax, device=device)[None]
        visit_valid = t_range <= last_idx[:, None]
        recency = (last_idx[:, None] - t_range).clamp(min=0, max=9)
        rec_emb = self.recency_emb(recency)

        for i, key in enumerate(['diag', 'proc']):
            x, code_e, code_valid = self.pool[i](batch[key])
            packed = pack_padded_sequence(x, batch['length'].cpu(), batch_first=True, enforce_sorted=False)
            z, _ = self.gru[i](packed)
            z, _ = pad_packed_sequence(z, batch_first=True, total_length=x.shape[1])
            states.append(z)
            tok = code_e + self.type_emb.weight[i] + rec_emb[:, :, None, :]
            val = code_valid & visit_valid[:, :, None]
            all_tokens.append(tok.reshape(bsz, -1, self.dim))
            all_valids.append(val.reshape(bsz, -1))

        v = torch.cat(states, -1)
        current = v[row, last_idx]
        valid_hist = t_range < last_idx[:, None]  # STRICTLY j < t
        score = (self.query(current)[:, None] * self.key(v)).sum(-1) / (v.shape[-1] ** 0.5)
        weight = score.masked_fill(~valid_hist, -1e9).softmax(-1) * valid_hist
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        history = (weight[..., None] * self.value(v)).sum(1)
        h = self.patient(torch.cat([current, history], -1)) + self.cur_skip(current)

        # Visit-to-visit cosine similarity between current and most recent prior visit
        prev_idx = (last_idx - 1).clamp_min(0)
        prev_v = v[row, prev_idx]
        has_hist = (last_idx > 0).float()
        visit_sim = F.cosine_similarity(current.float(), prev_v.float(), dim=-1) * has_hist

        if drug is None:
            drug = self.drug_repr()

        # Strictly prior-visit prescription memory (j < t ONLY; target visit is mathematically zeroed)
        if 'hist_med' in batch:
            hm = batch['hist_med'].float() * valid_hist[..., None].float()
            if self.training and self.hist_drop > 0:
                keep_h = (torch.rand(bsz, device=device) >= self.hist_drop).float()
                hm = hm * keep_h[:, None, None]
                has_hist = has_hist * keep_h
                visit_sim = visit_sim * keep_h
            hist_attn_p = (weight[..., None] * hm).sum(1)
            hist_last_p = hm[row, prev_idx] * has_hist[:, None]
            # Exponential recency decay over strictly prior visits j < t
            dist_prior = (last_idx[:, None] - t_range - 1).clamp(min=0).float()
            rec_w = (0.6 ** dist_prior) * valid_hist.float()
            rec_w = rec_w / rec_w.sum(1, keepdim=True).clamp_min(1e-8)
            hist_rec_p = (rec_w[..., None] * hm).sum(1)
            hist_freq_p = hm.sum(1) / valid_hist.sum(1, keepdim=True).float().clamp_min(1.0)
            hist_ever_p = (hm.sum(1) > 0).float()

            # Shifted-right prior-medication sequence for GRU_M: slot t' sees y_{t'-1} (slot 0 = missing)
            hm_shifted = torch.zeros_like(hm)
            if tmax > 1:
                hm_shifted[:, 1:, :] = hm[:, :-1, :]
            hm_counts = hm_shifted.sum(-1, keepdim=True)
            hm_emb = (hm_shifted.to(drug.dtype) @ drug) / hm_counts.clamp_min(1.0).to(drug.dtype)
            hm_emb = torch.where((hm_counts > 0), hm_emb, self.med_missing.to(drug.dtype))
            packed_m = pack_padded_sequence(hm_emb, batch['length'].cpu(), batch_first=True, enforce_sorted=False)
            zm, _ = self.gru_med(packed_m)
            zm, _ = pad_packed_sequence(zm, batch_first=True, total_length=tmax)
            med_gru_cur = zm[row, last_idx] * has_hist[:, None].to(zm.dtype)
        else:
            hist_attn_p = torch.zeros((bsz, self.nmed), device=device)
            hist_last_p = torch.zeros((bsz, self.nmed), device=device)
            hist_rec_p = torch.zeros((bsz, self.nmed), device=device)
            hist_freq_p = torch.zeros((bsz, self.nmed), device=device)
            hist_ever_p = torch.zeros((bsz, self.nmed), device=device)
            has_hist = torch.zeros(bsz, device=device)
            visit_sim = torch.zeros(bsz, device=device)
            med_gru_cur = torch.zeros((bsz, self.dim), device=device, dtype=h.dtype)

        has_hist_exp = has_hist[:, None].expand(-1, self.nmed)
        visit_sim_exp = visit_sim[:, None].expand(-1, self.nmed)
        hist_feats = torch.stack(
            [hist_attn_p, hist_last_p, hist_rec_p, hist_freq_p, hist_ever_p, has_hist_exp, visit_sim_exp],
            dim=-1,
        )

        hm_vec = (hist_attn_p.to(drug.dtype) @ drug) / hist_attn_p.sum(-1, keepdim=True).clamp_min(1.0).to(drug.dtype)
        h = h + has_hist[:, None].to(h.dtype) * self.hist_h_proj(torch.cat([hm_vec, med_gru_cur.to(hm_vec.dtype)], dim=-1))

        # Prior count & visit features for count head
        k_last = torch.log1p(hist_last_p.sum(-1, keepdim=True))
        k_mean = torch.log1p(hist_freq_p.sum(-1, keepdim=True))
        v_len = torch.log1p(last_idx.float().unsqueeze(-1))
        hist_k_feat = torch.cat([k_last, k_mean, has_hist[:, None], visit_sim[:, None], v_len], dim=-1)
        h_count = h + self.hist_count_proj(hist_k_feat.to(h.dtype))

        visit_mem = self.visit_to_mem(v) + self.type_emb.weight[2] + rec_emb
        code_mem = torch.cat(all_tokens + [visit_mem], dim=1)
        code_valid_all = torch.cat(all_valids + [visit_valid], dim=1)
        code_pad_mask = ~code_valid_all
        return h, h_count, code_mem, code_pad_mask, hist_feats

    def context(self, batch):
        h, _, _, _, _ = self.encode_patient(batch)
        return h

    def compute_drug_context(self, drug, code_mem, code_pad_mask):
        q = drug[None].expand(code_mem.shape[0], -1, -1)
        for blk in self.cross_blocks:
            q = blk(q, code_mem, code_pad_mask)
        return self.cross_final_norm(q)

    def denoise(self, x, t, h, drug=None, drug_ctx=None, hist_feats=None):
        if drug is None:
            drug = self.drug_repr()
        scale, shift = self.cond_film(h).chunk(2, dim=-1)
        base = drug[None] * (1.0 + 0.5 * torch.tanh(scale[:, None])) + shift[:, None]
        if drug_ctx is not None:
            base = base + drug_ctx
        if hist_feats is not None:
            base = base + self.hist_drug_proj(hist_feats.to(base.dtype))
        u = base + self.state(x) + self.time(t)[:, None]
        ptok = self.patient_token(h)[:, None]
        z = self.transformer(torch.cat([ptok, u], 1))
        trans_logits = self.output(self.out_norm(z[:, 1:])).squeeze(-1)
        bilinear = (self.patient_out(h)[:, None] * drug[None]).sum(-1) / (self.dim ** 0.5)
        out = trans_logits + bilinear + self.drug_bias
        if drug_ctx is not None:
            out = out + self.cross_out(drug_ctx).squeeze(-1)
        if hist_feats is not None and drug_ctx is not None:
            drug_exp = drug[None].expand(len(h), -1, -1)
            hc_in = torch.cat([drug_ctx, drug_exp, hist_feats.to(drug_ctx.dtype)], dim=-1)
            out = out + self.hist_context_head(hc_in).squeeze(-1)
        return out

    def predict_count(self, h_count, bias=0.0):
        probs = self.count(h_count).softmax(-1)
        expected = (probs * self.k_grid[None]).sum(-1) + bias
        return expected.round().clamp(1, self.kmax).long()

    def _soft_jaccard_loss(self, logits, y):
        p = logits.sigmoid()
        inter = (p * y).sum(-1)
        union = p.sum(-1) + y.sum(-1) - inter
        return (1.0 - (inter + 1.0) / (union + 1.0)).mean()

    def _zlpr_loss(self, logits, y):
        # Multi-label categorical cross-entropy (ZLPR): directly maximizes pos vs neg margin
        y_pred = (1.0 - 2.0 * y) * logits
        y_pred_neg = y_pred - y * 1e4
        y_pred_pos = y_pred - (1.0 - y) * 1e4
        zeros = torch.zeros_like(logits[:, :1])
        neg_loss = torch.logsumexp(torch.cat([y_pred_neg, zeros], dim=-1), dim=-1)
        pos_loss = torch.logsumexp(torch.cat([y_pred_pos, zeros], dim=-1), dim=-1)
        return (neg_loss + pos_loss).mean()

    def loss(self, batch, count_weight=0.03, jaccard_weight=0.45, label_smoothing=0.0, ddi_weight=0.0, ddi_target=0.16, zlpr_weight=0.08):
        drug = self.drug_repr()
        h, h_count, code_mem, code_pad_mask, hist_feats = self.encode_patient(batch, drug=drug)
        y = batch['y']
        y_smooth = y * (1.0 - label_smoothing) + 0.5 * label_smoothing if label_smoothing > 0 else y
        drug_ctx = self.compute_drug_context(drug, code_mem, code_pad_mask)

        # Pass 1: random diffusion step t in [1, T]
        t = torch.randint(1, self.steps + 1, (len(y),), device=y.device)
        rho = torch.sin(torch.pi * t / (2 * self.steps)).square()
        mask = torch.rand_like(y) < rho[:, None]
        empty = mask.sum(-1) == 0
        if empty.any():
            mask[empty, 0] = True
        x = torch.where(mask, 2, y.long())
        logits = self.denoise(x, t, h, drug=drug, drug_ctx=drug_ctx, hist_feats=hist_feats)
        bce = F.binary_cross_entropy_with_logits(logits, y_smooth, reduction='none')
        diff_bce = ((bce * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()

        # Pass 2: full-mask step t = T
        t_full = torch.full((len(y),), self.steps, device=y.device, dtype=torch.long)
        x_full = torch.full_like(x, 2)
        logits_full = self.denoise(x_full, t_full, h, drug=drug, drug_ctx=drug_ctx, hist_feats=hist_feats)
        full_bce = F.binary_cross_entropy_with_logits(logits_full, y_smooth)
        sjac = self._soft_jaccard_loss(logits_full, y)
        zlpr = self._zlpr_loss(logits_full.float(), y.float()) if zlpr_weight > 0 else 0.0

        # Ordinal-aware count loss
        k_true = y.sum(-1).clamp(0, self.kmax)
        count_logits = self.count(h_count)
        target_dist = torch.exp(-0.5 * ((self.k_grid[None] - k_true[:, None]) / 1.5) ** 2)
        target_dist = target_dist / target_dist.sum(-1, keepdim=True)
        count_ce = -(target_dist * F.log_softmax(count_logits, dim=-1)).sum(-1).mean()
        k_exp = (count_logits.softmax(-1) * self.k_grid[None]).sum(-1)
        count_l1 = F.smooth_l1_loss(k_exp, k_true, beta=1.0)
        count_loss = count_ce + 0.2 * count_l1

        total = diff_bce + 0.5 * full_bce + jaccard_weight * sjac + zlpr_weight * zlpr + count_weight * count_loss
        return total, diff_bce.detach(), count_loss.detach()
