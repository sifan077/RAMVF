from transformers import CLIPModel
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureImportance(nn.Module):
    """
    根据多视角特征计算重要度，增加温度参数与可学习门控
    """
    def __init__(self, hidden_size, temperature=1.0):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1)
        )
        self.temperature = temperature
        self.gate = nn.Parameter(torch.ones(1, 1, hidden_size))  # 可学习门控

    def forward(self, features):
        # features: (B, num_views, H)
        scores = self.fc(features).squeeze(-1)  # (B, num_views)
        scores = scores / self.temperature
        weights = F.softmax(scores, dim=-1)  # (B, num_views)
        gated = torch.sigmoid(self.gate) * features
        return weights, gated


class CoTransformerLayer(nn.Module):
    """文本-图像交替 Transformer，增加 PreNorm + 残差系数"""
    def __init__(self, hidden_size, num_heads, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 残差系数

        # 自注意力
        self.text_self_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.image_self_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        # 交叉注意力
        self.text_cross_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.image_cross_attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        # FFN
        self.text_ffn = nn.Sequential(nn.Linear(hidden_size, hidden_size*4), nn.GELU(), nn.Linear(hidden_size*4, hidden_size))
        self.image_ffn = nn.Sequential(nn.Linear(hidden_size, hidden_size*4), nn.GELU(), nn.Linear(hidden_size*4, hidden_size))
        # LayerNorm
        self.ln_text = nn.LayerNorm(hidden_size)
        self.ln_image = nn.LayerNorm(hidden_size)

    def forward(self, text_feats, image_feats):
        # PreNorm
        t = self.ln_text(text_feats)
        i = self.ln_image(image_feats)
        # Self-attention + residual
        text_feats = text_feats + self.alpha * self.text_self_attn(t, t, t)[0]
        image_feats = image_feats + self.alpha * self.image_self_attn(i, i, i)[0]
        # Cross-attention + residual
        text_feats = text_feats + self.alpha * self.text_cross_attn(text_feats, image_feats, image_feats)[0]
        image_feats = image_feats + self.alpha * self.image_cross_attn(image_feats, text_feats, text_feats)[0]
        # FFN + residual
        text_feats = text_feats + self.alpha * self.text_ffn(self.ln_text(text_feats))
        image_feats = image_feats + self.alpha * self.image_ffn(self.ln_image(image_feats))
        return text_feats, image_feats


class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, hidden_size, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.attn_heads = nn.ModuleList([nn.Linear(hidden_size, 1) for _ in range(num_heads)])

    def forward(self, seq_feats):
        # seq_feats: (B, L, H)
        pooled_heads = []
        for attn in self.attn_heads:
            scores = attn(seq_feats)            # (B, L, 1)
            weights = F.softmax(scores, dim=1) # (B, L, 1)
            pooled = torch.sum(weights * seq_feats, dim=1) # (B, H)
            pooled_heads.append(pooled)
        return torch.mean(torch.stack(pooled_heads, dim=0), dim=0)  # (B, H)


class RAMVF(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        hidden_size = 512

        # 文本 & 图像映射
        self.text_linear = nn.Sequential(nn.Linear(args.text_size, hidden_size), nn.GELU())
        self.image_linear = nn.Sequential(nn.Linear(args.image_size, hidden_size), nn.GELU())

        # 多层 Co-Transformer
        self.co_layers = nn.ModuleList([CoTransformerLayer(hidden_size, num_heads=8) for _ in range(args.layers)])
        # 融合层
        self.fusion_layer = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=8, dropout=0.1, batch_first=True)
        self.attn_pool = MultiHeadAttentionPooling(hidden_size, num_heads=4)
        # 多视角加权
        self.feature_importance = FeatureImportance(hidden_size, temperature=0.7)
        # 分类器
        self.classifier = nn.Linear(hidden_size, args.label_number)
        self.loss_fct = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, inputs, labels=None):
        # 1️⃣ CLIP 特征
        out = self.model(**inputs)
        # 使用 last_hidden_state + pooler_output
        text_feats = self.text_linear(out['text_model_output']['last_hidden_state'])
        image_feats = self.image_linear(out['vision_model_output']['last_hidden_state'])
        text_cls = self.text_linear(out['text_model_output']['pooler_output'])
        image_cls = self.image_linear(out['vision_model_output']['pooler_output'])

        # 2️⃣ Co-Transformer
        for layer in self.co_layers:
            text_feats, image_feats = layer(text_feats, image_feats)
        fuse_cross = self.fusion_layer(torch.cat([text_feats, image_feats], dim=1))
        fuse_cross = self.attn_pool(fuse_cross)

        # 3️⃣ 动态多视角加权
        all_feats = torch.stack([text_cls, image_cls, fuse_cross], dim=1)  # B x 3 x H
        weights, gated_feats = self.feature_importance(all_feats)
        fused = torch.sum(weights.unsqueeze(-1) * gated_feats, dim=1)

        # 4️⃣ 分类
        logits = self.classifier(fused)
        score = F.softmax(logits, dim=-1)

        outputs = (score,)
        if labels is not None:
            loss = self.loss_fct(logits, labels)
            outputs = (loss,) + outputs
            # outputs = (weights,) + outputs
        return outputs
