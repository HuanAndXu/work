import pickle as pkl
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

from cls_network import mix_transformer
from cls_network.attention import Block


class AdaptiveLayer(nn.Module):
    def __init__(self, in_dim, n_ratio, out_dim):
        super().__init__()
        hidden_dim = int(in_dim * n_ratio)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.relu = nn.ReLU(inplace=True)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class ClsNetwork(nn.Module):
    def __init__(
        self,
        backbone="mit_b1",
        cls_num_classes=4,
        stride=None,
        pretrained=True,
        n_ratio=0.5,
        k_fea_path=None,
        l_fea_path=None,
    ):
        super().__init__()
        if stride is None:
            stride = [4, 2, 2, 1]

        self.cls_num_classes = cls_num_classes
        self.stride = stride
        self.encoder = getattr(mix_transformer, backbone)(stride=self.stride)
        self.in_channels = self.encoder.embed_dims

        if pretrained:
            state_dict = torch.load("./pretrained/" + backbone + ".pth", map_location="cpu")
            state_dict.pop("head.weight")
            state_dict.pop("head.bias")
            state_dict = {k: v for k, v in state_dict.items() if k in self.encoder.state_dict().keys()}
            self.encoder.load_state_dict(state_dict, strict=False)

        with open("./text&features/text_features/{}.pkl".format(l_fea_path), "rb") as lf:
            self.l_fea = pkl.load(lf).cpu()
        with open("./text&features/text_features/{}.pkl".format(k_fea_path), "rb") as kf:
            self.k_fea = pkl.load(kf).cpu()

        self.l_fc = AdaptiveLayer(self.l_fea.shape[-1], n_ratio, 512)
        self.k_fc = AdaptiveLayer(self.k_fea.shape[-1], n_ratio, 512)

        self.fpn_conv = nn.Sequential(
            nn.Conv2d(128 + 320 + 512, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.ka_block = nn.ModuleList(
            [
                Block(
                    dim=512,
                    num_heads=8,
                    mlp_ratio=4,
                    qkv_bias=True,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6),
                    sr_ratio=1,
                )
                for _ in range(2)
            ]
        )

        self.logit_scale = nn.Parameter(torch.ones([1]) * (1 / 0.07))
        self.pooling = F.adaptive_avg_pool2d

    def get_param_groups(self):
        regularized = []
        not_regularized = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(".bias") or len(param.shape) == 1:
                not_regularized.append(param)
            else:
                regularized.append(param)
        return [{"params": regularized}, {"params": not_regularized, "weight_decay": 0.0}]

    def forward(self, x):
        _x, _attns = self.encoder(x)
        _x1, _x2, _x3, _x4 = _x

        h2, w2 = _x2.shape[2], _x2.shape[3]
        _x3_up = F.interpolate(_x3, size=(h2, w2), mode="bilinear", align_corners=False)
        _x4_up = F.interpolate(_x4, size=(h2, w2), mode="bilinear", align_corners=False)
        v_cat = torch.cat([_x2, _x3_up, _x4_up], dim=1)
        v_fused = self.fpn_conv(v_cat)

        b, c, h, w = v_fused.shape
        hw = h * w
        v_flat = v_fused.flatten(2).transpose(1, 2).contiguous()

        k_fea = self.k_fc(self.k_fea.to(x.device))
        k_fea_batch = k_fea.unsqueeze(0).expand(b, -1, -1).contiguous()
        z = torch.cat([v_flat, k_fea_batch], dim=1)

        attn = None
        for blk in self.ka_block:
            z, attn = blk(z, h, w)

        v_enhanced_flat = z[:, :hw, :]
        v_enhanced = v_enhanced_flat.transpose(1, 2).reshape(b, c, h, w).contiguous()

        if attn is not None:
            # 1. pure visual affinity for SABR
            spatial_affinity = attn[:, :, :hw, :hw].mean(dim=1)
            # 2. cross-modal knowledge-to-vision attention map for decoupled MAP
            knowledge_attn = attn[:, :, hw:, :hw].mean(dim=1)
            knowledge_cam = knowledge_attn.reshape(b, self.cls_num_classes, h, w)
        else:
            spatial_affinity = torch.eye(hw, device=x.device, dtype=v_enhanced.dtype).unsqueeze(0).repeat(b, 1, 1)
            knowledge_cam = torch.ones(b, self.cls_num_classes, h, w, device=x.device)

        p_t = self.l_fc(self.l_fea.to(x.device))

        v_enhanced_norm = F.normalize(v_enhanced, p=2, dim=1)
        p_t_norm = F.normalize(p_t, p=2, dim=1)

        cam = self.logit_scale * torch.einsum("bchw,nc->bnhw", v_enhanced_norm, p_t_norm)
        cls_logits = F.adaptive_avg_pool2d(cam, 1).squeeze(-1).squeeze(-1)

        return cls_logits, cam, v_enhanced, p_t, spatial_affinity, knowledge_cam
