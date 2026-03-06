import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeContrastiveLoss(nn.Module):
    def __init__(self, tau=0.07):
        super().__init__()
        self.tau = tau

    def forward(self, v_enhanced, p_t, labels, knowledge_cam):
        b, c, h, w = v_enhanced.shape
        labels = labels.float()

        # Use knowledge-guided attention map as pooling weights to break inner-product leakage.
        weight = torch.relu(knowledge_cam.detach())
        weight = weight / (weight.sum(dim=(2, 3), keepdim=True) + 1e-8)

        # 2. Class-specific visual prototypes
        # v_img: (B, N, C)
        v_img = torch.einsum("bnhw,bchw->bnc", weight, v_enhanced)
        v_img = F.normalize(v_img, p=2, dim=2)

        # 3. Text prototypes
        p_t = F.normalize(p_t, p=2, dim=1)  # (N, C)

        # 4. Similarity matrix
        # sim: (B, N, N)
        sim = torch.einsum("bnc,mc->bnm", v_img, p_t) / self.tau

        # 5. Stable CE-based contrastive loss
        loss = 0.0
        valid_count = 0
        for i in range(b):
            pos_indices = torch.where(labels[i] > 0)[0]
            if len(pos_indices) == 0:
                continue
            logits = sim[i, pos_indices]  # (num_pos, N)
            targets = pos_indices         # (num_pos,)
            loss = loss + F.cross_entropy(logits, targets, reduction="sum")
            valid_count += len(pos_indices)

        if valid_count > 0:
            return loss / valid_count
        return v_enhanced.sum() * 0.0
