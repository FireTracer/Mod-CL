import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiPositiveMACLLoss(nn.Module):
    def __init__(self, 
                 temperature=0.07, 
                 alpha=1.0, 
                 beta=1.0, 
                 gamma=1.0,
                 use_ac=True, 
                 use_sc=True, 
                 use_jc=True):
        """
        Multi-Positive Modulation-Aligned Contrastive Learning Loss
        
        Args:
            temperature: Scaling factor tau for contrastive logits.
            alpha, beta, gamma: Weight coefficients for AC, SC, and JC losses.
            use_ac: Toggle for Augmentation Consistency (L_AC).
            use_sc: Toggle for Segment Consistency (L_SC).
            use_jc: Toggle for Joint Consistency (L_JC).
        """
        super(MultiPositiveMACLLoss, self).__init__()
        self.temperature = temperature
        
        self.alpha = alpha if use_ac else 0.0
        self.beta = beta if use_sc else 0.0
        self.gamma = gamma if use_jc else 0.0

    def info_nce(self, sim_matrix, pos_mask, neg_mask):
        """
        Standard InfoNCE calculation with masking to exclude intra-instance interference.
        """
        exp_sim = torch.exp(sim_matrix)
        
        neg_sum = (exp_sim * neg_mask.float()).sum(dim=1, keepdim=True)
        
        log_prob = sim_matrix - torch.log(torch.exp(sim_matrix) + neg_sum + 1e-8)
        
        return -(log_prob * pos_mask.float()).sum() / (pos_mask.sum() + 1e-8)

    def forward(self, z1, z2):
        """
        z1, z2: [B, N, d] where B is Batch Size and N is number of segments.
        """
        B, N, d = z1.shape
        device = z1.device
        BN = B * N

        z1_flat = F.normalize(z1.reshape(BN, d), dim=-1)
        z2_flat = F.normalize(z2.reshape(BN, d), dim=-1)

        logits_cross = torch.matmul(z1_flat, z2_flat.T) / self.temperature
        
        idx = torch.arange(BN, device=device)
        inst_labels = idx // N  # instance identifier 
        seg_labels = idx % N    # segment position within instance 

        is_same_inst = (inst_labels[:, None] == inst_labels[None, :])
        is_same_seg = (seg_labels[:, None] == seg_labels[None, :])
        mask_neg = ~is_same_inst # Negatives must come from other signal instances.

        loss_ac = 0.0
        if self.alpha > 0:
            mask_ac = is_same_inst & is_same_seg
            loss_ac = 0.5 * (self.info_nce(logits_cross, mask_ac, mask_neg) + self.info_nce(logits_cross.t(), mask_ac, mask_neg))

        loss_sc = 0.0
        if self.beta > 0:
            logits_v1 = torch.matmul(z1_flat, z1_flat.T) / self.temperature
            logits_v2 = torch.matmul(z2_flat, z2_flat.T) / self.temperature
            mask_sc = is_same_inst & ~is_same_seg
            loss_sc = (self.info_nce(logits_v1, mask_sc, mask_neg) + 
                       self.info_nce(logits_v2, mask_sc, mask_neg)) / 2

        loss_jc = 0.0
        if self.gamma > 0:
            mask_jc = is_same_inst & ~is_same_seg
            loss_jc = 0.5 * (self.info_nce(logits_cross, mask_jc, mask_neg) + self.info_nce(logits_cross.t(), mask_jc, mask_neg))

        weighted_ac = self.alpha * loss_ac
        weighted_sc = self.beta * loss_sc
        weighted_jc = self.gamma * loss_jc
        
        total_loss = weighted_ac + weighted_sc + weighted_jc

        loss_dict = {
            "loss_ac": float(weighted_ac),
            "loss_sc": float(weighted_sc),
            "loss_jc": float(weighted_jc),
        }

        return total_loss, loss_dict
