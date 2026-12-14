import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np

import matplotlib.pyplot as plt
import os

class LinearProbe(nn.Module):
    def __init__(self, backbone, feature_dim=256, num_classes=11):
        super(LinearProbe, self).__init__()
        self.backbone = backbone

        for param in self.backbone.parameters():
            param.requires_grad = False
       
        self.classifier = nn.Linear(feature_dim, num_classes).cuda()
        
    def forward(self, x):    
        with torch.no_grad():
            features, _ = self.backbone(x)         
            features = features.view(x.shape[0],-1)
       
        logits = self.classifier(features)
        return logits

def test(model,loader,epoch,criterion):
    model.eval()
    test_correct = 0
    test_total = 0
    progress_bar2 = tqdm(
            loader,
            total=len(loader),
            desc=f"Epoch {epoch + 1}/{80}",
            leave=True,
            ncols=120
        )
    
    with torch.no_grad():
        for i,ddata in enumerate(progress_bar2):
            data, target, _ = ddata
            data, target = data.cuda(), target.cuda()       
            logits = model(data)
            _, predicted = torch.max(logits.data, 1)
            loss = criterion(logits,target)
            test_total += target.size(0)
            try:
                test_correct += (predicted == torch.argmax(target, dim=1)).sum().item()
            except:
                test_correct += (predicted == target).sum().item()
            log_dict = {
                    "CEloss": loss.item(),                  
                    }
            progress_bar2.set_postfix(log_dict)
    
    test_acc = 100. * test_correct / test_total
    return test_acc

def to_class_index(target: torch.Tensor) -> torch.Tensor:
    """target: one-hot [B,K] or class index [B]."""
    if target.dim() == 2:
        return target.argmax(dim=1)
    return target.long()

def row_normalize(cm: np.ndarray) -> np.ndarray:
    cm = cm.astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return cm / row_sum

def draw_confusion_matrix_png(
    cm: np.ndarray,
    class_names,
    save_path: str,
    title: str,
    normalize: bool = True,
    dpi: int = 300,
    fontsize: int = 12,
    cmap: str = "Blues",
):
    """
    cm: [K,K] rows=true cols=pred
    """
    K = cm.shape[0]
    assert cm.shape[0] == cm.shape[1], "confusion matrix must be square"
    assert len(class_names) == K, "class_names length must match K"

    cm_vis = row_normalize(cm) if normalize else cm.astype(np.float64)

    fig_w = max(7, 0.55 * K)
    fig_h = max(6, 0.55 * K)
    plt.figure(figsize=(fig_w, fig_h))

    plt.imshow(cm_vis, cmap=cmap)
    plt.colorbar()
    plt.title(title, fontproperties="Times New Roman", size=fontsize + 3)
    plt.xlabel("Pred label", fontproperties="Times New Roman", size=fontsize + 2)
    plt.ylabel("True label", fontproperties="Times New Roman", size=fontsize + 2)

    plt.xticks(range(K), class_names, rotation=45, ha="right",
               fontproperties="Times New Roman", size=fontsize)
    plt.yticks(range(K), class_names,
               fontproperties="Times New Roman", size=fontsize)

    for i in range(K):
        for j in range(K):
            val = cm_vis[i, j]
            color = (1, 1, 1) if i == j else (0, 0, 0)
            plt.text(j, i, float(f"{val:.2f}"),
                     va="center", ha="center",
                     color=color,
                     fontproperties="Times New Roman",
                     size=fontsize)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
    plt.close()

@torch.no_grad()
def inference_full(
    model: nn.Module,
    loader,
    device: torch.device,
    num_classes: int,
    out_dir: str,
    class_names=None,
):
   
    model.eval()
    os.makedirs(out_dir, exist_ok=True)

    preds_all = []
    targets_all = []
    snrs_all = []

    for batch in loader:      
        data, target, snr = batch

        data = data.to(device, non_blocking=True)
        y = to_class_index(target).to(device, non_blocking=True)

        logits = model(data)
        pred = logits.argmax(dim=1)

        preds_all.append(pred.detach().cpu().numpy())
        targets_all.append(y.detach().cpu().numpy())

        if torch.is_tensor(snr):
            snr_np = snr.detach().cpu().numpy()
        else:
            snr_np = np.asarray(snr)

        if snr_np.ndim == 0:
            snr_np = np.full((y.numel(),), snr_np, dtype=snr_np.dtype)

        snrs_all.append(snr_np)

    preds = np.concatenate(preds_all) if preds_all else np.empty((0,), dtype=np.int64)
    targets = np.concatenate(targets_all) if targets_all else np.empty((0,), dtype=np.int64)
    snrs = np.concatenate(snrs_all) if snrs_all else np.empty((0,), dtype=np.int64)

    if targets.size == 0:
        overall_acc = 0.0
    else:
        overall_acc = 100.0 * float((preds == targets).mean())

    snr_acc = {}
    snr_confmat = {}

    unique_snrs = np.unique(snrs) if snrs.size else np.array([], dtype=np.int64)

    for s in unique_snrs:
        m = (snrs == s)

        if m.sum() == 0:
            snr_acc[int(s)] = 0.0
        else:
            snr_acc[int(s)] = 100.0 * float((preds[m] == targets[m]).mean())

        cm = np.zeros((num_classes, num_classes), dtype=np.int64)  # rows=true, cols=pred
        for t, p in zip(targets[m], preds[m]):
            cm[int(t), int(p)] += 1
        snr_confmat[int(s)] = cm

    if unique_snrs.size > 0:
        max_snr = int(np.max(unique_snrs))
        cm_max = snr_confmat[max_snr]

        if class_names is None:
            class_names = [str(i) for i in range(num_classes)]

        png_path = os.path.join(out_dir, f"confmat_snr_{max_snr}.png")
        draw_confusion_matrix_png(
            cm=cm_max,
            class_names=class_names,
            save_path=png_path,
            title=f"Confusion Matrix @ SNR={max_snr}",
            normalize=True,
        )

    return overall_acc, snr_acc, snr_confmat
