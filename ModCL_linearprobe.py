import os
from tqdm import tqdm
import argparse
import warnings

import torch
import torch.nn as nn
import torch.optim as optim

from models.CLDNN import GNET
from models.linear_probe import LinearProbe, inference_full, test
from utils.utils import set_seed, mkdir
from utils.utils import DATASET_MAP

warnings.filterwarnings("ignore")
torch.set_num_threads(2)

parser = argparse.ArgumentParser(description="Linear probing for Mod-CL")

parser.add_argument(
    "--dataset",
    type=str,
    default="data1",
    choices=list(DATASET_MAP.keys()),
    help="data1: RML201610a | data2: RML201610b",
)

parser.add_argument("--epoch", type=int, default=80)
parser.add_argument("--batchsize", type=int, default=256)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--shot", type=int, default=5)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_workers", type=int, default=0)

parser.add_argument(
    "--temperature",
    type=float,
    default=0.07,
    help="Temperature parameter for contrastive loss.",
)

args = parser.parse_args()

print(f"GPU: {args.gpu}")
print(f"dataset: {args.dataset}")

set_seed(args.seed)
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

pretrain_dir = (
    f"checkpoints/pretrain/"
    f"{args.dataset}/"
    f"bs_{args.batchsize}/lr_{args.lr}/temp_{args.temperature}/"
    f"seed_{args.seed}/"
)
pretrain_path = os.path.join(pretrain_dir, "final.pth")

pt_path = (
    f"checkpoints/linearprobe/"
    f"{args.dataset}/"
    f"bs_{args.batchsize}/lr_{args.lr}/temp_{args.temperature}/"
    f"seed_{args.seed}/shot-{args.shot}/"
)

mkdir(pt_path)
mkdir(os.path.join(pt_path, "results"))

print(f"Pretrain checkpoint: {pretrain_path}")
print(f"Linear probe save path: {pt_path}")

dataset_cfg = DATASET_MAP[args.dataset]
dataset_name = dataset_cfg["name"]
data_path = dataset_cfg["path"]
class_names = dataset_cfg["class_names"]
num_classes = dataset_cfg["num_classes"]

from utils.loader_2016 import Loader

loader = Loader(
    path=data_path,
    shot=args.shot,
    batchsize=args.batchsize,
    split_seed=2026,
    fewshot_seed=args.seed,
    num_workers=args.num_workers,
)

train_loader = loader.few_shot_train_loader
val_loader = loader.val_loader_all
test_loader = loader.test_loader_all
len_dataloader = len(train_loader)

if not os.path.exists(pretrain_path):
    raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrain_path}")

generator = GNET().cuda()
generator.load_state_dict(torch.load(pretrain_path, map_location="cuda"))
generator.eval()

model = LinearProbe(
    generator,
    feature_dim=int(128 * 2),
    num_classes=num_classes,
).cuda()

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(
    f"Trainable parameters: {trainable_params}/{total_params} "
    f"({100.0 * trainable_params / total_params:.2f}%)"
)

optimizer = optim.Adam(model.classifier.parameters(), lr=args.lr)
criterion = nn.CrossEntropyLoss()

best_val_acc = -1.0
best_epoch = -1

for epoch in range(args.epoch):
    progress_bar = tqdm(
        train_loader,
        total=len_dataloader,
        desc=f"Epoch {epoch + 1}/{args.epoch}",
        leave=True,
        ncols=120,
    )

    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for batch_idx, (data, target, snr) in enumerate(progress_bar):
        data = data.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        logits = model(data)
        loss = criterion(logits, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = torch.max(logits.data, 1)
        train_total += target.size(0)

        try:
            train_correct += (predicted == torch.argmax(target, dim=1)).sum().item()
        except Exception:
            train_correct += (predicted == target).sum().item()

        progress_bar.set_postfix({"CEloss": loss.item()})

    train_acc = 100.0 * train_correct / train_total

    if epoch > 10:
        val_acc = test(
            model=model,
            loader=val_loader,
            epoch=epoch,
            criterion=criterion,
        )

        print(f"Epoch {epoch}/{args.epoch}:")
        print(
            f"Train Loss: {train_loss / len(train_loader):.4f}, "
            f"Train Acc: {train_acc:.2f}%, "
            f"Val Acc: {val_acc:.2f}% / Best Val: {best_val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), pt_path + "best.pth")

    else:
        print(
            f"Epoch {epoch}/{args.epoch}: "
            f"Train Loss: {train_loss / len(train_loader):.4f}, "
            f"Train Acc: {train_acc:.2f}%"
        )

best_path = pt_path + "best.pth"
if not os.path.exists(best_path):
    raise FileNotFoundError(
        f"No best checkpoint saved. Check whether validation was run correctly: {best_path}"
    )

model.load_state_dict(torch.load(best_path, map_location="cuda"))
model = model.cuda()
model.eval()

overall_acc, snr_acc, snr_confmat = inference_full(
    model=model,
    loader=test_loader,
    device=torch.device("cuda"),
    num_classes=num_classes,
    out_dir=pt_path + "/results",
    class_names=class_names,
)

print("============================================================")
print(f"Overall acc(%): {overall_acc}")
print(f"Per-SNR acc(%): {snr_acc}")
print("============================================================")

with open(pt_path + "/results/accuracy.txt", "w") as f:
    f.write(f"pretrain_checkpoint: {pretrain_path}\n")
    f.write(f"dataset: {args.dataset}\n")
    f.write(f"shot: {args.shot}\n")
    f.write(f"seed: {args.seed}\n")
    f.write(f"best_epoch: {best_epoch}\n")
    f.write(f"best_val_acc(%): {best_val_acc}\n")
    f.write(f"Overall acc(%): {overall_acc}\n")
    f.write(f"Per-SNR acc(%): {snr_acc}\n")
    f.write(f"Confmat keys (snr): {list(snr_confmat.keys())}\n")

print(f"Detailed accuracy results saved to: {pt_path}/results/accuracy.txt")
