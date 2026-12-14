import os
import csv
from tqdm import tqdm
import torch
import torch.optim as optim
import argparse
import warnings

from models.CLDNN import GNET
from models.losses.ctr_token_weight_symmetrical import MultiPositiveMACLLoss
from utils.aug_gpu import *
from utils.utils import set_seed, mkdir
from utils.utils import DATASET_MAP

warnings.filterwarnings("ignore")
torch.set_num_threads(2)

parser = argparse.ArgumentParser(description="Pretraining with multi-positive MA-CL loss")

parser.add_argument(
    "--dataset",
    type=str,
    default="data1",
    choices=list(DATASET_MAP.keys()),
    help="data1: RML201610a | data2: RML201610b",
)

parser.add_argument("--epoch", type=int, default=240)
parser.add_argument("--batchsize", type=int, default=256)
parser.add_argument("--lr", type=float, default=0.001)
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

set_seed(args.seed)
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

pt_path = (
    f"checkpoints/pretrain/"
    f"{args.dataset}/"
    f"bs_{args.batchsize}/lr_{args.lr}/temp_{args.temperature}/"
    f"seed_{args.seed}/"
)

print(f"pt_path: {pt_path}")
mkdir(pt_path)

dataset_cfg = DATASET_MAP[args.dataset]
dataset_name = dataset_cfg["name"]
data_path = dataset_cfg["path"]

from utils.loader_2016 import Loader

loader = Loader(
    path=data_path,
    batchsize=args.batchsize,
    split_seed=2026,
    num_workers=args.num_workers,
)

train_loader = loader.train_loader_all
len_dataloader = len(train_loader)

generator = GNET().cuda()
generator.train()

ctr_loss = MultiPositiveMACLLoss(temperature=args.temperature).cuda()

optimizer = optim.Adam(generator.parameters(), lr=args.lr)

for epoch in range(args.epoch):
    epoch_losses = {'total': 0, 'ac': 0, 'sc': 0, 'jc': 0}
    generator.train()

    progress_bar = tqdm(
        train_loader,
        total=len_dataloader,
        desc=f"Epoch {epoch + 1}/{args.epoch}",
        leave=True,
        ncols=120,
    )

    for i, sdata in enumerate(progress_bar):
        train_data, label, snr = sdata

        x = train_data.cuda(non_blocking=True)

        view1 = aug_mask(aug_rot(aug_shift(aug_resize(aug_reverse(x)))))
        view2 = aug_mask(aug_rot(aug_shift(aug_resize(aug_reverse(x)))))

        _, projection1 = generator(view1)
        _, projection2 = generator(view2)

        total_loss, loss_dict = ctr_loss(projection1, projection2)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        batch_loss = total_loss.item()
        epoch_losses['total'] += batch_loss
        epoch_losses['ac'] += loss_dict['loss_ac']
        epoch_losses['sc'] += loss_dict['loss_sc']
        epoch_losses['jc'] += loss_dict['loss_jc']

        log_dict = {
            "loss": batch_loss,
            "avg_loss": epoch_losses['total'] / (i + 1),
        }
        progress_bar.set_postfix(log_dict)

    epoch_record = {"epoch": epoch + 1}
    epoch_record.update({key: value / len_dataloader for key, value in epoch_losses.items()})
    with open(os.path.join(pt_path, "loss_history.csv"), "w" if epoch == 0 else "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "total", "ac", "sc", "jc"])
        if epoch == 0:
            writer.writeheader()
        writer.writerow(epoch_record)

    print(f"Epoch {epoch + 1}/{args.epoch}, avg loss: {epoch_record['total']:.6f}")

final_path = os.path.join(pt_path, "final.pth")
torch.save(generator.state_dict(), final_path)
print(f"Saved final checkpoint: {final_path}")
