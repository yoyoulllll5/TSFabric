import torch
import torch.nn as nn
import torchvision.models as models
from dataloader import TTDataset
from torch.utils.data import Dataset, DataLoader
import argparse
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, auc
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.colors as mcolors
import cv2
torch.cuda.empty_cache()
import pandas as pd
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score

import torch
import torch.nn as nn

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------- Basic 3D ResNet Block ----------
class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

# ---------- ResNet3D + LSTM for per-frame classification ----------
class ResNet3D_LSTM_Sequence(nn.Module):
    def __init__(self, block, num_blocks, num_classes=3, lstm_hidden_dim=256):
        super().__init__()
        self.in_planes = 64

        # Initial 3D convolution: (B, C, T, H, W)
        self.conv1 = nn.Conv3d(1, 64, kernel_size=3, stride=(1, 2, 2), padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(64)

        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=(1, 1, 1))
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=(1, 2, 2))
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=(1, 2, 2))
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=(1, 2, 2))

        # Temporal feature vector per frame
        self.pool = nn.AdaptiveAvgPool3d((None, 1, 1))  # (B, 512, T, 1, 1)
        self.lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_dim, batch_first=True)
        self.fc = nn.Linear(lstm_hidden_dim, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        layers = [block(self.in_planes, planes, stride)]
        self.in_planes = planes
        for _ in range(1, num_blocks):
            layers.append(block(planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, T, C, H, W) → (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)  # (B, 512, T, H', W')

        out = self.pool(out)  # (B, 512, T, 1, 1)
        out = out.squeeze(-1).squeeze(-1)     # (B, 512, T)
        out = out.permute(0, 2, 1)            # (B, T, 512)

        lstm_out, _ = self.lstm(out)          # (B, T, hidden)
        out = self.fc(lstm_out)               # (B, T, num_classes)
        return out

# ---------- Instantiate model ----------
def build_model(num_classes=3):
    return ResNet3D_LSTM_Sequence(BasicBlock3D, [2, 2, 2, 2], num_classes=num_classes)

# ---------- Test example ----------

class SegmentAD():
    def __init__(self, data_path, lr, cur_texture, cur_dataset_type, split='train', step_len = 5, batch_size=16, num_epoch = 200):
        self.num_epoch = num_epoch
        self.weight_save_path = rf'F:\Project\Self\ScientificData_2025\OUTPUT\TTResult\{cur_texture}'

        os.makedirs(self.weight_save_path, exist_ok=True)

        self.lr = lr
        self.cur_texture = cur_texture

        # model = MultiInputResNet(output_dim=1)
        model = build_model(num_classes=3)
        # model = TemporalConvLSTMNet(num_classes=3)
        model = model.to(device )

        self.model = model

        cur_dataset = TTDataset(data_path, cur_dataset_type, split=split, step_len = step_len)

        self.data_loader = DataLoader(cur_dataset, batch_size=batch_size, num_workers=0, shuffle=(split == 'train'))

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.001)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, [25, 50, 75, 100, 125, 150], gamma=0.5,
                                                              last_epoch=-1)

        self.loss = nn.CrossEntropyLoss()

    def train_step(self, img, msk, label):
        self.optimizer.zero_grad()

        prd = self.model(img)

        logits_flat = prd.view(-1, 3)  # [16*5, 3]
        labels_flat = label.view(-1)  # [16*5]

        loss = self.loss(logits_flat, labels_flat)

        loss.backward()
        self.optimizer.step()

        return prd, loss

    def train(self):

        num_epoch = self.num_epoch
        print('Training category: ')
        print('Training num_epoch: ', num_epoch)

        train_loader = self.data_loader
        # test_loader = self.test_loader

        self.model.train()

        path_checkpoint = self.weight_save_path

        for epoch in range(0, num_epoch):
            start_time = time.time()

            cur_loss = 0

            for idx, cur_data in enumerate(train_loader):
                img, msk, label = cur_data['img'], cur_data['msk'], cur_data['label']
                img = img.to(device)
                label = label.to(device)
                msk = msk.to(device)

                prd, loss = self.train_step(img, msk, label)
                cur_loss = cur_loss + loss


            if epoch % 20 == 0:
                save_path = rf"{path_checkpoint}/model_epoch_{epoch}.pth"
                torch.save(self.model.state_dict(), save_path)
                print(f"Model saved at epoch {epoch}")

            log_line = 'Epoch: {}/{} | loss: {:.4f} | Time consumed: {:.4f}'.format(
                epoch, num_epoch, float(cur_loss.data), time.time() - start_time)

            print(log_line)
            log_lines.append(log_line)


        torch.save(self.model.state_dict(), rf"{path_checkpoint}/model_epoch_{num_epoch}.pth")

        print('Train end.')

    def test(self):

        path_checkpoint = self.weight_save_path
        num_epoch = self.num_epoch

        print('Testing category: ')
        try:
            self.model.load_state_dict(torch.load(path_checkpoint + rf'/model_epoch_{num_epoch}.pth'))
        except:
            raise Exception('Check saved model path.')

        self.model.eval()
        test_loader = self.data_loader
        # prepare for calculating auc-pro

        start_time = time.time()
        all_preds = []
        all_labels = []

        metrics_per_category = {}

        for test_data in tqdm(test_loader):
            test_img, test_labels, test_cate = test_data['img'], test_data['label'].cpu(), test_data['cur_folder'],

            test_img = test_img.to(device)

            logits = self.model(test_img).to('cpu')
            preds = torch.argmax(logits, dim=-1).cpu()

            for ind, cur_label in enumerate(test_labels):
                cur_category = test_cate[0][ind]
                if cur_category not in metrics_per_category:
                    metrics_per_category[cur_category] = {'preds': [], 'labels': []}

                metrics_per_category[cur_category]['preds'].append(preds[ind].view(-1))
                metrics_per_category[cur_category]['labels'].append(cur_label.view(-1))


        for cat, data in metrics_per_category.items():

            preds_cat = torch.cat(data['preds'], dim=0)
            labels_cat = torch.cat(data['labels'], dim=0)

            acc = accuracy_score(labels_cat, preds_cat)
            precision = precision_score(labels_cat, preds_cat, average='macro', zero_division=0)
            recall = recall_score(labels_cat, preds_cat, average='macro', zero_division=0)
            f1 = f1_score(labels_cat, preds_cat, average='macro', zero_division=0)

            print(f"Category: {cat}:")
            print(f"Accuracy: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

            # 把每个结果存入列表
            results.append({
                'Category': cat,
                'Accuracy': acc,
                'Precision': precision,
                'Recall': recall,
                'F1': f1
            })

import yaml
import argparse

# ---------- 讀取 YAML ----------
def load_cfg(cfg_path):
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_cfg(args.config)

    device = torch.device(cfg["general"]["device"] if torch.cuda.is_available() else "cpu")
    step_len   = cfg["general"]["step_len"]
    batch_size = cfg["general"]["batch_size"]
    phase      = cfg["general"]["phase"]

    lr           = cfg["optimizer"]["lr"]
    weight_decay = cfg["optimizer"]["weight_decay"]
    milestones   = cfg["optimizer"]["milestones"]
    gamma        = cfg["optimizer"]["gamma"]

    # 迭代 protocols
    for key, value in cfg["protocols"].items():
        print("Running", key)

        results = []
        log_lines = []

        # 組結果輸出資料夾
        save_root = os.path.join(cfg["paths"]["output_root"], key)
        os.makedirs(save_root, exist_ok=True)

        # --------- train ---------
        if phase == "train":
            seg = SegmentAD(
                data_path   = cfg["paths"]["dataset_train"],
                lr          = lr,
                cur_texture = key,
                cur_dataset_type = value["train"],
                split       = "train",
                step_len    = step_len,
                batch_size  = batch_size,
                num_epoch   = value["epoch"])
            seg.train()
        else:
            # --------- test ---------
            seg_test = SegmentAD(
                data_path   = cfg["paths"]["dataset_test"],
                lr          = lr,
                cur_texture = key,
                cur_dataset_type = value["test"],
                split       = "test",
                step_len    = step_len,
                batch_size  = batch_size,
                num_epoch   = value["test_epoch"])
            seg_test.test()

            # 用 pandas 存储成 DataFrame
            df = pd.DataFrame(results)
            # 存成 Excel 文件
            df.to_excel(rf'output_root/{key}.xlsx', index=False)
            print(rf"结果已存入 \{key}.xlsx")


