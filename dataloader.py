import os
import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import torch

class MaskToBinary:
    def __call__(self, mask):
        # mask: PIL image
        mask = np.array(mask)  # 转 numpy
        mask = (mask > 0).astype(np.uint8)  # 大于0的地方设为1
        return Image.fromarray(mask, mode='L')


class TTDataset(Dataset):
    def __init__(self, root_dir, category, split='train', statue_continous = True, step_len = 5, transform=None):
        """
        root_dir: MVTec 根目录
        category: 类别 (如 'bottle', 'cable', ...)
        split: 'train' or 'test'
        transform: 图像预处理
        """
        self.root_dir = root_dir
        self.category = category
        self.split = split
        self.step_len = step_len
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),  # 确保读入是灰度
            transforms.Resize((224, 224)),  # 你可以根据需要调整尺寸
            transforms.ToTensor(),          # 转为 tensor，自动变成 [1, H, W]
            transforms.Normalize(mean=[0.5], std=[0.5])  # 灰度图只有一个通道
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        # 拼出路径
        self.data_dir = root_dir

        self.statue_continous = statue_continous

        if statue_continous:
            self.samples = self.load_continous_dataset(root_dir, category, step_len)
        else:
            self.samples = self.load_dataset(root_dir, category)

    def load_continous_dataset(self, root_dir, category, step_len = 5):
        samples = []
        for cur_cate in category:
            # train下只有good样本
            folder_img = os.path.join(self.data_dir, 'IMAGE', cur_cate)

            img_paths = os.listdir(folder_img)
            img_paths = sorted(img_paths)  # 确保顺序

            for i in range(0, len(img_paths), step_len):  # 每次取5张，步长=5
                cur_group = img_paths[i:i + step_len]

                # 如果不足5张就跳过（你也可以改成padding）
                if len(cur_group) < step_len:
                    continue

                img_path_list = []
                mask_path_list = []
                labels = []

                for cur_path in cur_group:
                    name, ext = os.path.splitext(cur_path)
                    img_path = os.path.join(folder_img, cur_path)
                    img_path_list.append(img_path)

                    cutline_folder = os.path.join(root_dir, 'Annotation', cur_cate, 'cutline')
                    defect_folder = os.path.join(root_dir, 'Annotation', cur_cate, 'defect')
                    cutline_path = os.path.join(cutline_folder, rf'{name}.png')
                    defect_path = os.path.join(defect_folder, rf'{name}.png')

                    if os.path.exists(cutline_path):
                        mask_path_list.append(cutline_path)
                        labels.append(1)
                    elif os.path.exists(defect_path):
                        mask_path_list.append(defect_path)
                        labels.append(2)
                    else:
                        mask_path_list.append(None)
                        labels.append(0)

                samples.append(
                    {
                        'img_path_list': img_path_list,
                        'mask_path_list': mask_path_list,
                        'label_list': labels,
                        'cur_folder': len(labels) * [cur_cate]
                    }
                )

        return samples

    def load_dataset(self, root_dir, category):
        samples = []
        for cur_cate in category:
            # train下只有good样本
            folder_img = os.path.join(self.data_dir, 'IMAGE', cur_cate)
            folder_mask = os.path.join(self.data_dir, 'ANNOTATION', cur_cate)
            img_paths = os.listdir(folder_img)
            for cur_path in img_paths:
                name, ext = os.path.splitext(cur_path)
                img_path = os.path.join(folder_img, cur_path)
                cutline_folder = os.path.join(root_dir, 'Annotation', cur_cate, 'cutline')
                defect_folder = os.path.join(root_dir, 'Annotation', cur_cate, 'defect')

                cutline_path = os.path.join(cutline_folder, rf'{name}.png')
                defect_path = os.path.join(defect_folder, rf'{name}.png')
                labels = 0
                mask_path = None
                if os.path.exists(cutline_path):
                    labels = 1
                    mask_path = cutline_path
                elif os.path.exists(defect_path):
                    labels = 2
                    mask_path = defect_path

                samples.append(
                {
                    'img_path': img_path,
                    'label': labels,
                    'mask_path': mask_path,
                    'cur_folder': cur_cate
                })

        return samples



    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.statue_continous:

            sample = self.samples[idx]
            img_path_list = sample['img_path_list']
            mask_path_list = sample['mask_path_list']
            label = sample['label_list']
            img_list = []
            mask_list = []

            for img_path, mask_path in zip(img_path_list, mask_path_list):
                # 读取图像
                img = Image.open(img_path).convert('L')  # 读取灰度图
                if self.transform:
                    img = self.transform(img)
                img_list.append(img)

                # 读取mask
                if mask_path is not None:
                    mask = Image.open(mask_path).convert('L')
                    if self.mask_transform:
                        mask = self.mask_transform(mask)
                else:
                    # mask_path=None的情况补0 mask
                    mask = torch.zeros((1, img.size(1), img.size(2)), dtype=torch.long)
                mask_list.append(mask)

            # 堆叠成 tensor (5, C, H, W)
            imgs = torch.stack(img_list, dim=0)
            masks = torch.stack(mask_list, dim=0)

            return {
                "img": imgs,
                "label": torch.tensor(label),
                "msk": masks,
                "cur_folder": sample['cur_folder']
            }


        else:
            cur_sample = self.samples[idx]
            img_path, label, mask_path = cur_sample['img_path'], cur_sample['label'], cur_sample['mask_path']
            image = Image.open(img_path).convert('L')
            width, height = image.size
            cur_mask = torch.zeros([1, 224, 224])

            if label > 0:
                cur_mask = Image.open(mask_path).convert('L')
                mask = np.array(cur_mask)  # 转 numpy
                mask = (mask > 0).astype(np.uint8)  # 大于0的地方设为1
                cur_mask = Image.fromarray(mask, mode='L')
                cur_mask = self.mask_transform(cur_mask)

            if self.transform:
                image = self.transform(image)

            return {
                "img": image,
                "label": label,
                "msk": cur_mask,
            }
