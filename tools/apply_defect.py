import numpy as np
import cv2
from PIL import Image
from dataloader.fag import*
import os
from torchvision import transforms
import yaml
import argparse


def compute_shift(img1, img2):
    a_f32 = np.float32(img1)
    b_f32 = np.float32(img2)
    shift, response = cv2.phaseCorrelate(a_f32, b_f32)
    return shift[0]  # 只回傳水平位移 dx

def batch_shift_analysis(image_dir):
    image_paths = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.jpeg') or f.endswith('.jpg') or f.endswith('.png')])
    shifts = []
    for i in range(len(image_paths) - 1):
        img1 = cv2.imread(image_paths[i], cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(image_paths[i + 1], cv2.IMREAD_GRAYSCALE)
        dx = compute_shift(img1, img2)
        shifts.append(dx)
        print(f"Shift between {os.path.basename(image_paths[i])} and {os.path.basename(image_paths[i+1])}: {dx:.2f} pixels")
    return image_paths, shifts

def find_defect_indices(image_paths, mask_dir):
    """
    根據 mask 資料夾中是否存在對應檔案，找出哪些影像是瑕疵影像。

    Args:
        image_paths (list[str]): 原始影像路徑清單
        mask_dir (str): 存放遮罩圖的資料夾路徑，檔名與影像相同但副檔名為 .png

    Returns:
        List[int]: 對應 image_paths 中是瑕疵影像的 index 清單
    """
    defect_indices = []

    for i, path in enumerate(image_paths):
        filename = os.path.splitext(os.path.basename(path))[0]
        cutline_mask_path = os.path.join(mask_dir, "cutline", filename + ".png")
        defect_mask_path = os.path.join(mask_dir, "defect", filename + ".png")
        if os.path.exists(cutline_mask_path) or os.path.exists(defect_mask_path):
            defect_indices.append(i)

    return defect_indices

def group_continuous_indices(indices, max_gap=1):
    """
    將瑕疵圖片的 index 分群為連續區段。
    預設最大間隔為 1（代表必須是連續 index 才歸在同一組）

    Args:
        indices (list[int]): 所有有 mask 的圖片索引（必須排序）
        max_gap (int): 可接受的最大間隔

    Returns:
        List[List[int]]: 每一組為一段連續瑕疵區段
    """
    if not indices:
        return []

    indices = sorted(indices)
    groups = []
    current = [indices[0]]

    for i in range(1, len(indices)):
        if indices[i] - indices[i - 1] <= max_gap:
            current.append(indices[i])
        else:
            groups.append(current)
            current = [indices[i]]

    groups.append(current)
    return groups

def apply_patch_with_mask(image, patch, mask_patch, position):
    """
    將 patch 貼到指定 image 中，image 為 BGR 格式，並處理邊界裁切。
    """
    pos_x, pos_y = map(int, position) # 要貼的起始位子
    image = Image.fromarray(image)
    img_w, img_h = image.size # 圖片大小 (800, 640)
    p_w, p_h = patch.size # 生成瑕疵的貼圖大小

    # 計算實際貼上的範圍（考慮貼圖可能超出邊界）
    x_start, y_start = 0, 0 # 要剪裁的貼圖x座標，y座標起點
    x_end, y_end = p_w, p_h # 要剪裁的貼圖x座標，y座標終點
    if pos_x + p_w > img_w: # 末端超出右邊 (向前擴散的情況)
        x_end = img_w - pos_x

    if pos_x < 0: # 前端超出左邊
        x_start = 0 - pos_x

    if pos_y + p_h > img_h: # 下端超出下側
        y_end = img_h - pos_y

    patch_cropped = patch.crop((x_start, y_start, x_end, y_end))
    mask_cropped = mask_patch.crop((x_start, y_start, x_end, y_end))
    image.paste(patch_cropped, (max(0, pos_x), max(0, pos_y)), mask=mask_cropped)

    return np.array(image)


def load_gt_images_from_folder(filenames, image_dir, cur_circle, folder_path):
    images = []
    gt_filenames = []
    idex_cutline = set()
    idex_defect = set()

    idex_list = set()


    for idx, filename in enumerate(filenames):
        imagepath = os.path.join(image_dir, filename)

        filename = os.path.splitext(os.path.basename(imagepath))[0]
        cutline_mask_path = os.path.join(mask_dir, "cutline", filename + ".png")
        defect_mask_path = os.path.join(mask_dir, "defect", filename + ".png")
        if os.path.exists(cutline_mask_path):
            img = cv2.imread(cutline_mask_path)
            images.append(img)
            gt_filenames.append(filename)
            idex_cutline.add(idx)


            min_idx = idx - cur_circle
            max_idx = idx + cur_circle
            if min_idx not in idex_list:
                idex_list.add(min_idx)
            if idx not in idex_list:
                idex_list.add(idx)
            if max_idx not in idex_list:
                idex_list.add(max_idx)


        elif os.path.exists(defect_mask_path):
            img = cv2.imread(defect_mask_path)
            images.append(img)
            gt_filenames.append(filename)
            idex_defect.add(idx)
            min_idx = idx - cur_circle
            max_idx = idx + cur_circle
            if min_idx not in idex_list:
                idex_list.add(min_idx)
            if idx not in idex_list:
                idex_list.add(idx)
            if max_idx not in idex_list:
                idex_list.add(max_idx)

        else:

            img = cv2.imread(imagepath)
            # 获取图像的高和宽（注意：img.shape 是 (height, width, channels)）
            img_h, img_w = img.shape[:2]
            # 创建一个空的 ground truth 数组（例如用于语义分割的 mask）
            gt = np.zeros((img_h, img_w, 1), dtype=np.uint8)
            images.append(gt)

    return images, filenames, idex_list, idex_defect, idex_cutline

def apply_FAG_defect_to_sequence(frames, mask_frames, shifts, base_indices, fag):
    """
    將 FAG 產生的瑕疵貼圖從 base_index 那張影像擴散到所有對應的影格。
    所有影像皆以 (height=640, width=800) 處理。
    """
    fixed_size = (800, 640)  # width, height

    # 確保所有 frames 都是固定大小
    frames = [cv2.resize(f, fixed_size) for f in frames]
    mask_frames = [cv2.resize(m_f, fixed_size) for m_f in mask_frames]

    for base_index in base_indices:
        img_base = Image.fromarray(frames[base_index])
        _, _, _, defect_patch, patch_mask, x, y = fag(img_base)
        p_w, p_h = defect_patch.size
        # 往後擴散
        pos_x = x
        for i in range(base_index, len(frames)):
            if i > base_index:
                pos_x += int(shifts[i-1]) # 第i張圖片要貼的x位置是第i-1張圖片的位移 ， pos_x會越來越小
            if pos_x + p_w< 0: # 完全超出左側
                break
            frames[i] = apply_patch_with_mask(frames[i], defect_patch, patch_mask, (pos_x, y))
            mask_frames[i] = apply_patch_with_mask(mask_frames[i], patch_mask, patch_mask, (pos_x, y))

        # 往前擴散
        pos_x = x
        for i in range(base_index-1, -1, -1):
            pos_x -= int(shifts[i]) # 第i張圖片要貼的x位置是第i張圖片的位移，pos_x會越來越大
            if pos_x >= fixed_size[0]: # 完全超出右側
                break
            frames[i] = apply_patch_with_mask(frames[i], defect_patch, patch_mask,(pos_x, y))
            mask_frames[i] = apply_patch_with_mask(mask_frames[i], patch_mask, patch_mask, (pos_x, y))

    return frames, mask_frames

def load_images_from_folder(folder_path):
    images = []
    filenames = []
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)

        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img = cv2.imread(filepath)
            images.append(img)
            filenames.append(filename)
    return images, filenames

import random

def generate_defect_positions(m, invalid_points, n, k):
    invalid_set = set(invalid_points)
    selected = []

    valid_candidates = list(set(range(m)) - invalid_set)
    valid_candidates.sort()

    while len(selected) < n:
        available = []
        for i in valid_candidates:
            if all(abs(i - j) >= k for j in selected):
                available.append(i)

        if not available:
            raise ValueError("无法在当前参数下找到满足间隔的点，可能是 n 太大或 k 太大。")

        new_point = random.choice(available)
        selected.append(new_point)

    selected.sort()
    return selected


# 找到原本瑕疵的index並用生成瑕疵覆蓋
def apply_defects_by_mask_groups(frames, image_paths, shifts, mask_dir, fag):
    defect_indices = find_defect_indices(image_paths, mask_dir) # frames圖片 : (640,800,3) = (h,w,c)
    groups = group_continuous_indices(defect_indices)
    for group in groups:
        print(group)
        fixed_size = (800,640)
        base_index = group[len(group)//2]
        print(base_index, ",")
        filename = os.path.splitext(os.path.basename(image_paths[base_index]))[0]

        mask_path = os.path.join(mask_dir, filename + ".png")
        mask_np = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask_np = cv2.resize(mask_np, fixed_size)
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"跳過 {filename}，未找到遮罩輪廓")
            continue
        x, y, w, h = map(int, cv2.boundingRect(max(contours, key=cv2.contourArea))) # 原始圖片瑕疵的mask位置

        img_base = Image.fromarray(frames[base_index])
        # 重試 FAG 直到生成的遮罩能覆蓋原瑕疵範圍
        for attempt in range(10):
            img, aug_img, mask_img, defect_patch, mask_patch, x2, y2 = fag(img_base) # 都是PIL image
            w2, h2 = defect_patch.size
            if w2 >= w and h2 >= h:
                break
        else:
            print(f"FAG 生成失敗，無法覆蓋瑕疵於 {filename}")
            continue

        # 擴散貼圖到 group 附近影格
        # 往後擴散
        pos_x = x
        for i in range(base_index, len(frames)):
            if i > base_index:
                pos_x += int(shifts[i-1]) # 第i張圖片要貼的x位置是第i-1張圖片的位移 ， pos_x會越來越小
            if pos_x + w2< 0: # 完全超出左側
                break
            frames[i] = apply_patch_with_mask(frames[i], defect_patch, mask_patch, (pos_x, y))

        # 往前擴散
        pos_x = x
        for i in range(base_index-1, -1, -1):
            pos_x -= int(shifts[i]) # 第i張圖片要貼的x位置是第i張圖片的位移，pos_x會越來越大
            if pos_x >= fixed_size[0]: # 完全超出右側
                break
            frames[i] = apply_patch_with_mask(frames[i], defect_patch, mask_patch,(pos_x, y))

    return frames

def compute_horizontal_overlap(img1, img2, max_shift=100):
    """
    img1, img2: numpy array (grayscale)
    max_shift: 最大滑动距离 (像素)
    return: 重叠宽度 (int)
    """
    h, w = img1.shape
    best_overlap = 0
    best_score = -np.inf

    for shift in range(1, max_shift):
        if shift >= w:
            break

        # 右边图的左边 和 左边图的右边 对齐部分
        region1 = img1[:, -shift:]
        region2 = img2[:, :shift]

        score = np.mean((region1 - region2) ** 2)  # MSE
        if -score > best_score:
            best_score = -score
            best_overlap = shift

    return best_overlap

def overlap_with_template_matching(img1, img2, max_shift=100):
    # 只取 img2 的左边 max_shift 部分做模板
    template = img2[:, :max_shift]
    result = cv2.matchTemplate(img1, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(result)
    return max_shift - max_loc[0]  # 大概估计重叠宽度

import random

def generate_valid_points(m, exclude_list):
    all_points = set(range(m))
    valid_points = list(all_points - set(exclude_list))
    if m > len(valid_points):
        raise ValueError("Too many points requested, not enough valid positions.")

    return random.sample(valid_points, m)

# ---------- 讀取 YAML ----------
def load_cfg(cfg_path):
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_cfg(args.config)

    save_dir = cfg["paths"]["dataset_train"]
    root_dir = cfg["paths"]["dataset_test"]

    for key, value in cfg["protocols"].items():
        print(key, value)

        cur_dataset = value["train"][0]

        os.makedirs(os.path.join(save_dir, "IMAGE", cur_dataset), exist_ok=True)
        os.makedirs(os.path.join(save_dir, "ANNOTATION", cur_dataset, "cutline"), exist_ok=True)
        os.makedirs(os.path.join(save_dir, "ANNOTATION", cur_dataset, "defect"), exist_ok=True)

        results = []

        image_dir = os.path.join(root_dir, 'IMAGE', cur_dataset)
        mask_dir = os.path.join(root_dir, 'ANNOTATION', cur_dataset)
        img_list = os.listdir(image_dir)

        img1 = np.array(Image.open(rf"{image_dir}/{img_list[0]}").convert('L'))
        img2 = np.array(Image.open(rf"{image_dir}/{img_list[1]}").convert('L'))

        over_img = overlap_with_template_matching(img1, img2)

        frames, filenames = load_images_from_folder(image_dir)
        mask_frames, mask_filenames, idx_list, idex_defect, idex_cutline = load_gt_images_from_folder(filenames, image_dir, int(800/over_img), mask_dir)
        # image_paths, shifts = batch_shift_analysis(image_dir)
        image_paths = sorted([os.path.join(image_dir, f) for f in img_list if f.endswith('.jpeg') or f.endswith('.jpg') or f.endswith('.png')])

        shifts = [-over_img] * len(image_paths)
        fag = FAG(load_size=(800,640), is_findobj=False)  # 注意 load_size 要與高度一致

        # base_indices = generate_defect_positions(len(image_paths), exclude)
        defect_num = int(( len(image_paths) - len(list(idx_list)) ) / int(800/over_img) / 3 )
        points = generate_defect_positions(len(image_paths), idx_list, defect_num, int(800/over_img))

        # new_frames = apply_defects_by_mask_groups(frames, image_paths, shifts, mask_dir, fag)
        new_frames, new_mask_frames = apply_FAG_defect_to_sequence(frames, mask_frames, shifts, points, fag)

        # 統一儲存所有影格
        idxx = 0
        for frame, path, mask in zip(new_frames, image_paths, new_mask_frames):

            filename = os.path.basename(path)
            file_name = os.path.splitext(filename)[0]
            save_path = os.path.join(save_dir, cur_dataset, filename)

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # 轉成灰圖再儲存
            cv2.imwrite(os.path.join(save_dir, "IMAGE", cur_dataset, filename), gray_frame)

            if mask.sum() > 0:
                if idxx in idex_cutline:
                    cv2.imwrite(os.path.join(save_dir, "ANNOTATION", cur_dataset, "cutline", rf"{file_name}.png"), mask)
                else:
                    cv2.imwrite(os.path.join(save_dir, "ANNOTATION", cur_dataset, "defect", rf"{file_name}.png"), mask)

            idxx = idxx + 1
