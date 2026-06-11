import os
import json
import glob
from PIL import Image

print('DEBUG FILE:', os.path.abspath(__file__))

# ================= 配置区域 =================
# 你的数据集根目录
ROOT_DIR = r"D:\env1\crowdhuman"

# 你的图片后缀（通常 CrowdHuman 是 .jpg）
IMG_EXT = ".jpg"
# ===========================================

def convert_split(split_name):
    """
    转换指定的数据集部分 (train 或 val)
    split_name: 'train' 或 'val'
    """
    # 1. 定义路径
    # 标注文件路径: D:\env1\crowdhuman\annotation_train.odgt
    anno_path = os.path.join(ROOT_DIR, f"annotation_{split_name}.odgt")
    
    # 图片文件夹路径: images/train 或 images/val
    image_dir = os.path.join(ROOT_DIR, "images", split_name)
    
    # 标签输出文件夹: D:\env1\crowdhuman\labels\train 或 labels\val
    label_dir = os.path.join(ROOT_DIR, "labels", split_name)
    
    # 确保输出文件夹存在
    os.makedirs(label_dir, exist_ok=True)

    # 检查标注文件是否存在
    if not os.path.exists(anno_path):
        print(f"❌ 错误：找不到标注文件 {anno_path}")
        return

    # 检查图片文件夹是否存在
    if not os.path.exists(image_dir):
        print(f"❌ 错误：找不到图片文件夹 {image_dir}")
        return

    print(f"🚀 正在处理 [{split_name}] 数据集...")
    
    # 2. 读取 odgt 文件
    with open(anno_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    success_count = 0
    fail_count = 0

    # 3. 开始转换
    for line in lines:
        line = line.strip()
        if not line:
            continue

        try:
            data = json.loads(line)
            img_id = data['ID']  # 获取图片ID，例如 "284193,faa9000f2678b5e"
            
            # 拼接图片完整路径： D:\env1\crowdhuman\train\284193,faa9000f2678b5e.jpg
            img_path = os.path.join(image_dir, img_id + IMG_EXT)
            if success_count < 5 and fail_count < 5:
                print(f"DEBUG path check: {img_path}, exists={os.path.exists(img_path)}")
            if not os.path.exists(img_path):
                # 尝试匹配任意后缀
                candidates = glob.glob(os.path.join(image_dir, img_id + ".*"))
                if candidates:
                    img_path = candidates[0]
                else:
                    fail_count += 1
                    continue

            try:
                with Image.open(img_path) as img:
                    img_w, img_h = img.size
                if success_count < 5 and fail_count < 5:
                    print(f"DEBUG open ok: {img_path}, size={img_w}x{img_h}")
            except Exception as e:
                print(f"DEBUG open fail: {img_path}, {type(e).__name__}: {e}")
                fail_count += 1
                continue

            # 读取 gtboxes (忽略 crowd boxes，只处理 valid boxes)
            gt_boxes = data.get('gtboxes', [])
            
            yolo_lines = []
            for box in gt_boxes:
                # 检查是否是有效的人体框 (tag == "person")
                if box.get('tag') != "person":
                    continue
                
                # 忽略 crowd 标签 (如果是 crowd 且你不想训练 crowd，可以跳过)
                is_crowd = box.get('extra', {}).get('ignore', 0)
                if is_crowd:
                    continue

                x, y, w, h = box['fbox']  # fbox 是 float 类型的 box [x, y, w, h]
                
                # 归一化之前先裁剪到图片边界，避免出现负值或超过边界的框
                x1 = max(0.0, float(x))
                y1 = max(0.0, float(y))
                x2 = min(float(img_w), x1 + float(w))
                y2 = min(float(img_h), y1 + float(h))
                box_w = x2 - x1
                box_h = y2 - y1

                if box_w <= 0 or box_h <= 0:
                    continue

                x_center = (x1 + x2) / 2.0 / img_w
                y_center = (y1 + y2) / 2.0 / img_h
                norm_w = box_w / img_w
                norm_h = box_h / img_h

                # 如果归一化坐标仍然超出 [0,1]，则裁剪到合法区间
                x_center = min(max(x_center, 0.0), 1.0)
                y_center = min(max(y_center, 0.0), 1.0)
                norm_w = min(max(norm_w, 0.0), 1.0)
                norm_h = min(max(norm_h, 0.0), 1.0)

                # YOLO 类别 ID: 0 代表人 (person)
                class_id = 0
                
                yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

            # 4. 写入 txt 文件
            # 标签文件名: 284193,faa9000f2678b5e.txt
            label_file_name = img_id + ".txt"
            label_file_path = os.path.join(label_dir, label_file_name)
            
            with open(label_file_path, 'w', encoding='utf-8') as f_out:
                f_out.write("\n".join(yolo_lines))
            
            success_count += 1
            if success_count <= 5:
                print(f"OK {split_name} {img_id} -> {label_file_path}")

        except Exception as e:
            fail_count += 1
            if fail_count <= 10:
                print(f"Error at ID={data.get('ID', 'Unknown')}: {type(e).__name__}: {e}")
            elif fail_count == 11:
                print("...更多错误已省略...")

    print(f"✅ [{split_name}] 处理完成。成功: {success_count}, 失败: {fail_count}")

if __name__ == "__main__":
    # 先处理 train
    convert_split("train")
    # 再处理 val
    convert_split("val")
    
    print("\n🎉 所有任务完成！标签已保存至 'labels' 文件夹。")