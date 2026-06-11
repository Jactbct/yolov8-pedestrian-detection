import json
import glob
from pathlib import Path
from PIL import Image

ROOT_DIR = Path('crowdhuman')

def convert_split(split_name):
    anno_path = ROOT_DIR / f'annotation_{split_name}.odgt'
    image_dir = ROOT_DIR / 'images' / split_name
    label_dir = ROOT_DIR / 'labels' / split_name
    label_dir.mkdir(parents=True, exist_ok=True)
    with anno_path.open('r', encoding='utf-8') as f:
        lines = f.readlines()
    success_count = 0
    fail_count = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            img_id = data['ID']
            img_path = image_dir / f'{img_id}.jpg'
            if not img_path.exists():
                candidates = glob.glob(str(image_dir / f'{img_id}.*'))
                if candidates:
                    img_path = Path(candidates[0])
                else:
                    fail_count += 1
                    continue
            with Image.open(img_path) as img:
                img_w, img_h = img.size
            gt_boxes = data.get('gtboxes', [])
            yolo_lines = []
            for box in gt_boxes:
                if box.get('tag') != 'person':
                    continue
                fbox = box.get('fbox')
                if not fbox:
                    continue
                x, y, w, h = fbox
                if w <= 0 or h <= 0:
                    continue
                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                norm_w = w / img_w
                norm_h = h / img_h
                yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
            label_file_path = label_dir / f'{img_id}.txt'
            with label_file_path.open('w', encoding='utf-8') as f_out:
                f_out.write('\n'.join(yolo_lines))
            success_count += 1
        except Exception as e:
            print('EXCEPT', img_id if 'img_id' in locals() else None, type(e).__name__, e)
            fail_count += 1
    print('RESULT', split_name, 'success', success_count, 'fail', fail_count)

convert_split('train')
convert_split('val')
