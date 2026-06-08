```bash
import xml.etree.ElementTree as ET
import os
import random
from shutil import copyfile
from PIL import Image

CLASSES = ["person","face"]
PATH = r'H:\xxx数据集'

TRAIN_RATIO = 70  # 70%
VAL_RATIO = 20    # 20%
TEST_RATIO = 10   # 10%
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ad8f3a8023d141f4a6f50d0740c4e12d.png)

# 创建目录并清理隐藏文件

```bash
def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)
    for f in os.listdir(path):
        if f.startswith("._"):
            os.remove(os.path.join(path, f))
```

# 转换 YOLO 格式

```bash
def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return x * dw, y * dh, w * dw, h * dh
```

# 读取并转换 XML 标注为 YOLO 格式

```bash
def convert_annotation(image_id):
    image_path = os.path.join(image_dir, f"{image_id}.jpg")
    img = Image.open(image_path)
    w, h = img.size
    in_file = open(os.path.join(annotation_dir, f"{image_id}.xml"), encoding='utf-8')
    out_file = open(os.path.join(yolo_labels_dir, f"{image_id}.txt"), 'w', encoding='utf-8')
    tree = ET.parse(in_file)
    root = tree.getroot()
    for obj in root.iter('object'):
        difficult = obj.find('difficult')
        if difficult is not None and int(difficult.text) == 1:
            continue
        cls = obj.find('name').text
        if cls not in CLASSES:
            continue
        cls_id = CLASSES.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
        bb = convert((w, h), b)
        out_file.write(f"{cls_id} {' '.join(map(str, bb))}\n")
    in_file.close()
    out_file.close()
```

# 初始化目录结构

```bash
work_dir = PATH
annotation_dir = os.path.join(work_dir, "Annotations")
image_dir = os.path.join(work_dir, "JPEGImages")
yolo_labels_dir = os.path.join(work_dir, "YOLOLabels")
train_img_dir = os.path.join(work_dir, "train/images")
train_lbl_dir = os.path.join(work_dir, "train/labels")
val_img_dir = os.path.join(work_dir, "val/images")
val_lbl_dir = os.path.join(work_dir, "val/labels")
test_img_dir = os.path.join(work_dir, "test/images")
test_lbl_dir = os.path.join(work_dir, "test/labels")

for d in [annotation_dir, image_dir, yolo_labels_dir,
          train_img_dir, train_lbl_dir,
          val_img_dir, val_lbl_dir,
          test_img_dir, test_lbl_dir]:
    ensure_dir(d)
```

# 处理所有图像

```bash
images = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]
total = len(images)
print(f"总共找到图像 {total} 张，开始转换并划分为 train/val/test (7:2:1)...")

for idx, img_name in enumerate(images, 1):
    name, _ = os.path.splitext(img_name)
    xml_path = os.path.join(annotation_dir, name + '.xml')
    if not os.path.exists(xml_path):
        continue

    convert_annotation(name)
    
    label_file = os.path.join(yolo_labels_dir, name + ".txt")
    rnd = random.randint(1, 100)
    if rnd <= TRAIN_RATIO:
        copyfile(os.path.join(image_dir, img_name), os.path.join(train_img_dir, img_name))
        copyfile(label_file, os.path.join(train_lbl_dir, name + ".txt"))
    elif rnd <= TRAIN_RATIO + VAL_RATIO:
        copyfile(os.path.join(image_dir, img_name), os.path.join(val_img_dir, img_name))
        copyfile(label_file, os.path.join(val_lbl_dir, name + ".txt"))
    else:
        copyfile(os.path.join(image_dir, img_name), os.path.join(test_img_dir, img_name))
        copyfile(label_file, os.path.join(test_lbl_dir, name + ".txt"))
    
    # 打印进度条
    progress = int((idx / total) * 50)
    bar = '█' * progress + '-' * (50 - progress)
    print(f"\r[{bar}] {idx}/{total} ({(idx / total) * 100:.1f}%)", end='')

print("\n处理完成！")
```

