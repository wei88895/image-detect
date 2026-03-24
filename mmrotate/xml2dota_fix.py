import os
import os.path as osp
import xml.etree.ElementTree as ET
import math
import glob
from tqdm import tqdm

# ================= 配置区 =================
# 1. XML 源文件仓库 (您提供的路径)
xml_source_dir = r"C:\Users\26021\mmrotate\data\hrsc2016\FullDataSet\Annotations"

# 2. 训练集配置
train_img_dir = r"data/hrsc2016/Train/images"
train_label_dir = r"data/hrsc2016/Train/labelTxt"

# 3. 测试集配置
test_img_dir = r"data/hrsc2016/Test/images"
test_label_dir = r"data/hrsc2016/Test/labelTxt"
# =========================================

def rotate_point(cx, cy, x, y, angle):
    """把点 (x,y) 绕 (cx,cy) 旋转 angle 弧度"""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dx = x - cx
    dy = y - cy
    nx = dx * cos_a - dy * sin_a + cx
    ny = dx * sin_a + dy * cos_a + cy
    return nx, ny

def process_dataset(img_dir, label_dir, xml_source, tag="Dataset"):
    if not os.path.exists(img_dir):
        print(f"⚠️ 跳过 {tag}: 找不到图片文件夹 {img_dir}")
        return

    if not os.path.exists(label_dir):
        os.makedirs(label_dir)
        print(f"📁 创建标签文件夹: {label_dir}")

    # 获取所有图片文件 (bmp, jpg, png)
    valid_exts = ['*.bmp', '*.jpg', '*.png']
    img_files = []
    for ext in valid_exts:
        img_files.extend(glob.glob(osp.join(img_dir, ext)))

    if len(img_files) == 0:
        print(f"⚠️ {tag} 文件夹里没有图片，无需转换。")
        return

    print(f"🚀 [{tag}] 正在为 {len(img_files)} 张图片生成标签...")
    
    success_count = 0
    missing_xml_count = 0
    
    for img_path in tqdm(img_files):
        # 获取文件名 (不带后缀)，例如 '100000001'
        file_id = osp.splitext(osp.basename(img_path))[0]
        
        # 对应的 XML 路径
        xml_path = osp.join(xml_source, file_id + '.xml')
        out_txt_path = osp.join(label_dir, file_id + '.txt')
        
        if not os.path.exists(xml_path):
            # print(f"  ❌ 缺失 XML: {xml_path}")
            missing_xml_count += 1
            continue

        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            objects = root.findall('HRSC_Objects/HRSC_Object')
            
            content_lines = []
            for obj in objects:
                cx = float(obj.find('mbox_cx').text)
                cy = float(obj.find('mbox_cy').text)
                w  = float(obj.find('mbox_w').text)
                h  = float(obj.find('mbox_h').text)
                ang = float(obj.find('mbox_ang').text)
                
                # HRSC 格式转换逻辑
                x0, y0 = cx - w/2, cy - h/2
                x1, y1 = cx + w/2, cy - h/2
                x2, y2 = cx + w/2, cy + h/2
                x3, y3 = cx - w/2, cy + h/2
                
                # HRSC XML 中的 angle 通常逆时针为负，需要取反
                rot_ang = -ang 
                
                p0 = rotate_point(cx, cy, x0, y0, rot_ang)
                p1 = rotate_point(cx, cy, x1, y1, rot_ang)
                p2 = rotate_point(cx, cy, x2, y2, rot_ang)
                p3 = rotate_point(cx, cy, x3, y3, rot_ang)
                
                corners = [p0, p1, p2, p3]
                
                # DOTA 格式: x1 y1 x2 y2 x3 y3 x4 y4 classname diff
                # 🔥 强制写入 'ship' 类别，难度 0
                line_str = f"{corners[0][0]:.2f} {corners[0][1]:.2f} " \
                           f"{corners[1][0]:.2f} {corners[1][1]:.2f} " \
                           f"{corners[2][0]:.2f} {corners[2][1]:.2f} " \
                           f"{corners[3][0]:.2f} {corners[3][1]:.2f} " \
                           f"ship 0"
                
                content_lines.append(line_str)
            
            # 写入 txt (即使没有物体也创建一个空文件，或者根据需求跳过)
            with open(out_txt_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(content_lines))
            
            success_count += 1
            
        except Exception as e:
            print(f"⚠️ 解析错误 {file_id}: {e}")

    print(f"✅ [{tag}] 完成！生成 {success_count} 个标签文件。")
    if missing_xml_count > 0:
        print(f"⚠️ 有 {missing_xml_count} 张图片没找到对应的 XML 文件。")

if __name__ == '__main__':
    # 处理训练集
    process_dataset(train_img_dir, train_label_dir, xml_source_dir, tag="Train")
    # 处理测试集
    process_dataset(test_img_dir, test_label_dir, xml_source_dir, tag="Test")