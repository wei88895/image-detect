import os
import glob

# 您的数据路径
label_path = 'data/hrsc2016/Train/labelTxt'

print(f"🔍 正在检查路径: {label_path}")

txt_files = glob.glob(os.path.join(label_path, '*.txt'))
if not txt_files:
    print("❌ 错误：没找到任何 .txt 文件！请检查路径是否正确。")
    exit()

print(f"✅ 找到了 {len(txt_files)} 个标签文件。")
print("-" * 30)

# 读取前 5 个文件看看里面写了啥
classes_found = set()
count = 0

for txt_file in txt_files[:100]: # 检查前100个文件
    with open(txt_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            # DOTA 格式通常是: x1 y1 x2 y2 x3 y3 x4 y4 classname difficult
            parts = line.strip().split()
            if len(parts) >= 9:
                classname = parts[8] # 第9列通常是类别名
                classes_found.add(classname)
                count += 1

print(f"📊 统计结果：")
print(f"  - 总共扫描到了 {count} 个目标框")
print(f"  - 发现的类别名称有: {classes_found}")

if 'ship' in classes_found:
    print("\n✅ 好消息：发现了 'ship' 类别！")
else:
    print("\n❌ 坏消息：没有发现 'ship'！")
    print("   👉 您必须修改 train_force.py 里的 hrsc_classes 变量，")
    print(f"      将其改为上面发现的名称，例如: hrsc_classes = {tuple(classes_found)}")