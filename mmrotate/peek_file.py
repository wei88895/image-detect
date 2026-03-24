import os
import glob

label_path = 'data/hrsc2016/Train/labelTxt'
txt_files = glob.glob(os.path.join(label_path, '*.txt'))

if len(txt_files) > 0:
    target_file = txt_files[0]
    print(f"📄 正在读取文件: {target_file}")
    print("-" * 40)
    with open(target_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        if not lines:
            print("❌ 文件是空的！")
        else:
            for i, line in enumerate(lines[:10]):
                print(f"Line {i+1}: {repr(line.strip())}")
    print("-" * 40)
    print("请把上面打印出来的内容发给我（特别是看起来像数字的那几行）。")
else:
    print("❌ 没找到文件。")