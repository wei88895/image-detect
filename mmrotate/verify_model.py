import sys
print("🔍 正在检查模型注册情况...")

try:
    # 1. 强制导入注册表
    import mmrotate.registry
    print("✅ 注册表导入成功")
    
    # 2. 强制导入模型包
    import mmrotate.models
    print("✅ mmrotate.models 包导入成功")
    
    # 3. 尝试直接导入类 (检查文件是否存在)
    from mmrotate.models.detectors.rotated_retinanet import RotatedRetinaNet
    print(f"✅ 成功找到模型类文件: {RotatedRetinaNet}")

    # 4. 检查是否在注册表中
    from mmrotate.registry import MODELS
    # 强制触发构建（模拟 Runner 的行为）
    if 'RotatedRetinaNet' in MODELS:
        print("🎉 成功！RotatedRetinaNet 已在注册表中登记！")
    else:
        print("❌ 失败！RotatedRetinaNet 没在注册表里。")
        print("当前注册的所有模型:", MODELS.module_dict.keys())

except ImportError as e:
    print(f"❌ 导入错误: {e}")
    print("提示：这说明您的 mmrotate/models/detectors/ 目录下可能缺少 rotated_retinanet.py 文件")
except Exception as e:
    print(f"❌ 其他错误: {e}")