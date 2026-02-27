# train_safe.py - 安全训练脚本
import os
import sys
import torch
import gc
from pathlib import Path

# ========== 内存优化设置 ==========
# 设置内存分配策略
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:32'

# 清理所有可能的缓存
torch.cuda.empty_cache()
gc.collect()

# 显示内存状态
print("=" * 50)
print("GPU 内存状态:")
print(f"已分配: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"已保留: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
print("=" * 50)

# ========== 训练配置 ==========
def main():
    from ultralytics import YOLO
    import datetime
    
    # 1. 加载模型
    print("加载预训练模型...")
    model = YOLO('yolo11n.pt')  # 确保这个文件存在
    
    # 2. 训练参数（极度保守，确保能运行）
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 3. 开始训练
    print("开始训练...")
    try:
        results = model.train(
            # 基础配置
            data='./----.v5i.yolov11/data.yaml',  # 请替换为实际路径
            epochs=3,                        # 先测试3个epoch
            patience=0,
            imgsz=640,
            batch=4,                         # 极小batch，避免OOM
            device=0,                        # 使用GPU
            workers=2,                       # 最小workers
            amp=True,                        # 混合精度
            
            # 优化器配置
            optimizer='SGD',
            lr0=0.001,                       # 对应batch=8
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=1,
            
            # 数据增强（全部关闭，减少内存使用）
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            fliplr=0.0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            
            # 其他设置
            label_smoothing=0.0,
            val=False,                       # 测试阶段关闭验证节省内存
            save=False,
            project='test_run',
            name=f'test_{current_time}',
            verbose=True,
        )
        print("✅ 训练测试成功！")
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()