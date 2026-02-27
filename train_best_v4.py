import torch
from pathlib import Path
from ultralytics import YOLO
import datetime
import os
git remote add origin https://github.com/emjio/object-detection-for-book-phone.git
git branch -M main
git push -u origin main
# ========== 全局修复：Windows兼容+显存优化 ==========
# 1. 关闭PyTorch多进程共享内存（Windows必加）
os.environ["PYTORCH_MULTIPROCESSING_SHARED_MEMORY"] = "False"
os.environ["OMP_NUM_THREADS"] = "1"
# 2. 显存分配优化（替代废弃的PYTORCH_CUDA_ALLOC_CONF）
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ['YOLO_VERBOSE'] = 'True'
# 3. CUDA加速（保留）
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
# 4. 关闭Windows多进程共享策略（避免张量报错）
torch.multiprocessing.set_sharing_strategy('file_system')

def main() -> None:
    # 检查CUDA和RTX 5060
    print(f"CUDA是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"当前显卡: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()  # 清空缓存
        # 降低显存占用比例（从0.95降至0.85，避免占满显存）
        torch.cuda.set_per_process_memory_fraction(0.85, device=0)

    # ========== 仅需修改这里：你的数据集路径 ==========
    data_path = ''
    
    model = YOLO("best.pt")

    # ========== RTX 5060 (8GB) 显存友好型训练参数 ==========
    # current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    train_args = {
        # 核心配置
        'data': data_path,
        'epochs': 200,        # 保持200，v8s用v8n预训练会快速收敛，无需减少
        'patience': 15,       # 早停耐心值，保持原有验证过的参数
        'batch': 8,           # 保持8，若显卡显存不足（如≤8G）可改为4，不影响核心效果
        'imgsz': 640,         # 保持640，桌面目标尺寸适配，无需调整
        'device': 0,          # 保持GPU训练
        'lr0': 0.008,         # 【修改】v8s参数量是v8n的3.5倍，降低学习率避免过拟合（原0.008）
        'lrf': 0.001,        # 【修改】同步降低最终学习率，保持合理的学习率衰减比例（原0.001）
        'momentum': 0.937,    # 保持YOLOv8默认最优值
        'weight_decay': 0.0005, # 【微调】轻微提升正则化，v8s参数量更大，防止小样本类过拟合（原0.0005）
        'warmup_epochs': 3,   # 保持3，短热身避免初始学习率震荡
        'warmup_momentum': 0.8,# 保持默认热身动量
        'box': 7.5,           # 保持7.5，v8s特征提取更强，无需调整回归损失
        'cls': 1.5,           # 【修改】强化分类损失，提升目标/背景、相似物的类别区分能力（原1.2），核心降误检
        'dfl': 1.5,           # 保持1.5，距离损失适配640尺寸
        'conf': 0.45,         # 保持训练置信度阈值，与推理端基础阈值对齐
        'iou': 0.45,          # 【修改】微调IoU，适配桌面相邻目标（如多本书/键盘按键），避免漏检（原0.4）
        'optimizer': 'AdamW', # 保持最优优化器，自动适配余弦退火学习率
        'perspective': 0.001, # 保持低透视变换，桌面目标无需强透视，避免特征失真
        # 数据增强：【重点修改】强化泛化，解决背景误检+小样本类（keyboard/mouse）多样性不足
        'hsv_h': 0.015,       # 保持低色调增强，避免书本/手机颜色失真
        'hsv_s': 0.7,         # 保持饱和度增强，适配不同桌面光照
        'hsv_v': 0.7,         # 【修改】提升亮度增强，覆盖桌面强光/弱光场景，降背景误检（原0.4）
        'degrees': 10,        # 【微调】适度提升旋转角度，增强目标摆放角度泛化（原5）
        'translate': 0.1,     # 保持平移增强，适配目标不同位置
        'scale': 0.5,         # 保持缩放增强，适配目标不同大小
        'flipud': 0.0,        # 保持0，桌面目标几乎无上下翻转，避免无效增强
        'fliplr': 0.5,        # 保持左右翻转，最优水平增强比例
        'mosaic': 1.0,        # 保持1.0，混合增强提升样本多样性，核心提泛化
        'mixup': 0.2,         # 【修改】提升混合增强，强化小样本类特征学习（原0.1）
        'copy_paste': 0.3,    # 【修改】大幅提升复制粘贴，模拟桌面多目标/干扰物同框，核心降背景误检（原0.1）
        # 保存与验证配置
        'save': True,
        'save_period': 10,    # 每10轮保存一次权重，方便回溯最优模型
        'val': True,          # 训练中验证，必开！用于早停和指标评估
        'project': 'YOLOv8s_4class', # 【修改】更新项目名，区分v8s和v8n的训练结果，避免覆盖
        'name': '',
        'exist_ok': True
    }


    # ========== 训练后评估 ==========
    print("\n🔍 评估测试集性能：")
    # 评估时也降低batch，避免显存不足
    test_results = model.val(data=str(data_path), split='test', batch=8)
    print(f"测试集mAP50: {test_results.box.map50:.3f}")
    print(f"测试集mAP50-95: {test_results.box.map:.3f}")

if __name__ == "__main__":
    # Windows强制单进程（必加）
    if os.name == 'nt':
        torch.multiprocessing.freeze_support()
    main()