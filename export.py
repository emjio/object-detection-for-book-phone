from ultralytics import YOLO

model_path = "best.pt"
# 1. 加载你的模型
model = YOLO(model_path)  # 请确保路径正确

# 2. 导出为ONNX格式（基础版）
model.export(format='onnx',dynamic=True,half=True,simplify=True)  # 导出的文件会保存在与best1.pt相同的目录下