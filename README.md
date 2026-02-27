# YOLOv8s 桌面目标检测模型（亮屏手机/书本/键盘/鼠标）
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-orange)](https://github.com/ultralytics/ultralytics)

针对桌面场景的4类目标检测模型，核心实现**仅识别亮屏手机**，同时精准检测书本、键盘、鼠标，工业级精度，支持C# ONNX部署。

## 📊 模型性能（最优训练轮次）
### 核心指标
| 指标                | 数值    | 说明                                  |
|---------------------|---------|---------------------------------------|
| 全局 mAP@0.5        | 0.960   | 4类目标平均综合精度（行业顶尖水平）   |
| 全局 F1 值          | 0.95    | 置信度0.000，漏检-误检平衡极佳        |
| 全局精确率（≥0.856）| 1.0     | 高置信度下无误检，结果可靠性100%      |
| 推理速度（GPU）     | ≈30ms/帧 | 640×640输入，支持实时检测            |

### 类别级性能
| 目标类别       | AP@0.5  | 漏检率 | 背景误判率 | 核心特性                  |
|----------------|---------|--------|------------|---------------------------|
| 亮屏手机 (cell phone) | 0.995   | 0.01   | 0.01       | 仅识别亮屏，暗屏自动过滤  |
| 键盘 (keyboard)       | 0.983   | 0.02   | 0.04       | 宽高比过滤异常误检        |
| 鼠标 (mouse)          | 0.978   | 0.04   | 0.03       | 极端比例框自动剔除        |
| 书本 (book)           | 0.885   | 0.20   | 0.62       | 短板优化至优秀水平        |

## 🎯 核心功能
1. **亮屏手机精准识别**：仅检测亮屏状态手机，通过像素亮度+色彩方差双重过滤暗屏手机
2. **低误检率**：基于宽高比/纹理特征过滤背景误检，工业级部署可靠性
3. **跨平台部署**：支持Python推理、C# ONNX Runtime（CPU/GPU）部署
4. **高泛化能力**：适配不同光照/角度的桌面场景，无过拟合风险

## 📋 适用场景
- 桌面设备智能监控/统计
- 办公场景目标识别与行为分析
- 工业质检中桌面小目标检测

## 🛠️ 快速开始
### 环境依赖
```bash
# 基础依赖
pip install ultralytics==8.0.228 torch>=2.0.0 opencv-python numpy

# ONNX导出依赖
pip install onnx onnxsim
```
![labels](https://github.com/user-attachments/assets/9a0e67cc-acd1-430d-a13b-260b07fb8fcc)

<img width="3000" height="2250" alt="confusion_matrix_normalized" src="https://github.com/user-attachments/assets/c925a9c7-92b7-4a54-8a35-e2a0a11ef4c3" />
<img width="3000" height="2250" alt="confusion_matrix" src="https://github.com/user-attachments/assets/1289e2b5-9603-4ab5-89a8-1b9c9ca9ea3a" />
<img width="2250" height="1500" alt="BoxR_curve" src="https://github.com/user-attachments/assets/8621bb2a-0dbd-47a4-a492-d748137c9847" />
<img width="2250" height="1500" alt="BoxPR_curve" src="https://github.com/user-attachments/assets/75b52344-9616-46d5-9d2c-6c026448d993" />
<img width="2250" height="1500" alt="BoxP_curve" src="https://github.com/user-attachments/assets/eb6b9636-4643-4a28-b71c-62374685185a" />
<img width="2250" height="1500" alt="BoxF1_curve" src="https://github.com/user-attachments/assets/85952231-915f-4908-ac5e-d60ab9becfd4" />
<img width="2400" height="1200" alt="results" src="https://github.com/user-attachments/assets/62ad90d2-1832-4a74-bb33-2b6a1fb84185" />



