# MoudelDefectDetection

基于 YOLO11 的手机模具缺陷检测项目。

## 使用步骤

```bash
# 1. 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或 .venv\Scripts\activate  # Windows

# 2. 安装本地 ultralytics（项目自带的 YOLO11 源码）
pip install -e ./ultralytics-main

# 3. 安装其他依赖
pip install -r requirement.txt

# 4. 训练模型
python train.py
```

> 训练参数请在 `HyperParameters.py` 中配置。
