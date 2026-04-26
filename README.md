

# data-rainsnow

#### 介绍

AAU RainSnow 数据集是一个用于雨雪检测和分割的多模态（RGB + Thermal）数据集。该数据集包含多个场景的同步RGB和热成像图像对，带有像素级标注，可用于训练和评估雨雪检测算法。

#### 数据集结构

```
data-rainsnow/
├── Egensevej/
│   ├── Egensevej-1/          # 场景1
│   │   ├── cam1-*.png        # RGB相机1帧
│   │   ├── cam2-*.png        # RGB相机2帧
│   │   ├── cam1.mkv          # 相机1原始视频
│   │   ├── cam2.mkv          # 相机2原始视频
│   │   ├── rgbMasks/         # RGB分割掩码
│   │   │   ├── maskNoDontCare/   # 不包含DontCare区域的掩码
│   │   │   └── maskOnlyDontCare/ # 仅DontCare区域掩码
│   │   ├── thermalMasks/     # 热成像分割掩码
│   │   ├── Egensevej-1-calib.yml  # 相机标定参数
│   │   ├── Egensevej-1-mask.png   # 全局掩码
│   │   └── Egensevej-1-mask-thermal.png
│   ├── Egensevej-2/          # 场景2
│   ├── Egensevej-3/          # 场景3
│   ├── Egensevej-4/          # 场景4
│   └── Egensevej-5/          # 场景5
```

#### 数据说明

- **cam1/cam2**: 双目RGB相机采集的图像
- **rgbMasks**: RGB图像的像素级语义分割标注
  - `maskNoDontCare`: 包含雨雪标注，不包含DontCare区域
  - `maskOnlyDontCare`: 仅包含DontCare区域（不参与训练的区域）
- **thermalMasks**: 热成像图像的分割标注
- **calib.yml**: 相机内外参数标定文件

#### 使用方法

1. **数据标注**
```bash
python annotate.py --rgb-json <标注文件路径>
```

2. **训练检测模型**
```bash
python train_detector.py \
  --ann-file aauRainSnow-rgb.json \
  --data-root <数据根目录路径> \
  --output-dir <输出目录路径>
```

#### 数据集特点

- 多模态：同时包含RGB和热成像数据
- 多场景：涵盖5个不同监控场景
- 像素级标注：提供细致的雨雪区域分割标注
- 同步采集：RGB和热成像图像 temporal 对齐

#### 参与贡献

1. Fork 本仓库
2. 新建 Feat_xxx 分支
3. 提交代码
4. 新建 Pull Request