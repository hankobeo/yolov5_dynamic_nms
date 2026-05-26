# YOLOv5 部署 (Ascend 310)

基于华为昇腾310的YOLOv5推理部署，支持三种后处理实现方式。

## 项目特点

- **输入格式**: YUV420SP (NV12)，通过AIPP硬件预处理
- **后处理**: 支持1head、3head、NMS三种实现方式
- **动态分辨率**: 支持多种输入分辨率
- **目标平台**: 华为昇腾310 (Ascend 310)

## 目录结构

```
yolov5_1head/
├── inc/                    # 头文件
│   ├── yolo.h             # YOLO推理类定义
│   ├── basic.h            # 基础功能
│   └── type_api.h         # 类型定义
├── src/                    # 源代码
│   ├── yolo.cpp           # YOLO推理实现
│   └── basic.cpp          # 基础功能实现
├── demo/                   # 示例程序
│   └── yolo_demo.cpp      # 推理示例
├── models/                 # 模型文件
├── build/                  # 编译输出目录
└── CMakeLists.txt         # 编译配置
```

## 环境依赖

- 华为昇腾nnrt SDK
- OpenCV 3.4.16
- aarch64-linux-gnu-gcc/g++

## 模型转换

使用 `yolo-convert` 工具将PyTorch模型转换为ONNX，再通过ATC转换为OM模型。

### 安装转换工具

```bash
pip install yolo-convert (0.1.7)
```

### 单输出头转换

```bash
yolo_convert -i yolov5s_ir_1280x1024_2cls.pt --img 1024 1280
```

### 三输出头转换

```bash
yolo_convert -i yolov5s_ir_1280x1024_2cls.pt --hisi3559 --img 1024 1280
```

### 带NMS算子转换

```bash
yolo_convert -i yolov5s_ir_1280x1024_2cls.pt --atlas --dynamic --class-num 2 \
    --conf-thres 0.01 --iou-thres 0.99 \
    --biases 10.0 13 16 30 33 23 30 61 62 45 59 119 116 90 156 198 373 326
```

## ATC模型转换

### 固定分辨率转OM

```bash
atc --output=best --soc_version=Ascend310 --framework=5 \
    --model=best.onnx --insert_op_conf=./aipp_YUV420.cfg
```

### 动态分辨率+NMS转OM

```bash
atc --output=best --soc_version=Ascend310 --framework=5 \
    --model=best.onnx --insert_op_conf=./aipp_YUV420.cfg \
    --input_shape="images:1,3,-1,-1" \
    --dynamic_image_size="512,640;640,640;512,960;544,960;768,960;960,960;768,1024;704,1280;736,1280;1024,1024;1024,1280;1280,1280;800,1408;896,1600;1056,1920;1088,1920"
```

## 编译

```bash
mkdir build && cd build
 cmake ..
 make
```

## 使用

```cpp
yolo *detect = new yolo(modelPath, modelWidth, modelHeight);
detect->Init();

// 图像预处理：BGR -> NV12
cv::Mat img = cv::imread("image.jpg");
cv::Mat resize_img, nv12Mat;
cv::resize(img, resize_img, cv::Size(modelWidth, modelHeight));
BGR2YUV_nv12(resize_img, nv12Mat);  // 转换为NV12格式

// 推理
detect->Preprocess(nv12Mat);
detect->Inference();

// 选择后处理方式
vector<BBox> output = detect->Postprocess_1head();   // 单输出头
// vector<BBox> output = detect->Postprocess_3head(); // 三输出头
// vector<BBox> output = detect->Postprocess_nms();   // 硬件NMS

detect->DrawBoundBoxToImage(output, img);
detect->UnInit();
```

## 后处理方式说明

| 方式 | 说明 |
|------|------|
| `Postprocess_1head` | 单输出头版本，适合优化后的模型 |
| `Postprocess_3head` | 三输出头版本，原始YOLOv5结构 |
| `Postprocess_nms` | 集成NMS算子，减少后处理开销 |

## AIPP配置

AIPP (Atlas Application Platform) 用于硬件级图像预处理，包括：
- 图像格式转换 (BGR/YUV -> RGB)
- 自动 padding
- 归一化处理

配置文件 `aipp_YUV420.cfg` 用于指定NV12输入格式的预处理参数。
