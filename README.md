# FrogMatch 奶蛙动作匹配

上传人物照片或使用摄像头拍照，系统根据姿态和动作语义返回三张候选表情包。课程项目，默认使用多图精排，可切换为双塔融合。

## Windows 本地运行

1. 准备 64 位 Windows、NVIDIA 显卡及兼容 CUDA 12.8 的驱动。8 GB 显存是适配目标，尚未完成该配置上的端到端测试。
2. 在项目根目录放置两个预训练模型目录。可从原始 Windows 交付包的 FrogMatch 目录复制 qwen 和 gte，或分别从 [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 和 [gte-small-zh](https://huggingface.co/thenlper/gte-small-zh) 获取完整文件。保留分词器和配置，检查 gte/pytorch_model.bin 与 qwen 下两片 safetensors 权重是否存在。直接下载的替代文件尚未做兼容性测试。
3. 双击“一键安装环境.bat”，联网安装 Python 3.12 环境和依赖。安装完成后双击“一键启动项目.bat”，保留终端窗口。浏览器会打开本机服务，端口从 7860 起自动选择。
4. 选择单人照片，尽量露出双肩与手腕。多人照片默认处理最大的人体框。按 Ctrl+C 退出。

## 代码导航

| 文件 | 职责 |
| --- | --- |
| launch.py | CUDA 检查、本机端口选择、Uvicorn 启动 |
| matchapp.py | FastAPI 接口、主体选择、动作修正、GTE 检索与结果返回 |
| describe.py / compare.py | 千问动作描述、候选正反序比较 |
| motion.py / ranker.py / coco_pair.py | 几何特征、配对评分、动作分类与双塔对齐 |
| index.html | 图片上传、相机和结果展示 |

仓库用于推理。单独存放千问和 GTE 权重，未包含真人训练集和完整训练日志。千问使用预训练权重，加载时配置 NF4 量化。项目另有三个训练好的轻量网络。图库包含人工分组与优先候选，检索分数不代表准确率。

第三方权重及表情素材保留原权利归属。公开发布或二次分发前请确认授权。
