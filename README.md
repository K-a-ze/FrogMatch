# FrogMatch 奶蛙动作匹配

上传人物照片或使用摄像头拍照，系统根据姿态和动作语义返回三张候选表情包。课程项目，默认使用多图精排，可切换为双塔融合。

## Windows 本地运行

**[下载 Windows 项目 ZIP](https://github.com/K-a-ze/FrogMatch/archive/refs/heads/main.zip)**

1. 使用 Windows 10/11 x64、NVIDIA RTX 显卡及支持 CUDA 12.8 的驱动。建议内存 16 GB 以上，磁盘预留 35 GB。8 GB 显存是适配目标，未在该配置完成全流程实测。
2. 完整解压，进入含有 launch.py 的文件夹。建议使用短路径，如 D:/FrogMatch。不要直接从压缩包启动。
3. 首次双击 **一键安装环境.bat**。安装程序创建独立 Python 3.12 环境，安装依赖，并从 Hugging Face 获取约 7.6 GB 预训练文件。需要访问 GitHub、PyPI、PyTorch 和 Hugging Face。下载中断可重新运行，已校验的文件会跳过。等待 Installation OK。
4. 双击 **一键启动项目.bat**。保留终端窗口，等待浏览器打开。若没有自动打开，访问终端显示的本机网址。选择照片或拍照，确保肩膀和手腕清晰。多人照片默认处理检测框最大的人。按 Ctrl+C 停止。

### 模型下载与排查

- [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 和 [gte-small-zh](https://huggingface.co/thenlper/gte-small-zh) 的版本和校验值见 models.json。大权重不在 Git 仓库中。若已有原版交付包，可先复制 qwen 和 gte 到项目根目录，再安装。
- 校验失败时先移走提示的文件，再重新执行安装。若未检测到 CUDA，请检查驱动和显卡。若显存不足，关闭其他占显存软件，尝试动作优先模式。
- 安装检查覆盖文件、依赖和 CUDA 基本运算。首次启动还需要加载模型并计算图库向量。推理在本机执行。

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
