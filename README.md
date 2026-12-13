# MiniMind_my

用 PyTorch 从头实现并训练一个约 **2,583 万参数**的自回归语言模型。这个仓库记录了我跟着木乔_Mokio 学习的过程，从实现注意力和位置编码，到单卡预训练，再到用 MATLAB 分析训练曲线。

想先看结果，可以直接打开[训练指标表](logs/train_metrics.csv)。想自己跑一轮，可以从[快速开始](#快速开始)进入。

## 一次完整的预训练

在 RTX 5070 Ti（16 GB）上，模型用 **1 小时 3 分 50 秒**遍历了 `pretrain_hq.jsonl` 中的 1,413,103 条样本。下图来自仓库中的[训练日志](logs/train.log)。

![预训练曲线，包含每批次的损失、最近 100 条记录的平均损失、学习率和区间训练速度](logs/train_analysis.png)

| 指标 | 本次实验 |
| --- | ---: |
| 训练轮数 | 1 |
| 批次数 | 88,319 |
| 每批样本数 | 16 |
| 梯度累积批次数 | 8 |
| 最大序列长度 | 512 tokens |
| 首批 / 末批 Loss | 8.8516 / 2.0529 |
| 前 100 条 / 后 100 条记录的平均 Loss | 6.1142 / 2.0154 |

这次训练每 10 个批次记录一次 Loss，首尾批次也会单独记录。曲线中的平滑窗口覆盖最近 100 条日志，约相当于 1,000 个批次。训练损失整体下降，模型在未见过的文本上表现如何，还需要用独立验证集评估。

## 快速开始

以下命令在项目根目录执行，示例使用 Windows PowerShell。

### 1. 准备环境

项目使用 Python 3.13 和 [uv](https://docs.astral.sh/uv/)。[依赖配置](pyproject.toml)固定了 PyTorch `2.15.0+cu132`。复现上面的 GPU 实验需要兼容的 NVIDIA 显卡和驱动。

```powershell
uv sync --locked
uv run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

第二行输出 `True` 表示 PyTorch 可以使用 CUDA。若输出 `False`，训练脚本默认会使用 CPU。

### 2. 准备数据

默认数据路径是 `dataset/pretrain_hq.jsonl`。如果本地没有这个文件，可以从 [MiniMind 数据集历史版本](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/0b1e540d824a65488bd1e8e5120550b6dcf85c75/pretrain_hq.jsonl) 单独下载，放进 `dataset/` 目录。

也可以使用自己的 UTF-8 JSONL 文件。每行放一个 JSON 对象，`text` 字段存放正文。

```json
{"text":"月球绕地球公转，地球绕太阳公转。"}
```

[数据加载器](dataset/lm_dataset.py)会对正文分词、截断并补齐长度。[训练循环](trainer/train_pretrain.py)将标签向后错开一个位置，让模型根据上文预测下一个 token，计算损失时忽略填充位置。

### 3. 启动预训练

下面的参数与上方实验一致。直接运行脚本时，默认批大小为 32，本次实验将它调到了 16。

```powershell
uv run python -m trainer.train_pretrain --batch_size 16 --num_workers 0 --log_interval 10 --save_interval 400
```

使用其他数据集时，在命令末尾添加 `--data_path` 和实际文件路径。查看完整参数可以运行 `uv run python -m trainer.train_pretrain --help`。

### 4. 查看日志与保存结果

另开一个 PowerShell 窗口，在项目根目录执行以下命令。按 `Ctrl+C` 可以退出日志查看，训练窗口会继续运行。

```powershell
Get-Content .\logs\train.log -Encoding UTF8 -Tail 10 -Wait
```

| 路径 | 用途 |
| --- | --- |
| `logs/train.log` | 追加记录启动参数、批次进度、Loss、学习率和本轮预计剩余时间 |
| `out/pretrain_512.pth` | 半精度模型权重，文件名中的 512 表示隐藏层维度 |
| `checkpoints/pretrain_512.pth` | 保存断点时写出的权重副本 |
| `checkpoints/pretrain_512_resume.pth` | 包含模型、优化器、梯度缩放器和训练进度的续训断点 |

同名权重和断点会被下一次保存覆盖。要保留多次实验，可以分别指定 `--save_weight run02` 和 `--log_file logs/run02.log`。仅改变 `--save_dir` 不会改变 `checkpoints/` 下的文件名。

### 5. 从中断处继续

确认对应的 `_resume.pth` 文件存在，再使用原训练参数并追加 `--from_resume 1`。如果之前设置过 `--save_weight`，续训时要使用相同的名称。

```powershell
uv run python -m trainer.train_pretrain --batch_size 16 --num_workers 0 --log_interval 10 --save_interval 400 --from_resume 1
```

## 用 MATLAB 分析日志

仓库已包含一次完整训练的日志，可以跳过训练，直接在 MATLAB 中将当前文件夹切换到项目根目录并运行以下命令。

```matlab
analyze_train_log
```

[分析脚本](analyze_train_log.m)默认读取 `logs/train.log` 中最后一次启动的训练，重新生成 [CSV 指标表](logs/train_metrics.csv)和[训练曲线图](logs/train_analysis.png)。如果训练时更改了日志文件名，请同步修改脚本开头的 `logPath`。

想单独观察训练后期的波动，可以只画最后 5,000 个批次。

```matlab
T = readtable('logs/train_metrics.csv');
tail = T.Batch > T.Batch(end) - 5000;
plot(T.Batch(tail), T.Loss(tail), 'Color', [0.75 0.82 0.90]);
hold on
plot(T.Batch(tail), T.LossMean(tail), 'LineWidth', 1.8);
hold off
xlabel('Batch');
ylabel('Loss');
legend('当前批次', '最近 100 条记录均值');
grid on
```

## 源码与学习笔记

| 文件 | 阅读重点 |
| --- | --- |
| [模型实现](model/model.py) | 8 层 Transformer、512 维隐藏状态、RMSNorm、RoPE、分组查询注意力（8 个查询头、2 个键值头）及输入输出权重共享 |
| [分词器](model/tokenizer.json) | 6,400 个词元的词表与分词规则 |
| [预训练入口](trainer/train_pretrain.py) | 混合精度、梯度累积、梯度裁剪和参数更新 |
| [训练工具](trainer/trainer_utils.py) | 学习率调度、日志、模型初始化及断点读写 |
| [RoPE 笔记](RoPE.md) · [YaRN 笔记](YaRN.md) | 从向量旋转理解位置编码与上下文扩展 |

## 致谢

感谢哔哩哔哩 UP 主 **木乔_Mokio** 分享教学视频并开源 **MokioMind**。在学习和实现这个项目的过程中，我参考了他的视频讲解和仓库代码。

- [木乔_Mokio 的哔哩哔哩教学视频](https://www.bilibili.com/video/BV1T2k6BaEeC/)
- [木乔_Mokio 的 GitHub 仓库 · Wood-Q/MokioMind](https://github.com/Wood-Q/MokioMind)
