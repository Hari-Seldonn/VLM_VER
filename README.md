# EEmo-Logic SFT

使用 Qwen2.5-VL-Instruct 和 LoRA 对图像情绪问答做监督微调（SFT），支持单图问答、双图对比和围绕同一组图片的多轮问答。训练产物是可以独立使用或合并到基础模型的 LoRA 适配器。

## 环境

训练面向 Linux 或 WSL2 的 NVIDIA CUDA 环境，默认使用 BF16、DeepSpeed ZeRO-3 和 SDPA。下面以 Python 3.10、CUDA 12.4 对应的 PyTorch 轮子为例。请根据 NVIDIA 驱动、CUDA 工具链和 GPU 选择环境。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## 准备数据

提供一个 UTF-8 编码的 JSON 数组和相应图片。每条记录包含 `image` 和 `conversations`。可以使用已整理的 情感图片训练 JSON，也可以用自己的图像与标注生成同格式的问答。

| 字段 | 格式 |
| --- | --- |
| `image` | 单图用字符串，双图用按出现顺序排列的路径数组。相对路径以启动命令传入的图片目录为基准。 |
| `conversations` | 由 `human` 和 `gpt` 交替组成的消息列表。消息包含 `from` 和 `value`。 |
| `<image>` | 在首条 `human` 消息中每张图标记一次，并与 `image` 的顺序一致。后续轮次可以继续询问同一组图。 |

[格式示例](examples/train.example.json)中的图名和答案用于演示结构。训练需要准备对应的真实图片和标注。例如将训练 JSON 放在 `data/train.json`，并将其中引用的图片放入 `data/images/`。建议先按图像划分训练集与验证集，再分别生成双图样本，以防同一张图片跨集合。训练损失仅作用于 `gpt` 回复。

## 开始训练

```bash
bash scripts/finetune_lora_vision.sh data/train.json data/images outputs/sft
```

默认基础模型为 `Qwen/Qwen2.5-VL-7B-Instruct`，运行 1 个 epoch，每卡微批大小为 1，梯度累积 8 步。语言模型和视觉编码器的基础权重保持冻结，二者的目标模块挂载 LoRA，视觉合并层保持冻结且不挂载 LoRA。单卡配置用于方便启动，能否加载 7B 模型取决于显存和输入分辨率。

通过环境变量设置模型和卡数，通过位置参数给出训练数据、图片及输出目录。脚本末尾可追加 Hugging Face 训练参数。例如下面用同系列 3B 基础模型和少量有效样本做一步检查。

```bash
MODEL_ID=Qwen/Qwen2.5-VL-3B-Instruct NUM_GPUS=1 GRAD_ACCUM_STEPS=1 \
  bash scripts/finetune_lora_vision.sh data/train.json data/images outputs/smoke \
  --max_steps 1 --image_max_pixels 401408
```

更多 GPU 可以通过 `NUM_GPUS` 指定。有效批大小为 GPU 数 × `BATCH_PER_DEVICE` × `GRAD_ACCUM_STEPS`。同一输出目录存在 `checkpoint-*` 时，会尝试从最近的检查点续训。新实验请使用新的输出目录。

## 合并 LoRA

默认训练结果在 `outputs/sft/`。可通过 PEFT 将适配器加载到训练时使用的基础模型，也可以合并为独立的模型目录。替换过基础模型时，合并命令应传入同一个 `MODEL_ID`。

```bash
bash scripts/merge_lora.sh outputs/sft outputs/merged
```

`data/`、`outputs/`、模型目录以及常见权重和压缩文件已加入 [`.gitignore`](.gitignore)，便于只把训练框架提交到 GitHub。

## 来源与许可

训练代码源自 Gao 等人的 EEmo-Logic Stage 1，并沿用其上游 Qwen2-VL-Finetune。独立版调整了训练入口、模型配置识别、检查点及适配器合并。代码沿用上游的 [Apache-2.0 许可证](LICENSE)。基础模型和训练数据的使用条件以对应发布方为准。[EEmo-Logic 论文](https://proceedings.mlr.press/v306/gao26l.html) · [Qwen2-VL-Finetune](https://github.com/2U1/Qwen2-VL-Finetune)
