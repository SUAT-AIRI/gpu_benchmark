<div align="center">

# NVIDIA GPU Benchmark Suite

面向 NVIDIA GPU 的可复现性能评测工具集，覆盖底层算力、显存带宽、LLM 在线推理与原生 Transformers 工作负载。

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-GPU-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![vLLM](https://img.shields.io/badge/vLLM-Serving-4B8BBE)](https://github.com/vllm-project/vllm)
[![Qwen](https://img.shields.io/badge/Model-Qwen2.5-6F42C1)](https://huggingface.co/Qwen)

</div>

---

## 项目简介

本项目用于在相同软硬件条件下，对不同 NVIDIA GPU 进行稳定、可复现的横向性能比较。评测覆盖三个层级：

1. **GPU 基础性能**：显存拷贝带宽，以及 FP32、TF32、FP16、BF16、INT8 和可选 FP8 矩阵乘法性能。
2. **vLLM 在线服务性能**：Prefill、Decode 与多并发场景下的吞吐、延迟、功耗和显存占用。
3. **LLM 原生工作负载**：基于 Hugging Face Transformers 的 Prefill、Decode 和 Batch Scaling 推理评测。

每项核心测试均包含预热、多轮测量和统计汇总。报告会记录运行环境、GPU 状态及原始轮次数据，便于复核结果并比较 RTX PRO 6000、RTX 6000D 等 GPU。

## 主要特性

- CUDA Event 精确计时，减少 CPU 调度对结果的干扰
- 多轮独立测试，输出中位数、均值、标准差、P10、P90 和变异系数（CV）
- 随机化基础算力测试顺序，降低温度和执行顺序造成的系统性偏差
- 实时采集 GPU 功耗、温度、利用率、频率和显存使用量
- 自动生成便于程序处理的 JSON 和便于阅读的 Markdown 报告
- vLLM 服务自动启动、健康检查、评测和关闭，无需手动维护服务进程
- 支持自定义矩阵规模、输入/输出长度、并发数、轮数及采样间隔

## 评测内容

| 评测层级 | 脚本 | 主要指标 |
|---|---|---|
| GPU 基础性能 | `fast_test.py` | 显存有效带宽、FP32/TF32/FP16/BF16/INT8/FP8 GEMM、TFLOPS、稳定性 |
| vLLM 在线服务 | `vllm_qwen25_serving_benchmark.py` | TTFT、TPOT、E2E、请求吞吐、Token 吞吐、每瓦吞吐、峰值显存 |
| Qwen2.5 原生 Transformers | `qwen25_native_transformers_benchmark.py` | Prefill、TTFT、Decode、Batch Scaling、Token 吞吐、每瓦吞吐、峰值显存 |

### vLLM 默认场景

| 场景 | 输入 Token | 输出 Token | 并发数 |
|---|---:|---:|---:|
| Prefill | 128 / 1024 / 4096 / 8192 / 16384 | 8 | 1 |
| Decode | 128 | 128 / 512 / 1024 | 1 |
| Concurrency | 1024 | 256 | 1 / 4 / 8 / 16 / 32 / 64 |

### Native Transformers 默认场景

| 场景 | 输入 Token | 输出 Token | Batch Size |
|---|---:|---:|---:|
| Short Input / Long Decode | 128 | 512 / 1024 | 1 |
| Long Input / Short Decode | 1024 / 4096 / 8192 / 16384 | 8 | 1 |
| Batch Scaling | 1024 | 256 | 1 / 4 / 8 / 16 |

## 环境要求

推荐在 Linux 服务器上运行，尤其是 vLLM 在线服务评测。

- NVIDIA GPU，且驱动支持目标 CUDA 版本
- `nvidia-smi` 可正常执行
- Python 3.12 或更高版本
- 足够的磁盘空间用于模型权重和评测结果
- 运行 Qwen2.5-7B BF16 时需要足够的 GPU 显存；长上下文和高并发会进一步增加 KV Cache 占用

> [!IMPORTANT]
> `requirements.txt` 固定使用 PyTorch CUDA 13.0 wheel。若服务器使用其他 CUDA wheel 渠道，请同时修改文件中的 PyTorch 下载地址和 `torch` 构建版本，避免混装。

## 安装

### 1. 创建隔离环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

也可以使用 Conda：

```bash
conda create -n gpu-benchmark python=3.12 -y
conda activate gpu-benchmark
```

### 2. 安装基础依赖

```bash
pip install -r requirements.txt
```

### 3. 安装 vLLM 评测依赖

`vllm_qwen25_serving_benchmark.py` 还需要 vLLM 和 aiohttp：

```bash
pip install "vllm[bench]" aiohttp
```

vLLM 可能对 PyTorch/CUDA 版本有特定要求。如果依赖解析发生冲突，建议为 vLLM 单独创建虚拟环境，并以 vLLM 官方兼容矩阵为准。

### 4. 可选：启用 FP8

`fast_test.py` 仅在检测到 NVIDIA Transformer Engine 时执行 FP8 测试：

```bash
pip install transformer-engine[pytorch]
```

未安装时 FP8 会被标记为跳过，不影响其他精度测试。

### 5. 准备模型

以下命令将 Qwen2.5-7B-Instruct 下载到项目内的默认模型目录：

```bash
hf download Qwen/Qwen2.5-7B-Instruct \
  --local-dir assets/models/Qwen--Qwen2.5-7B-Instruct
```

确认环境和模型可用：

```bash
nvidia-smi
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0))"
test -f assets/models/Qwen--Qwen2.5-7B-Instruct/config.json
```

## Quick Start

完成环境安装后，最快可以先运行一组轻量基础测试：

```bash
python fast_test.py \
  --device 0 \
  --matrix-sizes 4096 8192 \
  --warmup 3 \
  --iterations 10 \
  --rounds 2 \
  --memory-test-gib 4 \
  --output-prefix quick_test
```

运行结束后会生成：

```text
quick_test.json    # 完整结构化数据和原始轮次结果
quick_test.md      # 可直接阅读或归档的评测报告
```

## 完整评测命令

### 1. GPU 基础性能评测

```bash
python fast_test.py \
  --device 0 \
  --matrix-sizes 8192 12288 16384 \
  --warmup 10 \
  --iterations 30 \
  --rounds 5 \
  --cooldown-seconds 1 \
  --memory-test-gib 12 \
  --output-prefix rtx_pro_6000
```

输出文件：`rtx_pro_6000.json` 和 `rtx_pro_6000.md`。

脚本会根据当前空闲显存过滤无法安全运行的矩阵规模；显存带宽测试的单个张量最多使用指定容量，并限制为当前空闲显存的 30%。

### 2. vLLM Qwen2.5 在线服务评测

```bash
python vllm_qwen25_serving_benchmark.py \
  --model-path /root/autodl-tmp/assets/models/Qwen--Qwen2.5-7B-Instruct \
  --device 0 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --max-num-seqs 64 \
  --rounds 3 \
  --warmup-rounds 1 \
  --telemetry-interval 0.2 \
  --output-prefix vllm_qwen25_pro6000 \
  --server-log vllm_pro6000_server.log
```

输出文件：

- `vllm_qwen25_pro6000.json`：环境、逐请求数据、逐轮数据、遥测数据和汇总指标
- `vllm_qwen25_pro6000.md`：汇总报告
- `vllm_pro6000_server.log`：vLLM 服务日志

脚本会自动寻找可用端口、启动本地 vLLM OpenAI 兼容服务，并在评测结束或发生异常时关闭服务进程。

### 3. Qwen2.5 原生 Transformers 评测

```bash
python qwen25_native_transformers_benchmark.py \
  --model-path assets/models/Qwen--Qwen2.5-7B-Instruct \
  --device 0 \
  --dtype bfloat16 \
  --rounds 3 \
  --warmup-rounds 1 \
  --telemetry-interval 0.2 \
  --output-prefix qwen25_native_benchmark
```

输出文件：`qwen25_native_benchmark.json` 和 `qwen25_native_benchmark.md`。

该脚本直接使用 PyTorch/Transformers 加载本地模型，以固定 Token 输入分别测量 Prefill、近似 TTFT、自回归 Decode、Batch Scaling、峰值 CUDA 显存和 GPU 功耗。Tokenization、请求排队和文本解码不计入原生推理计时。

## 使用 Shell 脚本一键评测

仓库提供三个独立的 Bash 入口，分别对应上述三类评测。脚本会自动切换到项目根目录，并在启动前检查 Python、`nvidia-smi` 和模型路径。

```bash
chmod +x run_fast_test.sh run_vllm_benchmark.sh run_native_benchmark.sh

./run_fast_test.sh
./run_vllm_benchmark.sh
./run_native_benchmark.sh
```

也可以始终通过 `bash` 执行，此时不需要修改文件权限：

```bash
bash run_fast_test.sh
bash run_vllm_benchmark.sh
bash run_native_benchmark.sh
```

三个脚本均可通过环境变量覆盖默认配置。例如，在 GPU 1 上使用同一模型并区分输出文件：

```bash
GPU_ID=1 OUTPUT_PREFIX=rtx_pro_6000_gpu1 bash run_fast_test.sh

GPU_ID=1 \
MODEL_PATH=/root/autodl-tmp/assets/models/Qwen--Qwen2.5-7B-Instruct \
OUTPUT_PREFIX=vllm_qwen25_gpu1 \
SERVER_LOG=vllm_qwen25_gpu1_server.log \
bash run_vllm_benchmark.sh

GPU_ID=1 \
MODEL_PATH=/root/autodl-tmp/assets/models/Qwen--Qwen2.5-7B-Instruct \
OUTPUT_PREFIX=qwen25_native_gpu1 \
bash run_native_benchmark.sh
```

额外的 Python 命令行参数可以直接追加在脚本后面。例如，仅运行原生 Transformers 的 Prefill 场景：

```bash
bash run_native_benchmark.sh \
  --skip-decode-scenarios \
  --skip-batch-scenarios
```

### 一次运行全部评测

确认环境和模型准备完毕后，可以串行执行三个脚本。只有前一项成功时才会继续下一项：

```bash
export GPU_ID=0
export MODEL_PATH=/root/autodl-tmp/assets/models/Qwen--Qwen2.5-7B-Instruct

bash run_fast_test.sh && \
bash run_vllm_benchmark.sh && \
bash run_native_benchmark.sh
```

不同 GPU 之间应保持模型、精度、轮数、矩阵规模和场景参数一致，仅修改 `GPU_ID` 与输出前缀。

## 如何阅读结果

- **Median**：多轮结果的中位数，建议作为 GPU 对比的主要数值。
- **CV**：变异系数，用于判断结果稳定性。低于 2% 通常很稳定，2%–5% 可用，高于 5% 建议排查温度、后台负载并重测。
- **TTFT**：从请求发出到收到首个流式文本块的时间，越低越好，主要反映 Prefill 和服务调度效率。
- **TPOT**：首 Token 之后平均生成每个 Token 的耗时，越低越好，主要反映 Decode 性能。
- **Output tokens/s**：单位时间输出 Token 数，越高越好。
- **Output tokens/s/W**：单位功耗产生的输出吞吐，越高越好。

## 公平对比建议

1. 在所有 GPU 上使用完全相同的驱动、CUDA、PyTorch、vLLM、模型和命令参数。
2. 固定 GPU 功耗上限、ECC 状态、时钟策略、PCIe 插槽条件和散热环境。
3. 测试前停止其他 GPU 进程，并确认 `nvidia-smi` 中没有额外显存占用。
4. 等待 GPU 温度稳定后再开始测试；不同 GPU 的初始温度应尽量接近。
5. 每张 GPU 至少独立执行三次完整测试，优先比较中位数，并同时检查 CV。
6. 不要只依赖 GEMM 峰值判断 LLM 性能；应结合 vLLM 和真实模型结果做结论。
7. 保留 JSON 原始结果、Markdown 报告和 vLLM 服务日志，便于后续审计。

## 常见问题

### CUDA 不可用

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

若第一条失败，请检查 NVIDIA 驱动；若仅第二条为 `False`，通常是 PyTorch 与驱动/CUDA 构建不匹配。

### vLLM 服务启动失败

优先检查 `--server-log` 指定的日志。常见原因包括模型路径错误、显存不足、最大上下文过长或 vLLM 与 PyTorch/CUDA 不兼容。可尝试降低：

```text
--gpu-memory-utilization
--max-model-len
--max-num-seqs
```

### 评测出现 OOM

- 基础测试：减小 `--matrix-sizes` 或 `--memory-test-gib`
- vLLM：减小 `--max-model-len`、`--max-num-seqs` 或并发级别
- 原生 Transformers：减小 `--prefill-input-lengths`、`--batch-sizes`、`--batch-input-length` 或 `--batch-output-length`

## 项目结构

```text
gpu_benchmark/
├── fast_test.py                         # GPU 基础算力与显存带宽
├── vllm_qwen25_serving_benchmark.py     # vLLM 在线服务评测
├── qwen25_native_transformers_benchmark.py  # 原生 Qwen2.5 推理评测
├── run_fast_test.sh                     # 一键运行 GPU 基础评测
├── run_vllm_benchmark.sh                # 一键运行 vLLM 评测
├── run_native_benchmark.sh              # 一键运行原生 Transformers 评测
├── requirements.txt                     # 基础 Python 依赖
└── README.md
```

## License

当前仓库尚未提供开源许可证。公开发布前建议添加 `LICENSE` 文件；在许可证明确之前，默认不代表授予复制、修改或分发权限。
