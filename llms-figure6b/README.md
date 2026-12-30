# LLMS 图 6(b) 本机对照

使用 Qwen2.5-0.5B、WikiText-2 raw 测试集和 Transformers 做真实 KV 缓存实验。论文使用 Llama2-7B 和 LMDeploy，本实验实现的是按块分配位宽和量化。 [论文 §3.2](https://arxiv.org/html/2403.11805v1#S3.SS2)

每窗用 384 个 token 生成前缀缓存，按 16 token 分块。分配位宽只使用前缀注意力，续写评分使用独立的后续 token。混合策略每 24 块分给 8 位、4 位、2 位的数量分别为 6、6、12。实际整数打包载荷和量化参数都算入存储大小。

| 策略 | 单前缀存储（MiB） | 续写困惑度 ↓ |
| --- | ---: | ---: |
| FP16 | 4.500 | 13.481 |
| 统一 8 位 | 2.813 | 13.482 |
| 统一 4 位 | 1.688 | 13.559 |
| 注意力 8/4/2 位 | 1.688 | 13.672 |
| 随机 8/4/2 位 | 1.688 | 14.775 |

覆盖 583 个测试窗口，每种策略评分 74,041 个 token。存储列描述可序列化的前缀 KV 字节数。模型计算使用解包后的 FP16 KV。

![KV 存储大小与困惑度](figure6b.png)

## 复跑

已验证的环境是 Windows、Python 3.14、CUDA PyTorch 2.11.0、Transformers 4.57.3、PyArrow 24.0 和 RTX 5060 Laptop。使用启用 CUDA 的 PyTorch 环境，安装其余依赖。模型目录下载固定版本的四个文件 `config.json`、`tokenizer_config.json`、`tokenizer.json`、`model.safetensors`。数据使用测试 split 的 Parquet 文件。脚本会核对权重和数据文件的 SHA-256。 [固定模型版本](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) · [固定测试文件](https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

```powershell
python -m pip install transformers==4.57.3 pyarrow==24.0.0 matplotlib
python llms-figure6b/benchmark.py --model vendor/qwen --dataset vendor/wikitext-2-test.parquet --output artifacts/llms --windows 0
python llms-figure6b/plot_results.py artifacts/llms
```

[汇总 JSON](summary.json) · [逐窗口 CSV](windows.csv)
