# config 说明

本目录只保留 Qwen2.5-3B-Instruct 的**小体积配置文件**，用于说明模型结构与推理参数：

- `config.json`：模型结构（36 层、hidden 2048、16 头 / 2 KV 头、vocab 151936、`tie_word_embeddings=true`）
- `generation_config.json`：默认生成参数
- `tokenizer_config.json`：tokenizer 配置
- `configuration.json`：SOPHON 转换工具需要的占位配置
- `LICENSE` / `README.md`：Qwen 模型许可与模型卡

## 为什么缺少 tokenizer 大文件

`tokenizer.json`（约 7 MB）、`vocab.json`（约 2.8 MB）、`merges.txt`（约 1.7 MB）体积较大，为便于 GitHub 托管已移除。

如需运行评测脚本，请从 HuggingFace 下载完整模型配置：

```bash
huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir ./Qwen2.5-3B-Instruct
```

或直接从容器复制：

```bash
docker cp <容器名>:/workspace/<模型目录>/config/. ./config/
```

## 注意

- bmodel 权重文件（2–3 GB）不在本仓库中，需在容器内编译生成；
- 代码中的模型路径均为容器内绝对路径（`/workspace/...`），迁移后需替换。
