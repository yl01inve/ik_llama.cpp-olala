# ik_llama.cpp-olala — Olala 架構移植版

本專案是 [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)（基於上游
commit `d6960b3`）的 fork，加入 OVHai-LLM 的 **Olala / Olama** 混合架構支援。
本說明只涵蓋 Olala 相關內容；其餘皆為上游原樣，完整功能說明請參考
[ik_llama.cpp 上游](https://github.com/ikawrakow/ik_llama.cpp)。

## 支援的模型

OVHai-LLM 發布的 Olala 系列 GGUF，例如：

- `Olala-v1.0-mini-7A1B-q5_k_m.gguf`（6.78B 參數、5.57 GiB）

## 架構重點

- 36 層混合架構：24 層 Mamba3-MIMO 遞迴混合器 + 12 層差分 TPA 注意力層
- 潛在 MoE 前饋（routed experts + shared expert，ReLU² 激活）
- 頻道式聊天格式（`analysis` / `final` / `tools`），本 fork 的
  llama-server 已內建對應解析器：
  - 工具呼叫：`<toolcalls>` XML 格式 → OpenAI `tool_calls`
  - 推理頻道：`analysis` 內容抽出為 `reasoning_content`（支援串流）
  - 推理預算：`--reasoning-budget N` 可截斷過長的分析
- 移植的計算核心：M kernel（含 closed-form prefill 與 AVX-512 主核）、
  fused MoE op（選用，env `OLALA_FUSED_MOE_MAX_T`）

## 快速開始

```bash
# 編譯
cmake -B build && cmake --build build --target llama-cli llama-server -j

# 命令列對話
./build/bin/llama-cli -m Olala-v1.0-mini-7A1B-q5_k_m.gguf -t 32 -fa 1

# 伺服器（OpenAI 相容 API；建議開啟推理預算避免分析頻道過長）
./build/bin/llama-server -m Olala-v1.0-mini-7A1B-q5_k_m.gguf \
    -t 32 -c 65536 -fa 1 --jinja \
    --reasoning-budget 2048 \
    --reasoning-budget-message "Stop analyzing. Give your final answer now."
```

## 效能（同機、空載、與原 fork 對照）

| threads | fork pp512 | ik pp512 | fork tg128 | ik tg128 |
|---:|---:|---:|---:|---:|
| 32 | 391.3 | 416.9（+6.5%） | 51.0 | 56.4（+10.6%） |
| 48 | 426.9 | 434.4（+1.8%） | 45.9 | 52.9（+15.1%） |

## 文件

- [olala-port-report.md](olala-port-report.md)：移植報告（數值驗證方法、
  修正的關鍵 bug、效能對照、工程細節）

## 致謝

- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) — 本專案的基礎
- [OVHai-LLM](https://huggingface.co/OVHai-LLM) — Olala 模型與原始 llama.cpp fork
- 上游 llama.cpp / ik_llama.cpp 社群的全部貢獻者
