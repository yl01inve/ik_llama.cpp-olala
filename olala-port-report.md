# Olala / Olama 架構移植報告（ik_llama.cpp @ d6960b3）

## 摘要

將 OVHai/llama.cpp fork 的 `olala` 模型架構（混合 Mamba3-MIMO recurrent 層與
TPA attention 層的 7A1B MoE 模型）移植到最新 master（d6960b3）的
ik_llama.cpp，並通過與 fork 的逐層數值對照驗證。

- 模型：`Olala-v1.0-mini-7A1B`（6.78B 參數，q5_k_m = 5.99 GiB）
- 結構：36 層區塊，每區塊 = TPA attention（V-layer）或 Mamba3-MIMO
  recurrent（M-layer）→ geodesic residual → 256-expert MoE（latent
  bottleneck 384 + shared expert）
- 36 個 signal heads + 12 個 noise heads（SNR=3）、head_dim=128、
  TPA rank=4、softcap=150、sliding window 32768、expert_weights_scale≈2.45

## 變更檔案

| 檔案 | 內容 |
|---|---|
| `ggml/include/ggml.h`、`ggml/src/ggml.c` | 新增 op：`GEODESIC`、`OLALA_MOE`、`OLALA_MMV`、`OLALA_TPA_PREP/ATTN/EXPAND`、`OLALA_DIFF_GATE`、`MAMBA3_MIMO`、`CUSTOM`（raw-input kernel 用）；fused MoE kernel（預設停用，`OLALA_FUSED_MOE_MAX_T` 可開）；n_tasks 分派；work buffer 計算 |
| `ggml/src/ggml-olala.{cpp,h}` | geodesic / diff-gate / TPA（prep, attn, expand）/ MMV / raw-input MIMO kernel 等 CPU 實作；MoE fused op（q8 激活路徑，預設關閉） |
| `ggml/src/olala-pager.{cpp,h}` | M kernel 的 packed-weights / 狀態 pager 支援 |
| `src/graphs/build_olala.cpp` | 圖建構：M mixer（L2-norm → 動態/靜態投影 → MIMO kernel → wo）、V mixer（token-shift、TPA K/V、scalable softmax、FA softcap、diff-gate、wo）、geodesic residual、MoE（router fp32 → sigmoid+bias → top-k → MUL_MAT_ID 專家 → latent up → shared expert ReLU² → geodesic）、輸出（無 final norm） |
| `src/llama-arch.*`、`src/llama-hparams.*`、`src/llama-load-tensors.cpp`、`src/llama-model.*`、`src/llama.cpp` | arch 註冊、metadata（gate_bias、mimo_dim、heads 等）、張量載入、hparams（`olala_n_embd_s/r` 等）、V-layer token-shift carry cache、recurrent 層標記 |

## 數值驗證

方法：fork 端以 `OLALA_DUMP_DIR` 逐節點 dump（fp32，自訂 4×int32 header），
ik 端以同等 env-gated dump hook 對照；並支援 `OLALA_RESTORE_DIR/BLOCK`
將 fork 的中間態直接植入 ik 圖中做逐區塊二分。

對照項目（prefill 5 tokens "The capital of France is"）：

| 檢查點 | 結果 |
|---|---|
| tokenizer | 與 fork 完全一致（785 6722 315 9625 374） |
| block 輸入鏈（0→35） | 全部 cos ≥ 0.988（終層 0.988，其餘 ≥ 0.998） |
| M kernel 輸入/輸出（blk0） | pstat/pdyn 相對誤差 ~1e-3（GEMM 量化級） |
| V mixer 全 stages（blk4：Q/K/V TPA、shift、scalable softmax、FA、diff-gate） | cos ≥ 0.99995 |
| MoE router logits / top-k 專家 | cos=1.0 / 5/5 tokens 專家集合一致 |
| routed experts / shared expert / latent up | cos ≥ 0.99985 |
| prefill argmax | 12095（" Paris"）兩邊一致；logit 16.44 vs fork 16.33（0.7%，IQK 8-bit 激活 GEMM 精度） |
| 生成 8 tokens | **token 序列完全一致**：`."` → ` So` → ` the` → ` output` → ` is` → ` "` → `Paris` → `".` |

### 過程中發現並修復的兩個關鍵 bug

1. **共享專家缺 ReLU²**：MoE shared expert 最初寫成純線性
   `down(up(x))`，fork 為 `LLM_FFN_RELU_SQR`（relu²(x)）。這是 prefill
   逐層發散（cos 自 block 3 起崩壞）的根因；修復後全鏈 cos ≥ 0.988。
2. **除錯 harness 的 decode pos=0**：對照用小程式把 decode token 的
   position 傳 0，觸發 ik 圖的 position-0 狀態重置（recurrent state 歸
   零）且 KV 位置錯誤，造成 decode 輸出發散；改傳 `n_prompt + step`
   後與 fork 完全一致。

其餘修正：worst-case sizing graph 的 null batch 欄位防護、
`llm_build_kv` 的 wo 參數語義（diff combine 須在 wo 前）、
M kernel 以非 inplace 模式註冊（不需 src_ids）、dump op 對 strided
view（ggml_top_k 輸出）的 stride 處理。

### 效能優化（SIMD 編譯 + fork 的 closed-form prefill）

初版移植後同機 profiling 發現 Mamba3 MIMO kernel 佔 512-token prefill
約 72%，且 per-op 對照（callback profiler）顯示同演算法比 fork 慢 13.7×。
兩個根因：

1. **llama target 沒有 SIMD 編譯旗標**：`src/graphs/build_olala.cpp`
   內的自訂 kernel 全部以 `#if defined(__AVX512F__)`/`__AVX2__` 包裹，
   但 llama target 預設以 baseline x86-64 編譯（ggml target 才有
   `-march=native`），所有向量化路徑從未編譯，全程 scalar fallback。
   修法：`src/CMakeLists.txt` 對該檔案加 per-file `COMPILE_OPTIONS
   "-march=native"`（與 ggml 自身 kernel 同等待遇）。僅此一項 decode
   kernel 即加速 3–5×。
2. **M kernel 缺 closed-form prefill**：原實作逐 token 更新
   (p,d) 狀態；fork 對 T≥4 的 prefill 用 d-major 工作狀態 U（fork
   `m3_prefill_token`/`m3_prefill_epilogue`）：
   `U[d][p] = alpha·U + (gamma+delta)·k vᵀ`、`o[r][p] += q·U`、
   `y[p] = Σ w·(o + D·v − delta·Σ G[r'][r]·v[r'][p])`、
   `G[r'][r] = Σ k[r'][d]·q[r][d]`（delta 為「下一 token」的梯形項，
   末 token 歸零）。已逐行移植（含 AVX-512 主核 + scalar fallback），
   並修掉移植時的符號 bug（epilogue 的 delta 修正項寫成
   `fnmadd(-delta,·)`，實際變成加法；修正後 8 個生成 token 與 fork
   逐一一致）。

修正後空載交替對測（同時段、同工具；高負載時段的另一組數字見附註）：

| threads | fork pp512 | fork tg128 | ik pp512 | ik tg128 | pp | tg |
|---:|---:|---:|---:|---:|---|---|
| 32 | 391.3 | 51.0 | 416.9 | 56.4 | +6.5% | +10.6% |
| 48 | 426.9 | 45.9 | 434.4 | 52.9 | +1.8% | +15.1% |

附註：機器高負載（load 60–90）時段同法交替對測曾得 fork 311/45.7
vs ik 424/57.5（pp +36%、tg +26%）— ik 受系統負載影響較小，差距
放大；以上表空載數字為準。

**ik 版 prefill 與 decode 現在全面追平或超越 fork**（prefill +2~7%、
decode +11~15%）。

## 效能（第一輪：同機對照，優化前；當時段測得）

同一台機器、同一 bench 工具（llama-bench，fa=1，fork 加 `--repack 0`
與 `OLALA_NO_FUSED_MOE=1`）量測：

| threads | fork pp512 | fork tg128 | ik pp512 | ik tg128 | pp 差距 | tg 差距 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 397.8 | 50.4 | 138.5 | 42.7 | 2.9× | 1.18× |
| 40 | 402.3 | 46.1 | 92–120（變異大） | 36.6–36.9 | 3.4–4.4× | 1.25× |
| 48 | 433.1 | 45.2 | 146.4 | 42.7 | 3.0× | 1.06× |

（此表為**修正 llama target SIMD 旗標與 closed-form prefill 之前**的
數據；修正後見上方「效能優化」一節 — ik 已反超。）

ik 執行緒掃描（pp512/tg128）：t=16: 74/27、t=24: 121/38、t=32: 138/43、
t=40: 92–120/37（變異大）、t=48: 148/42、t=56: 151/41、t=64: 150/40、
t=80: 54（prefill 崩潰）。

（附註：模型卡數據 798/44 為 MacBook M5，不同硬體，僅供參考、不納入
同機比較。tg128 的 ik 移植值 42.7 恰與 M5 的 44 相當，屬巧合。）

**差距分析（優化前）**：fork 的速度優勢主要來自（1）MoE fused 單一 op（3 個
barrier 取代 ~14 個節點）與 packed/交錯權重、（2）Mamba3 kernel 的
in-place 模式與 chunked prefill、（3）bf16 投影 GEMV mega-kernel。移植
版目前使用 ik 通用 `MUL_MAT`/`MUL_MAT_ID` 與非 inplace raw-input
kernel。fused MoE op 已隨本移植帶入但預設停用（依賴通用
`ggml_vec_dot_q8_0_q8_0`，ik 的 IQK stub 不支援；已補本機 AVX2 實作，
開啟值仍受 q5_K→q8_K 量化 256 對齊限制，此模型不適用），後續可接上
ik 原生量化 GEMM 重啟（env `OLALA_FUSED_MOE_MAX_T`）。

## 官方量化版本驗證

官方（OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF）共發布 4 種量化：
`bf16`、`q8_0-safe2`、`q6_k`、`q5_k_m`。每種都以下列流程驗證
（ik 移植版 vs 官方 fork，同輸入 "The capital of France is"，5 token
prefill + 8 token 貪婪生成）：

| 量化 | tokenizer | prefill argmax | 8 生成 token | prefill logit 差 |
|---|---|---|---|---|
| bf16 | 一致 | 一致（12095） | 逐一相同 | 0.02% |
| q8_0-safe2 | 一致 | 一致 | 逐一相同 | 0.55% |
| q6_k | 一致 | 一致 | 逐一相同 | 0.58% |
| q5_k_m | 一致 | 一致 | 逐一相同 | ~0.7% |

生成序列（四種量化 ik 與 fork 全部相同）：
`."` → ` So` → ` the` → ` output` → ` is` → ` "` → `Paris` → `".`

logit 差異來自 ik 引擎的 8-bit 激活量化 GEMM（權重精度越高差異越小：
bf16 權重時僅 0.02%），屬精度特性而非錯誤。架構移植本身不限量化類型；
ik 引擎支援的量化類型（含 IQK 系列）均可載入 olala 模型。

## 精度說明

ik 的 IQK mul-mat 將激活量化為 8-bit（fork 為 fp32 激活），單層相對誤
差 ~1e-3，36 層傳播後 prefill top-1 logit 差 ~0.7%（16.44 vs 16.33），
top-6 集合一致，生成 token 序列一致。若需 fork 級精度，可為
`ssm_in`/`ssm_in_dyn`/attn 權重選用 F32 GEMM 路徑（犧牲速度）。

## 已知限制

- `GGML_OP_COUNT` 116 → 125；`ggml-rpc.h` 的 proto patch version 隨之
  +1（static_assert 綁定）。
- fused MoE 預設停用（見上）。
- M kernel 非 inplace 模式：每步多一次 state 複製（正確性優先，可再
  接 in-place 路徑）。
-Metal / Vulkan 等非 CPU backend 未移植（fork 的 Metal 路徑略過）。

## 安全提醒

本次上傳使用之 GitHub PAT 已在通訊中曝光，請於上傳後立即撤銷輪替。
