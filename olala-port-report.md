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

## 效能（本機：2× Sapphire Rapids，80 執行緒，無 GPU）

ik llama-bench（fa=1）對照 fork llama-bench（fa=1, repack=0）與模型卡
（MacBook M5）：

| 系統 | pp512 (t/s) | tg128 (t/s) | 備註 |
|---|---:|---:|---|
| 模型卡（M5） | 798 | 44 | 參考 |
| fork llama.cpp（本機 t=40） | 406.45 | 59.22 | 高度特化 kernel（in-place M op、prefill 分塊路徑、fused MoE、packed weights、bf16 GEMM） |
| ik 移植（本機 t=32） | 138.2 | 43.5 | 通用路徑（MUL_MAT/MUL_MAT_ID + raw-input MIMO kernel） |
| ik 移植（本機 t=48） | 148.1 | 42.4 | 本機最佳區間 |
| ik 移植（本機 t=40） | 92–120 | 36.6–36.9 | 與 fork 相同執行緒數對照 |

執行緒掃描（pp512/tg128）：t=16: 74/27、t=24: 121/38、t=32: 138/43.5、
t=40: ~120/37（變異大）、t=48: 148/42.4、t=56: 151/40.8、t=64: 150/40.4、
t=80: 54（prefill 崩潰）。

**差距分析**：fork 的速度優勢主要來自（1）MoE fused 單一 op（3 個
barrier 取代 ~14 個節點）與 packed/交錯權重、（2）Mamba3 kernel 的
in-place 模式與 chunked prefill、（3）bf16 投影 GEMV mega-kernel。移植
版目前使用 ik 通用 `MUL_MAT`/`MUL_MAT_ID` 與非 inplace raw-input
kernel，故 prefill 約 2.7×、decode 約 1.4× 落後。fused MoE op 已隨本
移植帶入但預設停用（依賴通用 `ggml_vec_dot_q8_0_q8_0`，ik 的 IQK
stub 不支援），後續可接上 ik 原生量化 GEMM 重啟（env
`OLALA_FUSED_MOE_MAX_T`）。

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
