# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Hoa Thanh Tùng (2A202603519) · Máy: Intel Core i5-1035G1 (4 nhân / 8 luồng, AVX-512), 16 GB RAM, Windows 10 Pro; GPU NVIDIA MX230 2 GB **không dùng** (bản build CPU) · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254, `llama-b12977-bin-win-cpu-x64`)
Model: **Qwen3-0.6B** (tier `smoke`: `unsloth/Qwen3-0.6B-GGUF` BF16, tự `llama-quantize` ra Q8_0 và Q4_K_M) · Ngày đo: 2026-12-08

> **Vì sao 0.6B, không phải 8B của đề.** Mình đã chạy Qwen3-8B trước (task 1–3 đủ, task 4 một phần). Trên laptop chỉ có CPU, một lượt prefill lạnh 3k token của 8B mất 174 s và một request mất 18 s, nên sweep 4 mức × 3 `-np` cần > 3 giờ và không mức nào đạt SLO. Vì vậy cả lab được **làm lại bằng Qwen3-0.6B**. Số 8B giữ trong `results/qwen3-8b/` (báo cáo đầy đủ: `results/qwen3-8b/REPORT-8b.md`) và tóm tắt ở **Phụ lục** cuối báo cáo.

## Khuyến nghị

**llama.cpp b12977 (CPU) + `Qwen3-0.6B-Q8_0.gguf` + `-np 1`**, prompt đặt khối system + 18 tool cố định ở đầu (mục 2). Q8_0 **qua gate** (KLD 0,0013, top-1 97,6 %, tiếng Việt 22/30 so với 21/30 của BF16) và decode 41.3 t/s (tg128), nhanh hơn BF16 1,63×. Q4_K_M nhanh hơn thêm 47 % nhưng **trượt** cửa 3 (tụt 4 câu), nên không ship.
**Tuy vậy, laptop này không đạt SLO đã ghi (TTFT p95 ≤ 2 s, ITL ≤ 100 ms) ở bất kỳ `-np` nào: không có knee** (`knee_rate = null` cho `-np` 1, 2, 4). Ngay khi rảnh, một request đã có TTFT 2,5 s. Goodput cao nhất chỉ 0,004 req/s. Chọn `-np 1` vì đó là đường duy nhất giữ ITL ≈ 100 ms (93–101 ms). Thêm slot tăng thông lượng (≈ 0,14 → 0,20 req/s) nhưng đẩy ITL lên 150–330 ms. Muốn đạt SLO 2 s thì cần máy có GPU; chỉnh cờ trên CPU này không đủ.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0.gguf` (qua gate) | `results/quant.json` |
| Số slot (-np) | 1 (giữ ITL ≈ 100 ms); không `-np` nào đạt SLO TTFT | `results/sweep.json` |
| Knee dưới SLO (req/s) | **không có**: `knee_rate = null` cho `-np` 1, 2, 4 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms (mặc định của đề) | `results/sweep.json` → `slo`; commit `a20b1b4` |

## 1 · KV calculator

Công thức (attention chuẩn, GQA): **bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes/phần tử**, đọc từ `config.json` (`servekit/kv.py`).
Hàm từ chối model MLA (`kv_lora_rank`), hybrid (`layer_types` có lớp không phải full attention) và sliding-window, vì công thức trên sẽ cho số sai với các model đó.

| Config | layers | kv_heads | head_dim | bytes/token (f16) | MiB @ 4096 (f16) | MiB @ 32k (f16) |
|---|---|---|---|---|---|---|
| **Qwen3-0.6B** | 28 | 8 | 128 | **114 688 (112 KiB)** | **448** | 3 584 |
| Qwen3-1.7B | 28 | 8 | 128 | 114 688 (112 KiB) | 448 | 3 584 |
| Qwen3-4B | 36 | 8 | 128 | 147 456 (144 KiB) | 576 | 4 608 |
| Qwen3-8B | 36 | 8 | 128 | 147 456 (144 KiB) | 576 | 4 608 |
| Qwen3-14B | 40 | 8 | 128 | 163 840 (160 KiB) | 640 | 5 120 |

Kiểm với llama-server b12977 (`-m Qwen3-0.6B-Q8_0.gguf -c 4096 -np 1 -v`, log ở `results/logs/`). Dòng `llama_kv_cache: size = …` in hai lần; lần đầu `KV buffer size = 0.00 MiB` là lượt thử "fit", nên mình lấy lần cuối:

| KV cache | Tính (MiB) | Server báo (MiB) | Lệch |
|---|---|---|---|
| f16 (`-ctk f16 -ctv f16`) | 448.00 | 448.00 (K 224 + V 224, 4096 cells, 28 layers) | +0.00 % |
| q8_0 (`-ctk q8_0 -ctv q8_0 -fa on`) | 238.00 | 238.00 (K 119 + V 119) | +0.00 % |

Hai con số khớp tuyệt đối vì llama.cpp cấp đúng `-c` = 4096 cell cho 28 lớp attention, mỗi lớp 8 KV head × 128 chiều, và không cộng overhead nào vào buffer KV. Với 8B (36 lớp), mình cũng đo được khớp 0,00 % (576 / 306 MiB, Phụ lục).
q8_0 tốn 34/32 byte/phần tử (32 int8 + 1 scale fp16 mỗi block 32), nên chỉ bằng 53 % f16 (238/448), không phải đúng 50 %.
Nhận xét: cỡ KV phụ thuộc vào số lớp và số KV head, **không** vào số tham số. 0.6B và 1.7B tốn KV/token như nhau. Với 0.6B, KV ở 4096 token (448 MiB) đã bằng ~70 % trọng số Q8_0 (610 MiB). Ở `-np 4` (`-c 16384`), KV là 1,75 GiB, gấp ~3 lần trọng số. Với model nhỏ, bộ nhớ chủ yếu nằm ở KV, không ở trọng số.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 2026-12-08 23:16, trước khi chạy `steps/2_prompt_order.py` với 0.6B):**
- **A**: `cache_n` ≈ 2.990, `prompt_n` ≈ 35–50 (giờ + câu hỏi). TTFT ≈ 2,5 s, theo số "1 request một mình" đo được khi warm-up sweep 0.6B. Trên CPU, batch nhỏ vẫn chậm.
- **B · reuse 0**: chỉ ~14 token đầu khớp cache (tới chữ số giờ đầu tiên khác nhau), nên `prompt_n` ≈ 3.020 mỗi lượt. TTFT = một lượt prefill lạnh, đoán 10–20 s (prefill 0.6B trên CPU này ~150–300 t/s), gấp A 4–8 lần.
- **B · reuse 256**: giống B · reuse 0. Vòng reuse của `server-context.cpp` chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên token giờ đổi ở đầu chặn mọi khớp phía sau. Với 8B mình đã thấy đúng như vậy (Phụ lục).

**Kết quả** (`results/prompt_order.json`): Qwen3-0.6B Q8_0, llama-server b12977 CPU, `-c 8192 -np 1`, 20 lượt đếm + 1 lượt khởi động không đếm cho mỗi biến thể, `n_predict` 8, `temperature` 0, `cache_prompt: true`, `id_slot: 0`.

| Biến thể | TTFT trung vị | TTFT min–max | `prompt_n` trung vị (min–max) | `cache_n` trung vị (min–max) |
|---|---|---|---|---|
| A · reuse 0 | **2522 ms** (2.52 s) | 2.03–2.93 s | 42.5 (35–51) | 2990 (2989–2992) |
| B · reuse 0 | **32006 ms** (32.01 s) | 30.63–38.72 s | 3018.5 (3011–3027) | 14 (13–16) |
| B · reuse 256 | **33260 ms** (33.26 s) | 30.81–40.28 s | 3018.5 (3011–3027) | 14 (13–16) |

- **Dự đoán đúng về cơ chế, đọc ra từ `cache_n`/`prompt_n`.** Ở A, ~2990 token lấy từ cache và mỗi lượt chỉ tính lại 42.5 token (giờ + câu hỏi). Ở B, chỉ 14 token đầu khớp cache (tới chữ số giờ đầu tiên khác nhau). Hơn 3.000 token còn lại phải prefill lại mỗi lượt. Đặt giờ lên đầu làm TTFT chậm **12.7×**. Cùng token, chỉ khác thứ tự.
- **`--cache-reuse 256` không cứu được B**: `cache_n` và `prompt_n` của B·reuse 256 giống hệt B·reuse 0 ở mọi lượt. TTFT trung vị chênh +3.9 %, chỉ là nhiễu: số token tính lại như nhau.
- **`--trim-demo`: `--cache-reuse` dùng để làm gì.** Prompt cũ có một ghi chú ca trước ở đầu, prompt mới bỏ ghi chú đó (giống việc cắt lịch sử). Với reuse 0, prompt mới có `cache_n` = 3 và TTFT 29940 ms (tính lại 3000 token). Với reuse 256, `cache_n` = 3002 và TTFT **377 ms** (chỉ tính lại 1 token). Reuse bỏ qua được đoạn token *thừa trong cache* rồi nối chunk khớp phía sau. Nó không bỏ qua được token *mới* trong prompt, nên cứu được việc cắt lịch sử nhưng không cứu được giờ đặt ở đầu.
- **So với dự đoán:** A 2.52 s (đoán ≈ 2,5 s), B 32.0 s (đoán 10–20 s). Prefill lạnh thực tế chỉ ~90 t/s khi có context 3k, chậm hơn 138 t/s đo bằng `llama-bench` pp512, vì attention với context dài tốn thêm.
- Kết luận cho Trợ lý Vận hành: luôn để khối system + 18 tool cố định ở **đầu** prompt, còn giờ và dữ liệu đổi theo lượt thì đặt ở **cuối**.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 2026-12-08 23:16:29; `results/quant.json` đo xong lúc 23:22:30): **mean KLD ≤ 0,10 · trùng token đầu ≥ 85 % · điểm tiếng Việt tụt ≤ 5 điểm % so với BF16.**
Lý do: 0.6B rất nhỏ nên mỗi bước quant làm lệch phân phối nhiều hơn 8B, vì vậy cửa 1 lỏng hơn ngưỡng mình dùng cho 8B (0,05 / 90 %). Cửa 3 vẫn chỉ cho phép tụt tối đa 1 câu (1 câu = 3,33 điểm).
Base KLD: **BF16 thật**. Base logits do mình tính bằng `llama-perplexity --kl-divergence-base` từ `Qwen3-0.6B-BF16.gguf` trên `data/logix/kld_text.txt`, `-c 512`, 8 chunk, rồi dùng cùng `-c` và cùng số chunk cho mọi bản.

`llama-bench -p 512 -n 128 -r 5` (5 lần lặp, mean ± stddev), CPU 4 luồng. KLD: `llama-perplexity --kl-divergence -c 512 --chunks 8`. Cửa 3: 30 task `vi_tasks.jsonl`, greedy (`temperature 0`, `seed 0`), `n_predict 32`, so với BF16.

| Bản | GiB | pp512 t/s | tg128 t/s | mean KLD | KLD p99 | trùng top % | PPL(Q)/PPL(base) | VN /30 | tụt VN | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M.gguf | 0.37 | 266.0 ± 16.9 | 60.77 ± 0.54 | 0.0602 | 0.535 | 85.59 | 1.0441 | 17 | **13.33 điểm** | **TRƯỢT** (cửa 3) |
| **Qwen3-0.6B-Q8_0.gguf** | 0.60 | 138.2 ± 1.3 | **41.33 ± 2.20** | 0.0013 | 0.013 | 97.60 | 0.9999 | 22 | −3.33 (hơn BF16 1 câu) | **QUA** |
| Qwen3-0.6B-BF16.gguf | 1.12 | 132.6 ± 2.8 | 25.34 ± 0.18 | 0 (base) | – | 100 (base) | 1.0000 | 21 | (tham chiếu) | QUA |

- **Q4_K_M trượt gate ở cửa 3**: 17/30 so với 21/30 của BF16, tụt 4 câu, gấp gần 3 lần ngưỡng 5 điểm. Cửa 1 thì Q4_K_M qua sát nút: KLD 0,060 ≤ 0,10 và top-1 85,59 % chỉ hơn ngưỡng 85 % 0,59 điểm. Kiểu lỗi nói lên nhiều điều: Q4_K_M trả lời "có" ở cả 3 câu luật COD (vi03, vi13, vi23), còn Q8_0 và BF16 đều đúng "Không". Q4_K_M cũng chép mã đơn thay cho biển số xe (vi11, vi21) và cộng sai tổng cân nặng (vi00: 1010 thay vì 910 kg). Như vậy cửa 1 (phân phối token) gần như qua, nhưng cửa 3 (việc thật) lộ ra lỗi. Đây đúng là lý do gate cần cả hai cửa.
- **Q8_0 qua gate.** KLD 0,0013 và top-1 97,6 %. Q8_0 đúng 22/30, hơn BF16 1 câu: với 30 câu, chênh 1 câu là nhiễu, không có nghĩa Q8_0 "giỏi hơn" BF16. Cả ba bản cùng sai 5 câu (vi05 quá tải, vi08 cộng giờ, vi17 ba số cuối điện thoại, vi19/vi29 luật hàng y tế). Đó là giới hạn của chính model 0.6B, không phải lỗi do quant.
- **Decode tăng theo đúng tỉ lệ kích thước** (bị giới hạn bởi băng thông bộ nhớ): BF16 → Q8_0 nhanh 1,63× (cỡ file nhỏ 1,87×), Q8_0 → Q4_K_M nhanh thêm 1,47× (cỡ file nhỏ 1,62×).
- **Prefill: BF16 → Q8_0 gần như không tăng** (133 → 138 t/s, +4 %, nằm trong sai số). Điều này khớp README: prefill bị giới hạn bởi tính toán, nên đọc ít byte hơn không giúp. **Nhưng Q4_K_M prefill nhanh gấp 1,92×** (266 t/s). Mình cho rằng lý do là kernel `CPU_REPACK` của llama.cpp cho Q4_K dùng AVX-512 VNNI (log ghi `REPACK = 1`), một đường tính khác chứ không phải do ít byte hơn. Với Qwen3-8B mình cũng thấy Q4_K_M prefill nhanh hơn Q8_0 2,29× (Phụ lục). Vậy trên CPU này, câu "quant không tăng tốc prefill" chỉ đúng cho Q8_0 so với BF16.
- Chọn **Q8_0**: bản nhanh nhất còn qua gate. Q4_K_M nhanh hơn 47 % ở decode nhưng trượt, nên không ship.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO: TTFT p95 ≤ 2 s · ITL ≤ 100 ms** (mặc định của đề). SLO này được ghi vào REPORT **trước khi chạy sweep 0.6B** (commit `a20b1b4` lúc 22:35; sweep chạy 22:37–23:11).

`results/sweep.json` · `steps/4_sweep.py --model models/Qwen3-0.6B-Q8_0.gguf --np 1 2 4 --min-levels 4`. Open-loop Poisson, seed 22 (cùng chuỗi đến cho mọi mức và mọi `-np`), 20 request mỗi mức, `ignore_eos`, `--n-predict 32`, `-c 4096 × -np`, warm-up mọi slot (2 vòng × `-np` request). Rate tự chọn = 0,5–1,25 × sức phục vụ của 1 slot (1 request một mình: TTFT 2,51 s, cả request 5,62 s). `--min-levels 4`: mỗi đường đo đủ 4 mức kể cả khi đã vỡ SLO, để thấy hình dạng đường.

| -np | 1 request một mình (TTFT) | rate (req/s) | p50 TTFT | **p95 TTFT** | ITL p50 / p95 | xong (req/s) | lỗi |
|---|---|---|---|---|---|---|---|
| 1 | 2.51 s | 0.089 | 2.97 s | **10.61 s** | 93 / 103 ms | 0.087 | 0 |
| 1 | | 0.133 | 6.82 s | **13.51 s** | 99 / 124 ms | 0.123 | 0 |
| 1 | | 0.178 | 19.00 s | **24.90 s** | 100 / 127 ms | 0.144 | 0 |
| 1 | | 0.222 | 19.07 s | **26.91 s** | 101 / 118 ms | 0.142 | 3 (> 30 s) |
| 2 | 2.79 s | 0.089 | 2.76 s | **10.18 s** | 152 / 252 ms | 0.087 | 0 |
| 2 | | 0.133 | 2.81 s | **10.52 s** | 150 / 240 ms | 0.130 | 0 |
| 2 | | 0.178 | 3.17 s | **11.44 s** | 164 / 244 ms | 0.167 | 0 |
| 2 | | 0.222 | 4.39 s | **11.87 s** | 166 / 247 ms | 0.202 | 0 |
| 4 | 2.69 s | 0.089 | 2.84 s | **6.92 s** | 169 / 515 ms | 0.087 | 0 |
| 4 | | 0.133 | 2.76 s | **4.83 s** | 164 / 364 ms | 0.129 | 0 |
| 4 | | 0.178 | 3.25 s | **10.12 s** | 332 / 450 ms | 0.159 | 0 |
| 4 | | 0.222 | 2.75 s | **9.93 s** | 325 / 574 ms | 0.208 | 0 |

- **Knee dưới SLO 2 s: không có, ở cả ba đường.** Ngay khi rảnh, một request đã có TTFT 2,5–2,8 s: trên CPU này, 0.6B vẫn mất ~2,5 s để tính ~40 token mới trên nền 3k token trong cache. Chỉ 1/20 request ở mức thấp nhất đạt SLO (goodput 0,004 req/s).
- **Thông lượng:** `-np 1` bão hoà ở ~0,14 req/s. Từ 0,178 req/s, số request xong mỗi giây thấp hơn số đến, p50 TTFT nhảy lên 19 s, và 3 request quá 30 s. `-np 2` và `-np 4` vẫn theo kịp tới 0,222 req/s (xong 0,20–0,21 req/s), nên thêm slot **có** tăng thông lượng với 0.6B.
- **Giá của slot (ITL):** ITL p50 đi từ 93–101 ms (`-np 1`, vừa đúng SLO 100 ms) lên 150–166 ms (`-np 2`) và 164–332 ms (`-np 4`). ITL p95 của `-np 4` lên tới 515–574 ms. Mỗi slot thêm vào là một chuỗi decode nữa tranh 4 nhân CPU.
- **Phân tích sau khi đo (không phải SLO đã cam kết):** đọc lại cùng dữ liệu với ngưỡng TTFT p95 nới ra thì: ≤ 8 s → chỉ `-np 4` có knee 0,133 req/s; ≤ 12 s → `-np 2` và `-np 4` có knee ≥ 0,222 req/s (mức cao nhất đã đo), `-np 1` có knee 0,089. Nếu chấp nhận SLO kiểu đó, `-np 2` là điểm cân bằng: ITL ~150–166 ms, thông lượng 0,20 req/s.
- p95 của 20 request là giá trị thứ 19, nên dễ bị 1–2 request xui đẩy lên. Ví dụ ở `-np 4`, mức 0,133 có p95 thấp hơn mức 0,089.

![Knee](../results/sweep.svg)

## Giới hạn

- **Model nhỏ hơn đề** (Qwen3-0.6B thay cho 8B), vì 8B không đo kịp trên CPU (Phụ lục). Knee và gate của 0.6B **không** áp dụng cho 8B.
- **Máy chỉ có CPU** (i5-1035G1, 4 nhân, laptop 2019, không dùng MX230 2 GB). Mọi số tốc độ chỉ đúng cho máy này. Trên máy có GPU, prefill nhanh hơn nhiều lần và kết luận về prefill (mục 3) có thể khác.
- **Tập đo nhỏ:** văn bản KLD chỉ 8 chunk × 512 token (văn bản LogiX tự sinh). Top-1 của Q4_K_M (85,59 %) chỉ hơn ngưỡng 85 % 0,59 điểm. 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn (1 câu = 3,33 điểm; Q8_0 "hơn" BF16 1 câu là nhiễu). Cửa 2 (context dài) không đo.
- **Máy không sạch:** Chrome và Zalo (~3,8 GB RAM) mở trong lúc đo. Laptop đã chạy liên tục hơn 6 giờ nên có thể bị nóng: tg của Q8_0 có stddev 2,2 t/s, pp của Q4_K_M ± 16,9 t/s.
- **Số lần lặp:** `llama-bench` 5 lần. Task 2 có 20 lượt mỗi biến thể nhưng chạy một lần. Sweep 20 request mỗi mức (p95 = giá trị thứ 19), một lần chạy, nên p95 nhảy không đơn điệu (`-np 4`: 6,92 → 4,83 s).
- **Script đã sửa so với starter** (đều có trong git): `servekit/server.py` (Windows không gửi được SIGINT → `terminate()`); `steps/3_quant.py` và `steps/4_sweep.py` (lưu checkpoint để chạy tiếp được; `--warmup-timeout`; `--min-levels`). Chạy với `PYTHONUTF8=1` vì console Windows không in được tiếng Việt.

## Phụ lục · Qwen3-8B (đề gốc), đo trước khi chuyển sang 0.6B

Số liệu đầy đủ: `results/qwen3-8b/` (`kv.json`, `prompt_order.json`, `quant.json`, báo cáo `REPORT-8b.md`), log sweep 8B ở `results/logs/` (không commit). Cùng máy, cùng llama.cpp b12977.

| Task | Qwen3-8B | Ghi chú |
|---|---|---|
| 1 · KV | 147 456 B/token; server 576,00 MiB (f16) / 306,00 MiB (q8_0) ở `-c 4096`, lệch 0,00 % | khớp tuyệt đối |
| 2 · Thứ tự prompt (Q4_K_M, 20 lượt) | A 9,15 s (cache_n 2990, prompt_n 42) · B·reuse 0 175,46 s (cache_n 14) · B·reuse 256 170,90 s (cache_n 14) | chậm 19×; reuse 256 không cứu được B |
| 3 · Quant (base = Q8_0, gate 0,05 / 90 % / 5) | Q4_K_M: tg 5,98 ± 0,35, pp 23,55, KLD 0,0154, top-1 90,39 %, VN 24/30 → qua · Q8_0: tg 3,72 ± 0,09, pp 10,28, VN 24/30 | không có base BF16 của GV |
| 4 · Sweep (SLO nới 15 s / 500 ms) | 0,027 req/s: p95 TTFT 35,45 s (`-np 1`), 55,31 s (`-np 2`), 21,85 s (`-np 4`); ITL 335 → 839 ms | không có knee; không đủ 4 mức |

Lý do đổi: prefill lạnh 3k token của 8B trên CPU này mất 174 s (17,4 t/s), decode 6 t/s. Riêng sweep 4 mức × 3 `-np` cho 8B đã cần > 3 giờ, nên mình chuyển cả lab sang 0.6B để có bộ số đầy đủ và nhất quán.
