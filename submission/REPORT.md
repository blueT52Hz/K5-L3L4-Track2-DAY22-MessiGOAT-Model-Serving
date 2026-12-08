# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Hoa Thanh Tùng (2A202603519) · Máy: Intel Core i5-1035G1 (4 nhân / 8 luồng, AVX-512), 16 GB RAM, Windows 10 Pro; GPU NVIDIA MX230 2 GB **không dùng** (bản build CPU) · Engine + phiên bản: llama.cpp b12977 (commit 1579b0254, `llama-b12977-bin-win-cpu-x64`)
Model: Qwen3-8B (Q4_K_M, Q8_0 từ `Qwen/Qwen3-8B-GGUF`) · Ngày đo: 2026-12-08

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 15 s · ITL ≤ 500 ms (nới từ 2 s / 100 ms của đề, xem mục 4) | `results/sweep.json` → `slo` |

## 1 · KV calculator

Công thức (attention chuẩn, GQA): **bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes/phần tử**, đọc từ `config.json` (`servekit/kv.py`).
Hàm từ chối model MLA (`kv_lora_rank`), hybrid (`layer_types` có lớp không phải full attention) và sliding-window, vì công thức trên sẽ cho số sai với các model đó.

| Config | layers | kv_heads | head_dim | bytes/token (f16) | MiB @ 4096 (f16) | MiB @ 32k (f16) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114 688 (112 KiB) | 448 | 3 584 |
| Qwen3-1.7B | 28 | 8 | 128 | 114 688 (112 KiB) | 448 | 3 584 |
| Qwen3-4B | 36 | 8 | 128 | 147 456 (144 KiB) | 576 | 4 608 |
| **Qwen3-8B** | 36 | 8 | 128 | **147 456 (144 KiB)** | **576** | 4 608 |
| Qwen3-14B | 40 | 8 | 128 | 163 840 (160 KiB) | 640 | 5 120 |

Kiểm với llama-server b12977 (`-m Qwen3-8B-Q4_K_M.gguf -c 4096 -np 1 -v`, log ở `results/logs/`). Dòng `llama_kv_cache: size = …` in hai lần; lần đầu `KV buffer size = 0.00 MiB` là lượt thử "fit", nên mình lấy lần cuối:

| KV cache | Tính (MiB) | Server báo (MiB) | Lệch |
|---|---|---|---|
| f16 (`-ctk f16 -ctv f16`) | 576.00 | 576.00 (K 288 + V 288, 4096 cells, 36 layers) | +0.00 % |
| q8_0 (`-ctk q8_0 -ctv q8_0 -fa on`) | 306.00 | 306.00 (K 153 + V 153) | +0.00 % |

Hai con số khớp tuyệt đối vì llama.cpp cấp đúng `-c` = 4096 cell cho 36 lớp attention, mỗi lớp 8 KV head × 128 chiều, và không cộng overhead nào vào buffer KV.
q8_0 tốn 34/32 byte/phần tử (32 int8 + 1 scale fp16 mỗi block 32), nên chỉ bằng 53 % f16 (306/576), không phải đúng 50 %.
Nhận xét: cỡ KV phụ thuộc vào số lớp và số KV head, **không** vào số tham số. 0.6B và 1.7B tốn KV/token như nhau; 4B và 8B cũng như nhau. Nhờ GQA (8 KV head so với 32 query head ở 8B), KV chỉ bằng 1/4 so với MHA.
Với Qwen3-8B, mỗi slot 4096 token tốn 576 MiB ở f16: `-np 4` (`-c 16384`) cần 2,25 GiB KV, cộng ~4,7 GiB trọng số Q4_K_M, vẫn vừa 16 GB RAM.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 2026-12-08, trước khi chạy `steps/2_prompt_order.py`):**
- **A** (khối cố định ở đầu): từ lượt 2 trở đi, gần hết khối ~3.000 token nằm sẵn trong cache của slot 0. Dự đoán `cache_n` ≈ 2.950–3.000 và `prompt_n` chỉ vài chục token (giờ + câu hỏi). TTFT ngắn, vài giây trên CPU này.
- **B · reuse 0** (giờ ở đầu): giờ đổi mỗi lượt, nên prefix chung chỉ dài tới chữ số giờ đầu tiên khác nhau, khoảng 10 token. Dự đoán `cache_n` ≈ 10 và `prompt_n` ≈ 3.000 ở mọi lượt. TTFT bằng một lượt prefill lạnh, gấp A hàng chục lần.
- **B · reuse 256**: README đã nói `--cache-reuse` không cứu được B, và mình đồng ý. Vòng reuse chỉ bỏ qua token thừa trong *cache* để tìm chunk khớp. Nó không bỏ qua token *mới* của prompt. Token giờ đã đổi nằm ngay đầu prompt, nên không chunk nào phía sau được nối lại. Dự đoán giống B · reuse 0.

**Kết quả** (`results/prompt_order.json`): Qwen3-8B Q4_K_M, llama-server b12977 CPU, `-c 8192 -np 1`, 20 lượt đếm + 1 lượt khởi động không đếm cho mỗi biến thể, `n_predict` 8, `temperature` 0, `cache_prompt: true`, `id_slot: 0`. Chạy đủ **20 lượt**, không cắt xuống 10.

| Biến thể | TTFT trung vị | TTFT min–max | `prompt_n` trung vị (min–max) | `cache_n` trung vị (min–max) |
|---|---|---|---|---|
| A · reuse 0 | **9147 ms** (9.15 s) | 6.90–11.00 s | 42.5 (35–51) | 2990 (2989–2992) |
| B · reuse 0 | **175464 ms** (175.46 s) | 166.14–196.89 s | 3018.5 (3011–3027) | 14 (13–16) |
| B · reuse 256 | **170901 ms** (170.90 s) | 163.77–175.08 s | 3018.5 (3011–3027) | 14 (13–16) |

- **Dự đoán đúng về cơ chế, đọc ra từ `cache_n`/`prompt_n` chứ không chỉ từ TTFT.** Ở A, 2.990 trong khoảng 3.030 token lấy từ cache; mỗi lượt chỉ tính lại 35–51 token (giờ + câu hỏi). Ở B, chỉ 13–16 token đầu (`<|im_start|>system
Thời điểm hiện tại: 08:4…`, tới chữ số giờ đầu tiên khác nhau) khớp cache. Hơn 3.000 token còn lại phải prefill lại mỗi lượt. Đặt giờ lên đầu làm TTFT chậm **19×** (175 s so với 9 s). Cùng token, chỉ khác thứ tự.
- **`--cache-reuse 256` không cứu được B**, đúng như dự đoán: `cache_n` và `prompt_n` của B·reuse 256 giống hệt B·reuse 0 ở mọi lượt. TTFT trung vị thấp hơn 2,6 % (171 so với 175 s), nhưng đó là nhiễu nhiệt/máy chứ không phải reuse: số token tính lại như nhau. Lượt chậm nhất của B·reuse 0 (197 s) rơi vào lúc máy nóng. Vòng reuse của `server-context.cpp` chỉ bỏ qua token thừa trong cache để tìm chunk ≥ 256 token khớp. Nó không bỏ qua token mới của prompt. Token giờ đã đổi ở vị trí ~14 chặn mọi khớp phía sau.
- **Khác dự đoán:** mình đoán A chỉ mất "vài giây", thực tế là 9 s. Lý do: trên CPU này, prefill 40 token mới tốn ~200 ms/token (log server: 3,7–5,4 tok/s), chậm như decode, vì batch nhỏ không tận dụng được SIMD và mỗi token vẫn phải attention qua ~3k token trong cache. Ngược lại, prefill lạnh 3k token chạy 17,4 tok/s. Lượt lạnh đầu tiên của A (khởi động, không đếm) mất 174 s, đúng bằng B. Như vậy cache vẫn tiết kiệm 95 % TTFT, nhưng không đưa được TTFT xuống dưới 2 s trên máy này.
- Kết luận cho Trợ lý Vận hành: luôn để khối system + 18 tool cố định ở **đầu** prompt, còn giờ và dữ liệu đổi theo lượt thì đặt ở **cuối**. Đừng trông vào `--cache-reuse` để sửa một prompt có token thay đổi ở đầu. Phần `--trim-demo` (tuỳ chọn) không chạy vì thiếu thời gian: mỗi lượt lạnh mất ~3 phút.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 2026-12-08 19:27:50, trước lần đo đầu; `results/quant.json` đo lúc 20:37): **mean KLD ≤ 0,05 · trùng token đầu ≥ 90 % · điểm tiếng Việt tụt ≤ 5 điểm % so với bản lớn nhất.**
Lý do: Qwen3-8B lớn hơn 0.6B nhiều nên chịu quant tốt hơn, vì vậy mình đặt cửa 1 chặt hơn ví dụ của GV (0,10 / 85 %). Với 30 task, 1 câu = 3,33 điểm, nên ngưỡng 5 điểm nghĩa là chỉ chấp nhận tụt tối đa 1 câu.

> **Sai khác so với đề: base KLD là Q8_0, không phải BF16.** Không có file `Qwen3-8B-base.kld` của GV, và tự tính từ BF16 (~16 GB) thì không vừa RAM. Vì vậy base logits được tính bằng `llama-perplexity --kl-divergence-base` từ **Qwen3-8B-Q8_0** trên `data/logix/kld_text.txt`, `-c 512`, 8 chunk (file 620 MB, khớp cỡ GV nêu).
> Hệ quả: (1) KLD của Q4_K_M ở đây là KLD *so với Q8_0*. Nó thấp hơn KLD so với BF16 một chút, vì Q8_0 cũng lệch BF16 một ít (thường cỡ 0,001). (2) Dòng Q8_0 so với chính nó (KLD ≈ 0, top 99,95 %) chỉ là kiểm tra tính nhất quán, **không phải** một phép đo cửa 1 thật cho Q8_0. Khi có file của GV thì chạy lại với `--kld-base`.

`llama-bench -p 512 -n 128 -r 5` (5 lần lặp, mean ± stddev), CPU 4 luồng, llama.cpp b12977. KLD: `llama-perplexity --kl-divergence -c 512 --chunks 8`. Cửa 3: 30 task `vi_tasks.jsonl`, greedy (`temperature 0`, `seed 0`), `n_predict 32`.

| Bản | GiB | pp512 t/s | tg128 t/s | mean KLD (vs Q8_0) | KLD p99 | trùng top % | PPL(Q)/PPL(base) | VN /30 | tụt VN | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-8B-Q4_K_M.gguf** | 4.68 | 23.55 ± 0.33 | **5.98 ± 0.35** | 0.0154 | 0.178 | 90.39 ± 0.65 | 1.0118 | 24 | 0 điểm | **QUA** (cửa 1 + 3) |
| Qwen3-8B-Q8_0.gguf | 8.11 | 10.28 ± 0.07 | 3.72 ± 0.09 | (base) ≈ 0 | – | (base) 99.95 | 1.0000 | 24 | (tham chiếu) | QUA* |

\*Q8_0 qua cửa 3 vì là bản tham chiếu. Cửa 1 của Q8_0 không đo được vì nó chính là base (xem ghi chú trên). Cửa 2 (context dài) không đo, `door2_long_context = null`.

- **Q4_K_M qua gate.** Mean KLD 0,0154 dưới ngưỡng 0,05 rất xa. Trùng top-1 90,39 % chỉ **vừa** qua 90 %, và sai số ± 0,65 % lớn hơn khoảng cách tới ngưỡng. Đây là cửa sát nhất, nên với văn bản khác thì kết quả có thể trượt. Cửa 3: hai bản cùng đúng 24/30, sai **đúng 6 câu giống nhau** (vi15, vi19, vi29 loại `overload`/`medical`: trả "có" thay vì "không"; vi17, vi27 `phone3`: lấy 3 số cuối điện thoại sai; vi28 `time_add`: 11:00 thay vì 11:30). Vậy các lỗi này đến từ chính model 8B với prompt không suy nghĩ (`<think>` rỗng), không phải từ quant.
- **Decode:** Q4_K_M nhanh hơn Q8_0 **1,61×** (5,98 so với 3,72 t/s), gần với tỉ lệ kích thước 1,73× (8,11/4,68 GiB). Decode bị giới hạn bởi băng thông bộ nhớ: mỗi token phải đọc toàn bộ trọng số một lần.
- **Prefill: khác README.** README nói quant không tăng tốc prefill. Điều đó đúng trên GPU/Metal, nơi prefill bị giới hạn bởi tính toán. **Trên CPU này, Q4_K_M prefill nhanh hơn 2,29×** (23,55 so với 10,28 t/s). Lý do có thể là CPU 4 nhân yếu tới mức prefill vẫn phụ thuộc vào việc giải nén/đọc trọng số, cộng thêm kernel `CPU_REPACK` của llama.cpp cho Q4_K, dùng AVX-512 VNNI (log ghi `REPACK = 1`), không áp dụng cho Q8_0. Kết luận "quant không tăng tốc prefill" vì vậy **không** đúng trên máy này. Đây đúng là lý do phải tự đo.
- Ghi chú về độ ổn định: một mẫu tg của Q4_K_M rơi xuống 5,36 t/s (4 mẫu còn lại 6,07–6,18), nên stddev 0,35. Khả năng là do Chrome/Zalo đang mở hoặc máy nóng lên. Lần đo đầu (bị hệ thống dừng vì thiếu RAM khi chạy Q8_0) không được dùng.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO (ghi lúc 2026-12-08 20:41, trước khi chạy `steps/4_sweep.py`): TTFT p95 ≤ 15 s · ITL ≤ 500 ms.**
Vì sao không dùng 2 s / 100 ms của đề: số đo ở task 2 cho thấy máy này, khi **rảnh và chỉ có 1 request** với prefix đã nằm trong cache, cho TTFT trung vị 9,15 s và ITL ≈ 362 ms. SLO của đề vì vậy không đạt được ở bất kỳ mức tải nào, và knee sẽ là "không có" cho mọi `-np`, không so được gì. 15 s cho hàng chờ khoảng 6 s trên mức rảnh 9 s. 500 ms là ITL mà người dùng còn đọc kịp (≈ 2 token/s). Đây là SLO của *máy này*, không phải SLO nên ship cho người dùng thật: với SLO của đề, kết luận là máy này **không phục vụ được** Trợ lý Vận hành bằng Qwen3-8B.


### 4a · Qwen3-8B Q4_K_M: đo được một phần, **không có knee**, không đo xong kịp

Open-loop Poisson (`steps/4_sweep.py`, cùng seed 22 cho mọi mức), `ignore_eos`, `--n-predict 32`, `-c 4096 × -np`, warm-up mọi slot trước khi đo. Rate tự chọn theo 1 request một mình của `-np 1` (18,26 s/request → μ ≈ 0,055 req/s), 20 request mỗi mức, dừng một đường khi p95 TTFT > 2,5 × SLO = 37,5 s. Số liệu thô: `results/logs/sweep-auto-n20-curve-np1.json`, `…-np2.json`, `sweep-auto-n20-np4-partial.txt`.

| -np | 1 request một mình: TTFT / cả request | rate (req/s) | p50 TTFT | **p95 TTFT** | ITL p50 / p95 | xong (req/s) | goodput (req/s) |
|---|---|---|---|---|---|---|---|
| 1 | 7.88 s / 18.26 s | 0.027 | 12.16 s | **35.45 s** | 335 / 453 ms | 0.026 | 0.014 |
| 1 | | 0.041 | 46.61 s | **70.89 s** | 406 / 435 ms | 0.037 | 0.004 |
| 2 | 8.93 s / 20.24 s | 0.027 | 11.52 s | **55.31 s** | 839 / 1290 ms | 0.026 | 0.008 |
| 4 | 12.72 s / 23.17 s | 0.027 | – | **21.85 s** | 801 ms (p50) | 0.03 | 0.007 |

- **Không đường nào có knee dưới SLO 15 s:** ngay mức thấp nhất (0,027 req/s, chỉ ≈ 50 % sức phục vụ của 1 slot), p95 TTFT đã 22–55 s. Với Poisson, vài request đến sát nhau là đủ xếp hàng sau một request dài 18 s.
- **Giá của việc thêm slot (ITL):** ITL p50 tăng từ 335 ms (`-np 1`) lên 839 ms (`-np 2`) và 801 ms (`-np 4`), vượt SLO ITL 500 ms. Trên CPU 4 nhân, các slot chia nhau cùng phần tính toán, nên mỗi bước decode chậm gấp đôi mà số request xong mỗi giây không tăng (0,026–0,03 req/s ở mọi `-np`). `-np 4` có p95 TTFT thấp hơn ở mức này vì request mới không phải chờ slot trống, nhưng TTFT khi rảnh đã là 12,7 s và ITL thì vỡ SLO.
- **Vì sao không đo xong:** để có ≥ 4 mức cho mỗi đường, mình phải đo các mức ≤ 0,027 req/s. 10 request ở 0,008 req/s riêng thời gian chờ đến đã ≈ 21 phút, nên 3 đường × 4 mức ≈ 3 giờ. Lần chạy mức thấp (0,008 / 0,012 / 0,018 / 0,027, n = 10) bị dừng ở mức đầu của `-np 1`, chưa có điểm nào (`results/logs/sweep-8b-lowrate-partial.txt`). **Do chọn model 8B trên máy chỉ có CPU, task 4 không kịp với 8B**, nên knee bên dưới được đo bằng **Qwen3-0.6B**.

### 4b · Qwen3-0.6B Q8_0: knee

**SLO (ghi lúc 2026-12-08 22:33, trước khi đo 0.6B): TTFT p95 ≤ 2 s · ITL ≤ 100 ms**, đúng mặc định của đề. Với 0.6B, mỗi token rẻ hơn 8B khoảng 13 lần, nên SLO gốc có cơ hội đạt; không cần nới như ở 4a.
Bản quant: **Q8_0**. Mình không đo gate cho 0.6B. Số của GV (`reference/m4air16-qwen3-0.6b/quant.json`) cho thấy 0.6B Q4_K_M trượt cả cửa 1 lẫn cửa 3, còn Q8_0 qua, nên mình dùng Q8_0.

[điền kết quả sau khi đo 0.6B]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
