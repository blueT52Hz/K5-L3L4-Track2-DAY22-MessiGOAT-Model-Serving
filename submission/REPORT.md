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
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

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

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
