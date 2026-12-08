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

[điền: TTFT trung vị của A, B (reuse 0), B (reuse 256) và cache_n. Trước khi đo bạn dự đoán gì? Kết quả có khác dự đoán không, vì sao?]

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
