# Kết quả preset `paper` (cập nhật 2026-11-24)

**Điều kiện:** đúng Table 1/2 (H=64, P=128, batch 64, K=10, lr 3e-4, critic Transformer), seed 0, chuẩn hóa Δu/Δu̇ (điểm lệch duy nhất có chủ đích), reward phạt u tổng. Hình và số: `results/paper/`.
Reward là **giá trị thật đã log khi train** (κ=100, e tính bằng rad; PID tất định cho −17 983). Bài không công bố κ, χ, ϖ nên giá trị tuyệt đối không so trực tiếp với trục y của bài; so sánh dựa trên % cải thiện, hình dạng đường cong và RMSE/MAE.

## Fig. 4: HPA-PPO và PPO-MLP (800 episode)

| | Reward TB 200 ep cuối |
|---|---|
| HPA-PPO | −2114 ± 531 |
| PPO-MLP | −5918 ± 996 |

HPA-PPO hơn PPO 64.3%. Trung bình trượt 10 ep của HPA-PPO: −11 146 ở ep 50, −4 751 ở ep 100, −2 954 ở ep 150, −2 443 ở ep 200; phần lớn cải thiện xảy ra trong 100–150 ep đầu (bài: hội tụ sau ~100 ep). PPO chững ở khoảng −7 000 đến −5 000 và dao động mạnh. **Khớp bài về định tính**, trừ cú sụt rất sâu của PPO quanh ep 150 trong bài (ở đây không có).

## Fig. 7: mô phỏng số mục 4.3 (trạng thái đầu 0, policy tất định, 20 s)

| Phương pháp | RMSE roll | RMSE pitch | RMSE yaw | MAE roll | MAE pitch | MAE yaw |
|---|---|---|---|---|---|---|
| PID | 0.789 | 1.022 | 1.194 | 0.702 | 0.850 | 0.999 |
| PPO-MLP | 0.265 | 0.499 | 0.681 | 0.161 | 0.147 | 0.312 |
| **HPA-PPO** | **0.121** | **0.467** | **0.498** | **0.036** | **0.075** | **0.092** |

Hình dạng sai số giống Fig. 7: PID dao động ±1–2° (lớn hơn PID trong bài ≈20–30%, xem README mục 4, dòng "Thành phần D của PID"), PPO ±0.5–1° với nhiều gai, HPA-PPO gần như phẳng sau quá độ đầu. Quá độ đầu (pitch ≈ −8.7°, yaw ≈ −7.8°) chủ yếu do tham chiếu bắt đầu khác 0, giống bài. RMSE pitch/yaw của HPA-PPO bị chi phối bởi quá độ này: bỏ 2 s đầu (`steady` trong `metrics.json`), RMSE còn PID 0.78/0.91/1.08, PPO 0.24/0.14/0.37, HPA-PPO **0.030/0.035/0.039**.

## Fig. 5: ablation (400 episode)

| Cấu hình | Reward TB 200 ep cuối | Bản đầy đủ hơn | Bài |
|---|---|---|---|
| 1. None | −2786 ± 538 | +10.3% | +44.9% |
| 2. Chỉ type encoding | −3228 ± 630 | +22.6% | +37.9% |
| 3. Chỉ PreProcNorm | −2733 ± 556 | +8.6% | +21.6% |
| 4. Đầy đủ | −2498 ± 555 | | |

Khớp: bản đầy đủ tốt nhất; bỏ PreProcNorm (cấu hình 2) kém rõ nhất; cấu hình 3 lên nhanh nhất ở 50 ep đầu. Không khớp: mức chênh nhỏ hơn nhiều, cấu hình 1 không kém nhất, và **tác dụng của hai module không cộng dồn**.

**So trực tiếp với None** (bài: suy ra từ 44.9/37.9/21.6%): chỉ PreProcNorm tốt hơn None 1.9% (bài 29.7%); chỉ Type encoding **kém hơn** None 15.9% (bài tốt hơn 11.3%). Xếp thành bảng 2×2 (reward TB ep 201–400):

| | Không Type | Có Type | Tác dụng của Type |
|---|---|---|---|
| Không PreProcNorm | −2786 | −3228 | −442 |
| Có PreProcNorm | −2733 | −2498 | +235 |
| Tác dụng của PreProcNorm | +53 | +730 | |

Tức là Type chỉ có ích khi đã có PreProcNorm, còn PreProcNorm chỉ có tác dụng lớn khi có Type (tương tác, không mâu thuẫn logic, nhưng khác bài: trong bài mỗi module một mình đều giúp). Đã kiểm tra `config.json` của 4 run: các cờ đúng.

**Độ bất định** (SE từ 10 khối 20 episode trong ep 201–400): None ±61, Type ±107, PPN ±86, đầy đủ ±80.
- PPN − None = 53, SE của hiệu ≈ 105: **nằm trong nhiễu**; thứ tự hai cấu hình này đảo khi đổi cửa sổ (ep 151–350: None > PPN). Chỉ được nói "không phân biệt được".
- None − Type = 442 (≈ 3.6 SE), thứ tự giữ ở mọi cửa sổ (151–350, 201–400, 251–400, 301–400). Đầy đủ − PPN = 235 (≈ 2 SE).
- SE này chỉ tính nhiễu giữa các episode **trong một run**, không tính sai khác giữa các seed, nên kể cả mức chênh −442 vẫn có thể chỉ do seed 0. **Cần seed 1, 2.**

**Giả thuyết cơ chế** (đã đo, chưa chứng minh). RMS mỗi phần tử của các thành phần cộng vào token lịch sử, đo trên model đã train:

| Run | Nội dung (tổng) | Phần thay đổi theo trạng thái | PE | Type embedding (lịch sử / xem trước) |
|---|---|---|---|---|
| None | 0.27 | 0.19 | 0.71 | — |
| Chỉ Type | 0.38 | 0.24 | 0.71 | 0.94 / 0.83 |
| Chỉ PPN | 0.91 | 0.57 | 0.71 | — |
| Đầy đủ | 1.14 | 0.68 | 0.71 | 0.97 / 0.85 |

1. PreProcNorm ≈ None: đầu vào đã chuẩn hóa (mục dưới), nên vai trò cân bằng thang của PreProcNorm phần lớn đã được làm trước. Tác dụng còn lại là LayerNorm đưa mỗi token về thang ≈ 1.
2. Type một mình làm hại: không có LayerNorm thì tín hiệu trạng thái chỉ ≈ 0.2, nhỏ hơn PE và bị type embedding (≈ 0.9, khởi tạo N(0,1) mặc định của PyTorch, sau train gần như không nhỏ đi) lấn át. Có PreProcNorm thì tín hiệu ≈ 0.7, ngang PE và Type, nên Type mới có ích.
3. Type phần lớn trùng lặp: nguồn của token đã được mã hóa qua PE (vị trí 0–63 / 64–191) và qua hai phép chiếu PreProcNorm riêng.

Hai yếu tố trong giả thuyết không do bài quy định: chuẩn hóa đầu vào (điểm lệch có chủ đích) và khởi tạo type embedding (bài không nêu). Ablation ở đây cũng bỏ module ở cả actor lẫn critic, và bỏ PreProcNorm nghĩa là giữ Linear, bỏ LayerNorm + ReLU (README mục 4).

**Bước tiếp:** chạy seed 1, 2. Nếu thứ tự Type < None vẫn giữ, thử khởi tạo type embedding std 0.02 (như BERT/GPT; đúng với bài ngang cách hiện tại), chạy lại "chỉ Type" và bản đầy đủ. Khi viết báo cáo, không viết "PreProcNorm cải thiện 1.9%" hay "type encoding có hại"; viết là với 1 seed PPN và None không phân biệt được, Type < None là điểm không khớp bài.

## Chuẩn hóa đầu vào và độ lớn các đặc trưng

Chỉ Δu, Δu̇ được chuẩn hóa, bằng hằng số cố định: Δu/5 = action a_{t−1}, Δu̇·dt/5 = a_{t−1} − a_{t−2} (dt = 20 s / 4000 bước = 5 ms, suy từ mục 4.1). Không mất thông tin, không cần lưu thống kê; train, đánh giá và SITL áp dụng giống nhau. Δu̇ thô lớn vì nhiễu khám phá độc lập mỗi bước (std ≈ 0.68 N·m) bị chia cho dt: std ≈ 0.68·√2/0.005 ≈ 190, trị tuyệt đối TB ≈ 150. Trị tuyệt đối TB từng nhóm đặc trưng trong token lịch sử:

| Đặc trưng | Bắt đầu train (σ = e⁻², thô) | Bắt đầu train (chuẩn hóa) | Sau train (hpa_paper_s0, chuẩn hóa) |
|---|---|---|---|
| e (rad) | 0.012–0.017 | như thô | 0.0018 |
| ė (rad/s) | 0.05–0.07 | như thô | 0.027–0.029 |
| η (rad) | 0.11–0.17 | như thô | 0.13 |
| Δu | 0.54 N·m | 0.11 | 0.50 |
| Δu̇ | ≈ 150 N·m/s | 0.15 | 0.053 (ngẫu nhiên) / 0.0095 (tất định) |
| Lớn nhất / nhỏ nhất | ≈ 12 600 | ≈ 14 | ≈ 280 (thô tương ứng ≈ 29 000) |

Token xem trước (η_d biên độ 0.17–0.26 rad, η̇_d biên độ 0.66 rad/s) không có đặc trưng vượt thang nên giữ thô. Về logic, cách chuẩn hóa này hợp lý (đúng thời điểm, không mất thông tin, trộn đơn vị không gây hại vì bài vốn đã trộn rad, rad/s, N·m). Hạn chế: e là đặc trưng nhỏ nhất dù quan trọng nhất, và càng nhỏ khi policy càng tốt; mạng tự khuếch đại qua trọng số của Linear.

## Đối chứng input thô (`--raw-obs`, 150 episode, preset paper, seed 0)

Cùng cấu hình với các run trên, chỉ khác là Δu, Δu̇ đưa vào thô như bài mô tả (`runs/raw_hpa_s0`, `runs/raw_mlp_s0`, chạy 2026-11-24). So với 150 episode đầu của run có chuẩn hóa (trung bình trượt 10 ep):

| Run | ep 50 | ep 100 | ep 150 | Tốt nhất | KL TB 50 ep cuối |
|---|---|---|---|---|---|
| HPA, input thô | −14 340 | −10 376 | −16 296 | −8 428 | 1.82 |
| HPA, chuẩn hóa | −11 146 | −4 751 | −2 954 | −2 474 | 0.11 |
| MLP, input thô | −23 679 | −25 127 | −26 802 | −19 050 | 0.16 |
| MLP, chuẩn hóa | −11 711 | −8 092 | −7 177 | −6 086 | 0.72 |

Đánh giá tất định checkpoint `best.pt` (mục 4.3), RMSE roll/pitch/yaw: HPA thô 0.52/0.61/0.77°, MLP thô 0.79/1.02/1.19° (trùng PID: residual ≈ 0), so với HPA chuẩn hóa 0.12/0.47/0.50°.

- **MLP với input thô không học được**, còn kém dần (PID ≈ −18 000); policy tốt nhất chỉ là PID.
- **HPA với input thô học được một phần** (lên ≈ −10 000 ở ep 100) rồi **sụp đổ** về ≈ −16 000; KL mỗi lần cập nhật cao gấp ~17 lần run có chuẩn hóa. PreProcNorm giúp được một ít so với MLP nhưng không giữ được việc học ổn định.
- Kết luận: với input thô, không tái tạo được Fig. 4. Chuẩn hóa Δu, Δu̇ là cần thiết trong cách cài đặt này (nguyên nhân: Δu̇ thô có trị tuyệt đối TB ≈ 150 do nhiễu khám phá chia dt; LayerNorm chuẩn hóa theo chiều ẩn của từng token chứ không theo từng đặc trưng đầu vào).

## Vai trò của PID nền và khả năng tổng quát (2026-12-06, ngoài bài báo)
Đánh giá tất định `best.pt`, trạng thái đầu 0, RMSE (độ) trong 2–20 s. Script tạm, chưa đưa vào repo.

Phân rã lệnh (RMS 2–20 s, N·m, roll/pitch/yaw): chỉ PID thì P 2.72/3.17/2.84, I ≈ 0.003–0.009, D (−Kd·η̇) 2.39/2.90/2.41; PID + HPA thì P 0.10/0.12/0.10, D 2.32/2.82/2.35, Δu 2.61/3.10/2.80 (Δu lý tưởng 2.62/3.06/2.70). Phần lớn lệnh do RL tạo ra, chủ yếu để bù khâu −Kd·η̇_d, feedforward và nhiễu.

1. **PID nền giữ an toàn khi residual sai** (|Δu| = 5 N·m, không dừng sớm): Δu = +5 hằng số RMSE 1.59/1.63/2.02; ±5 ngẫu nhiên mỗi bước 0.89/0.98/1.22; Δu = −5·sign(e) (đẩy ra xa tham chiếu) 1.57/1.69/2.17, max |e| 2.5/3.9/5.3°.
2. **Quỹ đạo tham chiếu chưa thấy khi train** (`Reference.random`: biên độ ×0.5–1.2, tần số ×0.6–1.2, pha ngẫu nhiên; 6 quỹ đạo, RMSE TB 3 trục): PID 0.68–0.80, PPO 0.55–0.67, **HPA 0.51–0.68**. Lợi thế ≈ 26 lần trên quỹ đạo huấn luyện **gần như biến mất** → policy học thuộc quỹ đạo và nhiễu cụ thể, chưa học được ánh xạ tổng quát từ token xem trước sang mô-men.
3. **Tắt nhiễu**: HPA yaw xấu đi 0.039 → 0.162 (vẫn bù nhiễu d₃ = 1.5 sin 5t dù nhiễu không còn) → phần bù nhiễu là học thuộc theo thời gian, không ước lượng từ trạng thái.
4. **Sai quán tính ±20%**: HPA vẫn tốt (0.04–0.07), PID và PPO gần như không đổi.

Hệ quả: kết quả Fig. 7 chỉ có giá trị trên đúng kịch bản huấn luyện (giống cách bài đánh giá). Muốn tổng quát hơn cần train với `--random-reference` (và pha nhiễu ngẫu nhiên `--random-dist-phase`).

## Chưa làm
Fig. 6 (DQN/DDPG/TD3/SAC), nhiều seed, SITL (Fig. 8–9), HITL (Fig. 12–13, cần phần cứng).

---

# Kết quả lần chạy demo (CPU 2 nhân, preset `fast`)

**Điều kiện chạy:** H=16, P=32 (bài báo dùng 64/128), 80 episode × 4000 bước, batch 64, 4 epoch, lr=1e-3, critic MLP, seed=0.
Mỗi phương pháp chỉ chạy **1 seed**. Đây là phép kiểm chứng tính đúng đắn của pipeline, chưa phải bản tái tạo đầy đủ các con số trong bài.

**Kịch bản đánh giá:** mục 4.3. Gồm quỹ đạo tham chiếu và nhiễu đa tần đúng như bài, trạng thái đầu bằng 0, policy chạy tất định (dùng mean). Thời gian 20 s. Đơn vị: độ.

| Phương pháp | RMSE roll | RMSE pitch | RMSE yaw | MAE roll | MAE pitch | MAE yaw |
|---|---|---|---|---|---|---|
| PID | 0.789 | 1.022 | 1.194 | 0.702 | 0.850 | 0.999 |
| PPO-MLP (residual) | 0.346 | 0.650 | 0.677 | 0.276 | 0.408 | 0.341 |
| HPA (không PreProcNorm, không type encoding) | 0.535 | 0.613 | 0.732 | 0.337 | **0.327** | 0.378 |
| **HPA-PPO** | **0.277** | **0.605** | **0.582** | **0.178** | 0.356 | **0.249** |

- So với PID, HPA-PPO giảm RMSE 64.9% / 40.8% / 51.3% (roll/pitch/yaw).
- So với PPO-MLP, HPA-PPO giảm RMSE 19.9% / 6.8% / 14.0% và MAE 35.5% / 12.7% / 26.9%.
- Return trung bình 20 episode cuối khi huấn luyện: HPA-PPO −6939, ablation −7466, PPO-MLP −8733. PID tất định đạt −17808.

Hình (đã dời vào `archive/fast_preset_2026-11-18/results/`): `fig4_reward.png` (giống Fig. 4/5), `fig7_tracking.png` (giống Fig. 7), `metrics_bar.png` (giống Fig. 9/13).

## So với bài báo

**Các điểm khớp về mặt định tính:**
- Residual RL cải thiện rõ so với PID: giảm độ trễ pha và sai số dao động theo chu kỳ (Fig. 7).
- HPA-PPO tốt hơn PPO-MLP ở cả 3 kênh.
- Bỏ PreProcNorm và type encoding làm kết quả kém đi, và việc học kém ổn định hơn (KL ở episode cuối tăng vọt lên 3.8). Điều này khớp với nhận xét của bài rằng PreProcNorm giúp ổn định.

**Các điểm chưa khớp hoặc chưa kiểm chứng được:**
- Bài báo cho rằng HPA-PPO hội tụ sau khoảng 100 episode, nhanh hơn hẳn PPO. Ở đây, trong khoảng 30 episode đầu, HPA-PPO **không nhanh hơn** PPO-MLP; nó chỉ vượt lên ở giai đoạn sau. Mức chênh cuối cùng (khoảng 20%) cũng nhỏ hơn nhiều so với Fig. 4. PPO-MLP trong bài có lẽ yếu hơn vì nhận đặc trưng thô (xem điểm tiếp theo).
- **Phát hiện quan trọng:** nếu đưa Δu và Δu̇ thô vào như bài mô tả, thì Δu̇ ≈ ±130 (sinh ra từ nhiễu khám phá chia cho dt) lấn át mọi đặc trưng khác. Khi đó *cả* HPA-PPO lẫn PPO-MLP đều không học được gì sau 40 đến 100 episode, kết quả ngang PID (log trong `archive/fast_preset_2026-11-18/runs_old/`). PreProcNorm (LayerNorm đặt sau Linear) không khắc phục được vấn đề này. Vì vậy code mặc định chuẩn hóa hai đặc trưng đó (cờ `--raw-obs` để quay lại cách của bài).
- Chưa chạy các phần sau: ablation 2/3 (chỉ type encoding, chỉ PreProcNorm), so sánh với DQN/DDPG/TD3/SAC (code đã có trong `train_baselines.py`), SITL và HITL.
- Chỉ có 1 seed nên chưa có khoảng tin cậy.

## Để tái tạo đầy đủ (khuyến nghị chạy trên GPU)

```bash
# seed 0 đã xong (xem phần đầu file); còn seed 1, 2:
for s in 1 2; do
  py -3.11 train.py --arch hpa --preset paper --seed $s --episodes 800 --out runs/hpa_paper_s$s
  py -3.11 train.py --arch mlp --preset paper --seed $s --episodes 800 --out runs/ppo_paper_s$s
  py -3.11 train.py --arch hpa --preset paper --seed $s --episodes 400 --no-preprocnorm --no-type-enc --out runs/abl_none_s$s
  py -3.11 train.py --arch hpa --preset paper --seed $s --episodes 400 --no-preprocnorm --out runs/abl_type_s$s
  py -3.11 train.py --arch hpa --preset paper --seed $s --episodes 400 --no-type-enc --out runs/abl_ppn_s$s
done
for a in ddpg td3 sac dqn; do py -3.11 train_baselines.py --algo $a --episodes 400 --seed 0 --out runs/${a}_s0; done
py -3.11 evaluate.py && py -3.11 plot_logs.py && py -3.11 plot_stats.py
```
