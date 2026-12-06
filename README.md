# Tái tạo HPA-PPO: PPO tăng cường attention với chuỗi lịch sử–xem trước cho bám tư thế quadrotor

Bài gốc: X. Li, B.-C. Zheng, W. Wang, W. Zhang, *HPA-PPO: A history-preview and attention-enhanced PPO for quadrotor attitude tracking*, Applied Mathematics and Computation 532 (2027) 130236. doi:10.1016/j.amc.2026.130236

Bài báo **không công bố code** (mục "Data availability" ghi không dùng dữ liệu). Toàn bộ code trong thư mục này được viết lại từ mô tả của bài. Những chỗ bài không nêu rõ được ghi ở mục 4 (Giả định).

---

## 1. Tóm tắt bài báo

**Bài toán:** bám quỹ đạo tư thế (roll φ, pitch θ, yaw ψ) cho quadrotor khi có nhiễu ngoài.

**Ý tưởng chính, gồm 3 đóng góp:**

1. **Residual RL trên nền PID** (Eq. 3): `u = u_pid + Δu_rl`. PID đảm bảo hệ ổn định từ đầu, còn agent PPO chỉ học phần hiệu chỉnh cộng thêm.
2. **Policy dạng Transformer trên chuỗi "lịch sử + xem trước"** (Eq. 25):
   `s_t = (o_{t-H+1}, …, o_t, p_{t+1}, …, p_{t+P})`, với H=64 và P=128.
   - `o_t ∈ R^15 = [e, ė, η, Δu_{t-1}, Δu̇_{t-1}]` (Eq. 24) là quan sát phản hồi.
   - `p_t ∈ R^6 = [η_d, η̇_d]` (Eq. 26) là tham chiếu tương lai, đóng vai trò thông tin feedforward.
   - Self-attention học cách trộn phản hồi và feedforward một cách thích nghi.
   - Đọc ra tại vị trí `f_{H-1}` (token hiện tại, Eq. 22), không cần token [CLS].
3. **PreProcNorm** (Linear → LayerNorm → ReLU, Eq. 10–13) để đồng nhất thang đo giữa các đặc trưng, cộng thêm **type encoding** nhị phân (lịch sử = 0, xem trước = 1, Eq. 18–19) và positional encoding sin/cos (Eq. 17).

**Kết quả bài báo báo cáo:**
- Fig. 4: HPA-PPO hội tụ sau khoảng 100 episode, còn PPO-MLP chậm và dao động mạnh.
- Fig. 5 (ablation): bản đầy đủ có reward trung bình tốt hơn 44.9% so với bản không có cả hai module, 37.9% so với bản chỉ có type encoding, và 21.6% so với bản chỉ có PreProcNorm.
- Fig. 6: HPA-PPO tốt hơn DQN, DDPG, TD3 và SAC.
- Fig. 7: mô phỏng số, HPA-PPO giảm độ trễ pha, độ vọt lố và sai số xác lập so với PID và PPO.
- SITL (PX4 + Gazebo): RMSE yaw giảm từ 4.82° (PID) xuống 1.6° (−66.8%). So với PPO, RMSE giảm 70.2% (roll), 32.6% (pitch) và 54.2% (yaw).
- SITL, số đọc từ Fig. 9 (độ, roll/pitch/yaw): RMSE PID 2.47/2.54/4.82, PPO 1.78/1.81/3.49, HPA-PPO 0.53/1.22/1.60; MAE PID 2.18/2.19/3.82, PPO 0.84/0.88/2.21, HPA-PPO 0.38/0.62/1.22.
- HITL (Pixhawk FMUv5, khung ZD550): HPA-PPO có RMSE/MAE nhỏ nhất ở cả 3 kênh. Chữ trong bài không nêu số, nhưng Fig. 13 ghi số trên cột (độ): RMSE PID 1.68/1.91/1.98, PPO 0.84/0.81/1.12, HPA-PPO 0.51/0.62/0.52; MAE PID 1.43/1.63/1.76, PPO 0.69/0.66/0.93, HPA-PPO 0.44/0.54/0.38.

## 2. Cấu trúc code

```
hpa/env.py        Mô hình Eq.(1) + Table 3, nhiễu và tham chiếu của mục 4.3, PID Eq.(4), reward Eq.(28), RK4 với dt = 5 ms
hpa/models.py     PreProcNorm, PE, type embedding, Transformer encoder, readout f_{H-1}, actor tanh + log std, critic
hpa/ppo.py        PPO clip (Eq. 5–9), GAE, Algorithm 1
hpa/gym_env.py    Wrapper Gymnasium (input phẳng) cho các baseline SB3
train.py          Huấn luyện HPA-PPO / PPO-MLP / các biến thể ablation
train_baselines.py DDPG / TD3 / SAC / DQN (mục 4.2.2), dùng Stable-Baselines3
evaluate.py       Vẽ lại Fig. 7 và biểu đồ RMSE/MAE (Fig. 9/13), đường cong train (train_curves.png), xuất metrics.json
plot_logs.py      Đường cong học kiểu bài báo (Fig. 4/5/6) từ train_log.json, kèm reward trung bình 200 episode cuối và % cải thiện
sitl/offboard_mavsdk.py  Template offboard PX4/MAVSDK cho SITL/HITL (CHƯA kiểm thử)
visualize.py      Phát lại 3D kịch bản mục 4.3 bằng PyBullet (chỉ hiển thị), cửa sổ GUI hoặc video .mp4
viz/              BulletScene (scene.py), mô hình drone quad.urdf (quán tính Table 3) và quad_ref.urdf (bộ chữ thập tham chiếu)
```

Ánh xạ công thức sang code:

| Bài báo | Code |
|---|---|
| Eq. (1) động lực học | `QuadAttitudeEnv.f` |
| Eq. (3)–(4) PID + residual | `QuadAttitudeEnv.step`, `PID` |
| Eq. (5)–(9) PPO | `ppo_update` |
| Eq. (10)–(13) PreProcNorm | `PreProcNorm` |
| Eq. (14)–(16) MHA | `nn.TransformerEncoderLayer` (post-norm, giống Fig. 2) |
| Eq. (17) PE | `sinusoidal_pe` |
| Eq. (18)–(19) type encoding | `HPAEncoder.type_emb` |
| Eq. (20)–(23) readout | `HPAEncoder.forward` trả về `f[:, H-1]`; `ActorCritic.dist` |
| Eq. (24)–(26) trạng thái | `QuadAttitudeEnv._obs`, `preview`, `SeqBuilder` |
| Eq. (27) action tanh rồi nhân hệ số scale | `mu = tanh(...)`, `action_scale` |
| Eq. (28) reward | `QuadAttitudeEnv.step` |
| Table 1, Table 2 | `PPOConfig`, preset `paper` |

## 3. Cách chạy

```bash
pip install torch numpy matplotlib gymnasium   # thêm stable-baselines3 nếu chạy baseline, mavsdk nếu chạy SITL

# Cấu hình đúng như bài báo (H=64, P=128, batch 64, 10 epoch). Nên chạy trên GPU.
# Tên thư mục theo quy ước <tên>_s<seed>; KHÔNG dùng lại tên đã có (train.py ghi đè không hỏi).
py -3.11 train.py --arch hpa --preset paper --seed 0 --episodes 800 --out runs/hpa_paper_s0
py -3.11 train.py --arch mlp --preset paper --seed 0 --episodes 800 --out runs/ppo_paper_s0
# Ablation (Fig. 5, 400 episode)
py -3.11 train.py --arch hpa --no-preprocnorm --no-type-enc --episodes 400 --seed 0 --out runs/abl_none_s0
py -3.11 train.py --arch hpa --no-preprocnorm                --episodes 400 --seed 0 --out runs/abl_type_s0
py -3.11 train.py --arch hpa --no-type-enc                   --episodes 400 --seed 0 --out runs/abl_ppn_s0
# Baseline (Fig. 6, 400 episode); tên <algo>_s0 khớp với danh sách mặc định của plot_logs.py
py -3.11 train_baselines.py --algo sac --episodes 400 --seed 0 --out runs/sac_s0   # tương tự ddpg, td3, dqn
# Đánh giá và vẽ hình: lệnh ngắn, dùng các run preset paper mặc định, kết quả vào results/paper/
py -3.11 evaluate.py              # Fig. 7, RMSE/MAE (metrics.json), train_curves.png
py -3.11 plot_logs.py             # Fig. 4, 5, 6 kiểu bài báo (bỏ qua run chưa train, vd. baseline Fig. 6)
py -3.11 plot_logs.py --fig 5     # chỉ một hình
py -3.11 visualize.py             # 3D PID + PPO + HPA-PPO
py -3.11 plot_stats.py            # KL, clip theo episode từ runs/<tên>.log -> results/stats_<tên>/{kl,clip}.png
py -3.11 plot_stats.py hpa_paper_s0   # chỉ một run
# Run mặc định: DEFAULT_RUNS trong evaluate.py, FIGS[n]["runs"] trong plot_logs.py (sửa ở đó khi có run mới).
# Muốn dùng run khác thì chỉ định --runs (với evaluate.py, không có --out thì ghi vào results/):
py -3.11 plot_logs.py --fig 4 --runs PPO=runs/ppo_paper_s0 HPA-PPO=runs/hpa_paper_s0
# nhiều seed: NAME=runs/hpa_paper_s0,runs/hpa_paper_s1,runs/hpa_paper_s2  -> đường trung bình ± dải std
```

Preset `fast` (dùng cho lần chạy demo trên CPU): H=16, P=32, 4 epoch, critic MLP, lr=1e-3, entropy coef=0. Learning rate lớn hơn để bù cho số bước gradient ít hơn.

**Lưu ý chi phí:** với preset `paper`, phần update PPO chiếm ~98% thời gian. Update chạy trên GPU nếu có (`--device auto|cpu|cuda`, mặc định `auto`), còn rollout luôn chạy trên CPU. Đo trên RTX 3050 Laptop: **32 s/episode** (chỉ CPU: ~11 phút/episode). `--device cpu` cho kết quả giống hệt phiên bản trước.

**Màn hình khi train (PowerShell, vừa hiện vừa lưu log):**
```powershell
py -3.11 train.py --arch hpa --preset paper --episodes 800 --seed 0 --out runs/hpa_paper_s0 | Tee-Object -FilePath runs\hpa_paper_s0.log
```
```
================ HPA-PPO training ================
arch=hpa  PreProcNorm=on  TypeEnc=on  H=64  P=128  episodes=800  steps/ep=4000  seed=0
device: cuda (update) / cpu (rollout)     out: runs/hpa_paper_s0
(full config saved in runs/hpa_paper_s0\config.json)
==================================================
[HPA] Ep  12/800 | Reward -17234.5 | Best10 -17890.2 | Steps 4000 | ValLoss 3.476 | KL 0.0111 | Clip 0.081 | Std 0.134 | Time 0:06:30 | ETA 7:00:12
...
================ DONE: 800/800 episodes in 7:05:41 ================
```
`Reward` là tổng reward của episode. `Best10` là giá trị lớn nhất từ đầu đến giờ của trung bình trượt 10 episode gần nhất (tiêu chí lưu `best.pt`, hiện `-` trước episode 5). `ValLoss`, `KL`, `Clip`, `Std` lần lượt là value loss, KL, clip fraction và nhiễu khám phá. `ETA` là thời gian còn lại. Dòng `device:` phải là `cuda`; nếu là `cpu` thì mỗi episode mất khoảng 11 phút. Lỗi (stderr) chỉ hiện trên màn hình, không được ghi vào file `.log`. Nếu muốn ghi vào file và không hiện gì trên màn hình, dùng `cmd /c "py -3.11 train.py ... > runs\x.log 2>&1"`. Đừng gõ `2>&1` trực tiếp trong PowerShell 5.1. Khi đang chạy, đừng bấm chuột vào cửa sổ terminal (chế độ chọn chữ của Windows sẽ tạm dừng chương trình; bấm `Esc` để chạy tiếp).

**Chạy tiếp khi bị dừng:** thêm `--resume` với cùng lệnh và cùng `--out`; code đọc `<out>/state.pt` (trọng số, trạng thái Adam, log, trạng thái RNG) và chạy tiếp đúng như chưa từng dừng. Có thể tăng `--episodes` khi resume. Lệnh bị từ chối nếu cấu hình khác lần chạy gốc.

**Baseline SB3:** `train_baselines.py --buffer-size` mặc định 200 000 (≈2.8 GB RAM). Mặc định của SB3 (1 000 000) cần ≈13.8 GB với quan sát 1728 chiều. Các cờ khác: `--seed` (mặc định 0), `--save-every N` (mặc định 10: ghi `model_latest.zip` sau mỗi N episode; `model.zip` khi chạy xong), `--device`, `--max-steps` (chỉ dùng khi chạy kiểm tra ngắn). `train_log.json` có các trường `episode, ret, steps, time`, giống `train.py`. **Không lưu replay buffer**, nên baseline bị dừng giữa chừng phải chạy lại từ đầu (không có `--resume`).

## 4. Giả định (những điểm bài báo KHÔNG nêu)

| Mục | Bài báo | Giá trị chọn ở đây | Lý do |
|---|---|---|---|
| Bước tích phân | 20 s ứng với 4000 bước | dt = 5 ms, RK4 | suy ra trực tiếp |
| Thành phần D của PID | `K_d ė` (Eq. 4) | D lấy trên tín hiệu đo (`−K_d η̇`), cờ `pid_d_on_measurement`. **Điểm lệch được chấp nhận (2026-11-25)** | Bài chỉ cho Eq. 4, **không nêu cách cài đặt cụ thể**, nên đây là suy luận gián tiếp từ Fig. 7. So sai số PID (độ, dấu η − η_d) sau quá độ 2–10 s, min/max roll · pitch · yaw: bài (đọc từ Fig. 7) −0.9/+0.95 · −1.1/+1.1 · −1.7/+1.0; D trên tín hiệu đo −1.13/+1.24 · −1.34/+1.37 · −1.88/+1.18; Eq. 4 −0.50/+0.49 · −0.43/+0.46 · −0.67/+0.89. Cách của dự án **gần Fig. 7 hơn Eq. 4** về biên độ và về hình dạng sai số yaw (lệch về phía âm, đáy ở ≈2.2/4.7/7.2 s; Eq. 4 lệch ngược chiều), nhưng biên độ lớn hơn bài ≈20–30%. Ngược lại, đỉnh quá độ đầu của pitch/yaw trong bài (+4.2/+4.4) gần Eq. 4 (+3.9/+4.3) hơn cách của dự án (+3.7/+3.2). Vậy PID của bài có lẽ không phải đúng Eq. 4 nhưng cũng không chính xác là cách này (có thể có bộ lọc đạo hàm, tần số điều khiển khác, hay trọng số setpoint của D giữa 0 và 1). Đây vẫn là PID thuần (dạng *derivative on measurement*; PX4 cũng dùng dạng này) nhưng không đúng chữ của Eq. 4. Hệ quả: PID nền yếu hơn PID theo Eq. 4 khoảng 2–2.5 lần (RMSE 0.79/1.02/1.19° so với 0.30/0.56/0.73°), nên mức cải thiện của RL so với PID trông lớn hơn; so sánh giữa các phương pháp RL (Fig. 4/5/6) không bị ảnh hưởng vì dùng chung PID. HPA-PPO vẫn tốt hơn cả PID theo Eq. 4 (sau 2 s đầu: 0.03–0.04° so với 0.27–0.46°) |
| Hệ số scale của action | "scaling coefficients" | 5 N·m mỗi trục | Residual lý tưởng cần tối đa 4.0/4.6/4.7 N·m (roll/pitch/yaw), phần lớn để bù khâu −Kd·η̇ của PID (với Eq. 4 chỉ 1.6/1.5/2.2 N·m); giới hạn 2 N·m bị bão hòa |
| Trọng số reward κ, χ, ϖ | không công bố | 100, 0.001, 0.1 (e tính bằng rad) | Để số hạng sai số chiếm ưu thế. Với ϖ=1, nhiễu khám phá lấn át tín hiệu học |
| u trong reward Eq. (28) | "attitude control torque" (u tổng) | **u tổng = u_pid + Δu**, đúng như bài (từ 2026-11-18). Cờ `--penalize-du-only` để quay lại cách cũ (chỉ phạt Δu) | Đo với PID: số hạng sai số vẫn chiếm 93–99% reward. Return của PID đổi từ −17808 thành khoảng −17982, nên không so trực tiếp return với các lần chạy trong `runs/` (các lần đó chỉ phạt Δu) |
| Phân phối trạng thái đầu | Gaussian trung bình 0 | σ = 5° cho góc, 0.2 rad/s cho vận tốc góc | |
| Ngưỡng dừng sớm | "predefined" | 60°, 15 rad/s, phạt −200 | Cần phạt, nếu không agent sẽ có lợi khi kết thúc sớm (reward luôn âm) |
| Critic | không mô tả | cùng kiến trúc với actor (preset `paper`) hoặc MLP (preset `fast`) | |
| PPO-MLP | "2 lớp FC" | 2×256, tanh, input phẳng | |
| DQN (Fig. 6) | "DQN [36]"; [36] là *Action Branching Architectures* (Branching DQN, mỗi trục một nhánh); không nêu số mức rời rạc | DQN thường của SB3, rời rạc hóa chung 5 mức/trục → 5³ = 125 action | SB3 không có Branching DQN. Trong Fig. 6, DQN là đường kém nhất; kết luận này gần như chắc không đổi. Có thể bổ sung Branching DQN sau và chỉ chạy lại DQN |
| Dropout 0.1 với PPO | Table 2: 0.1 | giữ 0.1 | Rollout ở chế độ eval, update ở chế độ train, nên tỉ số π/π_old lệch khỏi 1 ngay cả trước bước gradient đầu tiên (đo trên run fast `archive/fast_preset_2026-11-18/runs/hpa`: 8% mẫu bị clip). Giữ để đúng Table 2; `--dropout 0` để chạy đối chứng |
| Seed | không nêu (mỗi hình 1 đường cong) | lần chạy chính dùng seed 0; `--seed` có trong cả `train.py` và `train_baselines.py` | Thêm seed 1, 2 là chặt chẽ hơn bài, không đổi phương pháp |
| log σ khởi tạo | không công bố | −2 (σ ≈ 0.135) | |
| Scale reward khi học | không công bố | 0.1 (return log ra vẫn là giá trị thô) | Ổn định việc học value |
| Công thức "% cải thiện reward" (Fig. 5) | không công bố | `(R_full − R_k) / \|R_k\| × 100%`, với R là reward trung bình 200 episode cuối trong phạm vi 400 episode (`plot_logs.py`) | Reward âm, nên chia cho trị tuyệt đối. Fig. 5 cắt `hpa_paper_s0` còn 400 episode đầu để làm cấu hình 4 |
| Kiểu hình Fig. 4/5/6 | | màu, kiểu nét, phạm vi trục x và vị trí chú thích chép theo hình của bài; làm mượt trung bình trượt 5 episode (`--smooth 1` để giữ giá trị thô) | Giá trị trục y không so được với bài (κ, χ, ϖ không công bố); chỉ so hình dạng, thứ tự và % |
| Đệm lịch sử đầu episode | không công bố | lặp lại `o_0` | |
| Token preview 6 chiều và history 15 chiều | một PreProcNorm `x∈R^n` | hai phép chiếu riêng (15→d, 6→d; d = 64 là số chiều mỗi token, số token giữ nguyên H=64 và P=128) | Hai loại token có số chiều khác nhau. Hệ quả phụ: nguồn của token (lịch sử/xem trước) đã được mã hóa qua phép chiếu riêng và qua PE, nên type embedding phần lớn là thông tin trùng lặp |
| Thang đo của Δu, Δu̇ trong `o_t` | đưa thô vào, để PreProcNorm xử lý (Δu̇ là "time derivative", tức sai phân chia dt) | **chuẩn hóa bằng hằng số cố định**: Δu/scale (= action a_{t−1}) và Δu̇·dt/scale (= a_{t−1} − a_{t−2}), scale = 5 N·m. Chỉ 2 trong 5 nhóm đặc trưng; e, ė, η và token xem trước (η_d, η̇_d) giữ thô. Cờ `--raw-obs` để dùng giá trị thô | Δu̇ thô lớn vì nhiễu khám phá độc lập mỗi bước bị chia cho dt = 5 ms: std(Δu) ≈ 0.68 N·m → std(Δu̇) ≈ 0.68·√2/0.005 ≈ 190, trị tuyệt đối TB đo được ≈ 150, trong khi e ≈ 0.012 rad. Đặc trưng lớn nhất/nhỏ nhất: thô ≈ 12 600 lần, chuẩn hóa ≈ 14 lần (lúc bắt đầu train); sau khi train ≈ 29 000 so với ≈ 280 lần (e giảm còn ≈ 0.0018 rad, Δu/5 tăng lên ≈ 0.5). Các đặc trưng còn lại đều là rad, rad/s, cỡ 0.01–0.7, không có đặc trưng vượt thang nên không chuẩn hóa (giữ gần bài; e, η không có hằng số chuẩn hóa tự nhiên). Thực nghiệm: với giá trị thô cả HPA và MLP đều không học được (RESULTS.md). LayerNorm của PreProcNorm chuẩn hóa theo từng token chứ không theo từng đặc trưng, nên không tách được một đặc trưng vượt thang. Hạn chế còn lại: e là đặc trưng nhỏ nhất dù quan trọng nhất, mạng tự khuếch đại qua W. **Hệ quả cho Fig. 5:** việc cân bằng thang (vai trò chính của PreProcNorm theo bài) đã được làm trước, nên ablation ở đây đo "PreProcNorm trên nền đầu vào đã chuẩn hóa"; chỉ so thứ tự với bài, không so % trực tiếp |
| Ablation Fig. 5: bỏ PreProcNorm | "removed in isolation", không nói thay bằng gì | giữ Linear (bắt buộc để chiếu lên d), bỏ LayerNorm và ReLU | Cách hiểu khác: chỉ bỏ LayerNorm, giữ ReLU |
| Ablation Fig. 5: phạm vi | "modules in the HPA-PPO policy network" | bỏ ở cả actor lẫn critic (critic cũng là bộ mã hóa HPA, cùng cờ) | Bài mơ hồ; có thể chỉ bỏ ở actor |
| Khởi tạo type embedding E | không công bố | mặc định PyTorch `nn.Embedding`: N(0, 1), RMS ≈ 1 mỗi phần tử (sau train vẫn ≈ 0.83–0.97) | Lớn hơn PE (RMS 0.71) và lớn hơn nhiều tín hiệu trạng thái khi không có PreProcNorm (≈ 0.2). Phương án khác cũng đúng với bài: std 0.02 như BERT/GPT (xem RESULTS.md, Fig. 5) |
| Dropout 0.1 trong RL | có | giữ; rollout ở chế độ eval, update ở chế độ train | |
| Số lần cập nhật mỗi rollout | Algorithm 1 | duyệt hết rollout K lần, theo mini-batch (giống SB3) | Các giá trị ở Table 1 trùng với mặc định của SB3 |

## 5. Kết quả

**Preset paper (seed 0)**, xem `results/paper/` và `RESULTS.md`. Kịch bản mục 4.3, RMSE roll/pitch/yaw: PID 0.79/1.02/1.19°, PPO-MLP 0.27/0.50/0.68°, **HPA-PPO 0.12/0.47/0.50°**. Reward trung bình 200 ep cuối: HPA-PPO −2114, PPO −5918 (+64.3%).

Fig. 5 (ablation, 1 seed) **chưa khớp bài**: bản đầy đủ tốt nhất, nhưng tác dụng của hai module không cộng dồn như bài. Chỉ PreProcNorm ≈ None (chênh nằm trong nhiễu), chỉ Type encoding kém hơn None; Type chỉ có ích khi đã có PreProcNorm. Phân tích (sai số chuẩn, độ lớn các thành phần của token, giả thuyết) trong RESULTS.md; cần seed 1, 2.

Hình và số reward dùng **đúng reward đã log khi train** (κ=100 với e tính bằng rad), không quy đổi. Giá trị tuyệt đối không so trực tiếp được với trục y của bài, vì bài không công bố κ, χ, ϖ; so sánh dựa trên % cải thiện, tốc độ hội tụ và RMSE/MAE. Ghi chú: Fig. 4/5/6 của bài đều bắt đầu ở ≈ −10 000; nếu tính sai số theo độ với κ=1 thì PID ở đây cho ≈ −10 400, gợi ý rằng bài dùng thang đó.

Kết quả cũ của preset fast (80 episode) nằm ở `archive/fast_preset_2026-11-18/results/`: PID 0.79/1.02/1.19°, PPO-MLP 0.35/0.65/0.68°, HPA-PPO 0.28/0.61/0.58°.

`evaluate.py` mặc định vẽ sai số theo dấu η − η_d như Fig. 7 của bài (`--error-sign eq2` để vẽ η_d − η theo Eq. 2); RMSE/MAE không phụ thuộc dấu.

## 6. Trực quan hóa 3D (PyBullet, chỉ hiển thị)

PyBullet **chỉ dùng để vẽ**: không có trọng lực, không bước mô phỏng, không va chạm. Quỹ đạo vẫn do môi trường NumPy tính, theo đúng cách của `evaluate.py` (cùng `load_run`, `rollout`, trạng thái đầu bằng 0, seed 123). Vì vậy hình 3D khớp với Fig. 7 và `metrics.json`; đã kiểm tra RMSE trên 20 s trùng với `metrics.json`.

```bash
py -3.11 visualize.py --mode gui                                                                         # cửa sổ, thời gian thực
py -3.11 visualize.py --mode gui --speed 0.25                                                           # chậm 4 lần
py -3.11 visualize.py --mode video --out results/attitude.mp4                                          # khoảng 0.33 s/khung hình
py -3.11 visualize.py --from-npz traj.npz --mode video --out x.mp4                                      # phát lại quỹ đạo đã lưu (--save-npz)
```
- Các drone đứng thành một hàng (PID luôn có mặt, sau đó là các `--runs`). Tay màu đỏ là phía trước. Bộ chữ thập đen mảnh có kim vàng là **tư thế tham chiếu η_d(t)**; khi bám kém thì hai bộ tay tách nhau.
- `--seconds` (mặc định 10 như Fig. 7), `--fps` (50), `--exaggerate k` (phóng to góc k lần, chỉ khi hiển thị, mặc định 1), `--no-ghost`.
- Quy ước góc: Euler hàng không, thứ tự ZYX (+φ nghiêng phải xuống, +θ mũi ngẩng lên, +ψ mũi quay phải). PyBullet dùng hệ FLU, nên khi hiển thị đổi thành (φ, −θ, −ψ). Đã kiểm tra bằng phép chuyển qua lại và xác nhận chiều của từng trục.
- TinyRenderer (dùng khi xuất video) không hỗ trợ trong suốt và chữ debug: bóng tham chiếu là bộ chữ thập đen, còn nhãn và thời gian được vẽ đè bằng Pillow.
- Chuẩn bị cho mô phỏng vật lý bằng PyBullet (cách B): `BulletScene` chỉ nhận chuỗi góc. `quad.urdf` có quán tính Table 3, nạp với cờ `URDF_USE_INERTIA_FROM_FILE`; khối lượng 1 kg là giá trị tạm vì bài không cho. Sau này một môi trường `hpa/bullet_env.py` có cùng giao diện với `QuadAttitudeEnv` sẽ dùng lại được cả hai.

## 7. SITL / HITL

`sitl/offboard_mavsdk.py` là template theo kiến trúc Fig. 10: vòng attitude ngoài (PID cộng residual RL) sinh lệnh vận tốc góc, sau đó PX4 bám vận tốc góc. Cần lưu ý:
- Policy huấn luyện trên mô hình mô-men (Eq. 1) **không dùng trực tiếp được** khi giao diện là lệnh vận tốc góc. Cần huấn luyện lại trên mô hình lệnh rate, hoặc fine-tune ngay trong SITL.
- Mục 4.4 đổi tham chiếu yaw thành `ψ_d = π/4 · sin(0.2πt)`.
- Template nhất quán với môi trường train: D của PID lấy trên tín hiệu đo (đọc từ `config.json` của run; `--pid-d-on-error` khi chạy PID thuần theo Eq. 4), vận tốc góc thân (p, q, r) của PX4 được đổi sang đạo hàm góc Euler theo thứ tự ZYX và lệnh được đổi ngược lại, Δu/Δu̇ chuẩn hóa như lúc train.
- Template này chưa được chạy thử vì môi trường hiện tại không có PX4/Gazebo.
