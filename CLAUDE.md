# CLAUDE.md — Tái tạo bài báo HPA-PPO

## Mục tiêu
Tái tạo bài: X. Li, B.-C. Zheng, W. Wang, W. Zhang, *HPA-PPO: A history-preview and attention-enhanced PPO for quadrotor attitude tracking*, Applied Mathematics and Computation 532 (2027) 130236, doi:10.1016/j.amc.2026.130236.
Bài không công bố code. Toàn bộ code ở đây được viết lại từ mô tả trong bài.

Người dùng trao đổi bằng **tiếng Việt**, nên trả lời bằng tiếng Việt.

## Phương pháp (tóm tắt)
- Residual RL: `u = u_pid + Δu_rl`. PID có Kp=[200,200,150], Ki=[0.8,1.0,1.2], Kd=[5,6,5].
- Động lực học: Eq.(1), mô hình quay thuần túy, đầu vào là mô-men. Tham số Table 3: I=[0.5,0.5,0.7], kf=0.3.
- Nhiễu: d1=-0.5sin(15t), d2=0.5cos(10t), d3=1.5sin(5t).
- Tham chiếu: φd=π/18·sin(1.2πt), θd=π/18·sin(1.2πt+π/3), ψd=π/12·sin(0.8πt+π/6).
- Chuỗi trạng thái: H token lịch sử `o_t∈R^15=[e, ė, η, Δu_{t-1}, Δu̇_{t-1}]`, sau đó P token xem trước `p∈R^6=[η_d, η̇_d]`.
- Policy: PreProcNorm (Linear→LN→ReLU) → cộng PE sin/cos và type embedding (0 = lịch sử, 1 = xem trước) → Transformer encoder 2 lớp (d=64, 4 head, FFN 128, dropout 0.1). Readout tại `f_{H-1}`, action = `tanh`, Gaussian chéo với log σ học được.
- PPO theo Table 1: batch 64, lr 3e-4, K=10, clip 0.2, γ=0.99, λ=0.95, c1=0.5, c2=0.01, max grad norm 0.5, 4000 bước/episode (dt=5 ms), H=64, P=128, 800 episode.

## Cấu trúc
- `hpa/env.py`: môi trường tự viết bằng NumPy, tích phân RK4. **Không dùng PyBullet.** `EnvConfig` chứa mọi tham số.
- `hpa/models.py`: HPAEncoder, MLPEncoder, ActorCritic.
- `hpa/ppo.py`: rollout, GAE, cập nhật PPO, vòng train.
- `hpa/gym_env.py`: wrapper Gymnasium cho baseline SB3.
- `train.py`: preset `paper` (đúng như bài) và `fast` (cho CPU: H=16, P=32, 4 epoch, critic MLP, lr 1e-3, ent 0). Cờ ablation: `--no-preprocnorm`, `--no-type-enc`.
- `train_baselines.py`: DDPG/TD3/SAC/DQN bằng SB3. Đã kiểm tra chạy được, **chưa huấn luyện**.
- `evaluate.py`: vẽ lại Fig.7, biểu đồ RMSE/MAE, `train_curves.png`; xuất `metrics.json` (`steady` = bỏ 2 s đầu).
- `sitl/offboard_mavsdk.py`: template PX4/MAVSDK, **chưa kiểm thử** (chưa có PX4). Từ 2026-11-25 nhất quán với env train: D của PID trên tín hiệu đo (đọc `pid_d_on_measurement` từ config của run; không có run thì mặc định như vậy, `--pid-d-on-error` để dùng Eq. 4), đổi vận tốc thân (p,q,r) ↔ đạo hàm góc Euler theo ZYX (đã kiểm tra với scipy), chuẩn hóa Δu/Δu̇ theo `normalize_obs`, wrap góc yaw. Env lệnh vận tốc góc sau này cũng phải dùng cùng cách tính D.
- Lệnh ngắn (từ 2026-11-24): `evaluate.py`, `plot_logs.py`, `visualize.py` không cần `--runs`; run mặc định nằm ở `DEFAULT_RUNS` (evaluate.py, visualize.py dùng chung) và `FIGS[n]["runs"]` (plot_logs.py; run chưa có thì bỏ qua). Khi có run mới (seed, baseline) thì cập nhật các danh sách này. `evaluate.py` lưu hình reward của nó là `train_curves.png` để không đè `fig4_reward.png` của plot_logs.
- `plot_stats.py` (từ 2026-11-25, người dùng yêu cầu): đọc **file console log** `runs/<tên>.log` (UTF-16 do Tee-Object, hoặc UTF-8), vẽ **mỗi đại lượng một hình riêng** bằng matplotlib cơ bản: `results/stats_<tên>/kl.png` (trục log), `clip.png`. Không đối số: 5 run preset paper; có đối số: tên run hoặc đường dẫn .log. Log preset fast cũ không có Clip nên chỉ vẽ KL.
- `plot_logs.py` (từ 2026-11-19): vẽ Fig. 4/5/6 theo kiểu bài từ `train_log.json`, sau khi train xong (người dùng không cần đồ thị theo dõi lúc train). Tính reward trung bình N episode cuối (mặc định 200, trong phạm vi 800 hoặc 400 episode) và % cải thiện `(R_ref − R_k)/|R_k|`. Cảnh báo nếu cấu hình env giữa các lần chạy khác nhau. Đọc được cả log SB3.
- `visualize.py` + `viz/` (từ 2026-11-19): PyBullet **chỉ để hiển thị** (cách A). Quy tắc "không dùng PyBullet cho vật lý" vẫn giữ. Dữ liệu lấy theo đúng đường của `evaluate.py`. Hiển thị dùng (φ, −θ, −ψ) vì PyBullet dùng hệ FLU. `quad.urdf` có quán tính Table 3 (phải nạp với cờ `URDF_USE_INERTIA_FROM_FILE`, nếu không quán tính thành 0). Cách B về sau (vật lý PyBullet: B1 chỉ quay với đầu vào mô-men, B2 6 bậc tự do với lực đẩy động cơ, B3 lệnh vận tốc góc) sẽ là một env mới cùng giao diện `QuadAttitudeEnv`, dùng lại `BulletScene` và URDF. PyBullet trên py3.11 đã có sẵn trên máy; đã cài thêm `imageio-ffmpeg`.
- `runs/`: preset paper seed 0: `hpa_paper_s0`, `ppo_paper_s0` (800 ep), `abl_none_s0`, `abl_type_s0`, `abl_ppn_s0` (400 ep); đối chứng input thô `raw_hpa_s0`, `raw_mlp_s0` (150 ep, từ 2026-11-24). Run preset fast cũ (`hpa`, `ppo`, `abl_none`; 80 ep, chỉ phạt Δu), `runs_old/` (input thô preset fast, thất bại) và kết quả của chúng trong `results/` đã dời vào `archive/fast_preset_2026-11-18/` (2026-12-06). `results/` giờ chỉ còn `paper/` và `stats_*`. `archive/raw_input_2026-11-21/`: thử input thô với các tùy chọn code **đã bị gỡ** (shared_proj, update=alg1, obs_angle_unit, du_obs), không chạy lại được.
- Reward trong hình và bảng (quyết định của người dùng ngày 2026-11-24): luôn dùng **reward thật đã log**, không quy đổi sang thang của bài. Chỉ ghi chú: với κ=1 trên mỗi độ PID cho ≈ −10 400, khớp điểm đầu ≈ −10 000 của Fig. 4/5/6. `evaluate.py` mặc định vẽ sai số theo dấu η − η_d như Fig. 7 (`--error-sign eq2` để đổi).
- `README.md` và `RESULTS.md`: tài liệu chi tiết bằng tiếng Việt.

## Giả định quan trọng (bài báo không nêu). Không đổi khi chưa có lý do.
1. **Chuẩn hóa Δu và Δu̇** (`normalize_obs=True`, tức Δu/scale = a_{t−1} và Δu̇·dt/scale = a_{t−1} − a_{t−2}; hằng số cố định, scale = 5 N·m). Chỉ 2 trong 5 nhóm đặc trưng; e, ė, η và token xem trước giữ thô vì cùng cỡ 0.01–0.7 (rad, rad/s). Nếu để thô thì Δu̇ (nhiễu khám phá chia dt = 5 ms, trị tuyệt đối TB ≈ 150) lấn át mọi đặc trưng khác: lớn nhất/nhỏ nhất ≈ 12 600 lần, chuẩn hóa còn ≈ 14 lần (sau train ≈ 280 so với ≈ 29 000, vì e giảm còn ≈ 0.0018 rad). Cả HPA lẫn MLP không học được với đầu vào thô; PreProcNorm không khắc phục được (LayerNorm chuẩn hóa theo token, không theo đặc trưng). Cờ `--raw-obs` để chạy lại kiểu của bài. Người dùng xác nhận 2026-11-25: về logic hợp lý. Hạn chế: e là đặc trưng nhỏ nhất. **Hệ quả: Fig. 5 ở đây đo PreProcNorm trên nền đầu vào đã chuẩn hóa, chỉ so thứ tự với bài, không so %.** Bảng số đo: RESULTS.md.
2. **D của PID lấy trên tín hiệu đo** (`pid_d_on_measurement=True`, tức `−Kd·η̇`). **Người dùng chấp nhận điểm lệch này ngày 2026-11-25, không cần chạy đối chứng Eq. 4.** Bài không nêu cách cài đặt; đây là suy luận gián tiếp: cách này cho PID **gần Fig. 7 hơn Eq. 4** (biên độ sai số sau quá độ, hình dạng sai số yaw), nhưng biên độ lớn hơn bài ≈20–30% và đỉnh quá độ pitch/yaw lại gần Eq. 4 hơn → **không được viết là "bài đã dùng cách này"** hay "khớp Fig. 7". Eq. 4 cho PID RMSE 0.30/0.56/0.73°, cách này 0.79/1.02/1.19°. Vẫn là PID thuần (derivative on measurement). Khi viết báo cáo phải nói rõ: mức cải thiện RL so với PID bị phóng đại một phần, so sánh giữa các RL không bị ảnh hưởng. Số liệu so sánh chi tiết: README mục 4.
3. Scale residual 5 N·m mỗi trục. Residual lý tưởng (bám hoàn hảo, có bù nhiễu) cần tối đa 4.0/4.6/4.7 N·m (roll/pitch/yaw), phần lớn để bù khâu −Kd·η̇ của PID; với PID Eq. 4 chỉ cần 1.6/1.5/2.2 N·m. Giới hạn 2 N·m bị bão hòa. HPA đã học sát mức này (RMS Δu sau 2 s 2.61/3.10/2.80 so với lý tưởng 2.62/3.06/2.70, không bão hòa).
4. Reward: κ=100 (e tính bằng rad), χ=0.001, ϖ=0.1. Từ 2026-11-18 phạt **u tổng** như Eq. 28 (`penalize_total_u=True`; `--penalize-du-only` để quay lại). Các run preset fast cũ (nay trong `archive/fast_preset_2026-11-18/`) dùng cách cũ (chỉ phạt Δu), nên return của chúng không so trực tiếp được với lần chạy mới. Khi học, reward nhân 0.1; return log ra là giá trị thô.
5. log σ khởi tạo = −2. Phạt −200 khi dừng sớm (góc >60° hoặc vận tốc góc >15 rad/s).
6. Token lịch sử và xem trước dùng hai phép chiếu PreProcNorm riêng (15→d và 6→d; d = 64 là số chiều mỗi token, số token không đổi). Ablation: bỏ PreProcNorm = giữ Linear, bỏ LayerNorm + ReLU; áp dụng cho cả actor lẫn critic (bài chỉ nói "policy network"). Type embedding khởi tạo N(0,1) mặc định PyTorch (bài không nêu; RMS ≈ 1 > PE 0.71).
7. Cập nhật PPO theo kiểu SB3: duyệt hết rollout K lần theo mini-batch.
8. Quyết định ngày 2026-11-19 (người dùng đã duyệt): giữ dropout 0.1 như Table 2, dù rollout ở chế độ eval còn update ở chế độ train (đo trên run fast `archive/fast_preset_2026-11-18/runs/hpa`: 8% mẫu bị clip trước bước gradient đầu tiên; `--dropout 0` để chạy đối chứng). Lần chạy chính dùng seed 0. DQN dùng DQN thường của SB3 với 125 action rời rạc chung, trong khi bài trích dẫn Branching DQN [36]; ghi là điểm lệch. `train_baselines.py` có `--seed`, `--save-every` (lưu `model_latest.zip`) và `--max-steps`; không có resume vì không lưu replay buffer.

## Kết quả hiện có (preset paper, seed 0; chi tiết trong RESULTS.md, hình trong `results/paper/`)
- Fig. 7 / mục 4.3, RMSE roll/pitch/yaw (độ): PID 0.79/1.02/1.19 · PPO-MLP 0.27/0.50/0.68 · **HPA-PPO 0.12/0.47/0.50**.
- Fig. 4 (TB 200 ep cuối, reward đã log): HPA-PPO −2114, PPO −5918 (+64.3%). Khớp định tính, trừ cú sụt sâu của PPO trong bài.
- Fig. 5: bản đầy đủ tốt nhất nhưng chênh +10.3/+22.6/+8.6% (bài 44.9/37.9/21.6%), cấu hình 1 không kém nhất. **Không cộng dồn như bài**: chỉ PPN ≈ None (+53, trong nhiễu, SE hiệu ≈ 105), chỉ Type < None (−442, ≈ 3.6 SE trong run nhưng chưa tính sai khác giữa seed); Type chỉ có ích khi có PPN (+235). Giả thuyết: không có LayerNorm, tín hiệu trạng thái trong token ≈ 0.2 bị type embedding (≈ 0.9) và PE (0.71) lấn át. Không được viết "type encoding có hại" hay "PPN cải thiện 1.9%". Cần seed 1, 2.
- Tổng quát hóa (2026-12-06, RESULTS.md mục "Vai trò của PID nền"): trên quỹ đạo tham chiếu ngẫu nhiên chưa thấy khi train, HPA chỉ còn 0.51–0.68° so với PID 0.68–0.80° (lợi thế ≈ 26 lần biến mất); tắt nhiễu thì yaw HPA xấu đi (học thuộc d₃). PID nền giữ an toàn khi residual sai tối đa (max |e| ≤ 5.3°). Không được viết HPA "tổng quát tốt".
- Số liệu đọc từ hình của bài (Fig. 9 SITL, Fig. 13 HITL) nằm trong README mục 1.
Ước tính tiến độ tái tạo: khoảng 55–60% (đã có Fig. 4, 5, 7; còn Fig. 6, nhiều seed, SITL, HITL).

## Việc tiếp theo (theo thứ tự ưu tiên)
1. ~~Chuyển sang `cuda`~~ — XONG (2026-11-18): update PPO chạy trên `--device` (mặc định auto), rollout luôn trên bản CPU `actor`, đồng bộ trọng số sau mỗi update. `--device cpu` cho kết quả trùng bit với code cũ. Preset `paper` HPA: 32 s/episode trên RTX 3050 (CPU: ~11 phút). `--resume` chạy tiếp từ `<out>/state.pt` (trọng số + Adam + log + RNG, khớp tuyệt đối với chạy liền); từ chối nếu config khác hoặc thư mục cũ không có `state.pt`. `train_baselines.py` có `--buffer-size` (mặc định 2e5 ≈ 2.8 GB; mặc định SB3 1e6 cần ~13.8 GB > 11.7 GB RAM).
2. ~~Seed 0 preset paper cho hpa, mlp, 3 ablation~~ — XONG. ~~evaluate + Fig. 4/5/7~~ — XONG (2026-11-24). Còn: seed 1, 2 cho 3 ablation và hpa (400 ep, ~3.4 h/run) để kết luận Fig. 5; sau đó mlp 800 ep. Nếu Type < None vẫn giữ ở 3 seed: thử khởi tạo type embedding std 0.02 (cần thêm cờ), chạy lại "chỉ Type" và bản đầy đủ.
3. Chạy `train_baselines.py` cho ddpg/td3/sac/dqn (Fig.6), rồi vẽ chung với HPA-PPO. Cần quyết trước: wrapper SB3 dùng reward chưa nhân 0.1 (PPO thì có nhân) → nên nhân 0.1 khi học, log return thô. Chạy thử `--episodes 2` để đo tốc độ.
4. Thêm vào `evaluate.py`: trung bình và độ lệch chuẩn qua nhiều seed; kiểm tra khả năng tổng quát trên tham chiếu khác (`random_reference`).
5. SITL: tạo môi trường lệnh vận tốc góc (`η̈=(ω_cmd−η̇)/τ`), huấn luyện lại, rồi thử với PX4 + Gazebo qua `sitl/offboard_mavsdk.py`. Tham chiếu yaw ở mục 4.4 là ψd=π/4·sin(0.2πt).

## Lệnh nhanh
Trên máy này dùng **`py -3.11`** (có torch 2.11 + CUDA, GPU RTX 3050 6GB, gymnasium, SB3). Python 3.9/3.12 chưa có thư viện. Không dùng f-string lồng cùng loại dấu nháy (cú pháp chỉ có từ 3.12).
```bash
pip install -r requirements.txt
python train.py --arch hpa --preset paper --seed 0 --out runs/hpa_s0
py -3.11 evaluate.py      # PID + DEFAULT_RUNS (paper preset) -> results/paper
py -3.11 plot_logs.py     # Fig. 4/5/6 với FIGS[n]["runs"] -> results/paper (người dùng muốn lệnh ngắn, 2026-11-24)
```
