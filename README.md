# aoiq-lab — Tuổi thông tin trong hàng đợi G/G/1/C

Mô phỏng chính xác bài báo **Daming Cao, "A Recursive
Characterization of Age of Information in G/G/1/C Queues"**
(arXiv:2612.28057, nộp 17/12/2026; đã đọc abstract + toàn văn HTML
Mục I–VII và Phụ lục A–C).

Bài toán: cập nhật trạng thái đến theo quá trình renewal (khoảng đến
`X`), phục vụ FCFS không chiếm quyền (thời gian phục vụ `T`), dung
lượng `C` gồm cả gói đang phục vụ, gói đến khi đầy bị loại. **Tuổi
thông tin** `Δ_C` là thời gian từ lúc sinh của cập nhật mới nhất đã
giao. Thêm chỗ chứa giảm mất gói nhưng bắt gói tươi chờ sau nhiều
việc cũ hơn — hai tiêu chí tuổi trung bình và `P(Δ_C > h)` có thể
chọn dung lượng tối ưu khác nhau. Bài báo xác định toàn bộ luật tuổi
dừng bằng hai đệ quy ngược theo vị trí gói tại thời điểm rời hệ,
cho cách tính hữu hạn khi một đầu vào có hàm sinh xác suất hữu tỉ,
cận xấp xỉ chứng nhận khi không, và rút tối ưu dung lượng toàn cục
về một tập ứng viên hữu hạn bằng quá trình workload so sánh.

Repo này cài đặt và kiểm chứng bằng số hữu tỉ chính xác (`Fraction`)
những phần kiểm chứng được, với **ba đường tính độc lập** cho cùng
một luật tuổi:

- **Đệ quy ngược vị trí** (Theorem 1, pt. 4–10): đồng hồ đến đếm
  ngược vật lý, cân bằng tại thời điểm rời hệ (8), hạng tử cục bộ
  `b_j/d_j` (9)–(10), đệ quy `a_j = b_j + G(z)a_{j+1}`,
  `e_j = d_j + e_{j+1}G(zQ)`, luật tuổi là đa thức hệ số hữu tỉ.
- **Chuỗi admission xuôi** (Phụ lục A, Lemma 2, pt. 40): trạng thái
  sau admission `(n, r)`, khoảng admission kế tiếp qua số renewal
  `u_v`, xả hàng đợi từng slot.
- **Cân bằng post-offer** (Mục IV-B2, pt. 12–13): đồng hồ phục vụ
  hữu tỉ (ở đây bị chặn), chỉ mức đầy cần hàng timestamp `η_C`.

Cùng với: hỗn hợp hình học Proposition 4 + quy tắc tối ưu cục bộ
(28) + luật tăng trưởng Theorem 4; cận workload Lemma 1 (22)–(25) và
tìm kiếm hữu hạn Theorem 3; tọa độ có dấu Lemma 3 cho ví dụ hữu tỉ
Mục VII-A (đánh giá chính xác tại `z` hữu tỉ qua khối tăng cường
(11), Bảng I qua DFT float); cận cắt cụt chứng nhận Proposition 2
và Bảng II; ví dụ cùng mô-men Mục VII-C; ví dụ Remark 1 về tiền tố
hữu hạn không quyết định được `p_Δ(1)`.

Ranh giới ghi rõ: đường chính xác yêu cầu `X, T` support hữu hạn;
ví dụ VII-A mean/violation lấy bằng DFT float trên vòng tròn đơn vị
(throughput và giá trị tại `z=1/2` là hữu tỉ chính xác); Bảng II
giá trị capped là float (post-offer, tiền tố khoảng đến chính xác)
còn cận (17) tính theo công thức với `κ̃` từ throughput float;
`λ_2` của VII-C là tổng chuỗi float cắt cụt (đuôi ~`4/60000²`).

Thư viện chuẩn thuần, 29 test (~16 giây), benchmark 15 bảng
(~80 giây).

## Phát hiện chính (benchmark 15 bảng)

- **Ba đường tính khớp tuyệt đối** trên mọi ca kiểm tra (đa thức
  luật tuổi, throughput, hệ số tới tuổi 14), và Monte Carlo khớp
  (mean chính xác `4,9845` so MC `4,9865`). Kiểm tra nội bộ:
  `Σ_j b_j(1) = 1`, `a_0(1) = 1`, `e_0(1) = π_0` đều tuyệt đối.
- **Hai tiêu chí chọn dung lượng khác nhau.** Khoảng đến bùng nổ
  (`X∈{1,11}`, `μ_X=3`, `T∈{1,2}`): tuổi trung bình tối ưu tại
  `C=1` (`5,452`, tăng đơn điệu theo `C`) nhưng `V_8` tối ưu tại
  `C=4` (`0,2370` so `0,2524` tại `C=1`), trong khi throughput vẫn
  tăng tới `C=8` và blocking giảm `0,286 → 0,004`. Thêm chỗ chứa
  mua độ tươi deadline bằng tuổi trung bình, không mua cả hai.
- **Quá tải thì dung lượng là thuốc độc tuyến tính.** Tải bão hòa
  (`μ_X=1,25 < μ_T=3`): từ `C=2` throughput chạm trần `1/μ_T=1/3`
  và mỗi chỗ thêm cộng đúng `μ_T=3` vào tuổi trung bình
  (`6,97 → 24,97` tại `C=2..8`), `V_8` chạm `1`. Tải cân bằng
  `μ_X=μ_T=2` cũng vậy theo hướng mềm hơn: mean `3,11 → 9,42`,
  `V_8` `0 → 0,544` khi `C=1..8` dù blocking giảm `0,27 → 0,03`.
- **Hình học: luật tăng trưởng sắc sớm.** `p=1/4, γ=1/2`:
  `C_h = 1/2/3/5/10/19` tại `h=4/8/16/32/64/128` (quy tắc (28)
  khớp quét brute-force), xấp xỉ Theorem 4
  `c(h+1) + log(h+1)/(2ℓ_*)` với `c=0,14028, ℓ_*=1,8130` lệch
  dưới `0,7` chỗ tới `h=800`, và `V_*(h)/(b^{h+1}/η) = 1,0000`
  từ `h=100`. Remark 4 tái lập nguyên văn: mean `27/5, 91/17, 11/2`
  và `V_8 = 0,173953/0,164058/0,175516` tại `C=1, 2, ∞` — điểm
  trong thắng cả hai đầu mút ở cả hai tiêu chí.
- **Cận workload chứng nhận được nhưng yếu ở deadline dài.**
  Tìm kiếm Theorem 3 dừng tại `K=3` (mean, bursty), `K=8`
  (`h=8`, argmin `C=4`, `l_8=0,24309` so best `0,23695`), nhưng
  `h=16` phải tới `K=16` và cân bằng `h=8` tới `K=7`: cận
  `l_K = 0` cho tới khi cap workload `m_K` đủ lớn để biến so sánh
  `D_{m_K}` có thể vượt `h` — chứng nhận đúng nhưng phải quét
  gần hết vùng mà đáp án đã rõ.
- **Bảng I và II tái lập nguyên văn.** VII-A: `Q` Lemma 3 khớp từng
  phân số (kể cả phần tử âm `-297/202` và `11/10 > 1`),
  `b_0=0,27044034`, `b_1=0,14948830`, `a_0=0,33327390`,
  `e_0ℓ=0,13798827`, `H_2(1/2)=0,23667514`, `G(1/2)=4070/9683`;
  throughput/mean/`V_8` cả 6 dung lượng khớp Bảng I tới 8 chữ số.
  VII-B: cả 5 hàng Bảng II khớp (capped `0,12714410 → 0,13270654`,
  cận `0,109503207 → 0,000022800` khi `M=8 → 128`).
- **Cùng hai mô-men, dung lượng tối ưu ngược nhau (VII-C).**
  Phục vụ đuôi đa thức (34) (`E T=2, E T²=6` như hình học
  `γ=1/2`): `V_1(128)=5,40102e-5 < λ_2 f_T(128)=5,63364e-5` với
  `λ_2=0,23985215127` trong khoảng bài báo, nên `C=1` tối ưu;
  phục vụ hình học cùng mô-men cho `C_128=19`. Mô-men không quyết
  định dung lượng — đuôi mới quyết định.
- **Remark 1 đo được:** hai luật phục vụ cùng tiền tố và cùng mean
  cho `p_Δ(1)` khác nhau (`1/24` so `1/23` tại `n=20`, khớp công
  thức `P(T=1)/(2E⌈T/2⌉)`), khe hở giảm như `~1/n²`
  (`0,00549/0,00181/0,00053` tại `n=10/20/40`) — trung bình ma trận
  `G(S)` trong Proposition 1 không thay được bằng tiền tố hữu hạn.
- **Phương sai phục vụ tại mean cố định** (`μ_X=3, μ_T=2`):
  `T=2` hằng thì mọi `C` hòa (trường hợp `P(T>X)=0`);
  `T∈{1,3}` thì `C=2` thắng mean; phương sai `≥4` thì `C=1` thắng
  cả mean lẫn `V_8`, và `V_8` tăng đơn điệu theo `C`.

## Chạy

```bash
python3 -m unittest discover -s tests
python3 -u benchmarks/bench_aoiq.py
```

## English summary

Exact rational simulation of the stationary age of information in
slotted FCFS G/G/1/C queues with blocking (arXiv:2612.28057). The
age law is computed three independent exact ways — the backward
packet-position recursion of Theorem 1, the forward admission chain
of Lemma 2, and the post-offer rational-service balance of
Section IV-B2 — and all three agree exactly, as does Monte Carlo.
Also implemented: the geometric-input mixture and local optimality
rule of Proposition 4 with the Theorem 4 growth law (optimal
capacity within 0.7 places of the asymptotic formula up to h=800,
V_* rate ratio 1.0000), the workload lower bound and certified
finite capacity search of Lemma 1/Theorem 3, signed-coordinate
rational clocks (Lemma 3) reproducing Section VII-A's local terms
and Table I to eight digits, the certified service-truncation bound
of Proposition 2 reproducing Table II, and the equal-moments
example of Section VII-C where polynomial-tail service makes C=1
optimal at h=128 while geometric service with the same first two
moments wants C=19. Mean age and deadline violation routinely pick
different capacities (bursty gaps: C=1 vs C=4); under saturation
each extra place adds exactly mu_T to mean age at capped
throughput. Standard library only, 29 tests, 15-table benchmark.
