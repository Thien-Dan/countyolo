# Phương pháp luận: Đếm Đối tượng Video Từ vựng Mở không dùng SAM 2.1 dựa trên OV-DQUO v2 và ByteTrack thích nghi

## 1. Tổng quan bài toán & Nguyên lý tối ưu hóa

### 1.1. Phát biểu bài toán

Cho một chuỗi khung hình video $\mathcal{V} = \{I_1, I_2, \dots, I_T\}$ có độ phân giải không gian $W \times H$ được lấy mẫu với hệ số giãn cách thời gian $s \ge 1$ (bước nhảy khung hình gốc trên mỗi khung hình xử lý), cùng một truy vấn văn bản từ vựng mở $q$ (open-vocabulary text prompt). Mục tiêu của bài toán đếm đối tượng video (*Open-Vocabulary Video Object Counting*) là ước lượng chính xác tổng số thực thể đối tượng duy nhất $N^*$ thuộc lớp $q$ xuất hiện xuyên suốt chuỗi $\mathcal{V}$:

$$N^* = \bigl|\mathcal{I}_{\text{final}}(\mathcal{V}, q)\bigr|$$

trong đó $\mathcal{I}_{\text{final}}$ là tập định danh (identities) hợp nhất sau khi loại bỏ nhiễu nền, ngoại lai ngữ nghĩa và hiện tượng phân mảnh quỹ đạo do che khuất hoặc chuyển động máy quay.

Thay vì lan truyền mặt nạ phân đoạn dày đặc (*mask propagation*) theo từng khung hình bằng SAM 2.1 — vốn có chi phí tính toán tỷ lệ tuyến tính theo tích giữa số lượng vật thể và chiều dài video — kiến trúc đề xuất phân rã bài toán thành ba giai đoạn nối tiếp:

1. **Giai đoạn 1 (Mức khung hình):** Bộ phát hiện từ vựng mở **OV-DQUO v2** trích xuất các hộp giới hạn phân tầng độ tin cậy theo hai dải (*dual-band detections*).
2. **Giai đoạn 2 (Mức trực tuyến liên khung hình):** Bộ theo dõi trực tuyến dựa trên **ByteTrack** tích hợp **bù chuyển động camera 4 bậc tự do (CMC)**, **bộ lọc Kalman bất biến tỷ lệ** và **hiệu chỉnh vận tốc hướng quan sát (OC-SORT)** để tạo tập các quỹ đạo ngắn tin cậy (*confirmed tracklets*).
3. **Giai đoạn 3 (Mức toàn cục theo quỹ đạo):** Mô-đun xác thực ngữ nghĩa **Zero-Shot CLIP**, biểu diễn ngoại hình thưa **ROI-DINOv2** kết hợp phân ngưỡng **Otsu / Lower-MAD**, và thuật toán **hợp nhất quỹ đạo toàn cục 4 bước** để thu được tập định danh duy nhất $\mathcal{I}_{\text{final}}$.

### 1.2. Hàm mất mát huấn luyện và Bài toán tối ưu suy luận

Một đặc điểm cốt lõi của đường ống đề xuất là sự tách bạch hoàn toàn giữa **pha tiền huấn luyện ngoại tuyến** và **pha tối ưu hóa suy luận không cần huấn luyện (*training-free*)**:

- **Pha có tham số học (chỉ tại Giai đoạn 1):** Bộ phát hiện OV-DQUO v2 được tiền huấn luyện theo khung tối ưu ghép cặp hai phía kiểu DETR (*bipartite matching loss*) trên bài toán định vị và đếm từ vựng mở:
  $$\mathcal{L}_{\text{det}} = \lambda_{\text{cls}}\,\mathcal{L}_{\text{focal}}(c, c^*) + \lambda_{L_1}\,\|\mathbf{b} - \mathbf{b}^*\|_1 + \lambda_{\text{GIoU}}\,\bigl(1 - \mathrm{GIoU}(\mathbf{b}, \mathbf{b}^*)\bigr)$$
  trong đó $(c, \mathbf{b})$ và $(c^*, \mathbf{b}^*)$ lần lượt là xác suất phân loại theo văn bản và tọa độ hộp giới hạn dự đoán/nhãn thật sau phép gán Hungary tối ưu; $\lambda_{\text{cls}}, \lambda_{L_1}, \lambda_{\text{GIoU}} > 0$ là các trọng số cân bằng giữa phân loại đa phương thức và hồi quy hình học.
- **Pha không huấn luyện (toàn bộ Giai đoạn 2 và Giai đoạn 3):** Không tồn tại hàm mất mát lan truyền ngược (*backpropagation loss*); toàn bộ trọng số trích xuất đặc trưng (DINOv2, EVA02-CLIP) đều được đóng băng. Thay vào đó, hệ thống giải quyết tuần tự các bài toán tối ưu cấu trúc tại thời điểm suy luận:
  1. Ước lượng đồng dạng camera bền vững qua cực tiểu hóa sai số tái chiếu RANSAC;
  2. Ước lượng trạng thái tuyến tính tối ưu theo nghĩa sai số toàn phương trung bình cực tiểu (MMSE) bằng bộ lọc Kalman;
  3. Gán ghép hai phía cực tiểu hóa chi phí tổ hợp (*Linear Sum Assignment*) trong hai pha của ByteTrack;
  4. Cực đại hóa phương sai giữa các lớp (*Otsu's objective*) trong lọc ngoại lai ngữ nghĩa;
  5. Gán ghép toàn cục giữa các phân đoạn quỹ đạo để khôi phục tính liên tục định danh.

---

## 2. Giai đoạn 1: Phát hiện đối tượng từ vựng mở ở mức khung hình *(Sơ lược)*

Tại mỗi khung hình $I_t$ ($t = 1, \dots, T$), bộ phát hiện OV-DQUO v2 sinh ra tập các cặp hộp giới hạn và điểm tin cậy $\{(\mathbf{b}_d, c_d)\}$ khớp với truy vấn $q$, trong đó $\mathbf{b}_d = (x_1, y_1, x_2, y_2)$ và $c_d \in [0, 1]$. Hệ thống hỗ trợ chế độ cắt lát chồng lấn đa tỷ lệ ($2 \times 2$ ô với tỷ lệ chồng lấn $0.20$) kết hợp suy luận toàn khung nhằm bảo toàn độ nhạy đối với đối tượng nhỏ ở xa.

Để phục vụ cơ chế liên kết hai pha của ByteTrack ở Giai đoạn 2, tập phát hiện tại khung hình $t$ sau bước triệt tiêu cực đại không gian (*Global IoU NMS* với ngưỡng $\tau_{\text{NMS}} = 0.50$ và khử hộp lồng nhau) được phân hoạch thành hai dải tin cậy tách biệt:

$$\mathcal{D}_t^{\text{high}} = \bigl\{d \in \mathcal{D}_t \;\big|\; c_d \ge \tau_{\text{high}}\bigr\}, \qquad \mathcal{D}_t^{\text{low}} = \bigl\{d \in \mathcal{D}_t \;\big|\; \tau_{\text{low}} \le c_d < \tau_{\text{high}}\bigr\}$$

với $\tau_{\text{high}} = 0.26$ và $\tau_{\text{low}} = 0.15$. Để đảm bảo các hộp tin cậy thấp $\mathcal{D}_t^{\text{low}}$ chỉ đóng vai trò ứng viên cứu vớt đối tượng bị che khuất hoặc mờ nhòe mà không tạo trùng lặp quanh các đối tượng đã rõ nét, mọi ứng viên $l \in \mathcal{D}_t^{\text{low}}$ bị loại bỏ nếu bị che phủ mạnh bởi ít nhất một hộp $h \in \mathcal{D}_t^{\text{high}}$ theo điều kiện giao trên hợp ($\mathrm{IoU}$) hoặc giao trên diện tích nhỏ nhất ($\mathrm{IoM}$):

$$\mathrm{IoU}(\mathbf{b}_l, \mathbf{b}_h) \ge 0.50 \quad \lor \quad \mathrm{IoM}(\mathbf{b}_l, \mathbf{b}_h) \ge 0.70, \qquad \mathrm{IoM}(\mathbf{b}_l, \mathbf{b}_h) = \frac{\mathrm{Area}(\mathbf{b}_l \cap \mathbf{b}_h)}{\min\!\bigl(\mathrm{Area}(\mathbf{b}_l), \mathrm{Area}(\mathbf{b}_h)\bigr)}$$

---

## 3. Giai đoạn 2: Theo dõi trực tuyến theo ByteTrack tích hợp Bù chuyển động Camera

Giai đoạn 2 đóng vai trò thay thế trực tiếp mô-đun theo dõi mặt nạ SAM 2.1, biến chuỗi hộp phát hiện rời rạc $(\mathcal{D}_t^{\text{high}}, \mathcal{D}_t^{\text{low}})_{t=1}^T$ thành tập các quỹ đạo ngắn đã xác nhận (*confirmed tracklets*). Kiến trúc lõi xoay quanh chu trình dự đoán–cập nhật có bù chuyển động máy quay và gán ghép hai pha theo ByteTrack.

### 3.1. Bù chuyển động Camera 4 bậc tự do (4-DoF CMC)

Trong các video cầm tay hoặc gắn trên phương tiện di chuyển, chuyển động toàn cục của máy quay làm lệch vị trí biểu kiến của mọi vật thể tĩnh lẫn động, phá vỡ giả định vận tốc đều của bộ lọc Kalman. Giữa cặp khung hình liên tiếp $(I_{t-1}, I_t)$, mô-đun CMC trích xuất tối đa $250$ điểm đặc trưng góc (*Shi–Tomasi keypoints*) và theo dõi dịch chuyển bằng luồng quang học thưa đa tầng (*Pyramidal Lucas–Kanade optical flow*) cho tập cặp điểm tương ứng $\{(\mathbf{u}_m^{(t-1)}, \mathbf{u}_m^{(t)})\}_{m=1}^M$.

Phép biến đổi đồng dạng 4 bậc tự do (*partial affine similarity* — gồm quay, thu phóng đẳng hướng và tịnh tiến) $A_t = [R_t \mid \mathbf{t}_t] \in \mathbb{R}^{2 \times 3}$ được ước lượng thông qua thuật toán **RANSAC** nhằm cực tiểu hóa sai số tái chiếu trên tập điểm nội lai (*inliers*):

$$\min_{R_t,\, \mathbf{t}_t} \sum_{m \in \mathcal{M}_{\text{in}}} \rho_{\text{trunc}}\!\left(\bigl\|\mathbf{u}_m^{(t)} - \bigl(R_t \mathbf{u}_m^{(t-1)} + \mathbf{t}_t\bigr)\bigr\|_2^2\right), \qquad R_t = \sigma_t \begin{bmatrix} \cos\theta_t & -\sin\theta_t \\ \sin\theta_t & \cos\theta_t \end{bmatrix}$$

trong đó $\theta_t$ là góc xoay mặt phẳng ảnh, $\sigma_t = \sqrt{\det(R_t)}$ là hệ số phóng đại đồng nhất, $\mathbf{t}_t = [t_{x,t}, t_{y,t}]^\top$ là véc-tơ tịnh tiến toàn cục, và ngưỡng cắt nội lai là $3.0$ pixel. Để ngăn biến đổi suy biến trong cảnh quá động hoặc thiếu kết cấu, $A_t$ chỉ được chấp nhận khi thỏa mãn đồng thời ba ràng buộc hình học:

$$\frac{|\mathcal{M}_{\text{in}}|}{M} \ge 0.35, \qquad 0.85 \le \sigma_t \le 1.15, \qquad \|\mathbf{t}_t\|_2 \le 0.35 \max(W, H)$$

Nếu vi phạm, $A_t$ hồi quy về biến đổi đồng nhất $[I_2 \mid \mathbf{0}]$. Đồng thời, tỷ lệ dịch chuyển camera chuẩn hóa trên toàn video được ghi nhận để phục vụ bước nối tái xuất hiện ở Giai đoạn 3:

$$\bar{\delta}_{\text{cam}} = \mathrm{median}_{t} \frac{\|\mathbf{t}_t\|_2}{\sqrt{W^2 + H^2}}$$

### 3.2. Bộ lọc Kalman bất biến tỷ lệ & Hiệu chỉnh vận tốc hướng quan sát

Mỗi quỹ đạo $i$ được mô hình hóa bằng véc-tơ trạng thái tuyến tính $8$ chiều tại khung hình $t$:

$$\mathbf{x}_t = \bigl[c_x,\; c_y,\; w,\; h,\; v_x,\; v_y,\; v_w,\; v_h\bigr]^\top \in \mathbb{R}^8$$

với $(c_x, c_y)$ là tâm hộp, $(w, h)$ là chiều rộng và chiều cao, còn $(v_x, v_y, v_w, v_h)$ là vận tốc tương ứng trên mỗi bước khung hình.

**Bước 1 — Biến đổi CMC lên trạng thái và hiệp phương sai:** Trước khi dự đoán chuyển động riêng của vật thể ở bước $t$, trạng thái tiên nghiệm $(\mathbf{x}_{t-1}, P_{t-1})$ và vị trí quan sát cuối $\mathbf{p}_{\text{last}}$ được chiếu sang hệ quy chiếu khung hình $t$ theo phép biến đổi tuyến tính khối:

$$\tilde{\mathbf{x}}_{t-1} = \mathcal{T}_t \mathbf{x}_{t-1} + \mathbf{b}_t, \qquad \tilde{P}_{t-1} = \mathcal{T}_t P_{t-1} \mathcal{T}_t^\top$$

trong đó:

$$\mathcal{T}_t = \mathrm{blockdiag}\bigl(R_t,\; \sigma_t I_2,\; R_t,\; \sigma_t I_2\bigr) \in \mathbb{R}^{8 \times 8}, \qquad \mathbf{b}_t = \begin{bmatrix} \mathbf{t}_t \\ \mathbf{0}_6 \end{bmatrix} \in \mathbb{R}^8$$

Biến đổi $\mathcal{T}_t P_{t-1} \mathcal{T}_t^\top$ đảm bảo ma trận hiệp phương sai xoay và co giãn đồng bộ với không gian tọa độ mới của khung hình $I_t$.

**Bước 2 — Dự đoán trạng thái có suy giảm vận tốc khi bị che khuất:** Nếu quỹ đạo đang ở trạng thái mất dấu tạm thời ($m_i > 0$), vận tốc kích thước bị triệt tiêu và vận tốc tâm được làm tắt nhằm tránh hộp trôi dạt quá đà trong vùng bị che khuất:

$$v_w \leftarrow 0, \quad v_h \leftarrow 0, \qquad \begin{bmatrix} v_x \\ v_y \end{bmatrix} \leftarrow 0.85 \begin{bmatrix} v_x \\ v_y \end{bmatrix} \quad (\text{khi } m_i > 0)$$

Phương trình dự đoán Kalman với mô hình vận tốc hằng $F = \begin{bmatrix} I_4 & I_4 \\ 0 & I_4 \end{bmatrix}$ được cho bởi:

$$\hat{\mathbf{x}}_{t|t-1} = F \tilde{\mathbf{x}}_{t-1}, \qquad P_{t|t-1} = F \tilde{P}_{t-1} F^\top + Q_t$$

Điểm cốt lõi tạo nên tính **bất biến tỷ lệ (*scale invariance*)** là ma trận nhiễu quá trình $Q_t$ và nhiễu đo lường $R_t^{\text{meas}}$ không dùng hằng số pixel cố định mà tỷ lệ trực tiếp theo kích thước tức thời $(w, h)$ của từng vật thể:

$$Q_t = \mathrm{diag}\bigl((0.05w)^2, (0.05h)^2, (0.05w)^2, (0.05h)^2, (0.00625w)^2, (0.00625h)^2, (0.00625w)^2, (0.00625h)^2\bigr)$$

$$R_t^{\text{meas}} = \mathrm{diag}\bigl((0.05w)^2, (0.05h)^2, (0.05w)^2, (0.05h)^2\bigr)$$

**Bước 3 — Cập nhật Kalman và hiệu chỉnh vận tốc kiểu OC-SORT:** Khi quỹ đạo $i$ được gán với hộp quan sát $\mathbf{z}_t = [c_x^{\text{det}}, c_y^{\text{det}}, w^{\text{det}}, h^{\text{det}}]^\top = H \mathbf{x}_t + \boldsymbol{\epsilon}_t$ (với $H = [I_4 \mid 0_{4\times 4}]$), độ lợi Kalman $K_t$ và cập nhật hậu nghiệm là:

$$K_t = P_{t|t-1} H^\top \bigl(H P_{t|t-1} H^\top + R_t^{\text{meas}}\bigr)^{-1}$$

$$\hat{\mathbf{x}}_{t|t} = \hat{\mathbf{x}}_{t|t-1} + K_t \bigl(\mathbf{z}_t - H\hat{\mathbf{x}}_{t|t-1}\bigr), \qquad P_{t|t} = \bigl(I_8 - K_t H\bigr) P_{t|t-1}$$

Hơn nữa, khi một quỹ đạo được liên kết lại sau khoảng gián đoạn $g = t - t_{\text{last}} \ge 2$ khung hình (do mất dấu hoặc che khuất ngắn), sai số tích lũy tuyến tính của bộ lọc Kalman được hiệu chỉnh bằng vận tốc hướng quan sát (*observation-centric velocity*) có chặn ngưỡng theo đường chéo hộp:

$$\mathbf{v}_{\text{obs}} = \mathrm{clip\_norm}\!\left(\frac{\mathbf{p}_t - \tilde{\mathbf{p}}_{\text{last}}}{g},\; 0.5\sqrt{w^2 + h^2}\right), \qquad \begin{bmatrix} v_x \\ v_y \end{bmatrix} \leftarrow 0.5 \begin{bmatrix} v_x \\ v_y \end{bmatrix} + 0.5\,\mathbf{v}_{\text{obs}}$$

trong đó $\mathrm{clip\_norm}(\mathbf{v}, u) = \mathbf{v} \cdot \min\bigl(1, u / \max(\|\mathbf{v}\|_2, \epsilon)\bigr)$ và $\tilde{\mathbf{p}}_{\text{last}}$ là tọa độ quan sát cuối đã được biến đổi tích lũy qua các ma trận CMC.

### 3.3. Bán kính liên kết chuẩn hóa theo tỷ lệ & thời gian

Để xử lý đồng nhất cả vật thể nhỏ ở xa (như người trong MOT20) lẫn vật thể lớn cận cảnh ở các tốc độ lấy mẫu khác nhau, bán kính ngưỡng không gian cơ sở $r_0$ (hiệu chuẩn tại độ rộng tham chiếu $640\text{ px}$, mặc định $r_0 = 50\text{ px}$) được quy đổi thành bán kính thích nghi $r_i$ cho từng ứng viên có kích thước $(w_i, h_i)$:

$$r_i = r_0 \cdot \min\!\left(\frac{\sqrt{w_i^2 + h_i^2} / \rho}{128},\; 2.0\right) \cdot \rho \cdot \sqrt{\max(1, s)}, \qquad \rho = \frac{W}{640}$$

Với các quỹ đạo đã xác nhận (*confirmed*) đang trượt quán tính (*coasting*) qua $m_i$ khung hình mất dấu, bán kính hiệu dụng được nới rộng có giới hạn nhằm tránh phình to vô hạn gây bắt nhầm người lân cận:

$$r_i^{\text{eff}} = r_i \bigl(1 + 0.08\,\min(m_i, 4)\bigr)$$

### 3.4. Hàm chi phí liên kết & Cơ chế gán ghép hai pha theo ByteTrack

Giữa quỹ đạo dự đoán $i$ (hộp $\hat{\mathbf{b}}_i$, tâm $\hat{\mathbf{p}}_i$, diện tích $\hat{A}_i$) và hộp phát hiện $j$ (hộp $\mathbf{b}_j$, tâm $\mathbf{p}_j$, diện tích $A_j$), ba đại lượng hình học từng cặp được định nghĩa là:

$$\mathrm{IoU}_{ij} = \frac{\mathrm{Area}(\hat{\mathbf{b}}_i \cap \mathbf{b}_j)}{\mathrm{Area}(\hat{\mathbf{b}}_i \cup \mathbf{b}_j)}, \qquad d_{ij} = \|\hat{\mathbf{p}}_i - \mathbf{p}_j\|_2, \qquad \gamma_{ij} = \max\!\left(\frac{\hat{A}_i}{A_j},\; \frac{A_j}{\hat{A}_i}\right)$$

**Hàm chi phí liên kết tổng hợp (*Association Cost*):** Bộ theo dõi tối ưu hóa tổng hợp đồng thời độ chồng lấn khung, khoảng cách tâm chuẩn hóa và độ ổn định tỷ lệ diện tích:

$$C_{ij} = \mathrm{clip}\!\left(0.45\,(1 - \mathrm{IoU}_{ij}) + 0.40\,\min\!\left(\frac{d_{ij}}{r_i^{\text{eff}}},\; 1\right) + 0.15\,\min\!\left(\frac{\max(\gamma_{ij} - 1, 0)}{1.5},\; 1\right),\; 0,\; 1\right)$$

Tại mỗi lượt ghép cặp, phép gán tối ưu $1\text{-}1$ được giải bằng bài toán quy hoạch tuyến tính nguyên nhị phân (*Linear Sum Assignment* — thuật toán Hungary) trên tập cặp hợp lệ $\mathcal{G}$:

$$\min_{X \in \{0,1\}^{M \times N}} \sum_{i=1}^M \sum_{j=1}^N C_{ij} X_{ij} \qquad \text{s.t.} \quad \sum_{j=1}^N X_{ij} \le 1,\;\; \sum_{i=1}^M X_{ij} \le 1,\;\; X_{ij} = 0\;\; \forall (i,j) \notin \mathcal{G}$$

Kế thừa tư tưởng cốt lõi của **ByteTrack** — không vứt bỏ các phát hiện điểm thấp khi vật thể bị che khuất một phần nhưng vẫn bảo vệ nghiêm ngặt trước hiện tượng *cướp định danh (ID hijacking)* — mỗi khung hình $t$ thực hiện tuần tự **ba lượt gán**:

1. **Lượt 1 — Ghép quỹ đạo đã xác nhận với phát hiện tin cậy cao ($\mathcal{T}_{\text{conf}} \leftrightarrow \mathcal{D}_t^{\text{high}}$):**
   $$\mathcal{G}_1 = \Bigl\{(i, j) \;\Big|\; \bigl(d_{ij} \le \alpha_m\, r_i^{\text{eff}} \;\land\; (\mathrm{IoU}_{ij} \ge 0.15 \lor \gamma_{ij} \le 2.5)\bigr) \;\lor\; \bigl(\mathrm{IoU}_{ij} \ge 0.30 \;\land\; \gamma_{ij} \le 2.2\bigr)\Bigr\}$$
   trong đó hệ số thu hẹp tìm kiếm khi trôi dạt $\alpha_m = 0.70$ nếu $m_i \ge 2$, ngược lại $\alpha_m = 1.0$.

2. **Lượt 2 (Cốt lõi ByteTrack) — Cứu vớt bằng phát hiện tin cậy thấp ($\mathcal{T}_{\text{conf, unm}}^{(m \le 3)} \leftrightarrow \mathcal{D}_t^{\text{low}}$):**
   Chỉ áp dụng cho các quỹ đạo đã xác nhận nhưng chưa ghép ở Lượt 1 và mới mất dấu không quá $3$ khung hình ($m_i \le 3$). Để triệt tiêu nguy cơ ghép nhầm hộp nhiễu nền có $\mathrm{IoU} = 0$, điều kiện ràng buộc hình học nghiêm ngặt được áp đặt:
   $$\mathcal{G}_2 = \Bigl\{(i, j) \;\Big|\; d_{ij} \le 0.75\, r_i^{\text{eff}} \;\land\; \mathrm{IoU}_{ij} \ge 0.20 \;\land\; \gamma_{ij} \le 2.0\Bigr\}$$

3. **Lượt 3 — Xác nhận quỹ đạo tạm thời ($\mathcal{T}_{\text{tent}} \leftrightarrow \mathcal{D}_{t,\text{rem}}^{\text{high}}$):**
   Ghép các quỹ đạo thử nghiệm với phần còn lại của $\mathcal{D}_t^{\text{high}}$ qua cổng:
   $$\mathcal{G}_3 = \Bigl\{(i, j) \;\Big|\; d_{ij} \le r_i \;\land\; (\mathrm{IoU}_{ij} \ge 0.15 \lor \gamma_{ij} \le 2.2)\Bigr\}$$

### 3.5. Lọc bền vững & Ngăn sinh quỹ đạo trùng lặp (*Persistence Filter & Birth Suppression*)

- **Ngăn sinh trùng lặp:** Chỉ các phát hiện tin cậy cao còn dư sau Lượt 1 và Lượt 3 ($d \in \mathcal{D}_{t,\text{rem}}^{\text{high}}$) mới được xét khởi tạo quỹ đạo mới (sắp xếp giảm dần theo $c_d$). Ứng viên $d$ sẽ bị **triệt tiêu** nếu chồng lấn đáng kể với bất kỳ hộp nào đã được ghép ở khung hình $t$:
  $$\mathrm{IoU}(\mathbf{b}_d, \mathbf{b}_{\text{ref}}) \ge 0.55 \quad \lor \quad \bigl(\mathrm{IoM}(\mathbf{b}_d, \mathbf{b}_{\text{ref}}) \ge 0.75 \;\land\; \gamma(\mathbf{b}_d, \mathbf{b}_{\text{ref}}) \le 2.2\bigr)$$
- **Lọc bền vững theo cửa sổ $w$:** Một quỹ đạo mới khởi tạo ở trạng thái *tentative*; nếu bị đứt trước khi đủ $w$ quan sát ($w = 3$) thì bị hủy ngay lập tức (loại nhiễu chớp nhoáng một khung hình). Khi số lần bắt trúng đạt $h_i \ge w$, quỹ đạo được **xác nhận** và toàn bộ lịch sử $w$ khung hình chờ được phát hành. Các quỹ đạo đã xác nhận được duy trì bộ nhớ tối đa $m_{\max} = 12$ khung hình mất dấu liên tiếp trước khi kết thúc.

---

## 4. Giai đoạn 3: Xác thực ngữ nghĩa & Hợp nhất định danh toàn cục

Kết thúc Giai đoạn 2, ta thu được tập quỹ đạo đã xác nhận $\mathcal{T}_{\text{raw}}$ kéo dài từ khung hình $1$ đến $T$. Giai đoạn 3 giải quyết ba vấn đề còn tồn đọng của bộ theo dõi hình học thuần túy: **(i)** loại bỏ các quỹ đạo thực chất là nền/vật thể sai lớp (như cửa sổ, đèn, biển hiệu), **(ii)** lọc các ngoại lai phân bố ngoại hình cục bộ trong video, và **(iii)** nối lại các phân đoạn quỹ đạo cùng một cá thể bị tách rời qua che khuất dài hoặc camera lia quay lại.

### 4.1. Xác thực ngữ nghĩa Zero-Shot bằng EVA02-CLIP

Với mỗi quỹ đạo $k \in \mathcal{T}_{\text{raw}}$, hệ thống lấy mẫu thưa tối đa $3$ khung hình đại diện (ưu tiên đầu, cuối và khung hình có điểm phát hiện cao nhất), cắt các vùng vuông ngữ cảnh có cạnh $L_{\text{ctx}} = 1.35\max(w, h)$ và mã hóa qua bộ mã hóa ảnh đóng băng **EVA02-CLIP-L/14-336**, rồi lấy trung bình chuẩn hóa $L_2$ thành véc-tơ $\mathbf{e}_k^{\text{clip}} \in \mathbb{R}^{D_c}$ ($\|\mathbf{e}_k^{\text{clip}}\|_2 = 1$).

Về phía văn bản, truy vấn mục tiêu $q$ được mở rộng qua tập mẫu câu khẳng định (ví dụ *"a photo of a $q$."*, *"a close-up photo of a $q$."*, *"$q$"*) và lấy trung bình chuẩn hóa thành $\mathbf{t}^+$, đối chiếu với tập $B$ khái niệm nền phổ biến $\mathcal{B} = \{\mathbf{t}_1^-, \dots, \mathbf{t}_B^-\}$ (mặt tiền tòa nhà có cửa sổ, tường gạch, đèn tường, hàng rào/cột kim loại, biển báo, mặt đường, trần/sàn nhà, cây cối/bầu trời).

- **Cơ chế tự loại trừ (*Self-Exclusion Guard*):** Để không bao giờ loại nhầm đối tượng thật nếu truy vấn người dùng gần nghĩa với một khái niệm nền (ví dụ $q = \text{"tree"}$ hoặc $\text{"street sign"}$), chỉ giữ tập khái niệm nền chủ động trực giao tương đối với $q$:
  $$\mathcal{B}_{\text{act}} = \bigl\{b \in \mathcal{B} \;\big|\; \langle \mathbf{t}_b^-, \mathbf{t}^+ \rangle < 0.55\bigr\}$$
- **Tiêu chuẩn loại trừ có biên bảo vệ lệch miền (*Domain-Shift Margin*):** Điểm tương đồng dương và âm cực đại của quỹ đạo $k$ là:
  $$s_k^+ = \langle \mathbf{e}_k^{\text{clip}}, \mathbf{t}^+ \rangle, \qquad s_k^- = \max_{b \in \mathcal{B}_{\text{act}}} \langle \mathbf{e}_k^{\text{clip}}, \mathbf{t}_b^- \rangle$$
  Quỹ đạo $k$ bị loại bỏ trước bước chọn mỏ neo nếu đồng thời thỏa mãn ngưỡng sàn nền và biên chênh lệch tối thiểu:
  $$\text{Reject}_{\text{CLIP}}(k) \iff \bigl(s_k^- \ge 0.24\bigr) \;\land\; \bigl(s_k^- - s_k^+ \ge 0.03\bigr)$$
  Ngưỡng sàn $0.24$ bảo vệ các miền dữ liệu đặc thù (*out-of-distribution* như tinh thể hiển vi), nơi cả $s_k^+$ và $s_k^-$ đều thấp.

### 4.2. Biểu diễn ngoại hình ROI-DINOv2 thưa & Lọc ngữ nghĩa thích nghi

Trên các quỹ đạo vượt qua kiểm tra CLIP, hệ thống trích xuất đặc trưng ngoại hình định danh bằng **DINOv2-small** đóng băng với độ phức tạp tuyến tính $O(|\mathcal{T}|)$ theo số lượng quỹ đạo:

**Trích xuất đặc trưng gộp có trọng số không gian (*Box-Weighted ROI Pooling*):** Mỗi quỹ đạo $k$ lấy mẫu thưa tập chỉ số khung hình $\mathcal{S}_k$ ($|\mathcal{S}_k| \le 5$: tối đa $2$ đầu, $2$ cuối, $1$ đỉnh tin cậy cao nhất và lấy đều phần còn lại). Mỗi vùng cắt được mở rộng biên $+15\%$ và chia thành lưới token $G_h \times G_w$ ($G_h = G_w = 16$ tại cỡ crop $224\text{ px}$, patch $14\text{ px}$). Trọng số của mỗi patch $(u, v)$ phản ánh phần giao chuẩn hóa với hộp giới hạn thực:

$$w_{u,v} = 0.15 + 0.85 \cdot \mathrm{frac\_overlap}\bigl(\text{patch}_{u,v},\; \mathbf{b}_{k,t}\bigr)$$

Đặc trưng khung hình và đặc trưng đại diện toàn quỹ đạo $\mathbf{f}_k$, cũng như hai đầu mút $\mathbf{f}_k^{\text{start}}, \mathbf{f}_k^{\text{end}}$ (trên tối đa $2$ quan sát đầu/cuối), được tổng hợp và chuẩn hóa $L_2$:

$$\hat{\mathbf{f}}_{k,t} = \frac{\sum_{u,v} w_{u,v}\, \mathbf{h}_{u,v}^{(k,t)}}{\left\|\sum_{u,v} w_{u,v}\, \mathbf{h}_{u,v}^{(k,t)}\right\|_2}, \qquad \mathbf{f}_k = \frac{\sum_{t \in \mathcal{S}_k} \hat{\mathbf{f}}_{k,t}}{\left\|\sum_{t \in \mathcal{S}_k} \hat{\mathbf{f}}_{k,t}\right\|_2}$$

**Chọn mỏ neo & Tính điểm ngữ nghĩa tổng hợp:** Từ tập các quỹ đạo có bằng chứng trên suy luận toàn khung (*full-frame evidence*, hoặc toàn bộ quỹ đạo nếu không đủ tối thiểu $2$ mỏ neo), áp dụng phân ngưỡng Otsu trên độ tin cậy trung vị $\bar{c}_k$ để chọn tập mỏ neo $\mathcal{A}$ ($|\mathcal{A}| \ge 2$). Độ tương đồng ngoại hình của mỗi quỹ đạo $k$ so với tập mỏ neo (đánh giá *leave-one-out* nếu $k \in \mathcal{A}$) là:

$$a_k = \max_{j \in \mathcal{A} \setminus \{k\}} \langle \mathbf{f}_k, \mathbf{f}_j \rangle, \qquad \mu_a = \mathrm{median}_{j \in \mathcal{A}}(a_j), \qquad \mathrm{MAD}_a = \mathrm{median}_{j \in \mathcal{A}}\bigl(|a_j - \mu_a|\bigr)$$

Từ đây, xác định điểm kết hợp tin cậy phát hiện và ngoại hình DINOv2:

$$z_k = 0.40\,\bar{c}_k + 0.60\,\mathrm{clip}(a_k, 0, 1)$$

**Phân ngưỡng thích nghi Otsu / Lower-MAD:** Để tách nhóm dương tính thật và nhiễu ngoại lai trên phân phối $1$D của $\{z_k\}$, hệ thống giải bài toán **cực đại hóa phương sai giữa hai lớp của Otsu**:

$$\tau_{\text{Otsu}} = \arg\max_{\tau} \Bigl[ n_0(\tau)\,n_1(\tau)\,\bigl(\mu_1(\tau) - \mu_0(\tau)\bigr)^2 \Bigr]$$

trong đó $n_0, n_1$ và $\mu_0, \mu_1$ lần lượt là kích thước và trung bình hai nhóm phân chia bởi $\tau$. Ngưỡng $\tau_{\text{Otsu}}$ chỉ được áp dụng khi phân bố thực sự lưỡng đỉnh rõ rệt ($\mu_1 - \mu_0 \ge 0.15 \;\land\; \sigma_z \ge 0.06$). Trong trường hợp đơn đỉnh, hệ thống chuyển sang ngưỡng bền vững **Lower-MAD** có bảo vệ ngoại hình và quỹ đạo dài:

$$\tau_{\text{MAD}} = \mathrm{median}(z) - 2.5\,\mathrm{median}\bigl(|z_k - \mathrm{median}(z)|\bigr)$$

Những quỹ đạo thỏa mãn bảo vệ DINOv2 ($a_k \ge \mu_a - 1.5\,\mathrm{MAD}_a$) hoặc bền vững dài hạn (độ dài $\ge \max(6, 2w)$ và $a_k \ge \max(0.35, \mu_a - 2.5\max(\mathrm{MAD}_a, 0.03))$) được giữ lại ngoại trừ các track ngắn chỉ xuất hiện ở mảnh cắt SAHI mà điểm thấp.

### 4.3. Hợp nhất quỹ đạo toàn cục 4 bước (*Global Tracklet Stitching*)

Gọi $\mathcal{K}$ là tập các quỹ đạo giữ lại sau bước lọc CLIP và Otsu/Lower-MAD. Để thích nghi với độ đồng nhất ngoại hình đặc thù của từng video (ví dụ chim cánh cụt giống nhau hơn người mặc quần áo khác nhau), ngưỡng tương đồng cosine thích nghi $\tau_{\cos}$ được hiệu chuẩn tự động từ độ tương đồng từng cặp giữa các mỏ neo $\mathcal{A}$:

$$\mu_{\text{pair}} = \mathrm{median}_{i < j \in \mathcal{A}} \langle \mathbf{f}_i, \mathbf{f}_j \rangle, \qquad \tau_{\cos} = \mathrm{clip}\bigl(\mu_{\text{pair}} + \max(\mathrm{MAD}_{\text{pair}}, 0.05),\; 0.62,\; 0.84\bigr)$$

Thuật toán giải tuần tự 4 pha hợp nhất trên đồ thị quỹ đạo (kèm kiểm tra tỷ lệ diện tích giữa đoạn trước và đoạn sau):

- **Bước 3A — Gộp trùng lặp song song (*Parallel Duplicate Tracklets*):** Hợp nhất các cặp $(a, b)$ cùng tồn tại song song trên tối thiểu $\max(3, \lceil 0.70\min(L_a, L_b)\rceil)$ khung hình, có trung vị $\widetilde{\mathrm{IoU}} \ge 0.45$ (hoặc $\widetilde{\mathrm{IoM}} \ge 0.65$ với tỷ lệ diện tích $\in [0.45, 2.2]$) và $\langle \mathbf{f}_a, \mathbf{f}_b \rangle \ge \tau_{\cos}$. Sắp xếp tham lam theo chi phí tăng dần:
  $$C^{\text{par}}_{ab} = 0.5\bigl(1 - \max(\widetilde{\mathrm{IoU}}, 0.7\,\widetilde{\mathrm{IoM}})\bigr) + 0.5\bigl(1 - \langle \mathbf{f}_a, \mathbf{f}_b \rangle\bigr)$$

- **Bước 3B — Chuyển giao chồng lấn ngắn (*Short-Overlap Hand-off*):** Với các cặp $(a, b)$ có đoạn giao ngắn từ $1$ đến $4$ khung hình ở ranh giới chuyển tiếp ($t_a^{\text{start}} < t_b^{\text{start}} \le t_a^{\text{end}} < t_b^{\text{end}}$), kiểm tra $\widetilde{\mathrm{IoU}} \ge 0.30$ (hoặc $\widetilde{\mathrm{IoM}} \ge 0.60$), tỷ lệ diện tích ở $3$ khung hình ranh giới $\in [0.45, 2.2]$ và $\langle \mathbf{f}_a^{\text{end}}, \mathbf{f}_b^{\text{start}} \rangle \ge \tau_{\cos}$. Giải ghép cặp $1\text{-}1$ tối ưu Hungary theo cùng hàm chi phí $C^{\text{par}}_{ab}$.

- **Bước 3C — Nối quỹ đạo gián đoạn theo động học và ngoại hình (*Disjoint Gap Stitching*):** Với mọi cặp $(a, b)$ rời nhau cách nhau $1 \le g = t_b^{\text{start}} - t_a^{\text{end}} \le g_{\max}$ ($g_{\max} = 26$ khung hình), vận tốc đầu cuối $\mathbf{v}_a$ được ước lượng từ tối đa $4$ quan sát cuối của $a$ (chặn chuẩn tại $0.5\sqrt{w^2 + h^2}$). Khoảng cách chuẩn hóa theo kích thước đối tượng $s_{ab} = \max(\|\mathbf{b}_a^{\text{end}}\|, \|\mathbf{b}_b^{\text{start}}\|)$ là:
  $$\tilde{d}_{ab} = \frac{\min\Bigl(\bigl\|\mathbf{p}_a^{\text{end}} + \mathbf{v}_a\, g - \mathbf{p}_b^{\text{start}}\bigr\|_2,\;\; \bigl\|\mathbf{p}_a^{\text{end}} - \mathbf{p}_b^{\text{start}}\bigr\|_2\Bigr)}{s_{ab}}$$
  Cặp hợp lệ phải thỏa mãn $\tilde{d}_{ab} \le d_{\max}(g) = d_0\bigl(1 + 0.15\min(g, 10)\bigr)$ (với $d_0 = \max(\text{stitch\_ratio}, 0.75)$), tỷ lệ diện tích $\in [0.45, 2.2]$ và $\langle \mathbf{f}_a^{\text{end}}, \mathbf{f}_b^{\text{start}} \rangle \ge \tau_{\cos}$. Giải bài toán gán Hungary $1\text{-}1$ cực tiểu hóa:
  $$C^{\text{gap}}_{ab} = 0.45\,\frac{\tilde{d}_{ab}}{d_{\max}(g)} + 0.50\,\bigl(1 - \langle \mathbf{f}_a^{\text{end}}, \mathbf{f}_b^{\text{start}} \rangle\bigr) + 0.05\,\frac{g}{g_{\max}}$$

- **Bước 3D — Nối quỹ đạo tái xuất hiện khi camera di chuyển mạnh (*Camera-Motion Revisit*):** Kích hoạt khi chuyển động máy quay đủ lớn ($\bar{\delta}_{\text{cam}} \ge 0.008$) nhằm liên kết cùng một cá thể xuất hiện trở lại sau khoảng vắng dài ($g > g_{\max}$). Ràng buộc tỷ lệ diện tích $\in [0.40, 2.5]$ và ngưỡng cosine nghiêm ngặt $\tau_{\text{rev}} = \mathrm{clip}(\max(0.84, \mu_a + 0.5\max(\mathrm{MAD}_a, 0.04)), 0.84, 0.94)$, giải gán Hungary cực tiểu hóa chi phí ngoại hình:
  $$C^{\text{rev}}_{ab} = 1 - \langle \mathbf{f}_a, \mathbf{f}_b \rangle$$

Cuối cùng, thông qua bao đóng bắc cầu (*Union-Find transitive closure*) trên tập liên kết từ các bước 3A–3D, mỗi thành phần liên thông tương ứng với một định danh duy nhất, và số đếm dự đoán của video chính là lực lượng tập định danh gốc $N^* = |\mathcal{I}_{\text{final}}|$.

---

## 5. Tổng hợp ký hiệu và tham số cốt lõi

| Ký hiệu | Giá trị mặc định | Giai đoạn | Vai trò toán học / thuật toán |
|---|---:|---|---|
| $\tau_{\text{high}},\; \tau_{\text{low}}$ | $0.26,\; 0.15$ | Stage 1 & 2 | Hai ngưỡng tin cậy phân tách tập phát hiện rõ nét và tập cứu vớt ByteTrack |
| $\sigma_t,\; \mathbf{t}_t$ | Ước lượng RANSAC | Stage 2 (CMC) | Hệ số phóng đại và véc-tơ tịnh tiến 4-DoF biến đổi trạng thái Kalman |
| $r_0,\; r_i^{\text{eff}}$ | $50.0\text{ px}$ | Stage 2 | Bán kính liên kết chuẩn hóa theo kích thước hộp, bước khung hình $s$ và số frame mất dấu $m_i$ |
| $w,\; m_{\max}$ | $3,\; 12$ | Stage 2 | Cửa sổ bền vững xác nhận quỹ đạo mới và tuổi thọ tối đa khi mất dấu liên tiếp |
| $\mathrm{IoU}_{\text{pass2}}$ | $\ge 0.20$ | Stage 2 (ByteTrack) | Ngưỡng chồng lấn không gian bắt buộc ở Lượt 2 chống cướp định danh từ hộp tin cậy thấp |
| $s_{\text{neg}}^{\min},\; \Delta s_{\text{clip}}$ | $0.24,\; 0.03$ | Stage 3 (CLIP) | Ngưỡng sàn khái niệm nền và biên chênh lệch loại trừ dương tính giả ngữ nghĩa |
| $z_k$ | $0.40\bar{c}_k + 0.60\,\mathrm{clip}(a_k,0,1)$ | Stage 3 (DINOv2) | Điểm ngữ nghĩa tổng hợp giữa độ tin cậy phát hiện và tương đồng ngoại hình với mỏ neo |
| $\tau_{\text{Otsu}},\; \tau_{\text{MAD}}$ | Thích nghi theo video | Stage 3 | Ngưỡng tách cụm lưỡng đỉnh Otsu hoặc ngưỡng ngoại lai Lower-MAD khi đơn đỉnh |
| $g_{\max},\; \tau_{\cos},\; \tau_{\text{rev}}$ | $26,\; [0.62, 0.84],\; [0.84, 0.94]$ | Stage 3 (Stitching) | Khoảng trống tối đa và các ngưỡng cosine nối quỹ đạo gián đoạn / tái xuất hiện |
