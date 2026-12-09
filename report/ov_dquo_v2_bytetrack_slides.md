# Bản trình chiếu (Slide & Thuyết trình): OV-DQUO v2 + ByteTrack (CountFast)

> **Mục đích sử dụng:** Bản tóm lược trực quan, ít công thức, chia sẵn thành **6 slide** kèm **gợi ý lời thuyết trình** — rút gọn từ [ov_dquo_v2_bytetrack_method.md](ov_dquo_v2_bytetrack_method.md).

---

## Slide 1: Động lực & Kiến trúc tổng thể 3 giai đoạn

### Nội dung đưa lên Slide
- **Vấn đề của hướng tiếp cận cũ (CountVid / SAM 2.1):**
  - Lan truyền mặt nạ từng đối tượng trên toàn video cực kỳ tốn VRAM và thời gian (mất hàng giờ trên cảnh đông người như MOT20).
- **Giải pháp đề xuất — OV-DQUO v2 + ByteTrack (SAM-free):**
  - **Stage 1 (Khung hình):** Phát hiện hộp giới hạn từ vựng mở 2 dải điểm tin cậy (**OV-DQUO v2**).
  - **Stage 2 (Trực tuyến):** Theo dõi đa đối tượng theo **ByteTrack** tích hợp bù chuyển động camera (**CMC**) & **Kalman bất biến tỷ lệ**.
  - **Stage 3 (Toàn cục):** Lọc nhiễu ngữ nghĩa (**Zero-Shot CLIP + ROI-DINOv2 + Otsu**) và **hợp nhất quỹ đạo 4 bước** $\rightarrow$ **Số đếm cuối $N^*$**.
- **Điểm mạnh cốt lõi:** Chỉ Stage 1 tiền huấn luyện; **Stage 2 & Stage 3 hoàn toàn không cần train lại (*training-free*)**.

### Gợi ý lời thuyết trình
> "Các phương pháp đếm video như CountVid dùng SAM 2.1 để lan truyền mask qua từng frame nên chạy rất chậm trên video đông vật thể. Nhóm em đề xuất thay thế hoàn toàn bước SAM 2.1 bằng một kiến trúc 3 giai đoạn: phát hiện hai dải tin cậy ở Stage 1, theo dõi trực tuyến bằng ByteTrack có bù chuyển động camera ở Stage 2, và hậu kiểm ngữ nghĩa kết hợp nối quỹ đạo toàn cục ở Stage 3. Điểm quan trọng là toàn bộ Stage 2 và Stage 3 hoạt động hoàn toàn không cần huấn luyện lại."

---

## Slide 2: Giai đoạn 1 — Phát hiện hai dải tin cậy (Tóm lược)

### Nội dung đưa lên Slide
- **Đầu vào:** Từng khung hình video $I_t$ + truy vấn văn bản mở (ví dụ: *"person"*, *"penguin"*, *"white crystal"*).
- **Bộ phát hiện OV-DQUO v2** *(kèm tùy chọn cắt lát $2 \times 2$ cho vật nhỏ)* sinh tập hộp giới hạn và độ tin cậy.
- **Phân hoạch 2 dải phục vụ ByteTrack:**
  - **Dải Cao ($\ge 0.26$):** Các đối tượng rõ nét — dùng để khớp chính và khởi tạo quỹ đạo mới.
  - **Dải Thấp ($0.15 - 0.26$):** Các đối tượng bị che khuất hoặc mờ — giữ lại riêng cho pha cứu vớt của ByteTrack (đã loại bỏ các hộp bị đè lên hộp Cao).

### Gợi ý lời thuyết trình
> "Ở Stage 1, bộ phát hiện OV-DQUO v2 nhận khung hình và text prompt để trả về các bounding box. Thay vì cắt bỏ hoàn toàn các box điểm thấp như cách làm truyền thống, tụi em tách thành hai dải: dải điểm cao để theo dõi chính và tạo ID mới, còn dải điểm thấp được giữ lại có chọn lọc để giúp ByteTrack cứu các vật thể bị che khuất tạm thời ở Stage 2."

---

## Slide 3: Giai đoạn 2A — Bù chuyển động Camera & Bộ lọc Kalman thích nghi

### Nội dung đưa lên Slide
- **Bù chuyển động Camera 4-DoF (CMC):**
  - Theo dõi các điểm góc đặc trưng giữa 2 frame liên tiếp bằng **Lucas–Kanade + RANSAC** để tách riêng chuyển động toàn cục của máy quay (xoay, thu phóng, tịnh tiến).
  - Tự động hoàn nguyên về đồng nhất nếu khung hình rung nhiễu bất thường.
- **Bộ lọc Kalman bất biến tỷ lệ (Scale-Invariant Kalman):**
  - Chiếu cả trạng thái lẫn ma trận hiệp phương sai qua phép biến đổi CMC trước khi dự đoán.
  - Nhiễu mô hình tỷ lệ theo kích thước $(w, h)$ của từng vật $\rightarrow$ theo dõi ổn định cả người rất nhỏ ở xa lẫn vật thể lớn ở gần.
- **Hiệu chỉnh vận tốc hướng quan sát (OC-SORT):**
  - Khi nối lại sau mất dấu, cập nhật lại hướng vận tốc từ quan sát thật để tránh trôi hộp dự đoán; đồng thời hãm vận tốc khi vật thể đang bị che khuất.

### Gợi ý lời thuyết trình
> "Khi chuyển từ phân đoạn mask sang theo dõi box, thách thức lớn nhất là máy quay rung lắc hoặc lia nhanh khiến bộ lọc Kalman dự đoán sai vị trí. Do đó ở Stage 2, tụi em ước lượng chuyển động camera 4 bậc tự do bằng luồng quang học thưa và RANSAC để bù trực tiếp vào trạng thái và độ bất định của Kalman. Ngoài ra, nhiễu Kalman được chuẩn hóa theo kích thước từng box và kết hợp hiệu chỉnh vận tốc kiểu OC-SORT giúp tracking mượt ngay cả khi vật thể vừa đi qua vùng che khuất."

---

## Slide 4: Giai đoạn 2B — Liên kết hai pha theo ByteTrack & Lọc bền vững

### Nội dung đưa lên Slide
- **Chi phí ghép cặp tổng hợp (tối ưu 1-1 bằng thuật toán Hungary):**
  $$C_{ij} = 0.45\,(1 - \mathrm{IoU}_{ij}) + 0.40\,\text{Khoảng cách chuẩn hóa} + 0.15\,\text{Lệch kích thước}$$
- **Cơ chế gán 2 pha cốt lõi theo ByteTrack:**
  - **Lượt 1 (Ưu tiên cao):** Ghép các quỹ đạo đã xác nhận với **hộp điểm Cao** ($\ge 0.26$).
  - **Lượt 2 (Cứu vớt che khuất):** Các quỹ đạo còn sót tiếp tục ghép với **hộp điểm Thấp** ($0.15 - 0.26$) dưới điều kiện chặt **$\mathrm{IoU} \ge 0.20$** $\rightarrow$ cứu đối tượng mờ mà **không bị cướp ID** sang người bên cạnh.
  - **Lượt 3 & Khởi tạo:** Ghép các quỹ đạo thử nghiệm; chỉ hộp điểm Cao còn dư mới được tạo ID mới (chặn sinh trùng lặp).
- **Lọc bền vững ($w = 3$):** Một ID chỉ được xác nhận đếm khi xuất hiện tối thiểu $3$ khung hình (loại bỏ hoàn toàn nhiễu chớp nhoáng $1$ frame).

### Gợi ý lời thuyết trình
> "Trung tâm của Stage 2 là cơ chế gán hai pha theo ByteTrack kết hợp hàm chi phí dựa trên IoU, khoảng cách tâm chuẩn hóa theo kích thước vật và tỷ lệ diện tích. Ở Lượt 1, hệ thống ghép track với các box điểm cao; ở Lượt 2, các track mới mất dấu được cứu vớt bằng box điểm thấp nhưng bắt buộc phải có IoU từ 0.20 trở lên để tránh hiện tượng nuốt nhầm ID ở đám đông. Cuối cùng, chỉ những track tồn tại ít nhất 3 frame mới được xác nhận để loại bỏ nhiễu tức thời."

---

## Slide 5: Giai đoạn 3A — Xác thực ngữ nghĩa Zero-Shot CLIP & Lọc ngoại hình DINOv2

### Nội dung đưa lên Slide
- **Bài toán còn lại sau Stage 2:** Tracker hình học vẫn giữ lại các vật tĩnh giống mục tiêu nhưng **sai ngữ nghĩa** (như cửa sổ, đèn tường, cột, biển báo).
- **Lớp lọc 1 — Zero-Shot EVA02-CLIP:**
  - Lấy mẫu thưa tối đa $3$ ảnh cắt ngữ cảnh mỗi quỹ đạo, đối chiếu prompt mục tiêu với tập khái niệm nền (tường, cửa sổ, cây cối...).
  - Có cơ chế **tự loại trừ** (nếu người dùng đếm chính *"tree"* thì không coi *"tree"* là nền) và **biên bảo vệ lệch miền** (an toàn với ảnh hiển vi như tinh thể).
- **Lớp lọc 2 — Sparse ROI-DINOv2 + Ngưỡng thích nghi Otsu / MAD:**
  - Chỉ mã hóa tối đa $5$ khung hình/quỹ đạo ($O(\text{số quỹ đạo})$) và gộp token theo vùng giao hộp $\rightarrow$ tính điểm tổng hợp $z_k$ giữa độ tin cậy và tương đồng với nhóm mỏ neo.
  - Tự động tách cụm lưỡng đỉnh bằng **ngưỡng Otsu** (hoặc **Lower-MAD** khi phân bố đồng nhất) để loại nốt các track ngoại lai.

### Gợi ý lời thuyết trình
> "Vì Stage 2 chỉ theo dõi dựa trên hình học, các đối tượng nền đứng yên như cửa sổ hay cột đèn nếu bị detector bắt nhầm nhiều frame vẫn tạo thành track hợp lệ. Vì vậy ở đầu Stage 3, tụi em dùng hai lớp lọc hoàn toàn zero-shot: lớp thứ nhất dùng EVA02-CLIP để đối chiếu track với các khái niệm nền thông dụng; lớp thứ hai dùng DINOv2 lấy mẫu thưa kết hợp phân ngưỡng Otsu tự động để loại bỏ nốt các ngoại lai khác biệt về ngoại hình so với phần lớn đối tượng thật."

---

## Slide 6: Giai đoạn 3B — Hợp nhất quỹ đạo toàn cục & Hiệu năng thực nghiệm

### Nội dung đưa lên Slide
- **Hợp nhất quỹ đạo toàn cục 4 bước (Global Tracklet Stitching):**
  1. **Gộp trùng lặp song song:** Hợp nhất hai ID cùng bám một vật trên phần lớn chiều dài.
  2. **Chuyển giao biên ngắn:** Nối liền hai phân đoạn giao nhau $1$–$4$ khung hình.
  3. **Nối đứt gãy theo động học + DINOv2:** Giải ghép cặp Hungary qua khoảng trống che khuất tối đa $26$ frame bằng vận tốc dự đoán và ngoại hình hai đầu mút.
  4. **Tái xuất hiện khi camera lia mạnh:** Kích hoạt khi chuyển động camera lớn để hợp nhất cùng một cá thể quay lại khung hình.
  $\rightarrow$ **Số đếm cuối $N^*$** = số thành phần liên thông duy nhất sau 4 bước.

- **Đối chiếu nhanh trên 4 Benchmark (MAE ↓ / Avg Seconds per Video ↓):**

| Phương pháp | TAO-16 *(20)* | Penguins *(3)* | Crystals *(7)* | MOT20 *(3)* |
|---|---:|---:|---:|---:|
| **CountVid (`CountGD + SAM 2.1`)** *(Paper)* | `2.60` / — *(357)* | `4.00` / `~1,606s` | `69.10` / `~150s`† | `50.00` / `~3,350s`† |
| **`OV-DQUO v2 + SAM 2.1`** | `4.95` / `28.7s` | `7.00` / `352.8s` | `38.43` / `88.6s` | `55.67` / `9,288.5s` |
| **CountFast (`OV-DQUO v2 + ByteTrack`)** | **`4.40` / `8.3s`** | **`4.33` / `53.5s`** | **`26.57` / `29.7s`** | `207.00` / **`210.3s`** |

- **Kết luận thuyết trình:** **Thắng `OV-DQUO v2 + SAM 2.1` cả về MAE lẫn tốc độ trên 3/4 benchmark** (nhanh hơn **3×–6.6×**), và trên **MOT20 nhanh hơn `44.2×`** (`3.5` phút thay vì `2.6` giờ/video).

### Gợi ý lời thuyết trình
> "Cuối cùng, để khắc phục việc ID bị gãy khúc sau khi bị che khuất dài hoặc camera lia qua lại, Stage 3 chạy quy trình hợp nhất 4 bước kết hợp động học và đặc trưng ngoại hình DINOv2 để gom các phân đoạn của cùng một vật về chung một định danh duy nhất. Kết quả thực nghiệm cho thấy khi thay SAM 2.1 bằng kiến trúc ByteTrack và hậu kiểm đề xuất, hệ thống không chỉ nhanh hơn từ 3 đến 44 lần mà còn đạt MAE thấp hơn trên cả 3 tập TAO, Penguins và Crystals; hạn chế còn lại là trên cảnh cực kỳ đông đúc như MOT20-05 với hơn 1.200 người nhỏ sát nhau, tracker dạng box vẫn dễ bị gộp nhầm ID hơn so với phân đoạn mask từng người của SAM 2.1."
