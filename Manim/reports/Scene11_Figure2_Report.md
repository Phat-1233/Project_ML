# Scene 11 — Prediction Miss Rate and Gradient Norm

Scene 11 đã chuyển sang Figure 2 của tác giả, trích xuất từ vector PDF. Không dùng checkpoint hoặc kết quả đánh giá dở dang làm dữ liệu cho video. Không render scene, frame still hoặc toàn bộ video; chưa phát nghe audio hoặc kiểm tra hình ảnh scene sau render.

## Dừng đánh giá bổ sung

- Đã gửi Ctrl-C đúng command session `55983`; tiến trình kết thúc với exit code 1. Không dừng tiến trình ngoài task. Không tiếp tục forward pass, inference hoặc input gradient sau yêu cầu đổi kế hoạch.
- Checkpoint gốc ở `Source/results/checkpoint for figure 2/` được bảo toàn. Năm archive đã khôi phục được kiểm tra từng member bằng SHA256 với các file gốc, gồm các file ẩn; nội dung khớp hoàn toàn.
- Giữ nguyên các sản phẩm dở dang trong `Source/results/figure2/`, đánh dấu tại `STATUS.json`: `official_experimental_results: false`, `use_in_video: false`. Không tạo CSV tổng hợp chính thức từ chúng.
- Các thành phần không còn cần cho Scene 11: năm recovered checkpoints (`erm_seed0/1/2.pt`, `mixup_seed0/1.pt`), bốn `*_results.json` của seeds 0/1, ba `pairs_seed*.npz`, `protocol.json` và `checkpoint_audit.json`. Chúng được giữ để kiểm tra, không được loader Manim tham chiếu.
- Các script đánh giá tạm `Source/experiments/figure2.py`, `Source/tests/test_figure2.py`, `mixup_visuals/figure2_results.py` và `tools/export_figure2.py` không còn trong cây mã. Không xóa dữ liệu hoặc checkpoint gốc.

## Trích xuất và xác minh dữ liệu

Nguồn thực tế: `Paper/1710.09412v2.pdf`, trang 4, Figure 2(a)/(b). `tools/extract_figure2.py` sử dụng PyMuPDF `page.get_drawings()` để nhận diện bốn polyline, mỗi đường đúng 20 đoạn thẳng/21 điểm. Drawing indices trong PDF này là 14/15 cho miss rate và 36/37 cho gradient norm.

Phân biệt phương pháp bằng màu của đường và legend cùng màu: swatches 21/22 và 43/44, đối chiếu text `ERM` và `mixup`. Màu chỉ dùng để nhận nguồn; Manim sử dụng màu phương pháp hiện hành của `theme.py`.

Mỗi panel được hiệu chuẩn độc lập bằng cả 5 x ticks và 6 y ticks, bao gồm text nhãn. Chuyển đổi affine từ tọa độ PDF, có đảo chiều y vì PDF tăng y xuống dưới. Metadata lưu toàn bộ tick coordinates, hệ số chuyển đổi, path indices, màu nguồn, bounding boxes legend, SHA256 PDF/CSV và phiên bản PyMuPDF.

Kết quả xác minh:

- Đủ 84 điểm; tọa độ CSV khớp từng đỉnh vector PDF khi chạy trích xuất lại.
- Sai số lớn nhất khi hiệu chuẩn các tick là **0,00000916 PDF point**. Đây là sai số hình học của tọa độ, không phải sai số thống kê hoặc độ chính xác của thực nghiệm.
- Giữ đủ các đoạn gốc, không smoothing, không ép đối xứng, không thêm hoặc bỏ điểm. Lambda lưu full precision sau phép chuyển tọa độ; sai lệch rất nhỏ so với lưới 0,05 là độ chính xác tọa độ PDF.
- Đối chiếu ảnh tham chiếu được rasterize từ chính PDF tại `reports/scene11/paper_figure2_reference.png`. Ảnh này chỉ phục vụ kiểm tra nguồn, không được scene Manim tải hoặc hiển thị.
- Thang y gốc: miss rate **0–50%**; gradient norm **0–0,5**. Cả hai trục x là lambda **0–1**. Đỉnh đường miss rate xấp xỉ **16,516% ERM / 6,040% Mixup**; gradient xấp xỉ **0,176753 / 0,038287**.
- Trong các điểm trích xuất, Mixup có miss rate thấp hơn ở **21/21** điểm và gradient thấp hơn ở **17/21** điểm. Vì vậy narration giữ từ **“generally”**; không khẳng định gradient thấp hơn tại mọi điểm.

Các giá trị là **xấp xỉ trích xuất từ hình vector đã xuất bản**, không phải raw experimental data của tác giả hoặc kết quả tái lập của nhóm. Paper không mô tả đầy đủ target/input coordinate space để khôi phục toàn bộ protocol gradient; không gán giả định soft target hoặc normalized-input của kế hoạch cũ vào dữ liệu paper. Không thêm SD/confidence band.

## Manim và chuyển cảnh

`scene11_evidence.py` dùng các helper hiện có: `NarratedScene`, `method_legend`, `MixupDiagram`, `LambdaSlider`, `image_card` và `mixup_pixels`.

1. Tái tạo đúng header và legend frame cuối của code Scene 10, giữ nguyên code/narration/audio Scene 10.
2. Hiện Cat/Dog cố định và ảnh nội suy thật; cùng một tracker cập nhật marker, lambda và pixel. Lambda 1 là Cat, 0 là Dog.
3. Hiện Cat — Not a miss, Dog — Not a miss, Frog — Miss để giải thích định nghĩa; các candidates không được mô tả là dự đoán checkpoint trên cặp ảnh.
4. Dựng hai chart bằng các đoạn thẳng của CSV. Nguồn xuất hiện cùng chart: `Zhang et al., ICLR 2018, Fig. 2 — Redrawn from vector data`; thêm dòng `Approximate values extracted from the published PDF`.
5. Gradient có chú thích `Sensitivity of loss to input changes`; kết thúc với `More stable behavior between training samples`. Highlight nằm trong khoảng lambda 0,25–0,75 và không đổi các điểm đường cong.
6. Sau cuối WAV, fade charts/legend/nguồn, khôi phục labeled Cat/Dog cards tại x = −4,05/+4,05 và y = 0,7, làm frame dùng lại cho Scene 12.

Loader kiểm tra checksum CSV, số điểm, thứ tự và phép chuyển tọa độ; thiếu/sai dữ liệu thì báo lỗi, không tự sinh đường minh họa. Khi render không import PyMuPDF, load checkpoint hoặc chạy model. Helper `QualitativeEvidencePanel` với đường sin minh họa cũ đã được bỏ.

## Narration cuối cùng

To better understand why Mixup improves generalization, let's look at another experiment from the original paper.

The authors examined how ERM and Mixup behave between randomly selected training samples.

A prediction counts as a miss if it belongs to neither of the two original classes.

The Mixup model produced fewer such misses and generally exhibited smaller loss gradient norms with respect to the input.

These findings support the idea that Mixup encourages more stable behavior between training samples.

## Audio, timing và số scene

- Giữ nguyên cấu hình chung: Edge TTS, `en-US-AndrewMultilingualNeural`, `en-US`, rate `+10%`, pitch `+0Hz`, volume `+0%`.
- Audio mới đo từ PCM WAV: **30,648s**. Word alignment lấy từ **WordBoundary events thực** của chính lần tổng hợp này; phụ đề SRT/VTT gắn checksum với audio và narration.
- Cache Scene 11: `assets/voiceover_en/scene11/3183d77a7a9a8a8d04c6755013dc27071910e86afe8c1eb7567775a81804fbc2/`.
- Scene 11: **32s**, gồm handoff 0,6s sau WAV và giữ hình 0,752s; thời lượng video có lượng tử theo frame. Các beat dùng onset riêng trong `scripts/english_sync_11.json`; không dùng timestamp cũ hoặc co giãn toàn scene.
- Theo lựa chọn của người dùng, Conclusion chuyển từ 12 sang **14**; narration, PCM, audio MP3, alignment, phụ đề và thời lượng **32s** giữ nguyên. Cache được sao chép cùng content key sang `scene14`; chỉ scene ID trong manifest thay đổi, cache cũ giữ nguyên.
- **12 — Memorization of Corrupted Labels**, **13 — Ablation Studies**: giữ số, chưa triển khai, chưa đăng ký render hoặc phân bổ thời gian. Không tạo nội dung thay thế cho hai scene này.
- Video đang triển khai gồm **00–11 và 14**, tổng **560s (09:20)**. Các scene khác giữ nguyên thời lượng; Conclusion chỉ dịch offset thêm 11s sau Scene 11. Tổng này chưa bao gồm 12/13; cần kiểm tra lại giới hạn 10 phút khi bổ sung chúng.

## File của cập nhật này

Mới:

- `tools/extract_figure2.py`.
- `mixup_visuals/figure2_paper.py`.
- `assets/results/figure2_paper/figure2_curves.csv`, `metadata.json`.
- `scripts/english_sync_11.json`.
- `tests/test_scene11_paper.py`.
- `reports/scene11/before_changes.json`, `paper_figure2_reference.png`, `validation.json`, và báo cáo này.
- Cache voiceover mới của Scene 11, cache Conclusion `scene14`, và dấu trạng thái hủy `Source/results/figure2/STATUS.json` (các kết quả/checkpoint/cache cục bộ được Git ignore theo cấu hình sẵn có).

Cập nhật:

- `scene11_evidence.py`; `scene12_conclusion.py` chuyển tên/class/scene ID sang `scene14_conclusion.py`.
- `scripts/Mixup_Scene_Specification_EN.md`, `english_timeline.json`; các cue Conclusion trong `english_sync_06_12.json` đổi ID thành 14, cue Scene 11 cũ thay bằng manifest riêng mới.
- `render.py`, `mixup_visuals/video_timeline.py` giữ slots 12/13 và đăng ký 14; `mixup_visuals/evidence_visuals.py` bỏ qualitative curves cũ.
- `requirements.txt`, `README.md`; mô tả thứ tự trong `tools/check_english.py`.
- Các test narration/voiceover/timeline/introduction/English scenes được điều chỉnh cho số scene và nội dung Scene 11 mới; không sửa scene implementation ngoài phần chuyển số Conclusion.

Repository đã có nhiều thay đổi chưa commit trước task này; danh sách trên chỉ mô tả phần công việc hiện tại, không quy toàn bộ `git diff` cho cập nhật Scene 11.

## Kiểm tra và phần chưa xác nhận

- Compile/import/CLI registration: đạt.
- Sáu test mới của Scene 11: đạt, gồm đối chiếu toàn bộ vector, dữ liệu hỏng/thiếu, hình học đường, clock/lifecycle 15 và 30 fps, pixels/marker/source/handoff và bảo toàn audio/narration của các scene khác.
- Hai kiểm tra Scene 11 không có voiceover cache và training results, ở 15/30 fps: đạt; chỉ chạy `construct()` với animation clock giả lập, không render.
- Bộ kiểm tra rộng hơn: **97 passed, 2 failed**. Hai failure nằm ở test Scene 00 đang tham chiếu `Source/results/visualization_element/candidates.json` không tồn tại; dữ liệu hiện có nằm ở `Source/results/intro_element/`. Không sửa implementation hoặc dữ liệu Scene 00 trong task này.
- Kiểm tra ảnh scene, nghe phát âm và chất lượng render cuối cùng: chờ người dùng render. Không gọi `Scene.render()` trong kiểm tra Scene 11.

## Lệnh để người dùng render

Từ `D:\Project_ML`:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --scene 11 --quality preview --voiceover --subtitles
```

Bản production:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --scene 11 --quality production --voiceover --subtitles
```

Trích xuất lại dữ liệu chỉ cần PDF và PyMuPDF, không chạy model:

```powershell
.\.venv\Scripts\python.exe Visualization\tools\extract_figure2.py
```
