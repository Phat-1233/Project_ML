# Scene 11 — Evidence-driven Figure 2 redesign

## 1. Vấn đề của bản cũ

Scene thực tế là Scene11Evidence trong scene11_evidence.py. Bản cũ dành khoảng 17.5 giây đầu cho dẫn nhập, Cat/Dog interpolation và ví dụ Cat/Dog/Frog; đường miss rate chỉ xuất hiện sau đó. Hai chart dùng dữ liệu vector PDF có nguồn, nhưng chưa có probe lambda, số liệu tại midpoint, mũi tên chênh lệch hoặc phần trăm giảm. Thiết lập so sánh có kiểm soát chưa được trình bày trực tiếp.

Bộ dữ liệu cũ đã đúng nguồn. Đã giữ nguyên cả CSV, metadata và extractor, không thay thế bằng một bộ dữ liệu giả hoặc kết quả chạy model mới.

## 2. File thay đổi và tạo mới

Chỉnh sửa:

- Visualization/scene11_evidence.py: chuyển nội dung sang quan sát và so sánh hai chart; giữ incoming/outgoing handoff thực tế.
- Visualization/mixup_visuals/figure2_paper.py: giữ loader; bổ sung nội suy đúng các đoạn vector, phép tính midpoint, probe, callout, DoubleArrow và bố cục lớn/đôi.
- Visualization/scripts/Mixup_Scene_Specification_EN.md: chỉ thay section Scene 11, gồm narration, thiết kế và timing.
- Visualization/scripts/english_sync_11.json: thay toàn bộ semantic anchors bằng onset từ audio mới, gắn SHA256 audio.
- Visualization/scripts/english_timeline.json: Scene 11 tăng 1 giây; chỉ dịch offset tuyệt đối của các scene sau và cập nhật tổng timeline.
- Visualization/tests/test_scene11_paper.py: kiểm tra dữ liệu, phép tính, hình học, timing, subtitle và phạm vi thay đổi mới.
- Visualization/assets/voiceover_en/timing_report.json: tổng hợp lại metadata từ cache, không tạo lại audio scene khác.

Tạo mới:

- Visualization/tools/prepare_scene11.py: cập nhật sync/timeline và báo cáo số liệu từ cache đã ký; không tổng hợp audio hoặc render.
- Visualization/reports/Scene11_Evidence_Redesign_Report.md: báo cáo này.
- Visualization/reports/scene11_redesign/before_changes.json: snapshot của 111 file hiện có cùng narration, cache và timeline trước task này.
- Visualization/reports/scene11_redesign/data_and_timing.json: số liệu full precision, provenance, narration và các mốc đo từ audio.
- Visualization/reports/scene11_redesign/validation.json: kết quả xác minh cuối cùng.
- Cache Scene 11: Visualization/assets/voiceover_en/scene11/b23011898f9231bd689c8fa5316bb92c6128ecd7c3a8454d866bbc6f9dbdb0cd/. Có narration.wav, narration.mp3, narration.txt, tts_text.txt, boundaries.json, word_timing.json, cues.json, subtitles.srt, subtitles.vtt và manifest.json.

Giữ nguyên dữ liệu có nguồn ở Visualization/assets/results/figure2_paper/figure2_curves.csv và metadata.json. Các cache lịch sử được giữ lại. Repository đã có nhiều thay đổi chưa commit trước task; không quy toàn bộ git status hiện tại cho task này.

## 3. Nguồn và phương pháp lấy dữ liệu

Đã đọc Section 2, Figure 2 và caption trên trang 4 của Paper/1710.09412v2.pdf, bản paper ICLR 2018 hiện có trong repo. Không có bảng số gốc của tác giả được xác minh trong bộ asset đang dùng; sử dụng các vector paths xuất bản trong PDF.

tools/extract_figure2.py dùng PyMuPDF page.get_drawings(), nhận diện bốn polyline gồm 20 đoạn/21 đỉnh mỗi đường. Nhận diện ERM/Mixup từ legend cùng màu của chính PDF, không suy ra bằng thứ tự hoặc hình dáng. Hai hệ trục được hiệu chuẩn độc lập bằng toàn bộ 5 tick x và 6 tick y. Đã trích xuất lại trong bộ kiểm tra và đối chiếu đủ **84/84 điểm** với CSV hiện có, cùng hash PDF và metadata.

Không smoothing, không ép đối xứng, không thêm/bớt điểm, không inference. Đồ thị Manim dùng VMobject.set_points_as_corners; marker dùng nội suy tuyến tính của chính các đoạn đó và axes.c2p. Lambda trong PDF có sai lệch hình học rất nhỏ so với lưới 0.05; giá trị tại đúng lambda 0.5 được nội suy từ tọa độ lưu trong CSV.

Đơn vị miss rate là **phần trăm**, không phải tỷ lệ 0–1; giữ thang 0–50%. Gradient là norm của loss gradient theo **input**, giữ thang 0–0.5 và không tự gán thêm đơn vị, model architecture, hyperparameter, số cặp mẫu hoặc protocol target/input coordinate mà Figure 2 không cung cấp. Các chữ số nhiều dưới đây phục vụ truy vết hình học; không đại diện độ chính xác đo lường thực nghiệm.

## 4. Kết quả tại lambda = 0.5

| Metric | ERM, xấp xỉ | Mixup, xấp xỉ | Giảm tuyệt đối | Giảm tương đối |
|---|---:|---:|---:|---:|
| Prediction Miss Rate | 16.5159959389% | 6.0399986299% | 10.4759973091 điểm phần trăm | 63.4294010958% |
| Loss Gradient Norm | 0.1767529013 | 0.0382867118 | 0.1384661894 | 78.3388495783% |

Công thức: giảm tuyệt đối = ERM − Mixup; giảm tương đối = 100 × (ERM − Mixup) / ERM. Tính bằng full precision, sau đó mới làm tròn để hiển thị.

Callout: **ERM ≈ 16.5%**, **Mixup ≈ 6.0%**, **≈ 63% lower miss rate**; **ERM ≈ 0.177**, **Mixup ≈ 0.038**, **≈ 78% lower gradient norm**. Mỗi kết quả ghi rõ At λ = 0.50. Mức 64% trong đề xuất ban đầu được sửa thành 63% sau xác minh; không tính phần trăm giảm từ hai số đã làm tròn.

Numerical labels, phần trăm, chênh lệch, số trong narration và numeric speech triggers đều dùng cùng dữ liệu qua midpoint_comparison. evidence_narration tạo bản script tương ứng; công cụ chuẩn bị và test kiểm tra script trong spec khớp chính xác với bản này.

Nguồn trên màn hình: “Zhang et al., ICLR 2018, Fig. 2” và “Approx. digitized from Fig. 2”. Đây là giá trị xấp xỉ từ vector đã xuất bản, không phải raw author data hoặc kết quả tái lập của nhóm.

## 5. Animation mới

| Thời điểm audio, xấp xỉ | Nội dung |
|---|---|
| 0.080s | Headline CIFAR-10, cùng architecture/training procedure/evaluation points, công thức và axes lớn xuất hiện đồng thời. |
| 3.773s | Bắt đầu vẽ hai đường miss rate, hoàn thành trước 5s. |
| 5.375s | Giải thích miss ngay bên chart, không dựng lại nội suy ảnh hoặc prediction giả. |
| 7.977–10.057s | Probe lambda chung quét 0 → 1; sau đó trở về 0.5. Hai marker và DecimalNumber đi cùng nhau. |
| 12.818s | Hiện hai giá trị midpoint và DoubleArrow cho chênh lệch. |
| 14.375s / 16.170s | Nhấn ERM 16.5% / Mixup 6.0% đúng onset; hiện ≈63% giảm và ≈10.5 điểm phần trăm. |
| 17.261s | Chart trái reflow sang nửa trái; đồng thời dựng chart gradient và giải thích độ nhạy loss theo input ở nửa phải. |
| 21.330s | Probe gradient khảo sát 0.4 → 0.6 → 0.5. |
| 22.341s / 24.580s | Nhấn 0.177 / 0.038 đúng onset; hiện ≈78% giảm gradient norm. |
| 26.898–31.632s | Giữ cả hai chart, bốn giá trị, hai kết quả và nguồn; thêm kết luận ổn định hơn giữa các training samples. |
| 31.632–33s | Sau WAV, thực hiện handoff Cat/Dog cũ 0.6s và giữ frame cuối. |

Hai chart cuối có cùng chiều dài trục lambda 5.35 đơn vị và chiều cao 2.5 đơn vị, cùng baseline. Numerical callout nằm trong vùng trống phía trên đường cong, có leader line mảnh nối về đúng marker, để chữ không che dữ liệu. Reflow giữ nguyên font và thang y; kiểm tra marker/arrow/callout cả trong và sau Transform. Dừng updater khi reflow, gắn lại theo axes mới và clear trước handoff.

Curve entrance tới WAV end chiếm khoảng **84.4%** phân bổ 33s; đường vẽ xong tới WAV end chiếm khoảng **82.0%**. Hai chart cùng hiện diện đến hết lời đọc, không đổi sang màn hình chỉ có kết luận.

Màu yêu cầu được áp dụng **riêng Scene 11**: ERM #A0A0AB, Mixup #D0E88A, highlight #F3CD79, nền #121417, axes/grid #30343C. Global theme hiện dùng màu khác cho một số vai trò được giữ nguyên. Frame đầu tái tạo đúng header/legend Scene 10, rồi đổi palette trong animation; thẻ Cat/Dog handoff giữ đúng style và tọa độ Scene 12.

## 6. Narration và audio

On CIFAR-10, the authors compared ERM and Mixup between training samples.

A miss means predicting neither source class.

The curves separate toward the midpoint.

At lambda equals 0.5, the miss rate falls from approximately 16.5 percent to 6.0 percent.

The loss gradient norm measures sensitivity to input changes. It falls from approximately 0.177 to 0.038.

Together, these results support more stable behavior between training samples.

Script mới gồm 65 token cách nhau bởi khoảng trắng; các số thập phân tạo nhiều âm tiết hơn số token này. WAV tự nhiên đo được **31.632s**, từ cuối kết thúc tại **31.306832s**. Giữ Edge TTS, en-US-AndrewMultilingualNeural, en-US, rate +10%, pitch +0Hz, volume +0%. Không đổi voice hoặc xử lý tăng tốc/cắt lời.

Đã tổng hợp **riêng Scene 11**. Alignment lấy từ WordBoundary events thực của audio mới, rồi sinh lại word_timing, cue, SRT/VTT và manifest ký checksum. Cache của scene khác chỉ được đọc để kiểm tra. Không dùng timestamp audio cũ hoặc một hệ số co giãn animation toàn scene.

## 7. Timeline và chuyển cảnh

- Scene 11: từ **32s → 33s**, audio **31.632s**, handoff **0.6s**, final hold danh nghĩa **0.768s**; có lượng tử theo frame ở 15/30 fps.
- Offset Scene 11 giữ 496s; kết thúc mới 529s, tương ứng **08:16–08:49**.
- Scene 12: **529–561s**, vẫn dài 32s. Scene 14: **561–593s**, vẫn dài 32s. Chỉ tăng các offset này 1s.
- Tổng active timeline: **593s, 09:53**. Không đổi thứ tự scene hoặc slot Scene 13.
- Giữ frame vào từ Scene 10 và frame ra cho Scene 12. Header/legend đầu đúng geometry cũ; cuối là labeled Cat/Dog tại x=±4.05, tâm ảnh y=0.7.

## 8. Kiểm tra và giới hạn

Đã xác minh source-vector equality, CSV checksum, phép tính midpoint, original axes, cả 20 đoạn trên mỗi đường, marker qua full-width/side-by-side Transform, cập nhật probe trên 41 lambda, numeric-onset alignment, checksum audio/subtitle và preservation của các scene ngoài phạm vi. Đồng hồ animation được giả lập; Scene.render bị chặn trong các bài kiểm tra Scene 11.

Kết quả: **90 tests hồi quy đạt**, thêm **2 tests Scene 11 không có audio cache đạt**; sau chỉnh vị trí callout cuối cùng, chạy lại **9 tests Scene 11 đều đạt**. Các nhóm này có tổng 92 tests riêng biệt; không cộng lần chạy lại thành test mới. Compile bốn file Python, kiểm tra whitespace và CLI registration đều đạt. Lệnh và kết quả được ghi trong scene11_redesign/validation.json. Có kiểm tra hình học text bằng bounding boxes và kiểm tra progressive subtitle theo alignment, nhưng đây không phải đánh giá hình ảnh sau render.

Không render video, frame still hoặc toàn project. Chưa xem preview hoặc nghe voiceover. Chất lượng chuyển động, khả năng đọc ở độ phân giải cuối và phát âm số cần người dùng kiểm tra bằng preview. Các cảnh báo thư viện hiện hữu như pydub thiếu ffmpeg trên PATH và ImageMobject.set_height deprecation không được sửa ngoài phạm vi; pipeline audio hiện hành đã tạo và đọc lại WAV thành công.

Không đưa ra bảo đảm về generalization, robustness mọi hướng hoặc prediction luôn đúng. Figure 2 là bằng chứng về các điểm nội suy được khảo sát, không trực tiếp đo cải thiện test accuracy.

## 9. Lệnh render preview riêng Scene 11

Chạy từ D:\Project_ML:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --scene 11 --quality preview --voiceover --subtitles
```

Lệnh này dùng cache mới có sẵn và chỉ render Scene 11. Báo cáo này không thực thi lệnh render.

Làm mới metadata offline nếu cần:

```powershell
.\.venv\Scripts\python.exe -X utf8 Visualization\tools\prepare_scene11.py
```

Chỉ khi muốn tạo lại cache audio bị thiếu:

```powershell
.\.venv\Scripts\python.exe -X utf8 Visualization\tools\prepare_voiceover.py --scene 11
.\.venv\Scripts\python.exe -X utf8 Visualization\tools\prepare_scene11.py
```
