# Mixup — Visualization

Manim Community, theo
[`scripts/Mixup_Scene_Specification.md`](scripts/Mixup_Scene_Specification.md).
Đã triển khai **Scene 01 / 1.1 Empirical Risk Minimization** và
**Scene 02 / 1.2 Hạn chế của ERM**. Số scene theo đặc tả: mục 1.2 là Scene 02.
Các scene dùng chung `NarratedScene`, theme và thành phần đồ họa; âm thanh và
phụ đề riêng cho cả 13 scene đã có trong `assets/voiceover/`.

## Chạy từ thư mục gốc dự án

Yêu cầu Python 3.11 trở lên, LaTeX và `dvisvgm` có trong `PATH`.
Render dùng trực tiếp voiceover tại máy, không cần mạng và không tạo giọng đọc.
Ví dụ dưới đây dùng môi trường `.venv` sẵn có trên Windows:

```powershell
uv pip install --python .venv\Scripts\python.exe -r Visualization\requirements.txt
.\.venv\Scripts\python.exe Visualization\render.py --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --quality production
# 1.2 — Hạn chế của ERM:
.\.venv\Scripts\python.exe Visualization\render.py --scene 2 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 2 --quality production
```

- `preview`: 854×480, 15 fps, để duyệt chuyển động.
- `production`: 1920×1080, 30 fps, khung hình 16:9.
- `--scene 1` (mặc định) hoặc `--scene 2`: chọn scene theo đặc tả.
- `--still`: chỉ xuất frame cuối, dùng kiểm tra điểm nối scene; không tạo
  voiceover mới hoặc gọi dịch vụ mạng.

Video nằm trong `Visualization/media/videos/<độ phân giải>/scene01_erm.mp4`
hoặc `scene02_erm_limits.mp4`.
Khi có track đã chuẩn bị, `render.py` chép thêm phụ đề `.srt` và `.vtt` cạnh
video. Các file render/cache được bỏ qua bởi Git. Có thể chạy `render.py` từ bất kỳ
thư mục nào; toàn bộ đường dẫn đầu ra và tài nguyên dựa trên vị trí file.

## Voiceover và phụ đề

Nguồn lời đọc duy nhất là mục **Narration** của từng scene trong
[`Mixup_Scene_Specification.md`](scripts/Mixup_Scene_Specification.md).
Tool giữ nguyên lời, dấu câu, ký hiệu và câu chuyển tiếp; chỉ bỏ dòng chú thích
biên tập `*Câu chuyển tiếp nguyên văn:*` khỏi nội dung đọc. Bản thu hiện có dùng
giọng nữ `vi-VN-HoaiMyNeural`, tốc độ `+0%`.

`NarratedScene` luôn nạp audio với `allow_synthesis=False`. Nếu thiếu file hoặc
checksum không hợp lệ khi bật voiceover, render báo lỗi với đường dẫn
`assets/voiceover/sceneNN/<hash>/narration.wav`; không tự tạo hoặc thay thế audio.
Giữ nguyên MP3/WAV hiện có, kể cả tốc độ và câu chuyển tiếp. Phụ đề bị thiếu
có thể được dựng lại từ timestamp đã lưu mà không thay đổi âm thanh.

`tools/prepare_voiceover.py` là công cụ TTS cũ, tách khỏi render. Chỉ sử dụng
khi người dùng yêu cầu rõ ràng việc tạo âm thanh mới; không cần chạy để dựng
hai scene đã triển khai.

Mỗi scene có file MP3 gốc và WAV PCM dành cho Manim. Chuyển MP3 sang WAV dùng
PyAV, không yêu cầu cài riêng `ffmpeg` CLI. Dữ liệu `SentenceBoundary` từ Edge
TTS cung cấp thời điểm bắt đầu/kết thúc câu. Tool đối chiếu từng câu với văn bản
nguồn trước khi xuất phụ đề và các mốc đoạn; không ước lượng timestamp từ số từ.
Các mốc câu/đoạn này tiếp tục điều khiển animation. Phụ đề trong video dùng thêm
mốc từng từ trong `word_timing.json`, được căn trực tiếp với bản thu hiện có.

Phụ đề hiện dần từng từ từ trái sang phải, tối đa **một dòng**. Mỗi lượt là một
cụm ngắn, ưu tiên ngắt ở dấu câu, mệnh đề và cụm từ có nghĩa; giữ các thuật ngữ
như `Empirical Risk Minimization` liền nhau. Cả cụm được căn giữa trước khi hiện
chữ, nên các từ đã xuất hiện không bị dịch ngang khi thêm từ mới. Hết cụm thì
dòng cũ được xóa trước khi hiện cụm tiếp theo; khoảng nghỉ giữa câu được giữ.

Chuẩn bị mốc từng từ một lần từ audio có sẵn:

```powershell
uv pip install --python .venv\Scripts\python.exe -r Visualization\requirements-alignment.txt
.\.venv\Scripts\python.exe Visualization\tools\prepare_captions.py
# Hoặc chỉ chuẩn bị các scene cần dùng:
.\.venv\Scripts\python.exe Visualization\tools\prepare_captions.py --scene 1 2
```

Công cụ dùng [word alignment của Whisper](https://github.com/openai/whisper/blob/main/whisper/timing.py)
với văn bản Narration nguyên gốc, không nhận dạng lại để thay lời phụ đề và
không gọi TTS. Mô hình multilingual `base` được tải vào `assets/whisper/` khi
chuẩn bị lần đầu; audio chỉ được đọc và resample trong bộ nhớ bằng PyAV.
Chỉ các file JSON/SRT/VTT được tạo hoặc cập nhật. Dùng `--force` để căn lại mốc
từ mà vẫn giữ nguyên audio. Khi metadata đã hợp lệ, công cụ tái sử dụng nó và
không cần nạp mô hình. Render không tải mô hình hoặc gọi mạng; nếu thiếu mốc từ
cho audio thật, chương trình báo rõ lệnh cần chạy. Preview im lặng chưa có audio
vẫn dùng timing dự kiến.

SRT/VTT dùng cùng các cụm và ranh giới thời gian với video. Hiệu ứng hiện từng
từ được dựng trực tiếp vào video; file SRT/VTT thông thường hiển thị cả cụm.

Âm thanh được lưu theo khóa SHA-256 của Narration, giọng đọc, tốc độ và phiên
bản định dạng cache. Nếu các giá trị đó không đổi và file còn nguyên vẹn, mọi
lần chạy tiếp theo đều dùng lại bản thu. Thay mốc Timing, bố cục, tiêu đề scene
hoặc bật/tắt voiceover không tạo lại âm thanh. Khi một Narration thay đổi, chỉ
scene tương ứng sẽ báo không tìm thấy bản thu khớp khi render. Cache cũ vẫn được giữ lại; manifest và checksum
giúp phát hiện file thiếu/hỏng trước khi sử dụng.

[`voiceover.json`](voiceover.json) cấu hình bật/tắt voiceover, phụ đề, tốc độ,
thư mục cache và đường dẫn đặc tả. Đường dẫn trong JSON tính từ thư mục chứa
file cấu hình. Có thể ghi đè các lựa chọn khi render:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --voiceover --subtitles
.\.venv\Scripts\python.exe Visualization\render.py --no-voiceover
.\.venv\Scripts\python.exe Visualization\render.py --no-subtitles
.\.venv\Scripts\python.exe Visualization\render.py --voiceover-config Visualization\voiceover.json
.\.venv\Scripts\python.exe Visualization\render.py --still
.\.venv\Scripts\python.exe Visualization\render.py --scene 2 --no-voiceover
```

Tắt voiceover giữ timing/phụ đề từ cache hợp lệ và không gọi mạng. Nếu chưa có
cache, bản render im lặng dùng mốc dựng thử; Scene 01 có phụ đề dự kiến,
Scene 02 chỉ hiện phụ đề khi có timestamp từ voiceover thật.
Tắt phụ đề chỉ ẩn chữ trong video; phụ đề SRT/VTT vẫn được lưu cùng track.

Mỗi scene tự nạp đúng track của mình khi render độc lập bằng CLI Manim:

```powershell
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene01_erm.py Scene01ERM
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene02_erm_limits.py Scene02ERMLimits
```

CLI Manim trực tiếp đọc `voiceover.json` mặc định. Để chọn cấu hình khác cho cả
CLI trực tiếp và các tool, đặt biến môi trường trước khi chạy:

```powershell
$env:MIXUP_VOICEOVER_CONFIG = (Resolve-Path Visualization\voiceover.json).Path
```

## Cấu trúc

```text
Visualization/
├── scene01_erm.py                # Scene01ERM, 6 beat theo lời đọc thực tế
├── scene02_erm_limits.py         # Scene02ERMLimits, 7 beat theo lời đọc thực tế
├── render.py                     # Preview / production / still và tùy chọn voiceover
├── voiceover.json                # Giọng, tốc độ, bật/tắt âm thanh và phụ đề
├── requirements.txt             # Phụ thuộc riêng cho visualization
├── mixup_visuals/
│   ├── theme.py                  # Màu, font, nhãn dùng chung
│   ├── components.py             # Thẻ ảnh, network, điểm lớp, phân phối
│   ├── erm_models.py             # Dữ liệu và trường xác suất minh họa bằng NumPy
│   ├── decision_plot.py          # Axes, heatmap, boundary, điểm dò và thang màu chung
│   ├── narration.py              # Đọc nguyên văn Narration của 13 scene
│   ├── voiceover.py              # Nạp cache, alignment, phụ đề; TTS cũ tách khỏi render
│   └── narrated_scene.py         # Audio/caption và đồng bộ beat dùng chung
├── assets/cifar10/
│   ├── *.png                     # 6 ảnh train + 2 ảnh test, 32×32 gốc
│   └── manifest.json             # Batch, index, class, checksum, nguồn
├── assets/voiceover/             # Bản thu có sẵn, bỏ qua bởi Git
│   ├── timing_report.json        # Timing thực tế của các track đã chuẩn bị
│   └── sceneNN/<hash>/
│       ├── narration.mp3
│       ├── narration.wav
│       ├── narration.txt
│       ├── boundaries.json
│       ├── cues.json
│       ├── subtitles.srt
│       ├── subtitles.vtt
│       └── manifest.json
├── scripts/
│   ├── Mixup_Scene_Specification.md
│   └── scene01_captions.json      # Phụ đề dự kiến khi preview chưa có audio
├── tests/                        # Kiểm tra nội dung, cache và đồng bộ scene
└── tools/
    ├── prepare_cifar_assets.py    # Xuất lại ảnh từ dataset cục bộ
    └── prepare_voiceover.py       # Công cụ TTS cũ, chỉ dùng khi được yêu cầu
```

## Nội dung và timing

### Scene 02 / 1.2 — Hạn chế của ERM

Hai đồ thị chứa cùng 14 điểm (7 Cat / hình tròn, 7 Dog / tam giác), cùng miền
tọa độ và cùng thang màu `p(A | x)`. Cả hai mô hình đều phân loại đúng toàn bộ
điểm huấn luyện. Model 1 có ranh giới đơn giản; Model 2 có ranh giới dao động
trong dải không chứa mẫu. Đây là các trường xác suất dựng để minh họa, không
phải mô hình được huấn luyện hoặc kết quả đo accuracy trên test set.

`erm_models.py` định nghĩa xác suất bằng logistic quanh đường `x = b(y)`.
Đường được vẽ đúng tại `p(A | x) = 0.5`; ảnh heatmap và số xác suất đều tính
từ cùng hàm đó. Hai điểm dò dùng chung một `ValueTracker`, cùng quỹ đạo thẳng
hoàn toàn nằm trong dải trống. Vì vậy chuyển động và số hiển thị luôn nhất quán.

| Mốc thực tế trong voiceover | Nội dung |
|---|---|
| 0–5.975s | Nối từ 6 điểm cuối Scene 01, dựng tập hữu hạn và vùng giám sát |
| 5.975–15.5375s | Sao chép tập điểm; hiện hai ranh giới và trường xác suất |
| 15.5375–22.075s | Pulse điểm, đánh dấu phân loại đúng ở cả hai mô hình |
| 22.075–27.1125s | Highlight dải không có mẫu; hiện quỹ đạo và điểm dò |
| 27.1125–32.875s | Hai điểm dò di chuyển đồng bộ, cập nhật xác suất liên tục |
| 32.875–47.375s | “Unconstrained between samples”; training error thấp chưa bảo đảm generalization |
| 47.375–53.4s | Câu hỏi chuyển tiếp; thu gọn điểm rồi hiện thẻ Cat cho Scene 03 |

Thời lượng bản thu là **53.4 giây**, so với **45 giây** dự kiến. Scene ánh xạ
từng beat sang timestamp của đoạn tương ứng, giữ đến hết âm thanh. Khi render
im lặng mà chưa có cache, dùng timeline dự kiến 45 giây. Không gán tên Mixup
cho bất kỳ mô hình nào và chưa tạo điểm nội suy trong phần này.

### Scene 01 / 1.1 — Empirical Risk Minimization

Bảng sau là **mốc dự kiến trong đặc tả**, dùng làm khung các beat:

| Thời gian | Nội dung |
|---|---|
| 00–05s | Training Set 2×3, Cat/Dog và network input–hidden–output |
| 05–10s | Ảnh chưa thấy từ test set, truyền qua network, prediction minh họa |
| 10–16s | Phân phối giả lập, Expected Risk, highlight kỳ vọng và loss |
| 16–22s | Chọn 6 điểm, sao chép thành tập hữu hạn D |
| 22–30s | Approximation, thay kỳ vọng bằng trung bình hữu hạn, mục tiêu min |
| 30–35s | Tên ERM, câu hỏi chuyển tiếp, giữ 6 điểm cho scene 02 |

Chỉ một công thức risk lớn xuất hiện tại mỗi thời điểm; loss giữ cùng vị trí
khi đổi mục tiêu. “Approximation” không biểu diễn hai risk bằng nhau.
Cat là tròn xanh, Dog là tam giác cam; màu phương pháp ERM là xám.
Phần nội dung chừa 15% chiều cao phía dưới cho phụ đề. Các hình mô phỏng
được ghi “Illustration / Minh họa”; nguồn ảnh hiển thị cùng thẻ ảnh.

Khi có bản thu, Scene 01 đặt hai beat đầu tại hai câu của đoạn mở đầu. Các beat
Expected Risk, finite sample, Empirical Risk, tên ERM và câu chuyển tiếp bắt đầu
theo các đoạn tương ứng trong track. Thời lượng animation và khoảng giữ hình
được điều chỉnh theo từng beat và làm tròn theo frame; scene giữ đến hết audio.
Ví dụ bản thu `+0%` hiện tại dài **45.552 giây**, so với **35 giây** dự kiến
(chênh **+10.552 giây**). Lời đọc được giữ nguyên.

Mỗi lần chạy `prepare_voiceover.py`,
`assets/voiceover/timing_report.json` ghi thời lượng dự kiến/thực tế, độ chênh,
mốc bắt đầu và tổng thời lượng của các track đã chuẩn bị. Một scene được đánh
dấu chênh lệch đáng kể khi độ lệch tuyệt đối đạt
`max(significant_delta_seconds, expected_duration × significant_delta_ratio)`;
mặc định là **max(3 giây, 10%)**. `complete` cho biết đã chuẩn bị đủ 13 scene
hay chưa; `missing_scenes` liệt kê scene chưa có audio. Nếu thiếu track trước đó,
`actual_start_seconds` để trống thay vì suy đoán thời điểm bắt đầu; trường
`prepared_sequence_start_seconds` là mốc khi chỉ nối các track đã có.
`exceeds_10_minutes` ghi nhận khi tổng audio vượt mục tiêu 10 phút.
Báo cáo đo thời lượng audio, chưa cộng các khoảng giữ hình bổ sung của những
scene sẽ triển khai sau này.

Để bổ sung scene khác, kế thừa `NarratedScene`, gọi
`prepare_narration(scene_id)` ngay đầu `construct`, rồi ghép các mốc storyboard
với `track.sentences`/`track.paragraphs` qua `configure_timeline`. Dùng
`play(..., run_time=...)`, `_hold_to(...)` và `_add_captions(track.cues)` như
Scene 01. Mỗi scene tự chuẩn bị/nạp audio theo ID nên không phụ thuộc track
hay trạng thái của scene trước.

`Scene01ERM.handoff_points` chứa thứ tự lớp và tọa độ frame nối cuối.
Hai scene gọi chung `erm_handoff_points()` để dựng lại đúng các điểm đó;
Manim không giữ state giữa các video độc lập.

## Ảnh và tái lập

Ảnh PNG đã được xuất sẵn nên render không cần tải CIFAR-10 hoặc chạy PyTorch.
Để xuất lại từ dataset có sẵn trong dự án:

```powershell
.\.venv\Scripts\python.exe Visualization\tools\prepare_cifar_assets.py
# Hoặc chỉ định thư mục chứa data_batch_1 và test_batch:
.\.venv\Scripts\python.exe Visualization\tools\prepare_cifar_assets.py --data-dir D:\datasets\cifar-10-batches-py
```

Chỉ dùng tool này với các batch CIFAR-10 tin cậy: định dạng Python batch dùng
pickle. Tool chọn 3 mẫu đầu tiên của mỗi lớp trong `data_batch_1`, và 1 mẫu
mỗi lớp trong `test_batch`. Không sửa pixel, không suy luận bằng mô hình thật.
Ảnh hiển thị phóng lớn bằng nearest-neighbor. Cặp cố định dùng lại sau này:
`x_i = train_cat_0.png`, `x_j = train_dog_0.png`.

Nguồn: Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*,
2009. [Trang dữ liệu CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

Pillow được giới hạn dưới 12 để tương thích với thao tác ghép ảnh của Manim
0.19.2. Render và ghép âm thanh dùng PyAV của Manim.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m pytest Visualization\tests -q
```

Các kiểm tra chạy tại máy, không gọi Edge TTS: bao gồm giữ nguyên Narration,
alignment phụ đề, tái sử dụng/invalidate cache, báo cáo timing, gắn audio khi
render scene độc lập và căn animation theo từng mốc lời đọc. Phần 1.2 còn kiểm
tra hai mô hình cùng phân loại đúng mẫu, boundary đúng mức 0.5 và điểm dò chỉ
đi qua vùng chưa có dữ liệu. Scene 01 cũng đã
được kiểm tra bản production H.264 1920×1080 có audio AAC và bản tắt voiceover
chỉ chứa video. Thời lượng container có thể nhỉnh hơn track WAV do frame video
và phần đệm khi mã hóa AAC; báo cáo timing đo trực tiếp audio PCM.

Các kiểm tra phụ đề còn xác nhận ngắt cụm không đổi lời gốc, mốc từng từ không
bị chia đều theo số chữ, tâm dòng không dịch chuyển, và các frame Cairo thực
sự ẩn từ chưa đọc/xóa cụm cũ khi thay dòng hoặc gặp khoảng nghỉ.
