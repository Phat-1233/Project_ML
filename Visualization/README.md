# Mixup — Visualization

Manim Community, scene 01 / **1.1 Empirical Risk Minimization**, theo
[`scripts/Mixup_Scene_Specification.md`](scripts/Mixup_Scene_Specification.md).
Pipeline voiceover chuẩn bị âm thanh và phụ đề riêng cho cả 13 scene trong đặc
tả. Hiện tại animation đã triển khai cho Scene 01; các scene còn lại có thể dùng
lại lớp `NarratedScene` khi bổ sung mã Manim.

## Chạy từ thư mục gốc dự án

Yêu cầu Python 3.11 trở lên, LaTeX và `dvisvgm` có trong `PATH`.
Tạo giọng đọc lần đầu cần kết nối mạng đến dịch vụ Edge TTS. Sau khi có cache
hợp lệ, render dùng lại âm thanh tại máy.
Ví dụ dưới đây dùng môi trường `.venv` sẵn có trên Windows:

```powershell
uv pip install --python .venv\Scripts\python.exe -r Visualization\requirements.txt
.\.venv\Scripts\python.exe Visualization\render.py --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --quality production
```

- `preview`: 854×480, 15 fps, để duyệt chuyển động.
- `production`: 1920×1080, 30 fps, khung hình 16:9.
- `--still`: chỉ xuất frame cuối, dùng kiểm tra điểm nối scene 02; không tạo
  voiceover mới hoặc gọi dịch vụ mạng.

Video nằm trong `Visualization/media/videos/<độ phân giải>/scene01_erm.mp4`.
Khi có track đã chuẩn bị, `render.py` chép thêm phụ đề `.srt` và `.vtt` cạnh
video. Các file render/cache được bỏ qua bởi Git. Có thể chạy `render.py` từ bất kỳ
thư mục nào; toàn bộ đường dẫn đầu ra và tài nguyên dựa trên vị trí file.

## Voiceover và phụ đề

Nguồn lời đọc duy nhất là mục **Narration** của từng scene trong
[`Mixup_Scene_Specification.md`](scripts/Mixup_Scene_Specification.md).
Tool giữ nguyên lời, dấu câu, ký hiệu và câu chuyển tiếp; chỉ bỏ dòng chú thích
biên tập `*Câu chuyển tiếp nguyên văn:*` khỏi nội dung đọc. Giọng nữ cố định
`vi-VN-HoaiMyNeural`, tốc độ mặc định `+0%`, được tạo bằng `edge-tts`.

Chuẩn bị cả 13 scene, hoặc một số scene riêng:

```powershell
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py --scene 1
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py --scene 2 3 4
# Cấu hình khác:
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py --config Visualization\voiceover.json --scene 1
```

Nếu dịch vụ đóng kết nối khi nhận cả scene dài, có thể tạo những track còn
thiếu bằng từng đoạn Narration gốc:

```powershell
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py --scene 2 8 --paragraphs
```

`--paragraphs` gửi nguyên văn từng đoạn, ghép PCM đã giải mã thành một WAV,
gộp các phần MP3 cho scene và dịch timestamp theo số mẫu âm thanh thực tế đã ghép. Tùy chọn này
không đổi khóa cache; bản thu hợp lệ đã có luôn được dùng lại, không tạo lại
chỉ vì thêm cờ này.

Batch vẫn tiếp tục với scene kế tiếp nếu một yêu cầu thất bại. Báo cáo ghi
`errors`, trạng thái `complete` và tiến trình trả mã thoát khác 0 khi có lỗi.
Chạy lại cùng lệnh sẽ dùng cache của các scene đã xong và tạo những track còn
thiếu; có thể giới hạn `--scene` vào các scene lỗi.

Mỗi scene có file MP3 gốc và WAV PCM dành cho Manim. Chuyển MP3 sang WAV dùng
PyAV, không yêu cầu cài riêng `ffmpeg` CLI. Dữ liệu `SentenceBoundary` từ Edge
TTS cung cấp thời điểm bắt đầu/kết thúc câu. Tool đối chiếu từng câu với văn bản
nguồn trước khi xuất phụ đề và các mốc đoạn; không ước lượng timestamp từ số từ.
Phụ đề hiển thị trong video và các file SRT/VTT dùng cùng mốc thời gian này.

Âm thanh được lưu theo khóa SHA-256 của Narration, giọng đọc, tốc độ và phiên
bản định dạng cache. Nếu các giá trị đó không đổi và file còn nguyên vẹn, mọi
lần chạy tiếp theo đều dùng lại bản thu. Thay mốc Timing, bố cục, tiêu đề scene
hoặc bật/tắt voiceover không tạo lại âm thanh. Khi một Narration thay đổi, chỉ
scene tương ứng cần bản thu mới. Cache cũ vẫn được giữ lại; manifest và checksum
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
```

Tắt voiceover giữ timing/phụ đề từ cache hợp lệ và không gọi mạng. Nếu chưa có
cache, bản render im lặng dùng mốc dựng thử và phụ đề dự kiến của Scene 01.
Tắt phụ đề chỉ ẩn chữ trong video; phụ đề SRT/VTT vẫn được lưu cùng track.

Scene 01 tự nạp đúng track của mình khi render độc lập bằng CLI Manim:

```powershell
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene01_erm.py Scene01ERM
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
├── render.py                     # Preview / production / still và tùy chọn voiceover
├── voiceover.json                # Giọng, tốc độ, bật/tắt âm thanh và phụ đề
├── requirements.txt             # Phụ thuộc riêng cho visualization
├── mixup_visuals/
│   ├── theme.py                  # Màu, font, nhãn dùng chung
│   ├── components.py             # Thẻ ảnh, network, điểm lớp, phân phối
│   ├── narration.py              # Đọc nguyên văn Narration của 13 scene
│   ├── voiceover.py              # Edge TTS, cache, alignment, phụ đề, báo cáo
│   └── narrated_scene.py         # Audio/caption và đồng bộ beat dùng chung
├── assets/cifar10/
│   ├── *.png                     # 6 ảnh train + 2 ảnh test, 32×32 gốc
│   └── manifest.json             # Batch, index, class, checksum, nguồn
├── assets/voiceover/             # File tạo tự động, bỏ qua bởi Git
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
    └── prepare_voiceover.py       # Chuẩn bị audio/phụ đề và báo cáo timing
```

## Nội dung và timing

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
Scene 02 khi render riêng cần dựng lại các điểm đó; Manim không giữ state giữa video.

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
render scene độc lập và căn animation theo từng mốc lời đọc. Scene 01 cũng đã
được kiểm tra bản production H.264 1920×1080 có audio AAC và bản tắt voiceover
chỉ chứa video. Thời lượng container có thể nhỉnh hơn track WAV do frame video
và phần đệm khi mã hóa AAC; báo cáo timing đo trực tiếp audio PCM.
