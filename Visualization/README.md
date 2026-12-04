# Mixup — Visualization

Manim Community, theo
[`scripts/Mixup_Scene_Specification.md`](scripts/Mixup_Scene_Specification.md).
Đã triển khai **Scene 01 / 1.1 Empirical Risk Minimization**,
**Scene 02 / 1.2 Hạn chế của ERM**,
**Scene 03 / 2.1 Từ Data Augmentation đến Mixup**,
**Scene 04 / 2.2 Giới thiệu Mixup**,
**Scene 05 / 3.1 Input Interpolation**,
**Scene 06 / 3.2 Label Interpolation**,
**Scene 07 / 4 Controlling Mixup Strength**,
**Scene 08 / 5.1 Cơ chế Regularization**,
**Scene 09 / 5.2 Ảnh hưởng của Mixup đến hành vi dự đoán** và
**Scene 10 / 5.3 Từ Regularization đến Generalization**.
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
# 2.1 — Từ Data Augmentation đến Mixup:
.\.venv\Scripts\python.exe Visualization\render.py --scene 3 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 3 --quality production
# 2.2 — Giới thiệu Mixup:
.\.venv\Scripts\python.exe Visualization\render.py --scene 4 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 4 --quality production
# 3.1 — Input Interpolation:
.\.venv\Scripts\python.exe Visualization\render.py --scene 5 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 5 --quality production
# 3.2 — Label Interpolation:
.\.venv\Scripts\python.exe Visualization\render.py --scene 6 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 6 --quality production
# 4 — Controlling Mixup Strength:
.\.venv\Scripts\python.exe Visualization\render.py --scene 7 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 7 --quality production
# 5.1 — Cơ chế Regularization:
.\.venv\Scripts\python.exe Visualization\render.py --scene 8 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 8 --quality production
# 5.2 — Ảnh hưởng của Mixup đến hành vi dự đoán:
.\.venv\Scripts\python.exe Visualization\render.py --scene 9 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 9 --quality production
.\.venv\Scripts\python.exe Visualization\render.py --scene 9 --still
# 5.3 — Từ Regularization đến Generalization:
.\.venv\Scripts\python.exe Visualization\render.py --scene 10 --quality preview
.\.venv\Scripts\python.exe Visualization\render.py --scene 10 --quality production
.\.venv\Scripts\python.exe Visualization\render.py --scene 10 --still
```

- `preview`: 854×480, 15 fps, để duyệt chuyển động.
- `production`: 1920×1080, 30 fps, khung hình 16:9.
- `--scene 1` (mặc định) đến `--scene 10`: chọn scene theo đặc tả.
- `--still`: chỉ xuất frame cuối, dùng kiểm tra điểm nối scene; không tạo
  voiceover mới hoặc gọi dịch vụ mạng.

Video nằm trong `Visualization/media/videos/<độ phân giải>/scene01_erm.mp4`
hoặc `scene02_erm_limits.mp4`, `scene03_augmentation.mp4`, `scene04_mixup_intro.mp4`,
`scene05_input_interpolation.mp4`, `scene06_label_interpolation.mp4`,
`scene07_mixup_strength.mp4`, `scene08_regularization.mp4`,
`scene09_prediction_behavior.mp4`, `scene10_generalization.mp4`.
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
các scene đã triển khai.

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
Scene 02–10 chỉ hiện phụ đề khi có timestamp từ voiceover thật.
Tắt phụ đề chỉ ẩn chữ trong video; phụ đề SRT/VTT vẫn được lưu cùng track.

Mỗi scene tự nạp đúng track của mình khi render độc lập bằng CLI Manim:

```powershell
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene01_erm.py Scene01ERM
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene02_erm_limits.py Scene02ERMLimits
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene03_augmentation.py Scene03Augmentation
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene04_mixup_intro.py Scene04MixupIntro
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene05_input_interpolation.py Scene05InputInterpolation
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene06_label_interpolation.py Scene06LabelInterpolation
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene07_mixup_strength.py Scene07MixupStrength
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene08_regularization.py Scene08Regularization
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene09_prediction_behavior.py Scene09PredictionBehavior
.\.venv\Scripts\python.exe -m manim -ql Visualization\scene10_generalization.py Scene10Generalization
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
├── scene03_augmentation.py       # Scene03Augmentation, 7 beat theo lời đọc thực tế
├── scene04_mixup_intro.py        # Scene04MixupIntro, 8 beat theo lời đọc thực tế
├── scene05_input_interpolation.py # Scene05InputInterpolation, công thức và RGB từng pixel
├── scene06_label_interpolation.py # Scene06LabelInterpolation, soft target 10 lớp và loss
├── scene07_mixup_strength.py      # Scene07MixupStrength, phân phối Beta và mức độ trộn
├── scene08_regularization.py      # Scene08Regularization, soft target và cơ chế regularization
├── scene09_prediction_behavior.py # Scene09PredictionBehavior, cùng input và chart dự đoán 10 lớp
├── scene10_generalization.py      # Scene10Generalization, toy error, L1/L2 và underfitting
├── render.py                     # Preview / production / still và tùy chọn voiceover
├── voiceover.json                # Giọng, tốc độ, bật/tắt âm thanh và phụ đề
├── requirements.txt             # Phụ thuộc riêng cho visualization
├── mixup_visuals/
│   ├── theme.py                  # Màu, font, nhãn dùng chung
│   ├── components.py             # Thẻ ảnh, network, điểm lớp, phân phối
│   ├── erm_models.py             # Dữ liệu và trường xác suất minh họa bằng NumPy
│   ├── decision_plot.py          # Axes, heatmap, boundary, điểm dò và thang màu chung
│   ├── augmentation_visuals.py   # Biến thể ảnh, X-quang sơ đồ, chuyên gia, điểm nối 03 → 04
│   ├── interpolation.py          # Nội suy pixel RGB, giữ nguyên hai ảnh nguồn
│   ├── mixup_intro.py            # Bộ ba ảnh, thanh nhãn đồng bộ, biểu tượng loại dữ liệu
│   ├── input_interpolation.py    # Zoom cùng tọa độ pixel và phép tính RGB từ ảnh thật
│   ├── label_interpolation.py    # Vector 10 lớp, chart target và thanh lambda dùng chung tracker
│   ├── mixup_strength.py         # Mật độ Beta, lấy mẫu có seed, đồ thị và dải ảnh Mixup
│   ├── regularization.py         # Hàm dự đoán đồ chơi, soft CE, đồ thị và đoạn nội suy
│   ├── prediction_behavior.py   # Chuỗi xác suất minh họa, hai input đồng bộ và chart 10 lớp
│   ├── generalization_models.py  # Điểm train/test, boundary và error cho ví dụ đồ chơi
│   ├── generalization_visuals.py # Scatter, dấu lỗi, chart error và generalization gap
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
│   ├── test_regularization.py    # Miền xác suất, soft CE, hình học và timing Scene 08
│   ├── test_prediction_behavior.py # Tổng xác suất, pixel đồng bộ và timing Scene 09
│   └── test_generalization.py    # Error count, hình học và timing Scene 10
└── tools/
    ├── prepare_cifar_assets.py    # Xuất lại ảnh từ dataset cục bộ
    └── prepare_voiceover.py       # Công cụ TTS cũ, chỉ dùng khi được yêu cầu
```

## Nội dung và timing

### Scene 10 / 5.3 — Từ Regularization đến Generalization

Hai panel ERM (xám) và Mixup (xanh lá) dùng cùng **14 training points** và
**12 test points**, cùng giới hạn trục. Cat/A giữ ký hiệu tròn xanh dương,
Dog/B giữ ký hiệu tam giác cam; training points đặc và test points viền rỗng.
Các dấu X đánh dấu lỗi được tính từ boundary và nhãn của chính điểm hiển thị.

Trong **Toy example / Ví dụ đồ chơi** này, cả hai classifier phân loại đúng
`14/14` training points. ERM sai `3/12` test points (**25%**), Mixup sai
`1/12` (**8.3%** khi làm tròn). Scatter plot, cột train/test error và dấu ngoặc
Generalization Gap dùng cùng phép tính; gap bằng test error trừ training error.
Đây là dữ liệu và classifier giải tích minh họa, **không phải số liệu thực
nghiệm từ paper** hoặc output của mạng đã huấn luyện. Trong ví dụ, gap nhỏ hơn
đi cùng test error thấp hơn; điều đó không biểu diễn bảo đảm generalization
cho mọi dữ liệu hay mọi cấu hình Mixup.

Hai thẻ công thức phân biệt L1/L2 thêm penalty trên trọng số
`J(theta) = R_emp(theta) + gamma Omega(theta)` với Mixup thay đổi dữ liệu và
nhãn trong `R_mix(theta) = E[loss(f_theta(x_tilde), y_tilde)]`.
`Omega(theta)` là chuẩn L1 hoặc bình phương chuẩn L2 trên trọng số được
regularize. `gamma` là hệ số penalty, tách khỏi lambda của Mixup; kỳ vọng Mixup
lấy theo cặp mẫu và lambda, không thêm penalty lên trọng số trong công thức.

Phần cuối dùng boundary `x = 2` bỏ sót **3/14 training points**, minh họa
**Underfitting** có thể xảy ra khi nội suy quá mạnh. Đây là một tình huống
minh họa, không khẳng định mọi giá trị alpha lớn đều gây underfitting.
Khi chuyển sang Scene 11, toàn bộ giá trị và đồ thị toy được xóa, chỉ giữ
hai ô legend ERM/Mixup trước khi xuất hiện kết quả thực nghiệm có nguồn.

Scene dùng nguyên voiceover 10 dài **48.768 giây**, thay cho 35 giây dự kiến,
cùng phụ đề tiếng Việt từng từ đã căn với audio. Các mốc đoạn/câu lời đọc là:

| Mốc audio thực tế | Nội dung |
|---|---|
| 0–5.275s | Câu hỏi mở đầu; hai boundary cùng khớp training points |
| 5.275–16.8375s | Test points, lỗi và generalization gap trong ví dụ |
| 16.8375–25.2375s | L1/L2 regularization và penalty trên trọng số |
| 25.2375–32.35s | Mixup regularize qua dữ liệu và nhãn huấn luyện |
| 32.35–40.5125s | Nội suy quá mạnh có thể dẫn đến underfitting |
| 40.5125–44.6s | Từ trực giác đến kiểm chứng bằng thực nghiệm |
| 44.6–48.768s | Câu hỏi chuyển tiếp nguyên văn và điểm nối Scene 11 |

### Scene 09 / 5.2 — Ảnh hưởng của Mixup đến hành vi dự đoán

Hai panel ERM (xám) và Mixup (xanh lá) dùng hai network giống hệt nhau, với
nhãn **Same architecture**. Một giá trị lambda điều khiển cả hai bản sao của
đúng cùng ảnh nội suy từ cặp `train_cat_0.png` / `train_dog_0.png`: pixel input
ở hai panel luôn giống nhau. Chiều Cat → Dog tương ứng lambda giảm từ 1 về 0.

Mỗi panel có chart dự đoán **10 lớp**, cùng thứ tự CIFAR-10, cùng trục 0–1:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. Cat màu
xanh dương, Dog màu cam, Frog màu tím. Nhãn **Model prediction (illustrative)**
phân biệt rõ output minh họa với soft label dùng làm target huấn luyện.
Các mốc `(Cat, Dog, Frog)` theo đặc tả là:

| Lambda | ERM | Mixup |
|---:|---|---|
| 1 | (0.95, 0.04, 0.01) | (0.95, 0.04, 0.01) |
| 0.75 | (0.85, 0.10, 0.05) | (0.73, 0.25, 0.02) |
| 0.5 | (0.15, 0.20, 0.65) | (0.48, 0.50, 0.02) |
| 0.25 | (0.05, 0.93, 0.02) | (0.24, 0.74, 0.02) |
| 0 | (0.02, 0.97, 0.01) | (0.02, 0.97, 0.01) |

Bảy lớp còn lại bằng 0. Chuỗi được nội suy liên tục giữa các mốc; mọi giá trị
nằm trong [0, 1] và tổng xác suất luôn bằng 1. ERM minh họa thay đổi nhanh và
argmax Frog quanh vùng giữa; Mixup minh họa chuyển tiếp Cat/Dog mượt hơn mà
không ép prediction bằng đúng soft target. Đây là **chuỗi định nghĩa trước**,
không phải output mô hình đã huấn luyện hoặc kết quả thực nghiệm từ paper.
Đoạn quét nhỏ quanh vùng trung gian chỉ so sánh dọc hướng nội suy này, không
biểu diễn bảo đảm robustness theo mọi hướng. Cuối scene, ảnh, network và
chart biến mất, giữ nhãn phương pháp để nối sang phần generalization.

Scene dùng nguyên voiceover 09 dài **50.856 giây**, thay cho 45 giây dự kiến,
cùng phụ đề tiếng Việt từng từ đã căn với audio. Các mốc đoạn lời đọc là:

| Mốc audio thực tế | Nội dung |
|---|---|
| 0–5.5375s | Câu hỏi về regularization và hành vi dự đoán |
| 5.5375–12.75s | Hai mô hình cùng kiến trúc, hai phương pháp huấn luyện |
| 12.75–24.7s | ERM chuyển nhanh và xuất hiện lớp Frog không liên quan |
| 24.7–33.775s | Mixup chuyển tiếp xác suất Cat/Dog mượt hơn |
| 33.775–41.9125s | So sánh cùng thay đổi nhỏ của input quanh vùng giữa |
| 41.9125–50.856s | Tính ổn định giữa các mẫu và điểm nối phần generalization |

### Scene 08 / 5.1 — Cơ chế Regularization

Scene gợi lại hai mục tiêu ERM ở đầu mút, rồi so sánh ba hàm dự đoán minh họa:
đường thẳng `p = lambda`, đường chữ S `p = 3 lambda² − 2 lambda³` và đường dao
động `p = lambda + 0.7 lambda (1 − lambda) sin(3 pi lambda)`. Cả ba khớp cùng
hai đầu mút và nằm trong miền xác suất 0–1; đây là hàm đồ chơi, không phải mô
hình đã huấn luyện hay kết quả thực nghiệm.

Trục ngang là tỷ lệ nội suy lambda, đi từ **B/Dog tại 0** đến **A/Cat tại 1**.
Trục đứng là `p(A | x(lambda))`. Mixup thêm ba soft target tại lambda
`0.25, 0.5, 0.75`, mỗi target có nhãn `[p_A, p_B] = [lambda, 1 − lambda]`.
Các đoạn dọc biểu diễn độ lệch prediction–target; soft cross-entropy
`−lambda log(p) − (1 − lambda) log(1 − p)` dùng để so sánh loss trên cùng ba
target. Dự đoán khớp soft target có loss nhỏ nhất nhưng **không bằng 0** ở
những điểm này.

Việc làm mờ các đường có loss lớn hơn minh họa hướng tối ưu khuyến khích
**Near-linear behavior**, không mô phỏng thuật toán xóa mô hình. Mixup tác
động lên mục tiêu huấn luyện mà không đổi kiến trúc mạng. Cuối scene, hai
điểm trở lại ảnh Dog/Cat gốc để chuẩn bị chiều Cat → Dog, lambda giảm từ 1
xuống 0 trong Scene 09.

Scene dùng nguyên voiceover 08 dài **70.128 giây**, thay cho 60 giây dự kiến,
với phụ đề tiếng Việt từng từ và timestamp có sẵn. Âm thanh giữ nguyên nội
dung và tốc độ; animation bám các mốc đoạn lời đọc:

| Mốc audio thực tế | Nội dung |
|---|---|
| 0–8.425s | Gợi lại hạn chế của ERM |
| 8.425–18.35s | Hai lớp và hai mục tiêu tại đầu mút |
| 18.35–27.6875s | Ba hàm cùng khớp đầu mút, khác hành vi ở giữa |
| 27.6875–33.725s | Tạo mẫu trung gian và soft target tương ứng |
| 33.725–41.25s | Đối chiếu dự đoán với các nhãn trung gian |
| 41.25–48.3875s | Độ lệch khỏi target dẫn đến loss lớn hơn |
| 48.3875–58.3625s | Tối thiểu hóa loss khuyến khích chuyển tiếp gần tuyến tính |
| 58.3625–65.45s | Kiểm soát độ phức tạp, giữ kiến trúc mạng |
| 65.45–70.128s | Regularization và điểm nối Scene 09 |

### Scene 07 / 4 — Controlling Mixup Strength

Scene phân biệt **lambda là tỷ lệ được lấy mẫu** và **alpha là tham số của
phân phối** `Beta(alpha, alpha)`. Ba cấu hình `alpha = 0.2, 1, 8` dùng chung
trục lambda 0–1, trục mật độ 0–4 và bảy vị trí ảnh cố định. Mỗi cấu hình dùng
bảy mẫu Beta thật với seed `11`, sắp xếp theo lambda; các marker trên trục
khớp với tỷ lệ nội suy pixel trong từng ảnh. Đây là các mẫu minh họa có seed,
không phải các phân vị cách đều.

Mật độ với `alpha = 0.2` được cắt tại giới hạn khung nhìn, kèm mũi tên và
chú thích **density diverges near endpoints**. Không gán giá trị hữu hạn giả
tại 0/1. **Recovers ERM** chỉ xuất hiện với giới hạn `alpha → 0`, không dùng
`Beta(0, 0)`. Khi đổi cấu hình, ảnh, nhãn lambda và marker thay đổi đồng bộ;
hai ảnh Cat/Dog gốc giữ nguyên pixel, lambda luôn là trọng số Cat.
Cuối scene, ảnh gốc chuyển thành hai điểm A/Cat và B/Dog; các ảnh nội suy
thành điểm mờ rồi biến mất để nối Scene 08.

Scene dùng nguyên voiceover 07 dài **53.424 giây**, phụ đề tiếng Việt từng
từ và các mốc câu/đoạn có sẵn. Không tạo lại hoặc thay đổi âm thanh.

| Mốc audio thực tế | Nội dung |
|---|---|
| 0–4.375s | Bỏ câu hỏi về lambda cố định 0.7 |
| 4.375–12.9375s | Công thức Beta, vai trò lambda/alpha và trục mật độ |
| 12.9375–18.35s | Alpha 0.2: mẫu tập trung gần hai đầu |
| 18.35–23.225s | Giới hạn alpha tiến về 0 khôi phục ERM |
| 23.225–28.1s | Alpha 1: phân phối đều |
| 28.1–33.6625s | Alpha 8: tỷ lệ tập trung gần 0.5 |
| 33.6625–40.15s | Nhấn alpha điều khiển mức độ kết hợp |
| 40.15–44.8125s | Thu gọn biểu đồ, giữ cặp ảnh nguồn |
| 44.8125–53.424s | Câu hỏi về Generalization và điểm nối Scene 08 |

### Scene 06 / 3.2 — Label Interpolation

Scene nối từ bố cục và tỷ lệ Cat 0.7 của Scene 05, lần lượt chỉ ra phần thông
tin bị bỏ qua khi chọn riêng hard label Cat hoặc Dog. Hai vector one-hot giữ
đúng thứ tự CIFAR-10: Cat ở chỉ số 3, Dog ở chỉ số 5. Các hàng vector có đủ
10 ô bằng nhau, kể cả các số 0; sau khi nhân 0.7/0.3, cộng theo từng lớp để
tạo `[0, 0, 0, 0.7, 0, 0.3, 0, 0, 0, 0]`.

Biểu đồ ghi rõ **Soft label (target)**, dùng trục 0–1 và đủ 10 lớp. Một
`ValueTracker` điều khiển trực tiếp pixel RGB của ảnh tổng hợp, độ cao các cột
và giá trị thanh lambda. Chuyển động đi từ 0.7 → 1 → 0 → 0.5 → 0.7; hai ảnh
nguồn và các nhãn one-hot gốc được giữ nguyên. Sơ đồ huấn luyện tái sử dụng
network của Scene 01: chỉ ảnh đi vào input, prediction `f(x̃)` và target `ỹ`
cùng đi vào Loss. Nhãn **Same architecture** xuất hiện ở câu thuyết minh
tương ứng. Cuối scene giữ ảnh Cat/Dog, công thức và thanh lambda ở phía dưới
để nối sang phần phân phối Beta.

Voiceover có sẵn dài **65.4 giây**, so với **50 giây** dự kiến. Scene nạp
nguyên track 06 và phụ đề từng từ; không tạo lại hoặc thay đổi âm thanh.

| Mốc audio thực tế | Nội dung |
|---|---|
| 0–5.275s | Câu hỏi chọn nhãn cho ảnh nội suy |
| 5.275–10.6375s | Hard label Cat bỏ qua đóng góp của Dog |
| 10.6375–15.8625s | Hard label Dog bỏ qua đóng góp của Cat |
| 15.8625–20.975s | Hai vector one-hot và công thức nội suy nhãn |
| 20.975–29.975s | Nhân 0.7/0.3, cộng thành vector 10 lớp |
| 29.975–36.9625s | Chuyển vector thành biểu đồ Soft label (target) |
| 36.9625–44.1875s | Quét lambda; cập nhật ảnh và target đồng bộ |
| 44.1875–57.2125s | Huấn luyện bằng cặp input–target mới; giữ kiến trúc network |
| 57.2125–65.4s | Giữ câu hỏi gốc về tỷ lệ 0.7 và điểm nối Scene 07 |

### Scene 05 / 3.1 — Input Interpolation

Scene tiếp nhận ba ảnh đúng vị trí `INPUT_LAYOUT` từ Scene 04. Cat luôn là
`x_i` với hệ số `lambda`, Dog là `x_j` với hệ số `1 - lambda`. Công thức được
viết theo từng hạng đúng lời đọc, sau đó thay bằng `0.7 x_i + 0.3 x_j`.
Hai ảnh gốc không đổi; ảnh ở giữa được tính bằng `mixup_pixels` trên toàn bộ
mảng RGB cùng kích thước, cùng thang uint8.

`PixelInterpolation` phóng to vùng 5×5 bằng nearest-neighbor, đánh dấu cùng
pixel `(r, c) = (20, 20)` trên hai ảnh nguồn và ảnh kết quả. Giá trị thật là
Cat `(19, 19, 17)` và Dog `(62, 127, 177)`. Ba phép tính R/G/B cho kết quả
`(31.9, 51.4, 65)`; nhãn **Displayed RGB** ghi riêng giá trị sau làm tròn
`(32, 51, 65)` dùng trên ảnh. Không dùng số minh họa thay cho pixel thật.
Cuối scene, ánh sáng quét trên lưới pixel của ảnh tổng hợp rồi thu lại,
giữ ba ảnh và chừa khoảng trống cho phần Label Interpolation.

Voiceover hiện có dài **55.776s** (đặc tả dự kiến 45s); scene sử dụng nguyên
audio và phụ đề của scene 05, không tạo hoặc thay đổi bản thu.

| Mốc audio thực tế | Nội dung |
|---|---|
| 0–14.15s | CIFAR-10, cặp Cat/Dog và ký hiệu `x_i`, `x_j` |
| 14.15–19.9125s | Kết hợp hai đầu vào thành một ảnh mới |
| 19.9125–26.025s | Hệ số lambda thuộc [0, 1] |
| 26.025–34.425s | Viết từng hạng trong tổ hợp lồi |
| 34.425–37.325s | Thay lambda bằng 0.7 |
| 37.325–45.5125s | Đóng góp 70%/30% giá trị pixel; thu ảnh để mở ô zoom |
| 45.5125–51.2875s | Cùng tọa độ pixel, phép tính lần lượt R/G/B, màu kết quả |
| 51.2875–55.776s | Áp dụng lên toàn ảnh, giữ điểm nối Scene 06 |

### Scene 04 / 2.2 — Giới thiệu Mixup

Scene mở bằng đúng bố cục **Cat + Dog = ?** từ Scene 03, sau đó giới thiệu
“mixup” và nguồn “Zhang et al., ICLR 2018”. Hai ảnh cố định
`train_cat_0.png` / `train_dog_0.png` giữ nguyên pixel. Ảnh giữa được tính lại
trên từng pixel RGB cùng thang uint8, chỉ làm tròn ở bước hiển thị;
không ghép hai nửa ảnh hay chồng hai lớp ảnh để giả lập nội suy.

`MixupDiagram` dùng một `ValueTracker` cho cả pixel ảnh kết quả và độ rộng
hai phần Cat/Dog của thanh nhãn. Hai tầng mũi tên tách riêng đầu vào và nhãn;
scene chưa hiện hệ số, công thức hoặc vector one-hot. Các biểu tượng Images,
Audio và Tabular được tự vẽ, xuất hiện theo danh sách trong lời đọc. Dấu tích
chỉ minh họa nguyên lý kết hợp chung, không biểu diễn kết quả đo hiệu quả.

| Mốc thực tế trong voiceover | Nội dung |
|---|---|
| 0–10.1s | Tiếp nhận cặp Cat/Dog từ Scene 03; giới thiệu tên và nguồn Mixup |
| 10.1–19.8375s | Hai mũi tên hội tụ, hiện ảnh nội suy thật |
| 19.8375–27.2375s | Đổi ảnh giữa từ cân bằng sang thiên Dog rồi trở về |
| 27.2375–33.3375s | Hiện tầng nhãn; thanh màu và ảnh cùng thay đổi |
| 33.3375–43.5s | Thu nhóm ảnh lên trên; lần lượt hiện Images, Audio, Tabular |
| 43.5–46.9375s | Nhấn từ khóa “Data-agnostic” đúng câu thuyết minh |
| 46.9375–54.3125s | Trở lại bộ ba ảnh; nhấn “Learn between samples” |
| 54.3125–58.224s | Giữ câu hỏi cuối; đưa hai ảnh nguồn lên trên để nối Scene 05 |

Bản thu hiện có dài **58.224 giây**, so với **45 giây** dự kiến. Scene dùng
đủ bảy đoạn và tám câu từ track riêng, giữ hình đến hết audio và tái sử dụng
phụ đề từng từ. Bản im lặng chưa có cache dùng timeline dự kiến 45 giây.
`INPUT_LAYOUT` lưu vị trí ba khung ảnh cho điểm nối Scene 04 → 05; ảnh cuối
dùng trọng số Cat 0.7, chưa hiện con số lên màn hình.

### Scene 03 / 2.1 — Từ Data Augmentation đến Mixup

Scene dùng lại `train_cat_0.png` và `train_dog_0.png`. Từ một Cat gốc, ba bản
sao độc lập lần lượt được lật ngang, xoay 15° và thu nhỏ còn 85%; khung và nhãn
Cat giữ nguyên. Phép lật thay đổi trực tiếp bản sao của mảng pixel, kết hợp
chuyển động khép/mở ảnh để hiển thị đúng cả trên Cairo. Không sửa ảnh nguồn.

Ví dụ xoay 180° đặt bài toán phân loại Cat cạnh **bài toán X-quang có mục tiêu
phụ thuộc hướng**. X-quang là hình vector tự dựng với dấu chỉ hướng `UP`;
dấu X chỉ áp dụng cho bài toán minh họa này. Hai kết quả dẫn đến
“Dataset-dependent” và “Requires expert knowledge”, sau đó trở lại nhóm
“Same class”. Frame cuối giữ **Cat + Dog = ?**, chưa tạo ảnh Mixup.
`mixup_handoff()` cung cấp cặp ảnh và bố cục dùng lại khi triển khai Scene 04.

| Mốc thực tế trong voiceover | Nội dung |
|---|---|
| 0–6.3375s | Tiếp nhận Cat từ Scene 02; giới thiệu Data Augmentation |
| 6.3375–15.0375s | Tạo ba biến thể, giữ nhãn Cat |
| 15.0375–19.7625s | So sánh bài toán Cat và X-quang phụ thuộc hướng |
| 19.7625–28.1375s | Xoay đồng bộ 180° và đối chiếu kết quả |
| 28.1375–34.475s | Phụ thuộc bộ dữ liệu và kiến thức chuyên môn |
| 34.475–42.5625s | Khoanh nhóm biến thể, nhấn “Same class” |
| 42.5625–50.208s | Câu hỏi kết hợp hai mẫu; giữ Cat + Dog = ? |

Bản thu có sẵn dài **50.208 giây**, so với **45 giây** dự kiến. Scene nạp
track riêng qua `NarratedScene`, dùng timestamp đoạn/câu cho từng beat và
phụ đề từng từ đã có. Render không tạo lại hoặc chỉnh sửa audio. Bản im lặng
không có cache dùng timeline dự kiến 45 giây.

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

Scene 07 kiểm tra mật độ Beta với giá trị tham chiếu, điểm kỳ dị ở hai đầu,
độ tập trung của mẫu, marker và pixel ảnh tương ứng, cùng các mốc audio của
scene. Kiểm tra video Cairo xác nhận ảnh vẫn hiển thị sau hiệu ứng nhấn khung,
tránh nền khung che ảnh khi Manim thay đổi thứ tự vẽ.

Scene 08 kiểm tra các đường cùng khớp hai đầu mút, miền xác suất, soft CE
và mức loss trung bình trên ba target. Kiểm tra hình học xác nhận marker,
đường nối và độ lệch prediction–target dùng cùng tọa độ; kiểm tra timeline
bao gồm các mốc lời đọc, track đầy đủ khi tắt tiếng và đăng ký `--scene 8`.

Scene 09 kiểm tra các mốc xác suất 10 lớp, tính liên tục và tổng bằng 1,
pixel input giống nhau ở cả hai panel, cùng hình học cột sau khi đổi bố cục.
Kiểm tra khoảng lambda 0.62–0.57 xác nhận ví dụ đổi argmax Cat/Frog của ERM
trong khi Mixup vẫn chọn Cat; timeline dùng đầy đủ audio 09 và có `--scene 9`.

Scene 09 kiểm tra các mốc xác suất và tổng 10 lớp, argmax của Frog trong ví dụ
ERM, cùng pixel input ở hai panel và các mốc voiceover riêng. Các chuỗi minh
họa được giữ cố định để tái lập; kiểm tra không gọi TTS hay huấn luyện mạng.

`test_generalization.py` kiểm tra error count từ classifier trên cùng tập
train/test, gap khớp error và các lỗi training trong ví dụ underfit. Các kiểm
tra hình học đối chiếu điểm, dấu X và giá trị cột với dữ liệu gốc; kiểm tra
timeline bao gồm đầy đủ voiceover 10 khi bật/tắt tiếng và đăng ký `--scene 10`.
