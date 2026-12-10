# Visualization — hướng dẫn render video Mixup

Thư mục này dùng **Manim** để dựng video giải thích Mixup, gồm **14 scene (00–13)**
và **5 đoạn chuyển chương (Chapter Journey)**. Timeline hiện tại dài
**606,267 giây (10 phút 6,267 giây)**. Scene 06 giữ frame cuối 0,5 giây trước khi chuyển chương,
bỏ đoạn chuyển hai ảnh thành điểm A/B ở cuối.
Scene 10 giữ bảng kết quả thêm 0,5 giây sau từ “paper.” rồi cắt thẳng sang Scene 11.
Scene 11 và 12 giữ frame kết quả cuối thêm 0,5 giây sau lời thuyết minh rồi cắt thẳng sang scene kế tiếp.

Hướng dẫn **render bản không có subtitle và voiceover** nằm trước. Phần sau hướng
dẫn bật **subtitle (phụ đề lời nói)** và **voiceover (giọng thuyết minh tiếng Anh)**,
rồi giới thiệu công dụng các thành phần chính của thư mục.

## 1. Chuẩn bị môi trường

Yêu cầu trên Windows:

- Python 3.11 trở lên.
- LaTeX và `dvisvgm` có trong `PATH` để render công thức.
- Font Arial để giữ bố cục chữ của video.

Tất cả lệnh dưới đây chạy bằng PowerShell từ **thư mục gốc repository**
(thư mục chứa `Visualization/`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Visualization\requirements.txt
```

Nếu đã có `.venv`, chỉ cần chạy lệnh cài phụ thuộc. `requirements.txt` khai báo
Manim và phiên bản Pillow phù hợp; các thư viện render đi kèm được cài qua Manim.
Ảnh và số liệu cần thiết đã được đóng gói trong `assets/`, nên bản không tiếng
không cần tải toàn bộ dataset, checkpoint, huấn luyện lại mô hình, TTS hoặc Whisper.

## 2. Render và ghép bản không có subtitle, không có voiceover

### Bản production — 1920 × 1080, 30 fps

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --all --quality production --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\tools\combine_video.py --quality production
```

Video hoàn chỉnh: `Visualization/media/mixup_production.mp4`.

### Bản preview — 854 × 480, 15 fps

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --all --quality preview --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\tools\combine_video.py --quality preview
```

Video hoàn chỉnh: `Visualization/media/mixup_preview.mp4`.

| Chất lượng | Thư mục chứa các clip riêng và metadata |
| --- | --- |
| `production` | `Visualization/media/english_preflight/videos/1080p30/` |
| `preview` | `Visualization/media/english_preflight/videos/480p15/` |

`--all` render đủ 14 scene và 5 chapter theo thứ tự trong timeline. Chỉ chạy lệnh
ghép sau khi render xong; giữ mỗi file `.mp4` cùng file `.render.json` tương ứng.
Công cụ ghép kiểm tra đủ clip, độ phân giải, số frame và thời lượng rồi ghép H.264
mà không mã hóa lại hình ảnh. Các clip phải cùng chất lượng.

> **Chú ý về subtitle và voiceover:** `render.py` mặc định tắt cả hai. Các lệnh
> trên ghi rõ `--no-voiceover --no-subtitles` và không đọc cache giọng nói, kể cả
> khi máy đã có cache cũ. Chữ, nhãn, tiêu đề và công thức thuộc nội dung minh họa
> vẫn hiển thị; `--no-subtitles` chỉ tắt phụ đề lời thuyết minh.

Nếu file video ghép đã tồn tại, thêm `--force` để thay thế:

```powershell
.\.venv\Scripts\python.exe Visualization\tools\combine_video.py --quality production --force
```

## 3. Render riêng scene, chapter hoặc ảnh cuối

Ví dụ render lại Scene 12 ở chất lượng production:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --scene 12 --quality production --no-voiceover --no-subtitles
```

Render một chapter, cả năm chapter, hoặc chỉ lưu frame cuối để kiểm tra bố cục:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --chapter 3 --quality preview --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\render.py --chapters --quality preview --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\render.py --scene 5 --quality preview --no-voiceover --no-subtitles --still
```

`--scene` nhận số từ `0` đến `13`; `--chapter` nhận số từ `1` đến `5`.
`--still` chỉ xuất ảnh cuối, không tạo clip để ghép. Không truyền lựa chọn scene
hoặc chapter thì renderer mặc định chọn Scene 00; chất lượng mặc định là `preview`.

Mỗi Chapter Journey dài **3,6 giây**, được chèn trước Scene **00, 03, 05, 07, 10**.
Các chapter luôn không có voiceover hay phụ đề lời nói. `--all` đã bao gồm chúng,
không cần render chapter lần nữa. Sau khi sửa và render lại một scene hoặc chapter,
chạy lại lệnh ghép ở cùng chất lượng; thêm `--force` nếu cần cập nhật video cuối.

## 4. Render bản có subtitle và voiceover

### Điều kiện cần trước khi render

> **Bản clone mới chưa có đủ đầu vào cho chế độ này.** Cache
> `Visualization/assets/voiceover_en/` và các công cụ cục bộ như
> `tools/combine_preview.py`, `tools/prepare_voiceover.py`,
> `tools/prepare_captions.py` đang bị `.gitignore` bỏ qua. Cần khôi phục hoặc
> bổ sung các file này nếu muốn dùng các lệnh tương ứng bên dưới.

`--voiceover` chỉ sử dụng **cache đã có và hợp lệ**. Lệnh render không tự gọi TTS,
không tạo lại hay thay thế giọng đọc khi thiếu cache. Cần chuẩn bị cache của
Scene 00–13, khớp với kịch bản hiện tại và cấu hình `voiceover.json`.

Cấu hình mặc định dùng giọng `en-US-AndrewMultilingualNeural`, ngôn ngữ `en-US`,
tốc độ `+10%`, pitch `+0Hz`, volume `+0%`. Cache mỗi scene nằm dưới
`assets/voiceover_en/sceneXX/<cache_key>/`; nên sao chép toàn bộ thư mục cache,
gồm WAV, văn bản gốc, manifest, boundaries, `cues.json`, `word_timing.json`
và phụ đề `subtitles.srt`, `subtitles.vtt`, cùng các file được manifest tham chiếu.
Chỉ sao chép file WAV là chưa đủ.

Nếu đã có cache hợp lệ thì chuyển thẳng đến bước render. Nếu cần tạo cache mới
và đã có công cụ chuẩn bị cục bộ, có thể chạy:

```powershell
.\.venv\Scripts\python.exe -m pip install edge-tts
.\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py
```

Bước này cần kết nối dịch vụ TTS. Giọng tạo mới có thể có thời lượng khác cache
cũ; kiểm tra báo cáo `Visualization/assets/voiceover_en/timing_report.json` và
đối chiếu `scripts/english_timeline.json` trước khi render. Renderer sẽ từ chối
nếu âm thanh dài hơn thời lượng được cấp cho scene.

Nếu âm thanh và dữ liệu boundaries còn hợp lệ nhưng metadata phụ đề bị thiếu
hoặc hỏng, dùng công cụ chuẩn bị phụ đề riêng:

```powershell
.\.venv\Scripts\python.exe Visualization\tools\prepare_captions.py --scene 0 --force
```

Thay `0` bằng scene cần sửa, hoặc bỏ `--scene 0` để xử lý các scene đã có cache.
Công cụ này giữ nguyên âm thanh và dựng lại metadata. Cache tiếng Anh dùng
WordBoundary không cần Whisper; `requirements-alignment.txt` là phụ thuộc tùy
chọn cho luồng căn timestamp bằng Whisper khi cần.

### Render và ghép bản có thuyết minh, phụ đề

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --all --quality production --voiceover --subtitles
.\.venv\Scripts\python.exe Visualization\tools\combine_preview.py --quality production
```

Dù tên là `combine_preview.py`, công cụ này hỗ trợ cả `preview` và `production`.
Để dựng bản nháp, đổi `--quality production` thành `--quality preview` ở **cả hai
lệnh**. Khi video ghép đã tồn tại, thêm `--force` vào lệnh ghép.

| Chất lượng | Các clip riêng | Video hoàn chỉnh |
| --- | --- | --- |
| `production` | `Visualization/media/english/videos/1080p30/` | `Visualization/media/english/mixup_english_production.mp4` |
| `preview` | `Visualization/media/english/videos/480p15/` | `Visualization/media/english/mixup_english_preview.mp4` |

File phụ đề `.srt`, `.vtt` và báo cáo `.combine.json` của video ghép nằm cùng thư
mục, cùng tên gốc với video. Công cụ ghép căn phụ đề theo timeline, chèn khoảng
im lặng cho chapter và ghép audio liên tục; không kéo giãn giọng đọc.

**Lưu ý khi bật/tắt subtitle và voiceover:**

- `--subtitles` vẽ phụ đề trực tiếp lên hình video. File `.srt`/`.vtt` được xuất
  thêm để dùng riêng; tắt phụ đề trong trình phát không xóa được phần đã vẽ lên hình.
- Muốn một scene có giọng nhưng không có phụ đề trên hình, dùng
  `--voiceover --no-subtitles`. Chế độ này vẫn cần cache âm thanh và metadata hợp lệ.
- `combine_preview.py` hiện yêu cầu các scene có **cả voiceover và subtitle**,
  đồng thời hai mục `enabled`, `subtitles` trong cấu hình phải là `true`.
  Bản chỉ có giọng, không có phụ đề trên hình cần cách ghép khác.
- `combine_video.py` ở mục 2 chỉ nhận bản không tiếng, không subtitle trong
  `media/english_preflight/`; bản có thuyết minh dùng `combine_preview.py`.
- Khi render riêng một scene hoặc chapter cho bản có thuyết minh, truyền cùng
  `--voiceover --subtitles` để clip được đặt vào `media/english/`. Chapter vẫn
  không có voiceover hoặc phụ đề lời nói.
- Muốn dùng cấu hình riêng, truyền `--voiceover-config <duong-dan-json>` cho cả
  renderer và công cụ ghép có thuyết minh. Đường dẫn `cache_dir`, `spec_path`
  trong JSON được tính từ thư mục chứa file cấu hình đó.

## 5. Công dụng các thành phần chính

Các đường dẫn trong bảng dưới đây tính từ `Visualization/`.

| Thành phần | Công dụng |
| --- | --- |
| `render.py` | Điểm chạy chính: chọn scene/chapter, chất lượng, xuất ảnh cuối và bật/tắt voiceover, subtitle; ghi metadata `.render.json` cho từng clip. |
| `scene00_introduction.py` … `scene13_conclusion.py` | Kịch bản chuyển động và bố cục của 14 scene nội dung. |
| `chapter_transitions.py` | Khai báo năm lớp scene Chapter Journey để có thể dùng với Manim. |
| `mixup_visuals/` | Thành phần hình học, biểu đồ, xử lý dữ liệu và logic đồng bộ dùng chung giữa các scene. |
| `assets/` | Ảnh minh họa, mảng pixel, manifest nguồn dữ liệu và kết quả thí nghiệm đã đóng gói để render. |
| `scripts/Mixup_Scene_Specification_EN.md` | Kịch bản tiếng Anh, lời thuyết minh và thời lượng mục tiêu; code vẫn đọc file này khi render không tiếng. |
| `scripts/english_timeline.json` | Phân bổ thời lượng video và vị trí của từng scene, chapter trong video hoàn chỉnh. |
| `scripts/english_sync_00.json` | Các mốc chuyển động của Introduction khi render không tiếng. Các file `english_sync_*.json` khác là tài liệu đồng bộ cục bộ. |
| `voiceover.json` | Cấu hình giọng đọc, tốc độ, vị trí cache và kịch bản. Renderer vẫn đọc cấu hình khi tắt voiceover; cờ dòng lệnh quyết định chế độ render. |
| `requirements.txt` | Phụ thuộc của luồng render chính. |
| `tools/combine_video.py` | Kiểm tra và ghép đủ các clip không tiếng thành video cuối. |
| Các công cụ khác trong `tools/` | Chuẩn bị asset, audio, phụ đề; ghép bản có thuyết minh; tạo preview và kiểm tra đồng bộ. Phần lớn là công cụ cục bộ đang bị Git bỏ qua. |
| `media/` | Đầu ra Manim: video, ảnh cuối, cache TeX/chữ và metadata. Có `english_preflight/` cho bản không tiếng và `english/` cho bản có thuyết minh. |
| `reports/`, `tests/` | Báo cáo kiểm tra và test phục vụ chỉnh sửa; không cần để render video từ các đầu vào đã đóng gói. |

### Nội dung các scene

| Scene | File | Nội dung chính |
| --- | --- | --- |
| 00 | `scene00_introduction.py` | Mở đầu bằng dự đoán trên ảnh gốc và ảnh trộn, đặt vấn đề cho Mixup. |
| 01 | `scene01_erm.py` | Giải thích Empirical Risk Minimization (ERM). |
| 02 | `scene02_erm_limits.py` | Minh họa giới hạn của ERM. |
| 03 | `scene03_augmentation.py` | Giới thiệu data augmentation. |
| 04 | `scene04_mixup_intro.py` | Giới thiệu ý tưởng Mixup. |
| 05 | `scene05_input_interpolation.py` | Nội suy ảnh đầu vào và minh họa phép trộn pixel. |
| 06 | `scene06_label_interpolation.py` | Nội suy nhãn và giải thích mức độ trộn. |
| 07 | `scene07_regularization.py` | Minh họa tác dụng regularization. |
| 08 | `scene08_prediction_behavior.py` | So sánh hành vi dự đoán trên ảnh nội suy. |
| 09 | `scene09_generalization.py` | Giải thích generalization, training/test error và generalization gap. |
| 10 | `scene10_experiments.py` | Trình bày kết quả thí nghiệm tái lập trên CIFAR. |
| 11 | `scene11_evidence.py` | Minh họa bằng chứng từ Figure 2 của bài báo. |
| 12 | `scene12_memorization.py` | So sánh khả năng ghi nhớ khi nhãn huấn luyện bị làm nhiễu. |
| 13 | `scene13_conclusion.py` | Tổng kết và end card kết thúc video. |

### Các nhóm module trong `mixup_visuals/`

| Nhóm | Module tiêu biểu và vai trò |
| --- | --- |
| Giao diện dùng chung | `theme.py`, `components.py`: màu sắc, font, nhãn và thành phần trình bày. |
| Minh họa nội dung | `erm_models.py`, `augmentation_visuals.py`, `input_interpolation.py`, `label_interpolation.py`, `regularization.py`, `prediction_behavior.py`: hình ảnh, phép nội suy và biểu đồ cho từng chủ đề. |
| Đọc kết quả | `experiment_results.py`, `generalization_results.py`, `figure2_paper.py`, `corrupted_labels.py`: nạp, kiểm tra dữ liệu và dựng phần minh họa thí nghiệm. |
| Kịch bản và đồng bộ | `narration.py`, `narrated_scene.py`, `english_sync.py`: đọc lời thuyết minh, điều phối thời gian và gắn chuyển động với các mốc lời nói. |
| Âm thanh và phụ đề | `voiceover.py`, `captions.py`, `word_alignment.py`: kiểm tra cache, xử lý câu/từ và timestamp, tạo phụ đề. Vẫn giữ các module này vì renderer import chúng cả khi tắt tiếng/phụ đề. |
| Timeline và chapter | `video_timeline.py`, `chapters.py`, `chapter_journey.py`: thứ tự clip, thời lượng, metadata và chuyển động của năm chapter. |
| Kết thúc | `outro.py`: hình học và chữ vector của end card Scene 13. |

### Dữ liệu trong `assets/`

| Thư mục | Công dụng |
| --- | --- |
| `cifar100/` | Ảnh gốc, ảnh nội suy, mảng pixel và manifest cho Scene 00. |
| `cifar10/` | Ảnh Cat–Dog dùng chung cho các ví dụ Mixup. Cặp chính là `train_cat_0.png` và `train_dog_0.png`; Cat nhận trọng số λ, Dog nhận 1 − λ. |
| `scene08_predictions/` | Kết quả inference và thông tin nguồn để đối chiếu dự đoán, checksum của cặp ảnh Scene 08. |
| `xray/` | Ảnh X-ray và thông tin nguồn dùng trong minh họa. |
| `results/` | Dữ liệu đã xuất cho Scene 09–12: generalization gap, bảng so sánh, đường cong Figure 2 và thí nghiệm nhãn nhiễu. |
| `outro/` | Dữ liệu lettering tham chiếu để dựng end card. |
| `animation_timing.json` | Các mốc đo từ audio gốc cho reveal Scene 01 và outro Scene 13; bản không tiếng đọc trực tiếp file này, không cần cache voiceover. |
| `voiceover_en/`, `whisper/` | Cache giọng đọc/phụ đề và mô hình căn timestamp cục bộ; không được đưa vào Git. |

Các manifest lưu thông tin nguồn và kiểm tra tính nhất quán của asset. Giữ ảnh,
file `.npy`, CSV/JSON và manifest đi kèm khi sao chép thư mục để render. Scene 09
đọc kết quả đã đóng gói; Scene 10 và 12 có thể đọc kết quả trong `Source/results/`
nếu có, và dùng CSV đi kèm khi thiếu kết quả cục bộ.

## 6. Lưu ý khi sao chép và cập nhật

- Giữ code scene/chapter, `mixup_visuals/`, các asset hiện hành, kịch bản, timeline,
  `english_sync_00.json`, `voiceover.json`, phụ thuộc và công cụ ghép không tiếng
  để tái lập bản không subtitle/voiceover.
- Giữ `assets/animation_timing.json` cùng source; file này chứa timestamp đã đo,
  không chứa audio và không bị `.gitignore`. Scene 01 và 13 dùng nó khi tắt tiếng;
  khi có voiceover, hiệu ứng vẫn resolve theo word alignment của audio đang dùng.
- `media/`, báo cáo, test, cache audio/model và phần lớn công cụ chuẩn bị cục bộ
  bị `.gitignore` bỏ qua. Luồng không tiếng dùng đầu vào đóng gói trong
  `Visualization/`; không cần `Source/`, `Paper/` hoặc các báo cáo bên ngoài.
- `.gitignore` chỉ bỏ qua file chưa được theo dõi. File đã có trong Git vẫn được
  theo dõi và xuất hiện trong bản clone dù khớp mẫu bỏ qua.
- Nếu thiếu clip hoặc `.render.json`, hoặc công cụ ghép báo thời lượng/metadata
  cũ, render lại clip tương ứng ở đúng chế độ và chất lượng. Khi đổi timeline,
  render lại các clip bị ảnh hưởng trước khi ghép.
- Khi chuyển sang bản có thuyết minh, chuẩn bị riêng cache và công cụ như mục 4;
  không dùng các clip trong `english_preflight/` để ghép bản này.
