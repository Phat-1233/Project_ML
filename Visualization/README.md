# Mixup — render lại video không tiếng

Thư mục này chứa code và đầu vào để render **14 scene (00–13)** bằng Manim,
rồi ghép thành một video không tiếng. Timeline hiện tại dài **584,2 giây**.
Luồng bên dưới không dùng cache âm thanh, dịch vụ TTS, Whisper, checkpoint
huấn luyện hoặc các báo cáo/test cục bộ.

## Cài đặt trên Windows

- Python 3.11 trở lên.
- LaTeX và `dvisvgm` có trong `PATH`.
- Font Arial để giữ bố cục chữ như bản gốc.

Chạy từ thư mục gốc của repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Visualization\requirements.txt
```

## Render và ghép video

Bản production: 1920×1080, 30 fps.

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --all --quality production --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\tools\combine_video.py --quality production
```

Kết quả cuối: `Visualization/media/mixup_production.mp4`.
Các scene riêng nằm trong `Visualization/media/english_preflight/videos/1080p30/`.

Bản preview: 854×480, 15 fps.

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --all --quality preview --no-voiceover --no-subtitles
.\.venv\Scripts\python.exe Visualization\tools\combine_video.py --quality preview
```

Kết quả cuối: `Visualization/media/mixup_preview.mp4`.
Các scene riêng nằm trong `Visualization/media/english_preflight/videos/480p15/`.

Công cụ ghép cần đủ các scene 00–13 và file `.render.json` tương ứng.
Nó kiểm tra chất lượng, số frame và thời lượng theo timeline, rồi ghép các
gói H.264 mà không mã hóa lại hình ảnh. Chỉ ghép các scene cùng chất lượng.
Nếu video đích đã tồn tại, dùng `--force` để thay thế:

```powershell
.\.venv\Scripts\python.exe Visualization\tools\combine_video.py --quality production --force
```

Có thể render riêng một scene trước khi ghép lại:

```powershell
.\.venv\Scripts\python.exe Visualization\render.py --scene 12 --quality production --no-voiceover --no-subtitles
```

`render.py` mặc định tắt tiếng và phụ đề. Các lệnh trên ghi rõ hai tùy chọn
này để giữ cùng chế độ chạy cả khi máy có cache âm thanh cũ. Chữ, nhãn và
công thức thuộc nội dung scene vẫn được hiển thị.

## Những đầu vào cần giữ trong Git

- `scene00_introduction.py` đến `scene13_conclusion.py` và `render.py`.
- Các module trong `mixup_visuals/` được scene sử dụng.
- Ảnh, dữ liệu pixel, manifest và CSV hiện hành trong `assets/`.
- `scripts/Mixup_Scene_Specification_EN.md`: nguồn kịch bản mà code đọc để
  lấy nội dung và thời lượng, kể cả khi render không tiếng.
- `scripts/english_timeline.json`: thứ tự và phân bổ thời lượng của 14 scene.
- `scripts/english_sync_00.json`: mốc chuyển động của Introduction khi không có tiếng.
- `voiceover.json`: cấu hình chung vẫn được renderer đọc; cờ dòng lệnh tắt
  âm thanh và phụ đề trước khi dựng scene.
- `requirements.txt` và `tools/combine_video.py`.

Scene 00 dùng ảnh CIFAR-100 và kết quả dự đoán đã đóng gói trong manifest.
Các scene còn lại dùng ảnh CIFAR-10, ảnh X-ray và dữ liệu đi kèm trong `assets/`.
Scene 10 có `assets/results/scene10_comparison.csv`; Scene 11 có CSV và metadata
Figure 2; Scene 12 có `assets/results/scene12_corrupted_labels.csv`.
Khi không có kết quả huấn luyện trong `Source/results/`, code dùng các bản CSV
đi kèm. Không cần tải toàn bộ dataset hoặc huấn luyện lại để render video.

Các manifest giữ thông tin nguồn của ảnh và số liệu. Nội dung và bố cục
dùng chung được định nghĩa trong `mixup_visuals/theme.py` và các module scene.

## File chỉ dùng cục bộ

`reports/`, test và checker phục vụ chỉnh sửa, cache âm thanh/model, dữ liệu
huấn luyện đầy đủ, asset lịch sử và bản preview phụ không thuộc luồng tái lập
video không tiếng. `.gitignore` bỏ qua các file mới trong những nhóm này.
Video render, file metadata đi kèm và video ghép cũng nằm ngoài Git.

Với file đã được Git theo dõi từ trước, `.gitignore` không loại thay đổi khỏi
commit. Khi chuẩn bị commit cho luồng render này, không chọn các thay đổi
trong `Visualization/tests/` hoặc các công cụ cục bộ cũ trong `Visualization/tools/`;
chỉ thêm công cụ ghép mới `Visualization/tools/combine_video.py`.
