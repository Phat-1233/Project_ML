# MIXUP: BEYOND EMPIRICAL RISK MINIMIZATION

## Đặc tả chi tiết các scene dành cho Manim

**Nguồn nội dung chính:** Các mục `Narration` tiếng Anh trong `Mixup_Scene_Specification_EN.md`; giữ nguyên toàn bộ nội dung và câu chuyển tiếp hiện có.

**Nguồn đối chiếu:** `mixup.pdf` (Zhang et al., ICLR 2018, §2–3, Figure 2, Figure 3(a), Discussion); `ML - Course Project.pdf`, mục 1.3, trang 5–6.  
**Thời lượng hiện hành:** Theo `english_timeline.json`, gồm 14 scene từ 00 đến 13 và 5 Chapter Journey visual-only, tổng **602.267s (10:02.267)**. Scene 06 giữ frame cuối 0.5s trước khi chuyển chương, bỏ chuyển cảnh biến ảnh thành điểm A/B; năm chapter vẫn dài tổng cộng **18s** và narration của mọi scene giữ nguyên.
**Phạm vi:** Đặc tả bằng lời cho người viết Manim; không phải storyboard hình ảnh, không phải mã Manim, không thay thế script gốc.

### Quy ước triển khai chung (đề xuất, không thay đổi nội dung script)

- Khung ngang 16:9, 1920×1080, nền tối trung tính, chữ sáng; ưu tiên hình ảnh và công thức, tránh hiện nguyên đoạn thuyết minh. Chỉ chừa dải gọn phía dưới đủ cho phụ đề, tận dụng phần không gian còn lại và căn giữa nội dung chính theo chiều dọc; tránh để nguồn hoặc nhãn đồ thị đè lên phụ đề. Tiêu đề/nhãn ngắn dùng tiếng Anh theo script, narration và phụ đề tiếng Anh.
- **Global Mathematical Typesetting:** Mỗi công thức toán học hoàn chỉnh phải là một cụm liền mạch, ưu tiên một `MathTex` với khoảng cách toán học tự nhiên của LaTeX. Không ghép nhiều `MathTex` bằng `arrange` với `buff` lớn, không kéo giãn các toán tử/toán hạng để lấp đầy màn hình và không chèn `\quad` hoặc `\qquad` khi không cần thiết. Khi cần highlight hoặc `TransformMatchingTex` từng thành phần, tách chúng thành substring hoặc truy cập submobject trong cùng `MathTex` khi phù hợp. Căn giữa tiêu đề, công thức và chú thích ký hiệu thành một nhóm; đặt chú thích sát ngay dưới công thức. Chuyển từ Expected Risk sang Empirical Risk bằng thay thế trực tiếp công thức ở vị trí ổn định, giữ tính liền mạch và không trình bày hai đại lượng như một đẳng thức.
- Dùng xuyên suốt mint pastel `#86E3CE` cho Cat/lớp A/$x_i$/$y_i$/$\lambda$, lavender/tím pastel `#C4A1F2` cho Dog/lớp B/$x_j$/$y_j$/$(1-\lambda)$; phân biệt thêm bằng ký hiệu hoặc chữ để không phụ thuộc riêng vào màu. Phương pháp ERM dùng xám `#A0A0AB`, Mixup dùng cyan `#36C7F4` theo `theme.py` hiện hành (kể cả Scene 10); không dùng màu phương pháp thay cho màu lớp. Nền và panel/card `#121417`, chữ và công thức chính `#F1F3F5`, chữ phụ `#9298A3`, lưới/trục `#30343C`. Highlight và Class C không liên quan như Frog dùng vàng `#F3CD79`; Error, dự đoán sai, loss và cảnh báo dùng `#F08080`. Dùng màu lớp có chọn lọc, không lạm dụng glow.
- Cặp mẫu chính dùng chung xuyên suốt video là Cat train[21739] ($x_i$)–Dog train[28144] ($x_j$) của CIFAR-10, đúng cặp đang dùng trong Scene 08 từ `scene08_between/candidate01_cat21739_dog28144`, đi cùng bộ inference Kaggle có provenance. Asset runtime dùng chung là `assets/cifar10/train_cat_0.png` và `assets/cifar10/train_dog_0.png`; training index đếm từ 0. Chỉ thay cặp mẫu chính; giữ các ảnh training `_1`, `_2`, ảnh unseen và các cặp khảo sát khác. Scene 00 tiếp tục dùng riêng CIFAR-100. $y_i$ là one-hot Cat, $y_j$ là one-hot Dog. Tỷ lệ $\lambda$ luôn thuộc về Cat; $1-\lambda$ thuộc về Dog. Không đảo thứ tự giữa scene. Với hai lớp trừu tượng, dùng A = Cat, B = Dog nếu cần liên kết trực quan.
- Ảnh tổng hợp phải được tính từ các mảng pixel có cùng kích thước và cùng thang đo, không chỉ đặt hai ảnh chồng lên nhau tùy ý. Giữ hai ảnh gốc bất biến; chỉ thay ảnh kết quả. Các biểu đồ, neural network và không gian đặc trưng được tự dựng; Scene 03 dùng ảnh X-quang thật từ NIH ChestX-ray14 có ghi nguồn, cùng các mẫu CIFAR-10.
- Đồng bộ cặp chính và tái tạo asset phát sinh bằng `.venv/Scripts/python.exe Visualization/scripts/sync_canonical_pair.py`; chạy lại với `--check` để đối chiếu pixel, training indices, manifest và checksum mà không render video. Ảnh nội suy dùng phép tính trên RGB float, chỉ `np.rint` ở bước xuất RGB uint8; không thay xác suất inference đã ghi nhận, narration, voiceover, subtitle, timeline, layout, màu sắc, công thức hoặc animation.
- Khi có 10 lớp CIFAR-10, dùng thứ tự chuẩn: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck; có thể dùng nhãn rút gọn/biểu tượng với chú giải. Cat là phần tử chỉ số 3, Dog chỉ số 5 (đếm từ 0). Soft label là mục tiêu huấn luyện; biểu đồ prediction là đầu ra mô hình, phải ghi nhãn phân biệt.
- Mỗi scene có 7 mục. Scene 06 giữ toàn bộ lời đọc cũ và thêm đúng hai đoạn tiếng Anh sau hai câu hỏi kết thúc. **Narration** được trích từ script, chỉ tách thành đoạn như bản gốc; câu chuyển tiếp có sẵn được đặt cuối narration và không thêm lời đọc mới bắt buộc. Riêng Scene 01 kết thúc sau lời giải thích ERM, bỏ câu hỏi chuyển tiếp theo yêu cầu người dùng. **Animation sequence** dùng thời gian tương đối tính từ đầu scene, bao gồm cả giữ hình để đọc và chuyển cảnh. **Transition** mô tả nối hình, không cộng thêm thời lượng. Những thay đổi bố cục, màu, tọa độ, số lượng điểm, kiểu animation và các ví dụ trực quan là đề xuất sản xuất, không phải kết quả thực nghiệm mới.
- Không chèn nhãn “Illustration / Minh họa” vào vùng nội dung theo Global Design Requirements. Với biểu đồ lấy từ bài báo, ghi nguồn ngay khi biểu đồ xuất hiện, dùng số liệu có nguồn, không dùng đường minh họa như kết quả thực nghiệm. Không chèn trực tiếp hình của paper.
- Các animation biến đổi nên dùng chuyển động liên tục khi có quan hệ toán học, còn đối tượng không liên quan thì làm mờ/xóa. Video bắt đầu bằng Scene 00 Introduction rồi clean cut sang Scene 01; không tạo màn tiêu đề riêng; tiêu đề cuối nằm trong Scene 13. Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan. Conclusion là scene cuối, giữ nguyên audio và thời lượng khi đổi tên file và số scene.

### Voiceover Requirements (Bắt buộc)

- Nguồn lời đọc chính thức là phần **Narration** tiếng Anh của 14 scene đang hoạt động trong file này. Giữ nguyên nội dung, thứ tự và câu chuyển tiếp. Không đọc tiêu đề, nhãn `*Transition:*`, ghi chú hoặc chỉ dẫn ngoài narration.
- Dùng `edge-tts`, voice `en-US-AndrewMultilingualNeural`, language `en-US`, pitch `+0Hz`, volume `+0%` và **một rate chung +10% hiện hành**, đã được chọn sau khảo sát thực tế; không khảo sát lại hoặc đặt rate riêng cho Scene 00. Cấu hình dùng chung duy nhất nằm trong `Visualization/voiceover.json`; kết quả khảo sát nằm trong `assets/voiceover_en/rate_survey.json`.
- Lưu audio tiếng Anh, word alignment, timestamp, SRT/VTT và manifest trong `assets/voiceover_en/`. Đây là bộ tài nguyên lời đọc duy nhất của luồng sản xuất hiện tại.
- Cache phân biệt ngôn ngữ, narration, văn bản TTS, voice, rate, pitch, volume và phiên bản pipeline. Alignment và subtitle phải gắn bằng checksum với đúng audio cuối cùng và nội dung nguồn.
- Lấy **timeline video** trong `scripts/english_timeline.json` làm chuẩn: các scene đã triển khai là 00–13, với Conclusion ở cuối. Scene 02 tăng từ 39s lên 43s để thêm câu hỏi chuyển tiếp theo yêu cầu; Scene 06 kết thúc ở 68.066667s với audio 67.528s và giữ frame cuối 0.5s; Scene 11 giữ 24.2s. Outro Scene 13 kết thúc ở 32.2s khi thanh tiến trình đầy sau đuôi WAV 31.128s, không giữ thêm frame cuối. Scene 00 tiếp tục ở đầu video tại 00:00. Không cắt lời, thay rate riêng hoặc thay tốc độ audio hậu kỳ.
- Đồng bộ từng hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, chọn đúng lần xuất hiện. Trigger thiếu phải báo lỗi; không fallback timestamp của audio khác hoặc giãn toàn scene theo một hệ số chung.
- Tối ưu animation liên quan chạy đồng thời, `run_time` và `wait()` hợp lý; chừa đủ thời gian quan sát công thức/biểu đồ. Không kéo dài animation chỉ để chờ lời đọc. Báo rõ nếu các ràng buộc không thể đồng thời thỏa mãn.
- Phụ đề tiếng Anh dùng đúng narration gốc, ngắt cụm theo ý nghĩa, giữ phong cách hiện từng từ trên một dòng; không che nguồn hoặc nội dung chính.
- Render chỉ dùng cache hợp lệ, không gọi TTS hoặc mạng. Thiếu hoặc sai audio/alignment/subtitle phải báo lỗi với đường dẫn và lệnh chuẩn bị. Conclusion dùng cache `scene13`; đổi số scene chỉ cập nhật tên đường dẫn và metadata nhận diện, giữ nguyên audio, alignment và phụ đề đã có, không tạo TTS mới.
- Giữ tùy chọn bật/tắt voiceover và phụ đề, mặc định bật. Mỗi scene render độc lập có track và phụ đề riêng.
- Bảo toàn visual, layout, màu, font, công thức, ký hiệu, dữ liệu, nguồn, ảnh, hiệu ứng đã duyệt và frame nối scene. Timeline và timestamp của audio tiếng Anh hiện tại là nguồn chuẩn; không kéo video theo audio hoặc áp dụng mốc cắt ngoài timeline.
- Trong cập nhật Chapter Journey, chỉ render preview riêng và PNG của năm chapter; không render lại nội dung scene hoặc toàn bộ video. Không tuyên bố đã nghe hoặc đã kiểm tra trực quan khi chưa thực hiện.

### Timeline tổng thể

| Scene | Nội dung | Mốc video hiện hành | Thời lượng video |
|---|---|---|---:|
| Chapter 01 | Problem — The Problem with ERM | 00:00–00:03.6 | 3.6s |
| 00 | Introduction | 00:03.6–00:31.6 | 28s |
| 01 | 1.1. Empirical Risk Minimization | 00:31.6–01:02.6 | 31s |
| 02 | 1.2. Hạn chế của ERM | 01:02.6–01:45.6 | 43s |
| Chapter 02 | Idea — The Mixup Idea | 01:45.6–01:49.2 | 3.6s |
| 03 | 2.1. Từ Data Augmentation đến Mixup | 01:49.2–02:33.2 | 44s |
| 04 | 2.2. Giới thiệu Mixup | 02:33.2–03:21.2 | 48s |
| Chapter 03 | Math — The Mathematics of Mixup | 03:21.2–03:24.8 | 3.6s |
| 05 | 3.1. Nội suy dữ liệu đầu vào – Input Interpolation | 03:24.8–04:10.8 | 46s |
| 06 | 3.2. Nội suy nhãn – Label Interpolation; Random Sampling và Controlling Mixup Strength | 04:10.8–05:18.867 | 68.067s |
| Chapter 04 | Mechanism — Why Mixup Works | 05:18.867–05:22.467 | 3.6s |
| 07 | 4.1. Cơ chế regularization của Mixup | 05:22.467–06:20.467 | 58s |
| 08 | 4.2. Ảnh hưởng của Mixup đến hành vi dự đoán | 06:20.467–07:05.467 | 45s |
| 09 | 4.3. Từ Regularization đến Generalization | 07:05.467–07:43.8 | 38.333s |
| Chapter 05 | Results — Experimental Evidence | 07:43.8–07:47.4 | 3.6s |
| 10 | 5.1. CIFAR-10 and CIFAR-100 Classification | 07:47.4–08:35.4 | 48s |
| 11 | 5.2. Prediction Miss Rate and Gradient Norm | 08:35.4–08:59.4 | 24s |
| 12 | 5.2. Memorization of Corrupted Labels | 08:59.4–09:30.067 | 30.667s |
| 13 | 5.5. Kết luận | 09:30.067–10:02.267 | 32.2s |
|  | **Tổng cộng (14 scene và 5 chapter)** | **00:00–10:02.267** | **602.267s (10:02.267)** |

Bảng trên lấy phân bổ trong `scripts/english_timeline.json`; Conclusion là Scene 13 và kết thúc video. Trường “Thời lượng” giữ mốc script để đối chiếu hoặc phân bổ mới đã đo, còn “Video phân bổ” là thời lượng chạy. Hiệu ứng dùng word alignment tiếng Anh cuối cùng. Đổi số Conclusion không thay đổi tổng thời lượng video.

### Chapter Journey — visual-only navigation

- Chapter 01 đứng trước Scene 00; không chèn giữa Scene 00 và 01. Chapter 02 đứng sau câu hỏi kết thúc ERM ở Scene 02 và trước phần augmentation dẫn vào ý tưởng Mixup. Chapter 03 đứng sau handoff đã hoàn tất của Scene 04, trước input/label interpolation. Chapter 04 đứng sau khi Scene 06 đọc xong phần alpha và giữ frame cuối 0.5s, trước regularization; bỏ handoff biến ảnh thành điểm A/B ở cuối Scene 06. Chapter 05 đứng sau câu hỏi thực nghiệm đã hoàn tất của Scene 09, trước Scene 10. Giữ nguyên narration và thứ tự các đoạn.
- Dùng chung `ChapterJourney`, metadata `chapters.py`, một cubic Bézier hình S và năm checkpoint cố định. Robot dựng bằng Manim với mặt tối, mắt cyan, antenna và thân nhỏ; giữ thẳng đứng phía trên đường cong. Một `ValueTracker` cập nhật vị trí robot và `pointwise_become_partial` của đường cyan trong cùng lượt updater.
- Mỗi chapter dài 3.6s; chapter 02–05 khởi tạo đúng trạng thái kết thúc của chapter trước, di chuyển 1.15s, cập nhật chapter/text/progress trong 0.45s, giữ đọc rồi fade 0.3s. Chapter 01 giới thiệu toàn bộ đường nét đứt, checkpoints và robot tại Problem. Năm đoạn progress bar biểu thị chapter đã đến, không biểu thị hoàn thành nội dung thực nghiệm.
- Chỉ các chapter dùng grid mờ. Outro Scene 13 không lưới, các nhóm chữ xuất hiện theo cụm lời thuyết minh. Font Arial, palette nền/chữ/Mixup cyan lấy từ theme hiện hành. Không có audio, TTS, sound effects hay captions trong chapter.
- Chèn các clip riêng trong thứ tự ghép; cộng đúng 3.6s im lặng/chapter vào audio đầu ra, cộng offset của các clip đã ghép vào phụ đề toàn video. Mọi WAV, word alignment, SRT/VTT cục bộ và thời lượng scene được giữ nguyên.
- Preview riêng và frame hoàn chỉnh: `reports/chapter_journey/`. Tệp yêu cầu chỉ chứa mô tả chữ, chưa có ảnh mockup để đối chiếu trực tiếp; thiết kế dựng theo thông số văn bản. Không render lại toàn bộ video trong cập nhật này.

---

# PHẦN 0 — INTRODUCTION

## Scene 00 — Introduction

**Mốc video:** 00:00–00:28 · **Thời lượng:** 28 giây; **Video phân bổ:** 28s

**Audio lead-in:** 1s

### Objective

Tạo opening hook bằng bốn cặp CIFAR-100 training samples trong kết quả thực nghiệm của nhóm với PreAct ResNet-18 huấn luyện bằng ERM. Tám mẫu gốc được dự đoán đúng với confidence rất cao; bốn ảnh giữa được dự đoán thành lớp ngoài hai lớp nguồn. Giữ câu hỏi “Why does this happen?”, rồi dẫn người xem tìm hiểu mục tiêu và cách huấn luyện mô hình ở Scene 01 để kết nối với Generalization và Empirical Risk Minimization; chưa giải thích nguyên nhân hoặc tiết lộ Mixup. Đây là các ví dụ được chọn của một mô hình cụ thể, không phải khẳng định chung về mọi mô hình ERM; không gán hard ground-truth label cho ảnh giữa.

### Narration

These eight images come from our training set. Our model correctly classifies all of them with nearly one hundred percent confidence.

But what happens when we blend each pair of images together?

Surprisingly, the same model predicts classes that belong to neither of the original images, with almost absolute confidence.

Why does this happen?

To understand this behavior, let's first look at what we want a machine learning model to achieve, and how we train it to achieve that goal.

### Visual elements

- Hai keyframe chính với mười hai image card độc lập, cùng component và kích thước ảnh. Mỗi card gốc gồm ảnh, viền, predicted class, confidence và checkmark nhỏ; toàn bộ di chuyển như một nhóm. Card giữa chỉ có ảnh, viền, predicted class và confidence, không có dấu X.
- Cột trái gồm pair #1 ở trên, #8 ở dưới; cột phải gồm #3 ở trên, #7 ở dưới. #1: Spider (training index 7758, Spider 99.94%) và Orange (27735, Orange 99.92%), ảnh giữa Bowl ≈100%. #8: Chimpanzee (28909, Chimpanzee 99.99%) và Rose (9059, Rose 99.41%), ảnh giữa Aquarium fish 99.99%. #3: Butterfly (22868, Butterfly ≈100%) và Mushroom (7627, Mushroom 99.99%), ảnh giữa Squirrel ≈100%. #7: Bicycle (8545, Bicycle ≈100%) và Lion (31376, Lion ≈100%), ảnh giữa Leopard 99.99%. Đối chiếu `candidates.json`, từng `info.json` và sheet được cung cấp `candidates.png`; không có bản `.webp`. Confidence lưu bằng 1.0 luôn hiển thị ≈100%.
- Tám ảnh dùng trực tiếp PNG xuất sẵn của nhóm trong `Source/results/intro_element`, khôi phục chính xác RGB 32×32 từ bản phóng nearest-neighbor 256×256; không crop/augment hoặc đổi RGB. Training index bắt đầu từ 0 và class được đối chiếu `candidates.json` cùng `info.json`; theo yêu cầu dùng ảnh có sẵn, không tải lại toàn bộ dataset. Bốn ảnh giữa là trung bình từng pixel/kênh sau khi đổi sang float, không chồng ảnh bán trong suốt. Lưu nguồn, chỉ số, checksum, quy trình tiền xử lý và lượng tử hóa hiển thị trong `assets/cifar100/manifest.json`. Không dùng toàn bộ candidate sheet làm ImageMobject hoặc dùng dữ liệu CIFAR-10/Mixup thay thế.
- Headline lần lượt “Predictions on Training Samples” và “Predictions Between Training Samples”. Câu hỏi cuối “Why does this happen?” đậm màu chữ chính, nằm trên dòng nguồn. Không có màn hình câu hỏi riêng.
- Theo yêu cầu chỉnh sửa Scene 00: predicted class, confidence và checkmark của tám ảnh gốc dùng xanh lá #75D88B; class/confidence/viền ảnh giữa dùng đỏ #F08080. Nền/card #121417, chữ headline/câu hỏi #F1F3F5, nguồn #9298A3, viền phụ #30343C. Giữ font Arial, giảm cỡ predicted class từ 20 xuống 16 và confidence từ 18 xuống 14; confidence nhỏ hơn nhãn một chút. Chỉ áp dụng các màu này cho Scene 00, không đổi theme hoặc các scene cũ.
- Hiện nguồn nhỏ ngay cùng tám ảnh: “CIFAR-100 · PreAct ResNet-18 · Our experimental results”, ở dải riêng phía trên phụ đề; giữ đến khi toàn bộ ảnh tương ứng biến mất, rồi fade out cùng lúc thông điệp chuyển tiếp xuất hiện.
- Sau câu hỏi và khoảng nghỉ, hiện duy nhất visual text “What do we want a model to learn?” bằng Arial 30 in đậm, màu chữ chính #F1F3F5, căn giữa theo chiều ngang và chiều dọc trong vùng nội dung giữa headline và subtitle. Đúng cụm “and how we train it to achieve that goal”, chỉ từ “model” chuyển nhẹ sang màu highlight `ACCENT` hiện hành trong 0.4s; giữ toàn bộ câu hỏi đến hết Scene 00. Đây không phải narration, không đưa vào TTS hoặc subtitle; chưa hiện neural network ở Scene 00.
- Không hiển thị ERM trong headline, lambda/alpha, công thức, soft label, one-hot, cơ chế Mixup, model Mixup, miss-rate chart, probability chart, decision boundary, neural network diagram, giải thích nguyên nhân hoặc nhãn “Illustration / Minh họa”.

### Layout

- 16:9, production 1920×1080. Bốn cặp tạo thành lưới 2×2: mỗi nửa màn hình là một cột, chứa hai cặp theo chiều dọc. Căn giữa từng cụm trong ô của nó, chừa khoảng cách rõ giữa hai cột và hai hàng.
- Keyframe 1: mỗi ô có hai card gốc gọn, không placeholder hoặc chừa sẵn chỗ cho ảnh thứ ba. Tăng kích thước ảnh từ 1.10 lên 1.60 đơn vị; mỗi ảnh có khung 1.66, không đổi kích thước trong chuyển động. Khoảng cách ngang giữa hai card là 0.50 đơn vị, khoảng cách dọc giữa các cặp là 0.60.
- Keyframe 2: trong từng ô, dịch card trái/phải theo hai hướng đối diện để mở chỗ cho ảnh giữa. Giữ nguyên tọa độ dọc, kích thước ảnh, typography và tám prediction. Mỗi ô trở thành bộ ba, khoảng cách giữa các card là 0.42 đơn vị. Không clipping/overlap nhãn dài hoặc chạm vào cụm ở nửa màn hình còn lại.
- Câu hỏi nằm dưới cụm ảnh, nguồn bên dưới câu hỏi và trên phụ đề. Không để bất kỳ dòng nào đè lên card hoặc subtitle.
- Transition beat giữ nền #121417, fade out mười hai card (cả predicted class, confidence, checkmark), headline và câu hỏi; chỉ fade in thông điệp khi các ảnh đã biến mất. Căn giữa thông điệp theo chiều ngang và chiều dọc trong vùng giữa mép dưới headline và mép trên dải subtitle. Dòng nguồn ở dải riêng, không chồng thông điệp hay phụ đề. Hai keyframe chính và toàn bộ bố cục trước đoạn này giữ nguyên.

### Animation sequence

Headline, nguồn và tám ảnh xuất hiện từ đầu video; soundtrack có đúng 1 giây PCM im lặng trước lời đọc. Timestamp các hiệu ứng lấy từ từng cụm trong chính WAV cuối cùng đã thêm khoảng chờ, không giãn toàn animation bằng một hệ số.

| Trigger từ audio cuối cùng | Hình ảnh và chuyển động |
|---|---|
| “These eight images” | Bắt đầu lời đọc sau khoảng chờ; headline, nguồn và tám ảnh đã hiện đồng thời trong lưới 2×2. |
| “correctly classifies” | Hiện đồng thời tám predicted class, confidence và checkmark xanh lá; nháy opacity nhẹ tám confidence tại “nearly one hundred percent confidence”, giữ keyframe 1. |
| “But what happens” | Trong cả bốn ô, dịch đồng thời card trái/phải theo hai hướng; thay headline. Mọi thành phần của card di chuyển đồng bộ. |
| “blend each pair of images together” | Tạo tám bản sao tạm của ảnh gốc; hội tụ đồng thời về tâm bốn ô, thay bằng bốn ảnh trung bình thật đã tính sẵn và xóa mọi bản sao. Không tạo keyframe thứ ba. |
| “Surprisingly” / “neither of the original images” | Hiện đồng thời Bowl, Aquarium fish, Squirrel, Leopard màu đỏ; giữ tám prediction gốc. |
| “almost absolute confidence” | Hiện bốn confidence màu đỏ, giữ đối chiếu với các đầu mút. |
| “Why does this happen?” (18.965916–19.636375s) | Hiện câu hỏi đậm như cũ trong keyframe 2; giữ đủ mười hai ảnh và prediction. |
| Khoảng nghỉ sau câu hỏi | Giữ nguyên hình để người xem suy nghĩ; đoạn WAV bổ sung bắt đầu tại 21s, từ đầu tiên ở 21.090916s. |
| “To understand this behavior” (21.090916–22.261375s) | Bắt đầu FadeOut mười hai card, toàn bộ predicted class/confidence/checkmark, headline và câu hỏi. Giữ nguồn trong suốt lúc các ảnh còn hiện. |
| “let's first look at what we want a machine learning model to achieve” (22.511375–25.272749s) | Hoàn tất fade out ảnh tại onset; FadeIn thông điệp trung tâm “What do we want a model to learn?” và FadeOut dòng nguồn trong 0.45s. Không chồng thông điệp lên ảnh. |
| “and how we train it to achieve that goal” (25.681833–27.431791s) | Trong 0.4s từ onset, chỉ đổi màu từ “model” sang highlight vàng của theme; giữ các từ khác màu chữ chính, vị trí câu hỏi và toàn bộ nền. |
| Kết thúc Scene 00 (28s) | Giữ nguyên câu hỏi với từ “model” màu vàng. Frame đầu Scene 01 dùng cùng helper `intro_erm_handoff()` để khớp chính xác, không có frame đen hoặc header mới xuất hiện ngay tại cut. |

### Timing

- Giữ nguyên WAV cũ **19.984s**, gồm **1s** im lặng đầu và **18.984s** phần ghi âm còn lại, cùng mọi sample PCM và timestamp cũ. Giữ keyframe cuối qua câu hỏi và khoảng nghỉ; nối thêm **1.016s** PCM im lặng để WAV bổ sung bắt đầu ở **21s**. Đoạn bổ sung thực đo **6.768s** (ước lượng 7–9s không dùng làm timing), không đổi tốc độ. WAV hoàn chỉnh **27.768s**, phân bổ chính thức **28s** (00:00–00:28), gồm **0.232s** giữ thông điệp sau audio.
- Chỉ tạo TTS cho đúng đoạn narration bổ sung bằng pipeline chung: edge-tts, en-US-AndrewMultilingualNeural, en-US, rate +10% từ `voiceover.json`, pitch +0Hz, volume +0%. Không đổi cấu hình, khảo sát lại rate, tạo lại lời đọc cũ hoặc thay tốc độ audio hậu kỳ.
- Dùng `tools/append_voiceover.py --scene 0 --paragraphs 1 --start 21`, tương tự Scene 06. Giữ nguyên cache cũ, lưu riêng đoạn bổ sung tại `assets/voiceover_en/scene00_additions/<cache_key>/` và bản hoàn chỉnh tại `scene00/<cache_key>/`. PCM mono 24kHz, 16 bit: giữ nguyên **479616** frame cũ, nối **24384** frame im lặng, rồi **162432** frame mới. Offset WordBoundary mới chính xác **210000000** tick (21s); alignment cũ và subtitle cũ giữ nguyên. Cập nhật checksum WAV, word alignment, SRT/VTT, manifest, metadata lead-in và sync inventory theo audio hoàn chỉnh. Không thêm lại lead-in 1s vào đoạn bổ sung.
- Mọi animation mới dùng timestamp cụm từ thực tế trong WAV hoàn chỉnh; fade out ảnh từ 21.090916 đến 22.511375s, fade in thông điệp từ 22.511375s trong 0.45s; tại 25.681833s highlight riêng “model” trong 0.4s, giữ đến hết 28s. Mốc thực thi được lượng tử theo frame gần nhất, không thay audio hoặc cộng thời lượng. Trigger thiếu phải báo lỗi, không fallback hoặc giãn toàn scene. Điểm nối giữ đủ đuôi âm cũ; khoảng cách giữa word cuối câu hỏi và word đầu đoạn mới là **1.454541s**.
- Phụ đề tiếng Anh đúng nguyên Narration, giữ font, màu, vị trí và cách hiện từng từ trên một dòng. Dùng word alignment WAV cuối, bảo toàn nội dung và timing tương đối của mọi cue cũ; visual text chuyển tiếp không có trong subtitle. Voiceover/subtitle mặc định bật, có thể tắt độc lập. Render chỉ đọc cache hợp lệ, không TTS/mạng.
- Scene 00 tăng **7s**, từ **21s** lên **28s**; dịch mọi mốc tuyệt đối phía sau đúng **7s**, giữ nguyên tổng **517s** và thời lượng riêng Scene 01–12. Tổng **545s (09:05)** là mốc sau lần mở rộng Scene 00; cập nhật Scene 10 sau đó thêm 4s, đưa timeline hiện hành lên **549s (09:09)**, dưới 10 phút. Không render scene, still, preview hoặc toàn video trong cập nhật này.

### Transition

Giữ keyframe 2, câu hỏi “Why does this happen?” và toàn bộ Introduction trước thông điệp chuyển tiếp như hiện tại. Fade out cụm ảnh/kết quả/headline/câu hỏi theo đúng các trigger cũ; nguồn chỉ biến mất khi ảnh đã biến mất. Kết thúc Scene 00 với visual text “What do we want a model to learn?” ở vị trí hiện hành và riêng “model” màu vàng. Scene 01 khởi tạo đúng cùng text, glyph, font, màu, vị trí và nền bằng shared helper; chưa có header hoặc Training Set ở frame đầu. Sau cut liền hình, các từ khác fade out, “model” về giữa và được trực quan hóa thành neural network hiện có qua fade chữ, vẽ connections và grow các lớp node. Network được giữ nguyên đối tượng, thu nhỏ và di chuyển đồng thời về vị trí cũ; cùng lúc hiện header, Training Set CIFAR-10, nhãn model và mũi tên. Không morph ký tự méo thành node, không đổi ảnh CIFAR-100 thành CIFAR-10, không thêm cảnh trung gian hoặc thời lượng. Giữ nguyên narration/audio/subtitle/alignment: Scene 00 vẫn 28s, Scene 01 vẫn 31s.

---

# PHẦN 1 — EMPIRICAL RISK MINIMIZATION

## Scene 01 — 1.1. Empirical Risk Minimization

**Mốc video:** 00:28–00:59 · **Thời lượng:** 35 giây (mốc script); **Video phân bổ:** 31s

### Objective

Giúp người xem hiểu Generalization là mục tiêu dự đoán tốt trên dữ liệu chưa thấy; phân biệt rủi ro kỳ vọng trên phân phối thật chưa biết với rủi ro thực nghiệm trên tập hữu hạn, từ đó hiểu ERM là nguyên lý tối thiểu hóa loss trung bình.

### Narration

In machine learning, our goal is to build models that make accurate predictions on unseen data. This ability is called generalization.

Ideally, we want a model that minimizes the expected loss over the true data distribution.

But this distribution is usually unknown. All we have is a finite set of training examples.

So instead of minimizing the expected loss over the entire distribution, we minimize the average loss on the training set.

This principle is called Empirical Risk Minimization, or ERM.

### Visual elements

- Một nhóm 6 thẻ ảnh huấn luyện (3 Cat, 3 Dog, số lượng minh họa), mỗi thẻ có nhãn; một sơ đồ neural network gồm input, hidden, output; 2 thẻ ảnh chưa thấy có khung nét đứt và nhãn dự đoán.
- Neural Network Reveal nối từ câu hỏi cuối Scene 00: cùng Arial 30 đậm và riêng “model” màu vàng. Làm mờ các từ khác, đưa “model” vào giữa; chữ fade nhẹ khi connections được vẽ và các lớp node grow. Chỉ gọi thiết kế `neural_network()` hiện có một lần; cùng chín node và hai mươi connections được scale/move về đúng layout cũ, không xóa rồi tạo lại network. Header, Training Set, nhãn lớp/model và input arrow xuất hiện trong lúc di chuyển, dùng easing `smooth`.
- Vùng elip mờ chứa nhiều điểm màu đại diện cho phân phối thật $P(X,Y)$ (không phải scatter dữ liệu thật); chú thích “Unknown distribution”. Một tập con được chọn bằng vòng sáng, giữ màu lớp gốc; các điểm còn lại mờ đi. Bản sao các điểm được chọn nằm trong khung “Training Set”, với công thức đầy đủ $D=\{(x_i,y_i)\}_{i=1}^{n}$ ngay bên dưới. Có thể thêm mũi tên nhỏ đi từ phân phối xuống tập mẫu, kèm nhãn “Sampling”.
- Hai công thức xuất hiện kế tiếp: $R(f)=\mathbb{E}_{(X,Y)\sim P}[\ell(f(X),Y)]$ và $R_{\mathrm{emp}}(f)=\frac{1}{n}\sum_{i=1}^{n}\ell(f(x_i),y_i)$. Mỗi công thức dùng một `MathTex` thống nhất với khoảng cách LaTeX tự nhiên; mỗi lần nhấn mạnh, toàn bộ công thức nháy vàng đồng thời. Chú thích “f: model”, “ℓ: loss” ngay dưới công thức; khi hiện Empirical Risk, thêm “n: number of training samples”. Từ khóa “Generalization”, “Expected Risk”, “Empirical Risk”, “Empirical Risk Minimization (ERM)”; không có chữ “Approximation” hay mũi tên ngang giữa hai risk.

### Layout

- Mở đầu khớp nguyên câu hỏi cuối Scene 00; vùng phụ đề vẫn tách riêng. Sau reveal trong 2.4s đầu, khôi phục đúng layout cũ: thẻ Training Set bên trái (lưới 2×3), network, input arrow và nhãn lớp/model. Header nhỏ fade in cùng lúc network di chuyển, không có ngay tại cut. Các thẻ unseen/prediction xuất hiện theo beat cũ; không đặt nhãn ảnh lên mặt ảnh.
- Khi chuyển sang lý thuyết, giữ bố cục hai cột: phân phối dữ liệu và Training Set ở trái, nhóm risk ở phải. Căn giữa hai nhóm theo chiều dọc trong vùng nội dung chính, tận dụng khoảng trống phía dưới dải phụ đề đã thu gọn; không hiển thị “Illustration / Minh họa”.
- Khi hiện “Empirical Risk Minimization (ERM)” ở cuối scene, giữ nguyên vị trí dòng này; căn giữa toàn bộ nội dung hai cột còn lại theo chiều dọc trong khoảng giữa tiêu đề và phụ đề. Di chuyển các nhóm cùng nhau để giữ nguyên tương quan giữa phân phối, mũi tên Sampling, Training Set và nhóm risk.
- Nhãn “Training Set”, khung điểm mẫu và công thức $D=\{(x_i,y_i)\}_{i=1}^{n}$ là một nhóm thống nhất; công thức $D$ nằm ngay dưới khung bên trái, không ở cột công thức risk. Tăng nhẹ khoảng cách giữa elip phân phối và nhóm Training Set để phân biệt hai vùng, đồng thời đủ chỗ cho mũi tên Sampling nhỏ nếu dùng.
- Căn giữa tiêu đề Expected Risk hoặc Empirical Risk, toàn bộ công thức và các chú thích thành một nhóm ở cột phải. Chú thích nằm gần ngay dưới công thức, với dòng số mẫu ngay dưới chú thích model/loss khi cần; không có khoảng trắng dọc quá lớn. Hệ số $1/n$, ký hiệu tổng và loss giữ khoảng cách tự nhiên trong cùng công thức.
- Mỗi thời điểm chỉ một công thức risk lớn. Giữ vị trí nhóm công thức ổn định khi chuyển từ Expected Risk sang Empirical Risk; ưu tiên giữ vị trí thành phần loss nếu bố cục cho phép. Lần lượt `FadeOut` toàn bộ công thức Expected Risk rồi `FadeIn` toàn bộ công thức Empirical Risk tại cùng vị trí, đồng thời thay tiêu đề và chú thích theo thứ tự này để tránh chồng ký tự. Có thể dùng `TransformMatchingTex` với các substring chung khi phù hợp. Không đặt dấu bằng biểu thị quan hệ giữa hai risk; ý nghĩa xấp xỉ được thể hiện qua lấy mẫu, chuyển công thức và lời thuyết minh.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–5s | Frame đầu khớp câu hỏi cuối Scene 00. Đến hết “machine learning” (0.829541s), fade các từ khác và đưa “model” vào giữa. Từ đó đến hết “our goal” (1.738625s), fade chữ và vẽ/grow chính network hiện có ở giữa với kích thước 1.35 lần layout đích. Đến onset “models” (2.409083s), scale/move network đồng thời về đúng layout mở đầu cũ, kèm FadeIn Training Set/header/source/nhãn và Create input arrow. Sau đó giữ nguyên hai animation làm mờ/thu gọn training và định vị model cũ; unseen data vẫn xuất hiện đúng trigger của nó. |
| 5–10s | Làm mờ nhóm huấn luyện; đưa hai ảnh chưa thấy đến input, highlight đường truyền rồi hiện dự đoán đúng mang tính minh họa. Hiện “Generalization” ở trên output. |
| 10–16s | Thu nhỏ rồi fade out sơ đồ. Vẽ đám điểm trong elip phân phối thật; viết $P(X,Y)$ và nhóm Expected Risk ở phải với công thức liền mạch, chú thích ngay dưới. Toàn bộ công thức Expected Risk nháy vàng đồng thời tại các mốc nhấn mạnh theo lời giới thiệu lý thuyết. |
| 16–22s | Thu gọn vùng phân phối để chừa chỗ cho tập mẫu, rồi cho chú thích “Unknown distribution” nháy vàng đúng cụm “usually unknown”, từ onset của “usually” đến hết “unknown” theo word timing tiếng Anh. Đúng câu “Những gì chúng ta có chỉ là một tập hữu hạn các mẫu huấn luyện”, chọn một số điểm bằng vòng sáng, làm mờ phần còn lại và sao chép điểm được chọn xuống khung Training Set; hiện công thức $D=\{(x_i,y_i)\}_{i=1}^{n}$ ngay bên dưới. Bỏ vòng sáng sau khi chọn, giữ màu lớp gốc của cả điểm nguồn và điểm mẫu. |
| 22–30s | Khi đọc “thay vì tối thiểu hóa sai số kỳ vọng trên toàn bộ phân phối”, toàn bộ công thức Expected Risk nháy vàng đồng thời. Đến “chúng ta tối thiểu hóa giá trị hàm mất mát trung bình”, chuyển trực tiếp công thức và tiêu đề sang Empirical Risk, rồi cho toàn bộ công thức Empirical Risk nháy vàng đồng thời; giữ công thức thành cụm thống nhất ở vị trí ổn định. Khi đọc “trên tập huấn luyện”, highlight nhóm Training Set đồng thời với toàn bộ công thức Empirical Risk, rồi trả màu lớp về gốc. Không hiện “Approximation”, mũi tên ngang hoặc đẳng thức giữa hai risk. |
| 30–35s (dự kiến) | Khi giới thiệu tên Empirical Risk Minimization (ERM), hiện và làm nổi bật từ khóa này tại vị trí giữ nguyên; căn giữa toàn bộ nội dung hai cột còn lại theo chiều dọc trong khoảng giữa tiêu đề và phụ đề. Giữ chữ ERM màu vàng và toàn bộ bố cục lý thuyết đến hết scene; không fade out hoặc chuyển các điểm sang bố cục nối Scene 02. Kết thúc theo phân bổ video trong `english_timeline.json`. |

### Timing

- Timeline video phân bổ: **00:28–00:59**; tổng **31s**. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Scene 01 dùng nguyên vẹn Narration tiếng Anh ở trên và timestamp của chính audio đó.
- Reveal dùng ba biên word alignment thật: hết “machine learning” **0.829541s**, hết “our goal” **1.738625s**, bắt đầu “models” **2.409083s**; tại 30 fps tương ứng **0.833333s**, **1.733333s**, **2.400000s**. Chuyển động nằm trong thời gian giới thiệu ban đầu, không cộng vào timeline. Unseen data giữ onset **4.272708s**, “Ideally” **8.102291s** và mọi beat Expected Risk/Empirical Risk/ERM sau đó giữ nguyên. Khi tắt audio, reveal đọc đúng các mốc đã đo từ `assets/animation_timing.json`, không đọc cache voiceover. Khi có audio, vẫn dùng word alignment của recording đang chạy. Không ước lượng timestamp mới hoặc thay audio.
- Mốc storyboard chỉ tổ chức beat; điểm kết thúc phải bằng phân bổ video tiếng Anh của Scene 01.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Điểm vào nối liền Scene 00 bằng câu hỏi chung có từ “model” màu vàng, rồi Neural Network Reveal hoàn tất trước onset “models” ở 2.409083s; không tạo lại network sau khi reposition. Điểm ra giữ như cũ: kết thúc ngay sau phần giải thích ERM, giữ chữ viết tắt ERM màu vàng và nguyên bố cục hai cột đến hết frame cuối. Không đọc câu hỏi chuyển tiếp, không fade out nội dung và không tạo nhóm điểm handoff ở cuối Scene 01. Scene 02 khởi tạo cụm điểm của riêng nó khi bắt đầu.

---

## Scene 02 — 1.2. Hạn chế của ERM

**Mốc video:** 00:59–01:42 · **Thời lượng:** 45 giây (mốc script); **Video phân bổ:** 43s

### Objective

Cho thấy cùng một tập hữu hạn có thể được nhiều mô hình khớp đúng nhưng dự đoán khác nhau ở vùng chưa quan sát; ERM không trực tiếp giám sát các vùng ấy, nên training error thấp không đủ để bảo đảm generalization.

### Narration

However, ERM only directly evaluates the model at a finite set of training examples.

A high-capacity neural network can achieve very low training error simply by memorizing the data, rather than learning patterns that generalize.

Consider these two models. Both make correct predictions at the training points.

But between those points, their behavior can be very different.

One changes its predictions smoothly, while the other may fluctuate sharply.

That's because ERM does not directly constrain the model where there are no training samples. Low training error, therefore, does not guarantee good generalization to unseen data.

So how can we help the model generalize beyond the training samples?

### Visual elements

- Hai bản sao của cùng một bộ điểm 2D, gồm hai lớp A và B với ký hiệu tròn/tam giác. Dùng khoảng 6–8 điểm mỗi lớp, có một vùng trống rõ ở giữa.
- Hai trường xác suất minh họa $p(A\mid x)$, cùng thang màu và cùng miền tọa độ: một trường chuyển màu đều; một trường có nhiều vùng đổi màu cục bộ. Đường $p(A\mid x)=0.5$ là decision boundary.
- Các vòng kiểm tra tại điểm huấn luyện; nhãn “Training points classified correctly” cho cả hai. Đường nét đứt đi qua vùng trống, một điểm dò và vùng highlight “No training samples here”.

### Layout

- Màn hình chia trái/phải bằng đường phân cách mảnh. Thu nhỏ hai panel còn 4.95 × 2.95 đơn vị; hai Axes vẫn cùng kích thước, cùng giới hạn và vị trí điểm tương ứng. Tiêu đề “Model 1” và “Model 2”, không gọi một bên Mixup vì cả hai đều là nghiệm có thể có của ERM.
- Giảm cỡ toàn bộ chữ trong Scene 02, gồm tiêu đề, nhãn lớp, nhãn trục, chú thích xác suất và thông điệp chuyển cảnh; dùng hệ số 0.82 cho chữ nội dung và cỡ 18 cho phụ đề. Chừa khoảng cách dọc vừa phải giữa tiêu đề, thanh màu, panel, dòng trạng thái, thông điệp cuối và phụ đề.
- Dải màu xác suất nhỏ dùng chung đặt phía trên hai đồ thị; dòng “Decision boundary: p(A | x) = 0.5” nằm ngay dưới thanh màu. Vùng chú ý nằm giữa các cụm, không che mẫu. Thông điệp “Unconstrained between samples” ở phía trên, “Low training error ≠ guaranteed generalization” ở dưới các dòng trạng thái, có khoảng cách rõ ràng.
- Nhấn mạnh các dòng chữ bằng chữ đậm và giữ nguyên màu chữ gốc, thay cho đổi chữ sang vàng. Các vòng, vùng trống và đường dò vẫn có thể được highlight vàng.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Khởi tạo cụm điểm đầu Scene 02 rồi tạo bộ điểm 2D; hiện ký hiệu hai lớp và khung đánh dấu các điểm được giám sát. |
| 7–15s | Sao chép bộ điểm sang hai khung nhỏ hơn. Vẽ ranh giới đơn giản bên trái và ranh giới uốn lượn bên phải, rồi fill vùng xác suất tương ứng; hiện chú thích decision boundary ngay dưới thanh màu chung. |
| 15–22s | Pulse lần lượt các điểm có nhãn; hiện dấu tích và vòng kiểm tra tại các điểm minh họa, cả hai bên đều dự đoán đúng. Giữ dấu tích và vòng đến hết câu “Cả hai đều đưa ra dự đoán chính xác tại những điểm huấn luyện”. Không đưa ra test accuracy. |
| 22–32s | Khi narration chuyển sang đoạn về vùng chưa có mẫu, fade các dấu tích và vòng kiểm tra. Hiện “No training samples here” bằng chữ đậm, giữ màu gốc; vẽ cùng một quỹ đạo nét đứt qua vùng không có điểm trên hai đồ thị. Di chuyển hai điểm dò đồng bộ; màu/nhãn xác suất bên trái đổi dần, bên phải đổi nhiều lần. |
| 32–40s | Giảm độ sáng các điểm ở xa, highlight vùng giữa; hiện “Unconstrained between samples” bằng chữ đậm, giữ màu chữ gốc. Chỉ bắt đầu viết dòng “Low training error ≠ guaranteed generalization” khi lời đọc đến câu “Low training error, therefore, does not guarantee good generalization to unseen data.”, tại onset “Low training error, therefore” trong audio cuối cùng (32.818166s); không hiện dòng này trước câu đó. Giữ khoảng cách dọc giữa thông điệp, dòng trạng thái và phụ đề. Đây là ví dụ minh họa, không phải tất cả mô hình ERM. |
| 40–45s | Fade các panel, ranh giới, trường xác suất và điểm dò; khôi phục độ sáng của hai bản sao tập điểm rồi di chuyển chúng về giữa, cho các điểm tương ứng trùng nhau thành một tập 14 điểm. Sau khi gộp xong, vẽ một đường khoanh quanh vùng trống ở giữa và hiện một dấu “?” đậm màu chữ `#F1F3F5`; giữ bố cục này đến hết câu hỏi chuyển tiếp. |

### Timing

- Timeline video phân bổ: **00:59–01:42**; tổng **43s**. Giữ nguyên 38.136s audio cũ; nối câu hỏi ở 38.5s, onset từ đầu tiên 38.590916s, kết thúc từ cuối 42.204541s; WAV đầy đủ 42.532s. Transition bắt đầu theo onset câu hỏi; giữ frame cuối đến 43s. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Bắt đầu hiệu ứng chuyển cảnh tại từ đầu tiên của câu thuyết minh “So how can we help the model generalize beyond the training samples?”, sau khi kết thúc phần giải thích “Low training error, therefore, does not guarantee good generalization to unseen data.” Sau khi các panel fade, khôi phục opacity của hai bản sao tập huấn luyện và đưa cả hai về giữa; các điểm tương ứng trùng nhau, chỉ còn một tập 14 điểm ở trung tâm. Chờ gộp hoàn tất mới vẽ một đường khoanh vùng trống giữa các mẫu và hiện một dấu “?” đậm màu chữ `#F1F3F5` để hỏi về thông tin trong vùng này. Giữ frame cuối đến hết câu hỏi và theo phân bổ video, không chuyển sang thẻ Cat và không tạo điểm nội suy ở Scene 02.

---

# PHẦN 2 — Ý TƯỞNG CỦA MIXUP

## Scene 03 — 2.1. Từ Data Augmentation đến Mixup

**Mốc video:** 01:42–02:26 · **Thời lượng:** 45 giây (mốc script); **Video phân bổ:** 44s

### Objective

Giới thiệu Data Augmentation truyền thống và ba ý trong script: phụ thuộc bộ dữ liệu, cần kiến thức chuyên môn, thường tạo biến thể giữ nguyên lớp; dẫn tới câu hỏi kết hợp các mẫu khác lớp.

### Narration

One common way to improve generalization is data augmentation.

For example, by flipping, slightly rotating, or resizing a cat image, we can create new images that keep the same label.

But not every transformation works for every dataset. Rotating a cat image by 180 degrees may preserve its label, while the same rotation may be inappropriate for an X-ray image.

Traditional data augmentation is therefore often dataset-dependent and requires domain expertise.

It also typically creates variations of individual samples, without exploring relationships between samples from different classes.

So instead of designing transformations for each type of data, why not combine two samples directly?

### Visual elements

- Một thẻ Cat gốc; ba bản biến đổi lật ngang, xoay nhẹ (ví dụ 15°), thay đổi kích thước (ví dụ 85% trong khung), đều mang nhãn Cat. Mũi tên từ mẫu gốc sang các biến thể, nhãn thao tác.
- Cặp thẻ Cat và đúng ảnh X-quang thật `00022899_000.png` từ NIH ChestX-ray14 (NIH Clinical Center; Wang et al., CVPR 2017), lưu tại `assets/xray/00022899_000.png`, giữ nguyên PNG grayscale 1024×1024 và tỷ lệ ảnh gốc. Dataset gốc: https://nihcc.app.box.com/v/ChestXray-NIHCC; nguồn tải và thông tin file nằm trong `assets/xray/manifest.json`. Dòng nguồn hiển thị chính xác: “X-ray: NIH Clinical Center — ChestX-ray14 (00022899_000.png), Wang et al., CVPR 2017.” Ảnh cũ `chest_xray.png` chỉ lưu trữ, không còn được dùng trong scene.
- Đường bao vàng đánh dấu vùng Effusion, tọa độ `(x=716.2582, y=481.1175, w=222.1376, h=316.4106)` trên ảnh 1024×1024 với gốc ở góc trên trái. Chú giải lấy từ `assets/xray/BBox_List_2017.csv`, đối chiếu [CSV nguồn](https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/blob/main/data/BBox_List_2017.csv). Đường bao gắn cùng ảnh để xoay 180° và thu phóng đồng bộ, không thay đổi tỷ lệ ảnh, bố cục, lời đọc, phụ đề hoặc các animation khác.
- Mũi tên xoay 180°, dấu tích cho bài toán phân loại Cat, dấu X cho bài toán X-quang có mục tiêu phụ thuộc hướng; chú thích “Orientation-sensitive task”. Xoay ảnh chỉ minh họa nhiệm vụ phụ thuộc hướng, không khẳng định nhãn bệnh thay đổi khi xoay 180°.
- Biểu tượng chuyên gia y khoa, cụm biểu tượng phép xoay/lật/scale kèm dấu hỏi. Từ khóa “Dataset-dependent”, “Requires expert knowledge”. Cuối scene có ảnh Cat, Dog, dấu cộng, dấu bằng và dấu hỏi.

### Layout

- Hạ headline của Scene 03 đúng 1 đơn vị, từ tâm `y=2.94` xuống `y=1.94`. Căn giữa từng cụm nội dung chính theo chiều dọc tại `y=-0.45`, giữa headline và phụ đề, trong vùng cao tối đa 3.85 đơn vị; chỉ thu nhỏ thêm các cụm vượt giới hạn để tránh sát headline. Căn cả ảnh, nhãn thao tác, chú thích và thông điệp thành một cụm; nguồn nằm ở dải riêng phía trên phụ đề. Dùng hệ số 0.90 cho chữ nội dung và cỡ 18 cho phụ đề. Bố cục cuối `mixup_handoff()` vẫn giữ tâm dọc `y=-0.25` để khớp đầu Scene 04.
- Mở đầu đặt một thẻ Cat ở giữa, sau đó dịch sang trái để mở hàng ba biến thể. Thu nhỏ các thẻ Cat trong hàng augmentation và hàng “Same class” từ hệ số 1.8 xuống 1.55; ảnh bên trong thu thêm còn 90% để chừa viền. Xếp bốn thẻ cách đều, nhãn Cat, dòng thao tác và thông điệp nằm thành các hàng có khoảng cách vừa phải.
- Giai đoạn X-quang: hai cột cân đối, nhãn nhiệm vụ ở trên, ảnh và cung xoay ở giữa, kết quả và thông điệp ở dưới. Xoay ảnh cùng đường bao Effusion gắn với ảnh; khung và chữ giữ thẳng. Thu ảnh đủ để toàn bộ góc xoay 180° nằm trong khung, giữ nguyên tỷ lệ ảnh gốc.
- “Improve generalization” và “The valid transform depends on the task” dùng chữ đậm màu chữ chính `#F1F3F5`. Cung xoay, chữ “180°” và biểu tượng cung xoay trong ô “Rotate” dùng màu highlight vàng `#F6E228`. Các nhãn liên quan X-quang, dấu X và chữ ở cột chuyên gia dùng lavender `#C4A1F2`; riêng dòng ghi nguồn X-quang ở chân hình dùng màu phụ `#9298A3`, cùng màu dòng nguồn CIFAR-10.
- Khi quay lại “Same class”, giữ hàng bốn thẻ nhỏ và lấy kích thước khung bao theo giới hạn thực của hàng, có khoảng đệm. Cuối scene chỉ còn biểu thức ảnh Cat + ảnh Dog = ? trên trục ngang; dấu “?” màu chữ chính `#F1F3F5`. Cụm `mixup_handoff()` cùng tâm dọc `y=-0.25` được dùng lại ở đầu Scene 04 để nối khung hình.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–10s | Hiện “Data Augmentation”; toàn bộ headline nháy vàng đúng khi lời đọc nhắc tên phương pháp, rồi trở về màu chữ chính. Giữ Cat ở giữa với “Improve generalization” đậm màu chữ chính, rồi đưa Cat sang trái để mở hàng biến thể nhỏ hơn. Sao chép Cat và lần lượt flip, rotate nhẹ, scale; nhãn Cat hiện ngay dưới từng bản sao, không đổi theo phép biến đổi. |
| 10–20s | Fade các bản sao. Đặt Cat và ảnh X-quang NIH `00022899_000.png` có đường bao Effusion vàng cạnh nhau, hiện cung xoay và chữ 180° màu highlight vàng `#F6E228` rồi xoay đồng bộ; đường bao xoay và thu phóng theo ảnh. Dấu tích màu chữ chính xuất hiện bên Cat; dấu X và nhãn kết quả ở ví dụ nhiệm vụ X-quang phụ thuộc hướng dùng lavender `#C4A1F2`. Thông điệp về phép biến đổi hợp lệ dùng chữ đậm màu chữ chính. |
| 20–28s | Giữ hai kết quả đủ lâu, viết “Dataset-dependent”; thu nhỏ chúng, hiện chuyên gia cùng dấu hỏi trên ba phép biến đổi; viết “Requires expert knowledge” và các chú thích ở cột chuyên gia bằng lavender `#C4A1F2`. Căn giữa toàn bộ cụm cùng các dòng chữ. |
| 28–36s | Quay lại hàng Cat và ba biến thể nhỏ hơn, cách đều. Khoanh cả nhóm bằng khung vừa với giới hạn hàng, pulse các nhãn Cat; làm nổi bật “Same class”. Sau đó fade ba bản sao. |
| 36–45s | Đưa Dog từ ngoài khung vào; hiện dấu +, = và dấu ? màu chữ chính. Căn giữa cụm Cat + Dog = ? theo chiều dọc và giữ khi đọc câu cuối của narration. |

### Timing

- Timeline video phân bổ: **01:42–02:26**; tổng **44s**. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Câu hỏi đã nằm ở đoạn cuối narration gốc, không thêm câu mới. Giữ nguyên Cat/Dog và dấu hỏi màu chữ chính trong bố cục `mixup_handoff()` có tâm dọc `y=-0.25`; Scene 04 dùng lại cùng bố cục rồi thay dấu hỏi bằng ảnh tổng hợp, không đổi cặp ảnh.

---

## Scene 04 — 2.2. Giới thiệu Mixup

**Mốc video:** 02:26–03:14 · **Thời lượng:** 45 giây (mốc script); **Video phân bổ:** 48s

### Objective

Giới thiệu Mixup như nguyên lý kết hợp hai mẫu và nhãn, có thể kết hợp khác lớp, không phụ thuộc vào một phép biến đổi chuyên biệt; tạo trực giác về các mẫu nằm giữa trước khi trình bày công thức.

### Narration

In 2018, the paper *mixup: Beyond Empirical Risk Minimization* introduced a simple yet effective learning principle called Mixup.

Instead of transforming individual samples, Mixup creates new training examples by combining two samples, even from different classes.

For instance, we can blend a cat image with a dog image to create an image with features of both.

The key idea is that Mixup combines not only the inputs, but also their corresponding labels.

This linear combination requires no data-specific transformations, so it can be applied to images, audio, and tabular data. In other words, Mixup is data-agnostic.

The model learns not only from the original samples, but also how to make predictions between them.

*Transition:*

So how exactly are these new examples created?

### Visual elements

- Tiêu đề ngắn “mixup” và dòng nguồn “Zhang et al., ICLR 2018”. Hai ảnh gốc Cat/Dog, ảnh hỗn hợp ở giữa, hai mũi tên đi từ ảnh gốc đến ảnh kết quả.
- Nhãn Cat, Dog dưới ảnh gốc; dưới ảnh hỗn hợp là thanh nhãn kết hợp hai màu (không số, không công thức). Mũi tên riêng cho nhãn và từ “Mix”.
- Biểu tượng ảnh, waveform âm thanh, bảng dữ liệu; từ khóa “Data-agnostic”, ba mũi tên và dấu tích. Ba biểu tượng chỉ đại diện các loại dữ liệu, không ngụ ý tất cả dữ liệu đều áp dụng hiệu quả như nhau.

### Layout

- Hai ảnh gốc nằm ở trái/phải, ảnh Mixup ở trung tâm, cùng kích thước; nhãn nằm ngay bên dưới. Hai tầng mũi tên: tầng ảnh và tầng nhãn, tránh cắt qua ảnh.
- Khi lời đọc nhắc “a cat image” và “a dog image”, nháy opacity toàn bộ thẻ tương ứng gồm ảnh, khung và nhãn, giữ nguyên màu. Hiệu ứng bám word alignment tiếng Anh cuối cùng, chạy đồng thời với animation trọng số nội suy hiện có; timestamp lấy từ chính audio tiếng Anh đó.
- Sau khi giới thiệu nhãn, thu nhỏ nhóm ảnh lên nửa trên. “Data-agnostic” đặt giữa nửa dưới, ba biểu tượng nằm thành hàng ngang. Trong phần các loại dữ liệu và Data-agnostic, đặt dòng nguồn CIFAR-10 ở `y=-2.98` để cách rõ các nhãn Images/Audio/Tabular phía trên. Cuối phần này đưa nhóm ảnh trở lại trung tâm và trả dòng nguồn về `y=-2.72`.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Dấu hỏi từ Scene 03 fade out; hiện “mixup”, dòng paper nhỏ. Dịch ảnh gốc sang trái/phải để mở chỗ ở giữa. |
| 7–17s | Hai mũi tên hội tụ tại ảnh tổng hợp. Fade in ảnh thực sự được nội suy từ hai mảng pixel. Giữ nguyên ảnh gốc; thay ảnh giữa từ thiên Cat sang cân bằng rồi thiên Dog. Khi lời đọc nhắc tên ảnh Cat/Dog, toàn bộ thẻ ảnh, khung và nhãn tương ứng nháy opacity, không đổi màu, đồng thời với animation trọng số. Không hiện tỷ lệ. |
| 17–26s | Hiện nhãn Cat/Dog và hai mũi tên tầng dưới. Tạo thanh nhãn hai màu ở giữa, cập nhật tỷ lệ màu đồng thời với ảnh; viết “Mix”. Không diễn giải one-hot hay công thức sớm. |
| 26–37s | Thu nhỏ nhóm ảnh lên trên; hạ dòng nguồn CIFAR-10 xuống `y=-2.98`. Viết “Data-agnostic”, vẽ ba mũi tên đến biểu tượng ảnh/waveform/bảng, mỗi biểu tượng xuất hiện kèm dấu tích. |
| 37–45s | Fade các biểu tượng; trở lại bộ ba ảnh và trả dòng nguồn CIFAR-10 về `y=-2.72`, cho ảnh giữa biến đổi nhẹ để nhấn mạnh học ở giữa các mẫu. Giữ bộ ba khi đọc câu hỏi cuối. |

### Timing

- Timeline video phân bổ: **02:26–03:14**; tổng **48s**. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Giữ câu chuyển tiếp gốc. Fade chữ Data-agnostic; kéo hai ảnh gốc lên vị trí chuẩn của Scene 05, giữ ảnh tổng hợp làm đối tượng đích. Scene kế bắt đầu gắn ký hiệu toán học.

---

# PHẦN 3 — CƠ CHẾ HOẠT ĐỘNG CỦA MIXUP

## Scene 05 — 3.1. Nội suy dữ liệu đầu vào – Input Interpolation

**Mốc video:** 03:14–04:00 · **Thời lượng:** 45 giây (mốc script); **Video phân bổ:** 46s

### Objective

Giải thích cụ thể nội suy đầu vào bằng tổ hợp lồi: hệ số thuộc [0,1], cùng phép tính áp dụng cho từng pixel và từng kênh RGB; người xem thấy cách tạo đúng ảnh Mixup chứ không hiểu nhầm là ghép hai nửa ảnh.

### Narration

To see how Mixup works, let's take a cat image and a dog image from the CIFAR-10 training set. We'll call them x sub i and x sub j, respectively.

Instead of feeding them separately into the neural network, we'll blend them into a new image.

Mixup uses a mixing coefficient called lambda, ranging from zero to one.

We multiply the first image by lambda and the second by one minus lambda, then add the results.

Suppose lambda is 0.7.

The new image is a weighted sum: 70 percent of the first image's pixel values and 30 percent of the second's.

We apply this calculation to every corresponding pixel and RGB color channel.

The result is a blended image containing information from both original samples.

### Visual elements

- Hai ảnh CIFAR-10 cố định 32×32 RGB, Cat $x_i$, Dog $x_j$; giữ dòng nguồn CIFAR-10 ở chân hình. Công thức $\tilde{x}=\lambda x_i+(1-\lambda)x_j$, $0\leq\lambda\leq1$, rồi $\lambda=0.7$ và $\tilde{x}=0.7x_i+0.3x_j$.
- Hai ô zoom lấy cùng tọa độ pixel $(r,c)=(20,20)$ trên cặp ảnh chính: Cat $(9,4,1)$, Dog $(112,97,76)$. Với trọng số 0.7/0.3, kết quả chính xác là $(39.9,31.9,23.5)$; RGB uint8 hiển thị là $(40,32,24)$ sau `np.rint` (làm tròn về số chẵn khi ở đúng nửa đơn vị). Hai crop nearest-neighbor 5×5 đều lấy hàng `[18:23]`, cột `[18:23]`. Đọc giá trị từ chính mảng ảnh, giữ hai ảnh nguồn bất biến.
- Mảng/lưới pixel đầu ra, mũi tên từ hai ảnh gốc đến ảnh kết quả; nhãn “70% / 30% pixel values”. Không chia hình thành hai vùng 70% và 30%.

### Layout

- Đặt Cat trái, Dog phải, công thức ở giữa phía trên. Ảnh kết quả ở giữa phía dưới hoặc cùng hàng khi công thức đủ chỗ. Cùng tỷ lệ hiển thị và viền cho ba ảnh.
- Khi hiện đóng góp 70%/30%, giãn Cat và Dog sang `x=±4.8`; hai dòng chữ cỡ 20 đặt ở `x=±2.4`, `y=1.25`, phía trên mũi tên và cách rõ ba ảnh. Giữ bố cục nối cảnh ban đầu và khôi phục vị trí ký hiệu khi kết thúc.
- Khi zoom, thu nhỏ ảnh gốc lên trên; hai ô phóng to nằm trái/phải, phép tính RGB chính giữa hoặc trên một dòng phía dưới, vẫn chừa vùng phụ đề. Sau minh họa RGB, thu lại về ba ảnh ban đầu.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Hiện cặp Cat/Dog; nháy opacity ảnh, khung và nhãn Cat tại “a cat image”, Dog tại “a dog image”, theo từng cụm từ tiếng Anh thực tế, giữ nguyên màu. Gắn $x_i$ dưới Cat tại “x sub i” và $x_j$ dưới Dog tại “x sub j”. Hiện đích ảnh mới ở giữa. |
| 7–15s | Viết công thức theo cụm $\lambda x_i$, dấu +, $(1-\lambda)x_j$; màu hệ số theo lớp. Hiện khoảng giá trị lambda, mũi tên từ từng ảnh vào hạng tương ứng. |
| 15–22s | Gắn $\lambda=0.7$, transform biểu thức thành trọng số 0.7/0.3; xuất hiện nhãn phần đóng góp 70% và 30% cạnh mũi tên. |
| 22–35s | Đánh dấu cùng vị trí pixel trên hai ảnh, zoom bằng hai cửa sổ hoặc bản sao nearest-neighbor. Hiện 3 kênh RGB, phép nhân và cộng tương ứng; highlight từng kênh R, G, B theo thứ tự. Hiện màu pixel kết quả. |
| 35–42s | Thu nhỏ ô zoom, mô phỏng phép tính áp dụng trên toàn bộ lưới bằng ánh sáng quét nhẹ; hiện ảnh kết quả thật ở giữa với lambda 0.7. |
| 42–45s | Giữ ảnh kết quả và công thức, làm mờ lưới pixel; chừa khoảng trống ngay dưới ảnh cho nhãn mới. |

### Timing

- Timeline video phân bổ: **03:14–04:00**; tổng **46s**. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Không có câu chuyển tiếp riêng trong script. Giữ $\tilde{x}$ và hai ảnh gốc, thu công thức đầu vào lên cao; Scene 06 mở bằng chính câu hỏi “chúng ta nên gán nhãn gì…?” của narration mục 3.2.

---

## Scene 06 — 3.2. Nội suy nhãn – Label Interpolation

**Mốc video:** 04:10.8–05:18.867 · **Thời lượng:** 69 giây (mốc script); **Video phân bổ:** 68.066667s

### Objective

Giải thích vì sao không nên gán một hard label đơn lẻ cho ảnh nội suy, cách tạo soft label trên 10 lớp với cùng lambda, và việc sử dụng cặp dữ liệu–nhãn mới để huấn luyện mà không đổi kiến trúc network. Phần mở rộng phân biệt lambda được lấy mẫu và alpha điều khiển mức độ nội suy, rồi kết thúc khi lời thuyết minh đọc xong để chuyển sang Chapter 04.

### Narration

But what label should we give this new image?

Labeling it as a cat would ignore the information from the dog image.

Labeling it as a dog would also fail to reflect how the image was created.

So Mixup combines the two original labels using the same lambda.

Since CIFAR-10 has ten classes, our label vector has ten elements. With lambda set to 0.7, the new label assigns 0.7 to the cat class, 0.3 to the dog class, and zero to the remaining eight classes.

Instead of asking the model to predict just one class with certainty, we give it a soft label.

The key is that the inputs and labels are mixed using exactly the same lambda.

We then train the model on the blended image and its soft label as a regular training example. The network architecture stays the same; only the training inputs and labels change.

*Transition:*

But why choose 0.7? Does Mixup always use the same mixing ratio?

In practice, lambda is not fixed. Instead, it is randomly sampled from a Beta distribution.

By adjusting the hyperparameter alpha, we can control the strength of interpolation between data samples.

### Visual elements

- Ảnh Mixup từ Scene 05, hai nhãn ứng viên Cat/Dog kèm dấu hỏi; vector $y_i=[0,0,0,1,0,0,0,0,0,0]$, $y_j=[0,0,0,0,0,1,0,0,0,0]$.
- Công thức $\tilde{y}=\lambda y_i+(1-\lambda)y_j$; $0.7y_i+0.3y_j=[0,0,0,0.7,0,0.3,0,0,0,0]$. Thanh vector 10 ô đồng kích thước, highlight Cat và Dog. Biểu đồ cột 10 lớp, y-axis 0–1, nhãn “Soft label (target)”.
- Thanh điều khiển lambda và giá trị cập nhật liên tục, ảnh Mixup cùng các cột thay đổi đồng bộ. Neural network giống Scene 01; mũi tên input $\tilde{x}$, output $f(\tilde{x})$, target $\tilde{y}$ đi vào Loss, không đưa nhãn vào input network.

- Phần cuối giữ ba ảnh Cat, Mixup, Dog và cùng thanh lambda; công thức phía trên đổi thành $\lambda\sim\mathrm{Beta}(\alpha,\alpha)$. Hai trạng thái “Random Sampling” và “Controlling Mixup Strength”; alpha được highlight ở beat thứ hai. Lấy 10 mẫu Beta thật cho mỗi alpha, theo thứ tự RNG với seed cố định 11: alpha = 1, sau đó 0.2 và 8; chỉ cập nhật ảnh Mixup, giá trị và marker trên thanh. Không vẽ đồ thị mật độ Beta.
- Với alpha = 0.2 và 8, lưu các marker lambda trước đó thành chấm mờ ngay trên thanh; xóa toàn bộ chấm cũ trước mỗi alpha mới. Không tạo điểm dữ liệu nội suy của Scene 07 ở cuối Scene 06.
- Không có nhãn góc trên phải “CIFAR-10 · 10 classes” hoặc dấu hỏi vàng riêng cạnh “λ = 0.70” trong bất kỳ frame nào; vẫn có dòng hỏi vàng “Why lambda = 0.7?” tới đầu beat Random Sampling.

### Layout

- Đầu scene ảnh hỗn hợp ở trung tâm, nhãn ứng viên hai bên. Sau đó đưa ảnh Cat/Dog lên hai góc trên, ảnh hỗn hợp nằm giữa; hai vector nhãn dưới ảnh tương ứng, công thức cộng nằm giữa phía dưới.
- Sau khi tạo soft label, chuyển vector thành chart ở nửa phải, ảnh Mixup và thanh lambda ở nửa trái. Cuối scene thu gọn chart thành thẻ target, network xuất hiện ở giữa và loss ở bên phải.

- Hạ nguồn CIFAR-10 đúng 0.5 đơn vị Manim từ y = -2.72 xuống y = -3.22; riêng Scene 06 đặt phụ đề tại y = -3.66 để giữ khoảng cách; không thay đổi thiết kế và animation không liên quan.
- Frame cuối giữ ba ảnh Cat/Mixup/Dog, công thức Beta với alpha = 8, thanh lambda và các chấm mờ; không tạo điểm A/B ở Scene 06.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–8s | Hiện “Cat?” rồi “Dog?” dưới ảnh. Highlight phần thông tin đối lập trong ảnh và làm mờ từng lựa chọn, biểu thị hard label không phản ánh đầy đủ tỷ lệ. |
| 8–15s | Hai ảnh gốc rõ trở lại, tạo hai hàng 10 ô one-hot; hiện tên lớp tại hai ô bằng 1, các ô còn lại bằng 0. Viết công thức nội suy nhãn. |
| 15–23s | Nhân vector Cat với 0.7, Dog với 0.3 bằng đổi các ô nổi bật; cộng theo từng vị trí thành vector kết quả. Giữ các số 0 và ghi “Soft Label”. |
| 23–30s | Transform các ô vector thành cột tương ứng trên trục 0–1. Highlight Cat 0.7 và Dog 0.3, các lớp còn lại có giá trị 0. |
| 30–40s | Hiện thanh lambda, đưa từ 0.7 lên 1 rồi quét từ 1 xuống 0; hình ảnh và hai cột cập nhật chung. Tại 1 chỉ Cat; tại 0 chỉ Dog; giữ ngắn tại 0.5. Ghi lại $\lambda$ cho cả ảnh và nhãn để nhấn mạnh đồng bộ. |
| 40–47s | Thu ảnh/target thành cặp $ (\tilde{x},\tilde{y})$; đưa ảnh vào network, đầu ra và target cùng vào loss. Hiện “Same architecture”. |
| Tới 55s (frame kết cũ) | Giữ hai câu hỏi tiếng Anh, fade network và loss; ba ảnh Cat/Mixup/Dog, công thức, thanh lambda và câu “Why lambda = 0.7?” hiện như cũ. Không tạo dấu hỏi vàng riêng cạnh giá trị lambda. |
| Từ 55s, Beat 1 | Theo “In practice, lambda is not fixed…”, fade câu hỏi vàng; thay công thức nhãn bằng $\lambda\sim\mathrm{Beta}(\alpha,\alpha)$ và hiện “Random Sampling”. Lấy mẫu Beta(1,1), cập nhật đồng thời giá trị lambda, marker và pixel ảnh Mixup. |
| Beat 2 | Theo “By adjusting the hyperparameter alpha…”, highlight hai alpha trong công thức; đổi tiêu đề thành “Controlling Mixup Strength”. Minh họa lần lượt alpha = 0.2, alpha = 8 trên cùng thanh, lưu chấm mờ tại các mẫu đã lấy và xóa chấm trước khi đổi alpha. |
| Kết thúc | Sau beat alpha = 8, giữ nguyên frame cuối 0.5s rồi cắt sang Chapter 04. Công thức, thanh lambda, ba ảnh và chấm mờ giữ nguyên; bỏ chuyển cảnh biến hai ảnh thành điểm A/Cat và B/Dog. |

### Timing

- Audio gốc 54.216s được giữ nguyên từng mẫu PCM; hai câu hỏi cũ kết thúc tại 53.875s. Hai đoạn mới dài tổng 12.528s, nối từ 55s, audio hoàn chỉnh dài 67.528s. Scene kết thúc ở 68.066667s, ranh giới frame dùng chung cho 15/30fps sau audio và khoảng giữ hình cuối. Frame cuối được đóng băng đúng 15 frame (0.5s) ở 30fps; preview 15fps dùng 8 frame (0.533333s). Bỏ toàn bộ chuyển cảnh biến hai ảnh thành A/B.
- Mốc hiệu ứng thực: công thức/tiêu đề tại 55s; “randomly sampled” tại 59.034083s; “By adjusting the hyperparameter alpha” tại 61.762916s; “we can control” tại 63.899291s. Phụ đề dùng đúng word timing của hai clip mới. Đã kiểm tra clock 15/30fps, render lại Scene 06 ở 1080p30 và xem frame cuối: ba ảnh, công thức Beta, alpha = 8, thanh lambda và chấm mờ còn nguyên. Audio và phụ đề cache giữ nguyên checksum; chưa phát nghe trong cập nhật này.

- Timeline video phân bổ: **04:10.8–05:18.867**; tổng **68.066667s**. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video. Cập nhật hold chỉ sửa mã nguồn và timeline; không render lại scene hoặc video theo yêu cầu người dùng.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Hai câu hỏi kết cũ được giữ nguyên trước hai beat mới. Sau beat alpha = 8, giữ frame cuối “Controlling Mixup Strength” trong 0.5s rồi cắt sang Chapter 04. Scene 07 tự dựng các điểm A (Cat) và B (Dog) khi bắt đầu sau chapter; Scene 06 không tạo frame nối A/B.

---

# PHẦN 4 — TÁC DỤNG CỦA MIXUP – REGULARIZATION

## Scene 07 — 4.1. Cơ chế regularization của Mixup

**Mốc video:** 05:09–06:07 · **Thời lượng:** 60 giây (mốc script); **Video phân bổ:** 58s

### Objective

Làm rõ cơ chế regularization: ERM giám sát tại các điểm quan sát, còn Mixup bổ sung mục tiêu tại các điểm nội suy; những dự đoán không phù hợp với mục tiêu trung gian bị loss phạt nhiều hơn, từ đó khuyến khích hành vi gần tuyến tính mà không đổi kiến trúc.

### Narration

To understand why Mixup can improve generalization, let's revisit the limitation of ERM we saw earlier.

Suppose we have two data points from different classes. With ERM, the model only needs to minimize its loss at these two points.

Many different prediction functions can fit both training points correctly, yet behave very differently between them.

Mixup addresses this problem by creating intermediate samples with corresponding interpolated labels.

Now, the model needs to make predictions that match not only the original labels, but also the intermediate targets.

Prediction functions that fluctuate sharply or deviate from these targets incur a higher loss.

By minimizing this loss, Mixup encourages the model to learn nearly linear transitions between training samples, rather than unnecessarily complex behavior.

This indirectly controls the complexity of the learned function without changing the neural network architecture.

And that's how Mixup acts as a form of regularization.

### Visual elements

- Hai mẫu A/B trên một đoạn nội suy $x(\lambda)=\lambda x_i+(1-\lambda)x_j$. Trục ngang là $\lambda$ (0: B/Dog; 1: A/Cat), không phải trục xác suất; trục đứng là $p(A\mid x(\lambda))$ từ 0 đến 1. Hai điểm mục tiêu đầu mút $(0,0)$ và $(1,1)$; nhãn B/A.
- Ba hàm dự đoán minh họa có cùng giá trị ở hai đầu: một đường thẳng $p=\lambda$; một đường chữ S; một đường dao động có giới hạn [0,1]. Có thể dùng $p=\lambda+0.7\lambda(1-\lambda)\sin(3\pi\lambda)$ cho đường dao động, và $p=3\lambda^2-2\lambda^3$ cho đường chữ S. Đây là hàm đồ chơi, không phải mô hình đã train.
- Ba điểm soft target tại lambda 0.25, 0.5, 0.75 (tọa độ $(\lambda,\lambda)$); thẻ nhãn $[p_A,p_B]=[\lambda,1-\lambda]$; các đoạn thẳng đứng nối prediction đến target.
- Thẻ loss tương đối của từng đường (không cần giá trị số), công thức minh họa soft cross-entropy $-\lambda\log p-(1-\lambda)\log(1-p)$ tại điểm trung gian. Từ khóa “Regularization”, “Near-linear behavior”.

### Layout

- Đoạn nội suy hai mẫu nằm trên cùng, bên dưới là đồ thị hàm dự đoán kích thước lớn; đầu mút căn theo cùng hướng B → A. Đặt thẻ label trung gian dọc đoạn nội suy khi chúng xuất hiện, không che đường.
- Trong giai đoạn so sánh loss, chừa bên phải một cột hẹp chứa chú giải các đường và các mức loss tương đối. Kết thúc phóng đồ thị đường gần tuyến tính về trung tâm, giữ các mục tiêu trung gian làm điểm nhấn.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–9s | Gợi lại hai điểm A/B từ Scene 02. Tạo đoạn nội suy, dựng đồ thị theo lambda, đặt hai điểm đầu mút. Highlight chỉ hai mục tiêu đang được quan sát. |
| 9–20s | Vẽ lần lượt đường gần tuyến tính, chữ S và dao động. Mỗi đường kết thúc tại cùng hai điểm; pulse hai đầu mút, hiện dấu tích cho cả ba đường. Giữ chú giải “Illustration”. |
| 20–31s | Tạo lần lượt ba mẫu trung gian trên đoạn nối. Mỗi mẫu sinh ra một chấm soft target trên đồ thị và thẻ hai thành phần nhãn. Dùng đường nét đứt dọc để liên kết vị trí với target. |
| 31–41s | Đánh dấu giá trị dự đoán của từng đường tại các lambda trung gian; vẽ đoạn chênh lệch prediction–target. Hiện biểu thức soft CE nhỏ hoặc thẻ “Prediction vs. target → Loss”. Đường lệch nhiều bị đánh dấu loss cao hơn tại vị trí đó. |
| 41–53s | Hiện mức loss tương đối (thấp hơn/cao hơn); làm mờ dần các đường có mức loss lớn hơn trong ví dụ, giữ đường gần tuyến tính. Đây là ẩn dụ về hướng tối ưu, không mô phỏng việc thuật toán thực sự xóa mô hình. Không gán loss bằng 0 cho soft target. |
| 53–60s | Hiện “Regularization” và “Near-linear behavior”; giữ đường, các mục tiêu và hai đầu mút. Fade cột loss, đưa đoạn nối lên trên chuẩn bị so sánh mô hình. |

### Timing

- Timeline video phân bổ: **05:09–06:07**; tổng **58s**. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Không có câu chuyển tiếp riêng trong script. Giữ đoạn nội suy và thay hai điểm B/A bằng ảnh Dog/Cat tương ứng; đảo hướng hiển thị cho Scene 08 bằng cách cho lambda giảm từ 1 xuống 0 (Cat → Dog). Câu mở đầu Scene 08 tiếp nối nội dung regularization.

---

## Scene 08 — 4.2. Ảnh hưởng của Mixup đến hành vi dự đoán

**Mốc video:** 06:07–06:52 · **Thời lượng:** 45 giây (mốc script); **Video phân bổ:** 45s

### Objective

So sánh kết quả inference thực tế của hai mô hình cùng kiến trúc trên cặp minh họa Cat train[21739]–Dog train[28144], được chọn từ candidate01 của notebook `scene08_between` và dùng làm cặp mẫu chính xuyên suốt video. Giữ narration hiện hành: ERM chuyển Cat→Deer→Dog, còn Mixup chỉ chuyển Cat→Dog; trên cặp này Mixup có ít unrelated-class argmax hơn, bước thay đổi cục bộ lớn nhất nhỏ hơn và tổng biến thiên trên toàn đường nội suy thấp hơn ERM. Đây là cặp được chủ ý chọn để minh họa, không phải bằng chứng đại diện cho toàn bộ CIFAR-10. Các ảnh Cat/Dog khác không thuộc cặp mẫu chính được giữ nguyên.

### Narration

So how does this regularization affect the model's predictions?

Consider two neural networks with identical architectures: one trained with ERM and the other with Mixup.

As we move from a sample in class A to one in class B, the ERM model may change its predictions abruptly, even predicting a class unrelated to either original sample.

In contrast, training on intermediate samples and their soft labels encourages the Mixup model to transition more smoothly between the two classes.

As a result, small input changes along the interpolation path are less likely to cause large, unexpected changes in predictions.

In other words, Mixup helps the model learn not just how to classify individual samples, but also how to transition between them more consistently.

### Visual elements

- Hai panel “ERM” (xám) và “Mixup” (cyan theo theme); hai biểu tượng network giống hệt nhau với nhãn “Same architecture”. Một tracker lambda dùng chung cho hai chart và hai bản sao của đúng cùng một ảnh $x(\lambda)=\lambda\,Cat+(1-\lambda)\,Dog$ tại mọi frame.
- Nguồn animation duy nhất là `assets/scene08_predictions/predictions.json`. Đây là dữ liệu cho Scene 08. Bộ dữ liệu hiện hành được chọn từ `assets/scene08_between/candidate01_cat21739_dog28144/`, giữ nguyên xác suất/pixel và provenance Kaggle của ứng viên; manifest hiện hành ghi vai trò cặp đã chọn. Đọc 101 mẫu lambda tăng từ 0 đến 1, bước 0.01, mỗi mẫu có đủ hai vector 10 lớp. Thứ tự chuẩn: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck; Cat index 3, Dog index 5. `predictions.csv`, `manifest.json` và `summary.json` dùng để đối chiếu/provenance, không thay dữ liệu chính bằng bảng số viết tay. Thiếu hoặc sai dữ liệu phải báo lỗi; không fallback sang xác suất giả định.
- Hai mô hình CIFAR-10 cùng `preact_resnet18` (PreAct ResNet-18), seed 0, 200 epochs, checkpoint `final` sau epoch 200. ERM alpha=0, Mixup alpha=1; các thiết lập batch size, optimizer và lịch learning rate khớp nhau theo manifest. Việc render chỉ đọc JSON/PNG bằng CPU; không load checkpoint, chạy inference, train lại hoặc yêu cầu PyTorch/GPU.
- Hai ảnh RGB uint8 32×32 là mẫu training Cat index 21739 và Dog index 28144 (chỉ số toàn tập train, đếm từ 0), cùng thuộc `data_batch_3`; bản export `images/cat.png` và `images/dog.png` trong bộ dữ liệu hiện hành được giữ nguyên làm nguồn provenance. Sau khi đối chiếu pixel SHA-256 và artifact checksum của export với manifest, Scene 08 đọc asset runtime dùng chung `assets/cifar10/train_cat_0.png` và `assets/cifar10/train_dog_0.png`, bắt buộc khớp pixel/checksum nguồn. Không sửa pixel, xác suất hay bộ kết quả khảo sát gốc. Inference đã trộn tensor float32 trước Normalize, không lượng tử hóa uint8; ảnh hiển thị dùng đúng hai mảng RGB gốc và cùng lambda, chỉ `np.rint` khi chuyển thành RGB uint8 để hiển thị.
- Hai biểu đồ có đủ 10 cột, thứ tự cố định và cùng trục xác suất 0–1. Giữ toàn bộ xác suất đã xuất, kể cả các giá trị rất nhỏ ở tám lớp còn lại; không gán chúng bằng 0, chuẩn hóa lại, smoothing hoặc calibration. Tại các mốc đo dùng chính xác vector JSON; giữa hai mốc chỉ nội suy tuyến tính từng xác suất để chuyển động liên tục. Dưới mỗi chart dùng một nhãn cố định “Trained model predictions”, giữ nguyên vị trí và cỡ chữ, không đổi nhãn theo lambda. Phân biệt kết quả inference tại mốc đo, nội suy phục vụ hiển thị và soft-label target trong tài liệu mô tả.
- Tính predicted class bằng argmax của vector hiện tại, tự động đánh dấu cột/nhãn thắng. Cat/Dog giữ màu lớp; lớp khác chỉ được nhấn nếu dữ liệu thực sự có argmax ở lớp đó, không cố định Frog. Tại lời “even predicting a class”, dừng ở lambda 0.43 và highlight Deer của ERM với xác suất 0.999223; Mixup dự đoán Dog tại cùng đầu vào. “Unrelated Class” nghĩa là argmax nằm ngoài hai lớp nguồn Cat/Dog, không phải lỗi hard-label được xác định cho ảnh nội suy chưa có nhãn thật.
- Quan sát: cả bốn đầu mút được phân loại đúng. Khi lambda tăng, ERM đổi Dog→Deer giữa 0.11–0.12 rồi Deer→Cat giữa 0.63–0.64; Mixup đổi Dog→Cat giữa 0.46–0.47 (đảo hướng khi phát Cat→Dog). ERM có Deer argmax tại 52/101 mốc, từ lambda 0.12 đến 0.63; Prediction Miss Rate là 51.4851%, còn Mixup 0/101 = 0%. Các biên nêu ở đây là mốc đo, không phải ước lượng ranh giới liên tục. Prediction Total Variation theo định nghĩa L1 của export là $\sum_{k=0}^{99}\|p_{k+1}-p_k\|_1$: ERM 3.899692565, Mixup 2.495391157; TV-distance path length bằng một nửa các số này.
- Bước lambda 0.01 có độ thay đổi L1 lớn nhất: ERM 0.625851773 tại 0.63–0.64, Mixup 0.100295596 tại 0.48–0.49. Chọn đoạn replay chung 0.64↔0.63 từ cực đại cục bộ ERM để so sánh cùng thay đổi đầu vào: L1 của ERM 0.625851773, Mixup 0.031286733. Phân biệt bước thay đổi cục bộ này với PTV toàn đường; kết luận chỉ áp dụng cho cặp và lưới đo được chọn, không khẳng định Mixup luôn ổn định hơn ở mọi đầu vào.
- Nguồn ngắn: “Source: Our CIFAR-10 reproduction — selected interpolation example.” tại y=-2.91, font 12. Dòng metadata từ manifest: “PreAct ResNet-18 · α: ERM 0 / Mixup 1 · final, epoch 200” tại y=-3.10, font 11; seed 0 được lưu trong provenance. Phần phân biệt 101 mốc đo với nội suy hiển thị được giải thích trong tài liệu mô tả; nhãn dưới chart giữ cố định “Trained model predictions”. Các dòng nguồn, thông tin phạm vi và phụ đề ở các hàng riêng.

### Layout

- Chia đôi màn hình thành hai panel có vị trí tương ứng: tên phương pháp ở trên, network nhỏ và ảnh ở giữa, biểu đồ 10 cột bên dưới ảnh. Thanh lambda nằm trên đường phân cách hoặc ngay trên hai panel; chỉ một giá trị dùng chung.
- Giữ các trục và cột cố định, chỉ cập nhật chiều cao cột. Hai ảnh phải đồng kích thước và cùng dữ liệu, không để chuyển động khác nhau làm sai phép so sánh.
- Giữ nguồn và metadata ngắn gọn phía trên vùng phụ đề; phụ đề hiện hành có tâm y=-3.43. Chú thích phạm vi và PTV nằm ở vùng riêng, không che bar, class labels, argmax hoặc nguồn. Giữ các nhãn phương pháp và frame nối hiện tại.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| Mở scene → “As we move” (10.215916s) | Giữ bố cục hai network, ảnh, slider lambda=1 và cùng kiến trúc. Hiện chart inference thật, nguồn, metadata và chú thích mốc đo/nội suy hiển thị. Beat “Consider two neural networks” bắt đầu 3.840916s. |
| “As we move” → “even predicting a class” (16.954541s) | Quét Cat→Dog đến lambda 0.43 theo dữ liệu; hai ảnh và đủ 10 cột cập nhật đồng bộ, đi qua bước ERM Cat→Deer ở 0.64–0.63. Dừng tại mốc đo 0.43 để highlight argmax thực tế; không ép hiện tượng ở lambda 0.5. |
| “even predicting a class” → “In contrast” (20.250000s) | Giữ kết quả đo, highlight Deer của ERM (p≈0.9992), nhãn chart “Unrelated Class” và trạng thái “Unrelated prediction: Deer”; Mixup vẫn dự đoán Dog tại cùng lambda. Chỉ nhấn lớp thắng từ dữ liệu, không dựng cột Frog. |
| “In contrast” → “As a result” (29.295458s) | Tiếp tục quét đến lambda=0, đi qua vùng đổi argmax ERM Deer→Dog ở 0.12–0.11. Mixup chỉ có Cat/Dog argmax trên đường nội suy, ghi “Cat/Dog throughout this path”; không ép xác suất bằng soft target. Sau beat “more smoothly” (26.931833s), trở về 0.64 cho replay; nhãn mô tả phân biệt độ thay đổi cục bộ với PTV. |
| “As a result” → “In other words” (36.931833s) | Phát lại đoạn chung 0.64↔0.63 với Δlambda=0.01; so sánh cùng bước đầu vào và highlight argmax theo dữ liệu của từng mô hình. Nhãn “Local ΔL1” lấy từ hai vector đo: ERM≈0.6259 / Mixup≈0.0313. Không hiển thị các số này như tổng biến thiên toàn đường. |
| “In other words” → kết thúc 45s | Hiện “Smoother transitions on this pair”, PTV (L1) toàn đường ERM≈3.8997 / Mixup≈2.4954 và “Selected Cat–Dog pair; no dataset-wide conclusion”. PMR ngoài Cat/Dog ERM 52/101 / Mixup 0/101 được ghi trong dữ liệu và phần phân tích; các nhãn trước đó đã minh họa unrelated argmax. Giữ chart đến beat “more consistently” (43.556833s), rồi fade ảnh/network/chart và các chú thích bổ sung. Giữ nhãn ERM/Mixup ở vị trí frame cuối hiện hành cho Scene 09. |

### Timing

- Timeline video phân bổ: **06:07–06:52**; tổng **45s**. Các mốc tương đối cũ là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Giữ nguyên narration ở trên, WAV 44.832s, subtitle và `word_timing.json` đang hoạt động của Scene08 (nguồn `edge-tts-WordBoundary`, voice AndrewMultilingual, rate +10%); không tạo lại hoặc sửa audio/alignment. Cache hiện hành: `assets/voiceover_en/scene08/f120b410b307bf20f701d0d42fd2effa153323bf129c3a2127ddb9e37a03b6dd/`.
- Giữ nguyên các biên nominal `(0, 4, 9, 12.2, 17.8, 22, 29.2, 32, 39, 44, 45)`; ánh xạ sang word onsets hiện hành `(0, 3.840916, 10.215916, 11.863625, 16.954541, 20.25, 26.931833, 29.295458, 36.931833, 43.556833, 45)`. Không đổi `scripts/english_timeline.json`, độ dài scene hoặc các mốc của scene khác; chỉ đổi nội dung/đích lambda trong các beat.

### Transition

Không có câu chuyển tiếp riêng. Giữ nguyên frame mở và frame nối hiện hành; cuối scene fade biểu đồ, ảnh/network và các chú thích inference bổ sung, giữ hai nhãn ERM/Mixup tại x=±3.45, y=2 cùng chrome/source hiện có. Scene 09 vẫn là phần generalization, mở bằng câu hỏi về ý nghĩa của tính ổn định; không sửa Scene 07, Scene 09 hoặc Scene 10 để triển khai thay đổi này.

---

## Scene 09 — 4.3. Từ Regularization đến Generalization

**Mốc video:** 07:05.467–07:43.8 · **Thời lượng:** 33 giây (mốc script, chưa gồm giữ hình cuối); **Video phân bổ:** 38.333333s

### Objective

Kết nối regularization với giảm ghi nhớ/overfitting và khả năng generalization qua đồ thị toy và phép đo CIFAR-10 ở một seed; phân biệt việc thay đổi dữ liệu với hình phạt L1/L2 trên trọng số; nhắc giới hạn underfitting khi nội suy quá mạnh.

### Narration

What does this more stable prediction behavior mean for generalization?

By encouraging simpler, more stable relationships between samples, Mixup can reduce memorization, limit overfitting, and improve generalization.

Unlike L1 or L2 regularization, Mixup does not directly add a penalty to the model's weights.

Instead, it regularizes the model by changing the data and labels used during training.

However, if the mixing is too strong, the model may struggle to learn important features, leading to underfitting.

*Transition:*

This gives us an intuition for why Mixup works. But do these benefits show up in experiments?

### Visual elements

- Hai đồ thị 2D cùng bộ training/test points, cùng giới hạn trục, decision boundary ERM phức tạp và Mixup đơn giản hơn trong ví dụ. Training points ký hiệu đặc, test points viền rỗng; các lỗi test có dấu X nhỏ.
- Biểu đồ cột **thực nghiệm** từ `Source/results/scene09_generalization/generalization_gap.json`, do notebook `evaluate_generalization_gap.ipynb` đo trên toàn bộ 50.000 ảnh train và 10.000 ảnh test gốc, không augmentation/Mixup. Dùng đúng hai final checkpoint của Scene 08: CIFAR-10, PreAct ResNet-18, seed 0, epoch 200, ERM α=0 / Mixup α=1. ERM: Training Error **0.000%** (0/50.000 lỗi), Test Error **5.570%** (557/10.000 lỗi), Generalization Gap **5.570 pp**. Mixup: Training Error **0.024%** (12/50.000 lỗi), Test Error **4.150%** (415/10.000 lỗi), Generalization Gap **4.126 pp**. Giữ độ chính xác gốc để dựng cột, chỉ làm tròn nhãn. Chung trục tung 0–6%; không phóng đại cột train rất nhỏ, không dùng `train_mixed_acc` hoặc best checkpoint. Ghi rõ cấu hình, “one seed only” và Gap = Test Error − Training Error; kết quả một seed không chứng minh Mixup luôn tốt hơn. JSON và provenance được đóng gói nguyên byte trong `assets/results/scene09_generalization/` để render độc lập với Source.
- Hai thẻ công thức: L1/L2 $J(\theta)=R_{\mathrm{emp}}(\theta)+\gamma\Omega(\theta)$, với $\Omega=\|\theta\|_1$ hoặc $\|\theta\|_2^2$ trên trọng số được regularize; Mixup $R_{\mathrm{mix}}(\theta)=\mathbb{E}[\ell(f_\theta(\tilde x),\tilde y)]$ (kỳ vọng theo cặp mẫu và lambda). Highlight penalty đối lập với cặp dữ liệu–nhãn. $\gamma$ là hệ số phạt, không trùng ký hiệu lambda của Mixup.
- Hình minh họa underfitting: một ranh giới quá đơn giản bỏ sót cả một số điểm huấn luyện, hoặc đồ thị dự đoán bị làm phẳng quá mức; từ khóa “Underfitting”.

### Layout

- Giữ hai panel như Scene 08. Ở lượt đầu, hai scatter plot nằm cạnh nhau, chú giải test/training chung và nhãn “Toy example”. Sau khi test points được kiểm tra, fade toàn bộ scatter/chú thích toy và hiện biểu đồ CIFAR-10 với cấu hình riêng. Không biến các điểm toy thành cột thực nghiệm vì hai phần dùng dữ liệu khác nhau.
- Chuyển sang hai thẻ so sánh L1/L2 và Mixup; chỉ giữ công thức ngắn và thành phần được highlight. Lượt cuối một đồ thị underfit lớn ở giữa, giảm chữ phụ để giữ tốc độ.
- Hạ nội dung vào giữa tiêu đề scene và phụ đề: headline y=2.55, chú giải y=2.0, tên phương pháp y=1.38. Scatter thu còn 5.3×2.65, underfit 7.8×2.4, trục biểu đồ cột cao 2.3; giữ cỡ chữ và giãn các dòng thống kê, gap và ghi chú. Hạ toàn bộ hai thẻ công thức 0.6, tăng khoảng cách hai dòng chú thích. Khung nối Scene 10 dùng hai ô y=0 và câu hỏi y=-1.25; phụ đề giữ y=-3.43.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–6s | Vẽ hai boundary và cùng bộ điểm huấn luyện, highlight những điểm được phân loại đúng ở cả hai ví dụ. |
| 6–13s | Thêm cùng một bộ test points vào hai panel toy; đánh dấu điểm sai 3/12 bên ERM, 1/12 bên Mixup. Tại beat “limit overfitting” (nominal 10.5s), fade scatter và nhãn toy; hiện bốn cột Training Error/Test Error từ inference CIFAR-10, cùng cấu hình một seed. Dấu ngoặc và nhãn gap dùng chênh lệch test−train: 5.570 pp / 4.126 pp. |
| 13–23s | Fade scatter/chart. Chia đôi thẻ: L1/L2 hiện risk và penalty; Mixup hiện cặp $(\tilde{x},\tilde{y})$ đi vào loss, highlight rằng phần thay đổi là dữ liệu/target. |
| 23–30s | Giữ thẻ Mixup, chuyển sang ranh giới quá đơn giản, đánh dấu một số training points bị phân loại sai. Hiện “Underfitting” và ghi “Too strong interpolation (possible)”. |
| 30–33s | Fade hình underfit khi đọc câu hỏi chuyển tiếp; giữ tên ERM/Mixup và màu phương pháp để chuẩn bị biểu đồ test error thực nghiệm. |

### Timing

- Timeline video phân bổ: **07:05.467–07:43.8**; tổng **38.333333s**. Các mốc tương đối là storyboard; hiệu ứng dùng word timing tiếng Anh và phân bổ video.
- Từ cuối “experiments?” kết thúc tại **37.784082s** trong audio hiện hành. Giữ nguyên câu hỏi và legend ERM/Mixup thêm **0.5s**, rồi kết thúc scene tại **38.333333s** sau khi làm tròn lên lưới frame chung 15/30fps. Toàn bộ WAV **38.136s** được giữ nguyên; không render lại scene hoặc video trong lần sửa này.
- Giữ phân bổ video trong `scripts/english_timeline.json`; đồng bộ từng beat và hiệu ứng bằng timestamp từ/cụm từ trong audio tiếng Anh cuối cùng, giữ nguyên thời lượng các scene không liên quan; Scene 10 và phần mở rộng Scene 06 theo audio đã đo, không cắt hay đổi tốc độ lời đọc.

### Transition

Giữ câu hỏi cuối gốc và narration/audio/timestamp hiện hành. Biến hình dạng hai cột test thành hai ô legend ERM/Mixup, xóa toàn bộ số liệu, trục và nhãn cấu hình trước Scene 10. Phân biệt rõ phép đo final checkpoint ở seed 0 trong Scene 09 với thống kê ba seed và quy tắc chọn metric của Scene 10; không dùng lẫn hai bộ số liệu.

---

# PHẦN 5 — EXPERIMENTAL RESULTS AND CONCLUSION

## Scene 10 — 5.1. CIFAR-10 and CIFAR-100 Classification

**Mốc video:** 07:47.4–08:35.4 · **Thời lượng:** 49 giây (mốc script); **Video phân bổ:** 48s. Voiceover cuối cùng **47.328s** giữ nguyên; từ “paper.” kết thúc ở **46.988624s**, giữ frame kết quả thêm **1.0s** rồi cắt thẳng sang Scene 11, làm tròn lên lưới frame dùng chung 15/30fps. Bỏ handoff fade/header ở cuối.

### Objective

Cung cấp bằng chứng từ kết quả tái lập thực tế của nhóm trên CIFAR-10 và CIFAR-100 với PreAct ResNet-18 và WideResNet-28-10. Trong cả bốn thiết lập đã khảo sát, Mixup đạt mean best test error thấp hơn ERM. Các giá trị khác paper nhưng tái hiện xu hướng cải thiện chung; không suy rộng thành luôn tốt hơn hoặc có ý nghĩa thống kê.

### Narration

To see whether Mixup improves generalization in practice, we reproduced the experiments on CIFAR-10 and CIFAR-100 using two neural network architectures: PreAct ResNet-18 and WideResNet.

Each model was trained for two hundred epochs, and we averaged the best test errors across three runs.

On CIFAR-10, Mixup reduced the average best test error from 5.34 to 4.25 percent with PreAct ResNet-18, and from 4.64 to 3.32 percent with WideResNet.

We observed similar improvements on CIFAR-100.

Across all four experimental settings, Mixup consistently achieved a lower test error than ERM.

Although the exact numbers differ, our experiments reproduce the same overall trend reported in the original paper.

### Visual elements

- Nguồn số liệu duy nhất cho mọi giá trị, cột, error bar và phần tổng hợp: `Source/results/exp 3.2/3.2/comparison.csv`. Đường dẫn thực tế có thêm thư mục con `3.2`. Loader `mixup_visuals/experiment_results.py` chỉ giữ các trường reproduction và protocol, không đưa `paper_err` hoặc các cột so sánh paper vào dữ liệu đồ họa. Provenance và SHA256 lưu tại `reports/scene10_data_provenance.json`.
- Dùng nguyên `mean_err` và `sample_std_err` có độ chính xác đầy đủ để tính hình học; chỉ nhãn trên màn hình làm tròn hai chữ số thập phân. Hai phương pháp dùng màu hiện hành từ `theme.py`: ERM `#A0A0AB`, Mixup `#36C7F4`, thống nhất với code Scene 07–09 và Scene 11.
- Headline “Experimental Results”; giới thiệu CIFAR-10/CIFAR-100 bằng ảnh thật đã có: Cat/Dog và Orange/Spider. Giữ provenance/checksum từ manifest hiện hành và ghi nguồn dataset cùng ảnh. Hai architecture labels: “PreAct ResNet-18”, “WideResNet-28-10”. Settings ngắn: “200 epochs”, “3 random seeds”, “Mixup α = 1”.
- Protocol kiểm tra từ CSV: 200 epochs, batch size 128, seeds 0/1/2, weight decay 0.0001, Mixup alpha 1; metric mean best test error qua 3 runs. Không huấn luyện lại, không thêm thực nghiệm.
- Grouped bar charts tự dựng bằng Manim, chỉ hai architecture theo cùng thứ tự. Trục tung “Mean best test error (%)”, baseline 0; CIFAR-10 dùng 0–7%, CIFAR-100 dùng 0–30%. Error bars tinh tế, đúng ±1 sample SD, không phóng đại để dễ nhìn. Legend ERM/Mixup, “Lower is better”, “Mean ± SD across 3 seeds”. Nguồn hiển thị cùng biểu đồ: “Source: Our reproduction of Zhang et al. (ICLR 2018), Sec. 3.2”.

| Dataset | Architecture | ERM mean ± sample SD (%) | Mixup mean ± sample SD (%) |
|---|---|---:|---:|
| CIFAR-10 | PreAct ResNet-18 | 5.343333333333334 ± 0.14153915830375102 | 4.246666666666665 ± 0.18502252115170414 |
| CIFAR-10 | WideResNet-28-10 | 4.640000000000003 ± 0.13076696830621823 | 3.3233333333333337 ± 0.09073771725877507 |
| CIFAR-100 | PreAct ResNet-18 | 24.386666666666667 ± 0.24946609656090352 | 21.723333333333336 ± 0.13868429375143296 |
| CIFAR-100 | WideResNet-28-10 | 22.236666666666668 ± 0.07094598884597295 | 18.62 ± 0.0435889894354058 |

- Tổng hợp 2 × 2 theo dataset và architecture, các cặp màu ERM → Mixup: 5.34% → 4.25%; 4.64% → 3.32%; 24.39% → 21.72%; 22.24% → 18.62%. Thông điệp “Lower test error in all four settings”. Không có số liệu paper, DenseNet, phần trăm giảm tương đối, hoặc tuyên bố “Statistically significant”, “Guaranteed improvement”, “Always better”.

### Layout

- Dùng nguyên nền, font, palette, header trái trên, headline y=2.98 và phụ đề từng từ của `NarratedScene` (y=-3.43). Không tạo design system mới.
- Giới thiệu hai dataset cân đối trái/phải; architecture và settings hiện theo lời đọc. Sau đó thu gọn settings phía trên chart; legend đi cùng phần chart và summary. Cuối scene giữ nguyên vị trí mọi thành phần, cắt trực tiếp sang Scene 11.
- Chart lớn ở vùng nội dung chính; chiều rộng cột, baseline, vị trí hai nhóm và nhãn architecture giữ nguyên khi đổi dataset. Nhãn có thể ngắt dòng; giá trị nằm trên error bars. Notes y=-2.60, nguồn y=-2.95, tách khỏi phụ đề.
- Summary dùng bốn thẻ gọn: hàng trên CIFAR-10, hàng dưới CIFAR-100; mỗi thẻ chứa dataset, architecture, cặp ERM → Mixup. Message y=-2.20, nguồn giữ nguyên đến khi các kết quả biến mất.

### Animation sequence

Các số beat trong code là định danh, không phải timestamp. Mỗi mốc lấy từ word alignment của chính audio tiếng Anh cuối cùng; `play_speech` chạy animation bằng giây thực, không giãn toàn scene.

| Cue lời đọc | Hình ảnh và chuyển động |
|---|---|
| “To see whether Mixup improves generalization in practice…” | Tái tạo đúng frame cuối của code Scene 09: headline, câu hỏi và hai thẻ ERM/Mixup. Chuyển thành “Experimental Results”, đưa thẻ phương pháp thành legend chung. |
| “CIFAR-10 and CIFAR-100” | Hiện lần lượt hai dataset và các ảnh mẫu đã có, cùng nguồn dataset. |
| “PreAct ResNet-18 and WideResNet” | Hiện lần lượt hai tên architecture, không mô phỏng layer chi tiết. |
| “two hundred epochs … three runs” | Hiện 200 epochs và alpha, rồi 3 random seeds. |
| “On CIFAR-10” (lần 2 của cụm này trong toàn narration) | Thu gọn settings; hiện axes, nhãn, legend và nguồn. Grow đồng thời bốn cột từ baseline 0, rồi hiện error bars và giá trị. Lần 1 nằm trong câu giới thiệu “experiments on CIFAR-10”, không dùng để mở chart. |
| “5.34 … 4.25” | Làm mờ nhóm WideResNet; pulse từng giá trị của PreAct đúng onset đọc số. |
| “and from 4.64 … 3.32 … with WideResNet” | Đổi sự chú ý sang WideResNet; pulse từng số đúng onset; khôi phục cả hai nhóm ở cuối câu. |
| “We observed similar improvements…” | Fade toàn bộ chart và title cũ trước khi hiện trục CIFAR-100 0–30%, sau đó mới grow cột và hiện SD/giá trị; giữ cùng layout. Không morph chiều cao giữa hai thang đo. |
| “Across all four experimental settings…” | Giữ chart CIFAR-100 vào đầu câu tổng hợp để có thêm thời gian đọc bốn số không được đọc thành tiếng. |
| “Mixup consistently … lower test error” | Chuyển sang summary bốn kết quả đã xem; hiện thông điệp và highlight đồng thời bốn giá trị Mixup. |
| “Although the exact numbers differ … same overall trend” | Giữ bốn kết quả, pulse thông điệp về xu hướng chung và giữ nguồn paper/reproduction; không thêm số paper. |
| Sau khi đọc xong “paper.” | Giữ nguyên frame cuối với bốn kết quả, tên architecture, message, nguồn, title, header và legend trong 1.0s rồi cắt thẳng sang Scene 11. Không fade nội dung hoặc đổi header ở Scene 10. |

### Timing

- Giữ nguyên voiceover, word alignment và subtitle Scene 10, voice `en-US-AndrewMultilingualNeural`, language `en-US`, rate chung `+10%`, pitch `+0Hz`, volume `+0%`. Không tạo lại cache, đổi cấu hình chung hoặc tốc độ audio hậu kỳ.
- Audio cuối cùng đo từ WAV: **47.328s**. Mốc kết thúc từ “paper.” theo WordBoundary là **46.988624s**. Tăng thời gian giữ frame kết quả thêm **0.5s**, từ **0.5s** lên **1.0s** sau mốc này rồi cắt sang Scene 11; phân bổ **48s** là ranh giới frame 15/30fps đầu tiên sau mốc yêu cầu **47.988624s**. Audio vẫn nằm trọn trong scene. Tổng video **602.266667s (10:02.267)**; chỉ offset tuyệt đối Scene 11–13 dịch **+0.466667s** do làm tròn theo frame, mọi thời lượng khác giữ nguyên. Cache `scene10/e771614fcf7fd53b74d3a8c62de072838b08774de4955d25785bceec9f25d4c3/` giữ nguyên. Không render lại scene hoặc video trong cập nhật này.
- Chạy kiểm tra dữ liệu/hình học, word/subtitle checksum và mô phỏng lịch animation bằng `construct()` với clock/animation mock, không gọi `render()`, không preview/still. Kiểm tra timeline tổng và offset nối scene. Chưa xác nhận bằng nghe hoặc xem video.

### Transition

- Incoming: tái tạo đúng code frame cuối Scene 09 (hai thẻ tại x=±1.9,y=0, headline y=2.55, câu hỏi y=-1.25); không dùng lại toy counts hay toy percentages. Giữ màu phương pháp từ theme hiện hành.
- Outgoing: đọc xong “paper.”, giữ nguyên toàn bộ kết quả và nguồn thêm 1.0s rồi cắt thẳng sang Scene 11. Bỏ fade, đổi header và di chuyển legend cuối Scene 10. Scene 11 mở bằng header/legend riêng đang có; không tái tạo summary của Scene 10 ở Scene 11. Không thay narration hoặc code Scene 09/11/12, không thêm narration chuyển cảnh.
- Đã đối chiếu các đối tượng và tọa độ trong code lân cận; frame video hiện hành và chất lượng chuyển cảnh cần người dùng render/preview riêng để kiểm tra trực quan.

---

## Scene 11 — 5.2. Prediction Miss Rate and Gradient Norm

**Mốc video:** 08:35.4–08:59.4 · **Thời lượng:** 24.2 giây (mốc script); **Video phân bổ:** 24s; WAV 23.472s giữ nguyên.

### Objective

Show both graphs in Figure 2 together from the opening, then guide attention through the miss-rate comparison, input-loss-gradient comparison and joint conclusion. Read only the relative reductions; let the graphs carry the individual values. The comparison is evaluated on interpolated training pairs at lambda 0.50; it is not ordinary test error or a claim about test accuracy.

### Narration

On CIFAR-10, these experiments compare ERM and Mixup between training samples.

At lambda equals 0.5, predictions outside the two source classes are approximately 63 percent less frequent.

The loss gradient norm also decreases by approximately 78 percent.

Together, these results support more stable behavior between training samples.

### Visual elements

- Headline: “Empirical Evidence on CIFAR-10”. Both complete charts, their short definitions, a shared legend and the paper source enter together in one 0.6s fade. Remove the long setup and interpolation formula.
- Retain all 84 verified vector points in assets/results/figure2_paper/figure2_curves.csv and their provenance in metadata.json. Each of the four published paths has 20 straight segments and 21 vertices. No curve fitting, smoothing, forced symmetry, synthetic values, checkpoint inference, or paper screenshots.
- Source: local Paper/1710.09412v2.pdf, page 4, Figure 2(a)/(b) and Section 2. Extraction by tools/extract_figure2.py, identifying the original same-color legend labels and calibrating against all five x ticks and six y ticks in each panel. Values approximate published vector graphics; they are not the authors' raw numerical measurements.
- “Prediction Miss Rate”: original y domain 0–50%, lambda 0–1 with quarter ticks. Compact definition: “Miss = Prediction outside the two source classes”. Do not repeat Cat/Dog interpolation or show a fictional observed Frog prediction.
- “Loss Gradient Norm”: original y domain 0–0.5, matching lambda ticks. Display $\|\nabla_x\ell\|$ and “Sensitivity of loss to input changes”. This gradient is with respect to input, not model parameters.
- Fix each graph's dashed reference, two curve markers and lambda readout directly at lambda 0.50 before reveal. Evaluate markers by linear interpolation of the original vector segments, then use axes.c2p. Do not sweep or return markers, including the previous 0.4–0.6 gradient probe.
- At lambda 0.50, CSV-derived miss rates are approximately 16.515996% and 6.039999%; the relative reduction is 63.429401%. Display “ERM ≈ 16.5%”, “Mixup ≈ 6.0%” and “≈ 63% lower miss rate”. Read 63%, not 64%; compute from the original precision before rounding.
- At the same lambda, gradient norms are approximately 0.176752901 and 0.038286712; the relative reduction is 78.338850%. Display “ERM ≈ 0.177”, “Mixup ≈ 0.038” and “≈ 78% lower gradient norm”. Keep the lambda readout, but omit the separate absolute-reduction/detail rows for both panels.
- Citation: “Zhang et al., ICLR 2018, Fig. 2”. Approximation note: “Approx. digitized from Fig. 2”. Both stay visible alongside all empirical results, in a source row above the separate progressive subtitle region.
- Use the shared semantic `MIXUP_COLOR` (#36C7F4) for Mixup curves, markers, legend items, values/leaders, reductions, takeaway and Mixup-specific highlights. Keep background #121417, ERM #A0A0AB, neutral highlight #F3CD79, main text #F1F3F5, secondary #9298A3 and axes/grid #30343C. Focus transitions lower only the inactive curves' opacity to 0.55; titles, axes, definitions, values and results remain readable at their normal opacity. Restore both sets of curves for the conclusion.
- Smaller typography is local to Scene 11: header/legend 16, headline 24, compact definitions 16, panel titles 21, ticks 14, units 13/18, lambda text 18, value callouts 15, reductions 18, takeaway/subtitles 17 and source 12/11. There is no outgoing Cat/Dog frame. Keep the global theme unchanged.
- Keep the interpretation local to sampled intermediate points. Mixup's gradient is not smaller at every extracted endpoint; neither chart establishes universal robustness, perfect predictions or guaranteed generalization.

### Layout

- Keep the inherited section-header content and placement with smaller local type. Move its legend into the top row during entry; separate headline (y=2.89), definitions (1.99) and chart titles (1.53) into distinct rows.
- Construct compact miss-rate and gradient panels at x=-3.35/+3.35 from the opening. Each x axis is 5.35 units long, both graph heights are 2.5 units, and the baselines align. Preserve both original y scales. No fullscreen chart, resizing, translation or later chart construction is needed.
- Keep the probe geometry at lambda 0.50 throughout the scene. Do not use a probe updater to animate a scan. The annotations appear during analysis while the graph geometry stays fixed.
- Keep both graphs and every revealed quantitative result through the final spoken word. Summary: “More stable behavior between training samples”. Separate the lower rows: lambda axis label y=-1.84, reduction -2.20, takeaway -2.85, source -3.16 and subtitles -3.53. The source and approximation note do not share the subtitle region.

### Animation sequence

The final WAV's genuine WordBoundary alignment supplies the actual spoken onsets in `scripts/english_sync_11.json`. Each visual effect follows its matching phrase in the existing 23.472s recording; no fixed storyboard windows override speech timing. The video lasts 24s, keeping both charts and the conclusion for a requested 0.5s after the WAV, rounded up to the shared 15/30fps grid. Beat IDs in code are not seconds.

| Measured onset | Narration cue | Animation |
|---|---|---|
| 0.079541s | “On CIFAR-10” | Fade in both complete charts, short definitions, headline and source together in 0.6s. |
| 6.022708s | “At lambda equals 0.5” | Dim the right curves to 55% opacity and reveal the left guide and markers directly at 0.50. |
| 8.659083s | “predictions outside the two source classes” | Reveal both left midpoint values and the difference arrow. |
| 10.943166s | “approximately 63 percent” | Reveal and emphasize the data-derived relative miss-rate reduction. |
| 14.284083s | “The loss gradient norm” | Transfer focus in about 0.3s: restore right curves, dim left curves, reveal the right guide/markers and values at the same lambda. Keep every left result. |
| 16.795458s | “approximately 78 percent” | Reveal and emphasize the relative gradient-norm reduction. |
| 18.852291s | “Together, these results support” | Restore both sets of curves while retaining both quantitative results. |
| 20.738625s | “more stable behavior” | Show takeaway while retaining both charts, comparisons and source. |
| 23.472000s | After the complete measured WAV | Freeze both charts, results, source and takeaway for 0.5s, then cut directly to Scene 12 at the shared frame boundary of 24s. No fade or Cat/Dog handoff. |

### Timing

- Reuse the existing 47-word recording, measured at **23.472s**, with Edge TTS voice en-US-AndrewMultilingualNeural, language en-US, common rate +10%, pitch +0Hz and volume +0%. No new speech request, trimming, private scene rate or postproduction speed change is needed.
- Reuse its WAV/MP3, genuine WordBoundary events, signed word alignment, SRT/VTT, cues and manifest under `assets/voiceover_en/scene11/ca3159524aed1f8bfb2c333f877d81904aecb895fd5ae4f669b92216486b1250/`. Keep historical caches. The signed cache and `reports/scene11_dual_chart_proposal/data_and_timing.json` record the measured duration, audio checksum and active cache path.
- Allocate **24s**: the complete WAV ends at 23.472s, then the final evidence frame stays visible for the requested **0.5s**, rounded up to the next shared frame boundary. Remove the former 23.6–24.2s Cat/Dog handoff entirely.
- Scene 12 begins at **08:59.4**, following Scene 11's held charts. Combined with Scene 12's new ending, Scene 13 begins at **09:30.067** and runs for **32.2s**, ending immediately when progress reaches 100%. Total active sequence: **602.267s (10:02.267)**. Original narration, audio and local subtitles remain unchanged.
- Complete curves appear together during the opening 0.6s fade and remain through the conclusion. Each effect uses a local measured phrase onset from the final English alignment.
- `tools/prepare_scene11.py` refreshes this scene's sync manifest, audio-aligned allocation and timing summary from the signed cache without rendering or synthesizing.

### Transition

Incoming: cut directly from Scene 10's held summary to Scene 11's own 20-point header and 19-point legend at y=2.75. During the existing 0.6s entry, transform them into Scene 11's local 16-point header/legend, moving the legend to y=3.5, while both compact charts fade in together. Preserve the semantic Mixup color. Outgoing: keep both graphs, quantitative results, source and takeaway intact through the complete WAV, freeze that final frame for 0.5s, then cut directly to Scene 12. Do not fade the evidence or create Cat/Dog cards at the end of Scene 11. Scene 12 independently opens with its own existing cards.

### Verification

Use source-vector equality, checksum/provenance, midpoint arithmetic, simultaneous-entry and fixed-midpoint checks, measured relative-reduction onset checks, simulated animation clocks at 15/30 fps and byte-preservation checks for unrelated assets. Verify that both graphs and results remain visible through the frozen final hold and that no outgoing fade or Cat/Dog handoff runs. Do not call Scene.render, generate still frames or claim visual/listening review. Historical dual-chart baseline and report: `reports/scene11_dual_chart_proposal/`; final-hold update checks: `.tmp_scene11_12_final_hold_checks/` at repository root.

---

## Scene 12 — 5.2. Memorization of Corrupted Labels

**Mốc video:** 08:59.4–09:30.067 · **Thời lượng:** 34 giây (mốc script); **Video phân bổ:** 30.666667s; WAV giữ nguyên 30.120s

### Objective

Cung cấp bằng chứng từ thực nghiệm tái lập của nhóm ở mức 80% label corruption: ERM khớp với nhãn nhiễu nhưng có final test error cao; Mixup ít khớp các nhãn này hơn và có final test error thấp hơn. Phân biệt memorization và generalization, không suy rộng thành Mixup tự sửa nhãn hoặc luôn tốt hơn.

### Narration

What happens when the training labels themselves are wrong?

In our experiment, we deliberately corrupted eighty percent of the training labels.

ERM achieved a training error of only 1.04 percent on these incorrect labels, yet its final test error reached 73.71 percent.

Mixup resisted memorizing these incorrect labels, reducing the final test error to 30.51 percent.

Memorizing training labels is not the same as learning patterns that generalize.

### Visual elements

- Headline `Memorization of Corrupted Labels`. Dùng `image_card` và ảnh CIFAR-10 hiện có: Cat giữ nguyên pixel khi nhãn chuyển Cat → Dog, viền/nhãn dùng `ERROR_COLOR` hiện hành, chú thích `Corrupted label`.
- Mở thành lưới 2×5 gồm 10 thẻ Cat/Dog, tái sử dụng sáu training assets (có lặp ảnh), không dùng test assets. Cả 10 nhãn ban đầu đúng; thay đồng thời 8 nhãn, giữ nguyên toàn bộ ảnh. Hiện `80% Label Corruption`, `Illustrative training samples` và `Random relabeling can retain the original class`. Đây là sơ đồ giải thích tỷ lệ danh nghĩa, không phải mười mẫu đo thực tế hoặc tỷ lệ nhãn thực sự sai của dataset.
- Chỉ lấy `noise=80%`, `method=ERM` và `method=mixup (α=32)` từ `Source/results/exp 3.4/3.4/exp34_report.csv`. Parser loại phần tham khảo trong ngoặc đơn trước khi đọc mean và reported dispersion. Không đưa kết quả paper vào đồ họa.
- Hai metrics duy nhất: `Train corrupted` → `Training error on corrupted labels`: ERM **1.04%**, Mixup **88.12%**; `Test last` → `Final test error`: ERM **73.71%**, Mixup **30.51%**. Không dùng `Test best`, `Train real`, training error toàn bộ, mức nhiễu khác hoặc phương pháp khác.
- Experimental settings: `CIFAR-10 · 80% label corruption · 3 seeds`, `Mixup α = 32`. Chart tự dựng từ Manim, không chèn PNG curves. ERM/Mixup dùng màu phương pháp hiện hành từ theme, không mã hóa training error cao/thấp bằng màu good/bad.
- Chú thích training: `Measured against assigned noisy labels`, `Fits most incorrect labels`, `Fits fewer incorrect labels`; không ghi `Lower is better` cho training. Chú thích test: `Clean test data · Lower is better`. Giữ nguyên hai metrics và bốn số đến câu kết luận; chỉ tại câu này chuyển trực tiếp sang card nhấn mạnh final test error.
- Closing card: section label nhỏ `MEMORIZATION OF CORRUPTED LABELS`; tiêu đề đậm `Memorization ≠ Generalization`, ký hiệu ≠ màu cyan Mixup, đường ngang mờ. Dưới `Final Test Error`, ERM trái **73.71%** màu xám, Mixup phải **30.51%** màu cyan, hai thanh cùng thang 0–100%. Count-up dùng `ValueTracker` và các vị trí chữ số cố định, không dịch dấu thập phân hay dấu %. Số **−58.6%** tính từ `(73.71 − 30.51) / 73.71 × 100`, kèm `Relative reduction in test error`; đây là giảm tương đối test error, không phải tăng accuracy hay giảm theo điểm phần trăm. Footer `CIFAR-10 · 80% label corruption · 3 seeds · α = 32`; giữ nguồn reproduction.
- Nguồn đi cùng mọi kết quả: `Source: Our reproduction of Zhang et al. (ICLR 2018), Sec. 3.4`. Nguồn ảnh CIFAR-10 hiện cùng các thẻ ảnh.
- Provenance: CSV có `n_seeds=3`; XLSX không có sheet cấu hình/run metadata; PNG curves thể hiện 200 epochs nhưng không cung cấp dữ liệu theo epoch. Không có run logs, config, notebook exp34 hoặc aggregation code trong thư mục kết quả. `Source/README.md` gợi ý PreAct ResNet-18; chưa xác minh được model/epochs/seed IDs của chính các runs này. Không hiển thị architecture/epochs như thông tin đã xác minh.
- `Source/cifar/data.py` đánh giá `train_corrupted` trên subset được chọn relabel với **nhãn nhiễu đã gán**, không phải nhãn gốc; test loader giữ nhãn sạch. `Source/core/data_utils.py` chọn ngẫu nhiên khoảng 80% và thay đều trên cả 10 lớp, có thể giữ lớp cũ (kỳ vọng khoảng 72% nhãn thực sự khác). Không có mask/log từ run để xác nhận số thực tế; narration theo yêu cầu dùng tỷ lệ danh nghĩa 80%. Không gọi subset này là chính xác 80% ảnh có nhãn khác ban đầu.
- Các ± trong CSV lưu là `reported_dispersion` nhưng không có bằng chứng là sample/population SD, SEM hoặc CI. **Không hiển thị ± hoặc error bars**, không tự gọi chúng là SD. Xem `reports/scene12/data_provenance.json`.

### Layout

- Nền, Arial, headline/header, màu, image card và progressive subtitle y=-3.43 dùng hệ thống hiện hành. Header trái trên `5.2   MEMORIZATION OF CORRUPTED LABELS`; headline dưới header.
- Phase A: sau cut từ hai biểu đồ của Scene 11, Scene 12 tự mở bằng cặp Cat/Dog ở x=±4.05, tâm ảnh y=0.7; đưa Cat về giữa và ẩn Dog, chỉ đổi nhãn. Mở trực tiếp thành lưới 2×5. Thẻ ảnh có cùng kích thước và nhãn đọc được; nguồn và note trên phụ đề.
- Phase B: hai panel bằng nhau ERM trái, Mixup phải. Hai hàng metrics training phía trên, final test phía dưới; tiêu đề metrics ở dải trái riêng. Bốn bars cùng chiều dài tối đa, thang 0–100%, cùng baseline cục bộ và hàng y tương ứng; không nối hai metric khác tập dữ liệu thành một phép đo. Số lớn đặt trên bar, endpoint 0%/100% nhỏ phía dưới. Thanh ERM 1.04% giữ tỷ lệ thật, không đặt chiều dài tối thiểu để phóng đại.
- Phase C chỉ thay bố cục tại câu kết luận: takeaway xuất hiện ở vị trí cũ rồi chuyển lên y=2.53, section label y=3.29; card có hai cột cân đối x=±3, thanh test error y=-0.55. Kết quả giảm tương đối y=-1.58, giải thích y=-2.2, điều kiện y=-2.64, nguồn y=-3.02; giữ riêng dải subtitle y=-3.43. Mọi đối tượng là Manim nguyên bản; không dùng ảnh nền tĩnh hoặc tạo scene thực nghiệm mới.

### Animation sequence

Beat IDs trong code không phải giây. Mỗi onset lấy từ final English WordBoundary bằng `phrase_time`; `play_speech` dùng giây thực.

| Narration cue | Hình ảnh và chuyển động |
|---|---|
| `What happens` | Mở bằng cặp ảnh riêng của Scene 12 sau cut; đưa Cat ra giữa, hiện headline. |
| `training labels themselves are wrong` | Đổi duy nhất nhãn Cat → Dog và viền cảnh báo; hiện `Corrupted label`. |
| `In our experiment` | Mở lưới 10 mẫu với nhãn đúng, có ghi illustrative. |
| `eighty percent` | Đổi đồng thời 8 nhãn, giữ ảnh; hiện tỷ lệ danh nghĩa và note random relabeling. |
| `ERM achieved` | Chuyển trực tiếp sang hai panel; hiện settings và nguồn reproduction. |
| `1.04 percent` | Grow training bar ERM từ baseline, hiện số/annotation. |
| `yet its final test error reached` | Hiện row test và note clean test data. |
| `73.71 percent` | Grow test bar ERM, giữ training 1.04%. |
| `Mixup resisted memorizing` | Grow training bar Mixup 88.12%, giữ rõ đến hết comparison; chú thích fits fewer incorrect labels. |
| `30.51 percent` | Grow test bar Mixup; giữ đồng thời bốn số và hai metrics. |
| `Memorizing training labels` — 25.068166s | Hiện takeaway tại vị trí cũ, chuyển lên tiêu đề card; pulse `Memorization`, hiện `Final Test Error` và count-up ERM 0.00% → 73.71% cùng thanh. |
| `is not the same as` — 26.670458s | Pulse ký hiệu ≠ cyan; reveal Mixup và count-up 0.00% → 30.51% cùng thanh trên thang đo giống ERM. |
| `learning patterns that generalize` — 28.000000s | Pulse `Generalization` và Mixup; FadeIn/Scale nhẹ **−58.6%**, giải thích giảm tương đối và điều kiện thực nghiệm. |
| Sau cuối WAV 30.120s | Đóng băng trọn card kết quả thêm **0.5s** rồi cắt thẳng sang Scene 13; kết thúc ở **30.666667s** sau khi làm tròn lên lưới frame 15/30fps. Bỏ fade card và tái tạo cặp Cat/Dog ở cuối. |

### Timing

- Giữ nguyên narration, WAV 30.120s, word alignment, SRT/VTT, metadata và checksums tại `assets/voiceover_en/scene12/<content-key>/`; không tạo TTS, thêm nhạc hoặc sound effects. Voice hiện có: AndrewMultilingualNeural, en-US, rate chung +10%, pitch +0Hz, volume +0%.
- Scene 12 phân bổ **30.666667s**: sau WAV **30.120s**, giữ card kết quả thêm **0.5s**, làm tròn lên lưới frame 15/30fps rồi cắt thẳng sang Scene 13. Thay khoảng giữ **2.5s** cũ và bỏ handoff **0.6s** cùng khoảng giữ cặp ảnh sau đó. Ba nhịp dựng card vẫn lấy từ `phrase_time` của chính audio và giữ nguyên. Scene 11 đồng thời giảm **0.2s**; Scene 13 dịch sớm tổng **3.533333s**, sang **09:30.067–10:02.267**, thời lượng riêng **32.2s** sau cập nhật outro. Tổng video **602.267s (10:02.267)**. Subtitle cục bộ giữ nguyên; offset mới nằm trong video timeline. `scripts/english_sync_12.json` giữ nguyên ba onset thật. Không render lại scene hoặc video.
- Chỉ kiểm tra data/provenance, geometry, cache/subtitle và animation state/clock tại 15/30fps, không gọi render/preview/still. Thời lượng scene là phân bổ đã kiểm tra clock; thời lượng container thực tế và đánh giá nghe/nhìn chờ người dùng render.

### Transition

- Incoming: cắt thẳng từ hai biểu đồ và kết luận còn nguyên của Scene 11 sang cặp Cat/Dog riêng của Scene 12 ở x=±4.05,y=0.7. Phần mở đầu và minh họa nhãn nhiễu của Scene 12 giữ nguyên.
- Outgoing: giữ nguyên card “Memorization ≠ Generalization”, hai kết quả, mức giảm tương đối và nguồn thêm 0.5s sau WAV, rồi cắt thẳng sang Scene 13 — Conclusion. Không fade card hoặc tạo cặp Cat/Dog ở cuối Scene 12. Scene 13 tự mở bằng cặp ảnh và header Conclusion đang có; không sửa nội dung, audio hoặc thời lượng riêng của scene kế tiếp.

## Scene 13 — 5.5. Kết luận

**Mốc video:** 09:30.067–10:02.267 · **Thời lượng:** 30 giây (mốc script); **Video phân bổ:** 32.2s; WAV giữ nguyên 31.128s

### Objective

Khép lại câu chuyện bằng ý tưởng học từ sự kết hợp của các mẫu, nội suy đồng thời đầu vào và nhãn, khuyến khích dự đoán ổn định mà không đổi kiến trúc; nhấn mạnh thông điệp cuối và ghi nguồn.

### Narration

Mixup, then, is built on a very simple idea.

Instead of learning only from existing samples, let the model learn from combinations of them as well.

By interpolating both inputs and labels, Mixup exposes the model to a wider range of training examples and encourages more stable predictions between them.

It can act as an effective regularizer without changing the neural network architecture.

And sometimes, to help a model learn better, what we need to change is not the model itself, but the way it sees the data.

### Visual elements

- Hai ảnh Cat/Dog đã dùng xuyên suốt, hàng ảnh nội suy ở các lambda 1, 0.75, 0.5, 0.25, 0 (hoặc 7 mốc nếu bố cục đủ chỗ), thẻ nhãn kết hợp nhỏ dưới ảnh nếu cần.
- Đoạn nối và các điểm dữ liệu trung gian có màu thay đổi theo tỷ lệ hai lớp; hai công thức $\tilde{x}=\lambda x_i+(1-\lambda)x_j$ và $\tilde{y}=\lambda y_i+(1-\lambda)y_j$.
- Network đơn giản tái sử dụng từ Scene 01 giữ nguyên cùng nhãn “Same architecture” trước câu outro. Chỉ thay đoạn từ “And sometimes” trở đi.
- End card bám sát ảnh người dùng `mixup_outro.png`, với nền trơn #141618 và bỏ hoàn toàn lưới trong mọi giai đoạn outro theo yêu cầu mới. Điểm mint #76DDC9 tại (299,797) và điểm hồng #EA83B4 tại (1620,385) trên canvas 1920×1080; hai cubic Bézier cyan mờ nối hai đầu, ba điểm trung gian chuyển màu mint→hồng, veil tối bán trong suốt tại vùng tiêu đề.
- “MIXUP” lớn, đậm, tracking rộng, cyan #51C9ED; subtitle trắng “Beyond Empirical Risk Minimization”; kicker phía trên trái “MACHINE LEARNING • VISUAL EXPLAINED”; footer “RESEARCH PAPER EXPLAINED • ICLR 2018”. Typography được tái tạo bằng outline vector Manim từ chữ trong ảnh tham chiếu, không dùng toàn bộ ảnh làm ImageMobject và không đổi theme của các phần trước.
- Thanh tiến trình cao 18px sát cạnh dưới. Hoàn tất ở 100% theo yêu cầu, dù ảnh tham chiếu đang thể hiện một thanh chưa đầy. Trích dẫn đầy đủ bài báo và dữ liệu vẫn được giữ trong nguồn đặc tả/mô tả video; không thêm các dòng tác giả lên end card khác thiết kế tham chiếu.

### Layout

- Đặt Cat bên trái, Dog bên phải; các ảnh hỗn hợp cách đều ở giữa trên cùng một hàng. Khi chuyển thành điểm, giữ trật tự từ Cat đến Dog và đưa đoạn nối lên nửa trên, hai công thức lớn ở nửa dưới vùng nội dung.
- Bố cục cuối theo đúng tọa độ ảnh tham chiếu: title x≈576–1344, y≈360–510; subtitle x≈434–1485, y≈580–642; kicker x≈99–1168, y≈84–114; footer x≈478–1442, y≈920–949. Veil x=367–1553, y=307–758 nằm trên đường cong/điểm giữa nhưng dưới chữ. Nền trơn phủ toàn bộ khung 16:9, thanh tiến trình ở y=1062–1080. Không tạo đối tượng lưới; giữ font và palette hiện tại.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Fade in hai ảnh gốc. Tạo các ảnh nội suy lần lượt từ Cat đến Dog bằng cách copy từ vị trí hai đầu và biến thành ảnh pixel tương ứng. |
| 7–13s | Thu nhỏ từng thẻ ảnh thành chấm theo đúng trật tự trên đoạn nối; highlight các điểm ở giữa. Giữ hai đầu để người xem nhận ra ý nghĩa. |
| 13–20s | Viết hai công thức cốt lõi; pulse lambda và 1−lambda đồng thời ở hai công thức. Nếu dùng network, hiện nhỏ kèm nhãn “Same architecture”, sau đó fade. |
| Outro: 24.000–24.600s (audio thực) | Đúng “And sometimes”, fade nội dung trước trong **0.6s**; hiện nền trơn và hai điểm đầu mút. |
| Khoảng 24.600–25.500s | Vẽ đồng thời hai đường cong trong **0.9s**, grow ba điểm trung gian và fade veil. Chưa hiện nhóm chữ outro. |
| 26.875s — “what we need to change…” | Bắt đầu FadeIn/Scale riêng “MIXUP” trong **0.55s**, rồi hoàn tất scale title trong **0.35s**. Giữ các dòng chữ khác ẩn. Dùng đúng onset trong audio hiện hành; không đổi lời đọc. |
| 29.431833s — “but the way…” | Bắt đầu reveal subtitle “Beyond Empirical Risk Minimization”, kicker và footer trong **0.65s**; giữ “MIXUP” đã hiện. Toàn bộ chữ hoàn chỉnh khoảng **30.08s**, trước đuôi WAV. |
| Khoảng 30.080–31.128s | Giữ card đã đầy đủ chữ trong lúc narration kết thúc; mọi timestamp và nội dung phụ đề giữ nguyên. |
| 31.128–32.200s | Sau đúng đuôi WAV, animate thanh tiến trình đến 100%. |

### Timing

- Timeline video phân bổ **32.2s**, tổng video hiện hành **602.266667s (10:02.267)**. Sau đúng đuôi WAV tại **31.128s**, animate thanh tiến trình đến 100% tại **32.2s** rồi kết thúc scene ngay; bỏ toàn bộ hold cuối **2.5s**. Nền, đường cong, chữ, animation trước đó và mọi allocation/offset của scene khác giữ nguyên. WAV Scene 13 vẫn **31.128s**, word cuối kết thúc ở **30.806833s**; không tạo TTS hoặc thay các byte audio/alignment/subtitle.
- File triển khai: `scene13_conclusion.py`, lớp `Scene13Conclusion`; chọn bằng `render.py --scene 13`. Cache audio/phụ đề nằm dưới `assets/voiceover_en/scene13/<content-key>/` và dùng nguyên nội dung đã chuẩn bị.
- Danh mục cụm từ đồng bộ của Conclusion nằm trong `scripts/english_sync_13.json`; giữ nguyên nội dung và trạng thái timestamp khi đổi số scene. Khi chạy, từng hiệu ứng vẫn resolve onset từ word alignment của audio hiện hành.
- Helper `mixup_visuals/outro.py` dùng word alignment khi có audio và các mốc đã đo trong `assets/animation_timing.json` khi tắt tiếng; bản không tiếng không đọc cache voiceover. “MIXUP” vẫn theo “what we need to change is not the model itself” tại **26.875s**, các dòng chữ còn lại theo “but the way it sees the data” tại **29.431833s**. Thanh tiến trình chạy từ **31.128s** đến **32.2s**, kết thúc scene ngay khi đầy; không có hold cuối. Asset lưu cả checksum nguồn để đối chiếu timing với recording gốc. Chỉ kiểm tra animation clock/state ở 15/30fps trong cập nhật này, không render lại scene, preview, PNG hoặc video. `tools/preview_scene13_outro.py` dùng chung choreography khi người dùng tự render sau này; các artifact cũ trong `reports/scene13_outro` không dùng để xác nhận timing mới.

### Transition

Đây là scene cuối; không có scene kế tiếp. Giữ end card đúng ảnh tham chiếu và thanh tiến trình đầy làm frame cuối cùng, không fade/hard cut sang đen trong Manim. FadeOut và âm thanh kết thúc bổ sung sẽ được làm trong CapCut; video xuất từ project kết thúc tại **32.2s** khi thanh tiến trình vừa đầy, không giữ thêm frame cuối.

---

# Ghi chú cần xác nhận trước khi triển khai (không sửa nội dung gốc)

Các ghi chú dưới đây tách riêng khỏi các scene. Những nhận định kỹ thuật có mục đích tránh diễn đạt hoặc dựng hình gây hiểu nhầm; không có ghi chú nào được tự động thay thế các mục `Narration` tiếng Anh trong đặc tả này.

| ID | Vị trí | Điểm cần lưu ý | Đề xuất xử lý |
|---|---|---|---|
| N01 | Timeline | Video chính gồm 14 scene, theo thứ tự liên tục 00–13; Conclusion là scene cuối cùng. | Lấy phân bổ hiện hành trong `scripts/english_timeline.json`; giữ nguyên thời lượng khi đổi số Conclusion. |
| N02 | Toàn bộ 14 scene đang hoạt động | Cân bằng lời đọc tự nhiên, công thức và chuyển động. | Giữ rate chung +10%, bảo toàn audio và alignment đã chuẩn bị, dùng animation đồng thời và báo rõ xung đột; không cắt lời hoặc đổi rate riêng. |
| N03 | 1.1 | Expected Risk và Empirical Risk không bằng nhau nói chung; empirical risk là đại lượng xấp xỉ dựa trên dữ liệu huấn luyện. Mỗi công thức phải được trình bày liền mạch theo Global Mathematical Typesetting. | Xóa chữ “Approximation” và mũi tên ngang; chuyển trực tiếp Expected Risk sang Empirical Risk bằng `FadeOut` rồi `FadeIn` toàn bộ công thức tại cùng vị trí, tránh chồng ký tự. `TransformMatchingTex` là tùy chọn cho các substring chung khi phù hợp. Mỗi lần nhấn mạnh, toàn bộ công thức Expected Risk hoặc Empirical Risk nháy vàng đồng thời. Không đặt dấu bằng giữa hai risk. Thể hiện ý nghĩa xấp xỉ qua lấy mẫu xuống Training Set, công thức $D$ dưới khung và narration; giữ các mốc nhấn mạnh theo lời đọc, bao gồm highlight Training Set đồng thời với toàn bộ công thức Empirical Risk. |
| N04 | 1.2 và 4.1 | Decision boundary (ranh giới) khác trường xác suất/hàm dự đoán. Một boundary uốn lượn không tự động có nghĩa mọi dự đoán dao động mạnh; ERM cũng không luôn gây overfitting. | Dựng trường xác suất, điểm dò và contour 0.5 trong Scene 02; ở Scene 07 trục đứng là xác suất, không gọi các đường là boundary. Ghi “Illustration”. |
| N05 | 2.1 | Ví dụ dùng ảnh X-quang NIH thật; ý nghĩa phép xoay 180° phụ thuộc nhiệm vụ/nhãn và hướng ảnh, không suy ra nhãn bệnh thay đổi khi xoay. | Giữ nguyên narration “có thể không phù hợp”; thêm chú thích “Orientation-sensitive task”. Dấu X lavender chỉ áp dụng cho nhiệm vụ minh họa phụ thuộc hướng. Ghi công NIH Clinical Center, liên kết dataset và Wang et al. (2017); lưu nguồn file trong `assets/xray/manifest.json`. |
| N06 | 2.2, 3.1, 3.2 | “Hai hình ảnh chó và mèo … lần lượt ký hiệu $x_i$ và $x_j$” ở 3.1 có thể khiến hiểu $x_i$ là Dog, trong khi 3.2 cho Cat=0.7 và Dog=0.3 với lambda=0.7. | Đặc tả chọn $x_i$=Cat, $x_j$=Dog để khớp 3.2; không sửa narration. Nên đổi thứ tự từ “chó và mèo” thành “mèo và chó” ở câu đầu 3.1 nếu nhóm duyệt. |
| N07 | 3.1–3.2 | “70% giá trị pixel” không phải 70% số pixel, diện tích ảnh hoặc độ giống ngữ nghĩa. Soft label cũng là mục tiêu được xây dựng từ tỷ lệ trộn, không phải xác suất thật đã biết của ảnh. | Giữ phép tính theo từng RGB, không dùng mask cắt ảnh; ghi “target” cho soft label và “prediction” cho đầu ra. |
| N08 | 4.1 | Soft cross-entropy thường không bằng 0 tại dự đoán khớp soft target; loss tối thiểu tại target nhưng có thể dương. Độ chênh xác suất trong hình chỉ biểu thị mismatch, không phải giá trị CE. Mixup khuyến khích gần tuyến tính, không bắt buộc mô hình là hàm tuyến tính toàn cục. | Không gắn “Loss=0” ở các soft target; dùng mức loss tương đối và tách đoạn chênh lệch khỏi hàm loss. Việc fade các đường là hình ảnh ẩn dụ. |
| N09 | 4.2–4.3 | Xác suất Mixup không bắt buộc đúng bằng lambda; giảm thay đổi cục bộ không bảo đảm tổng biến thiên nhỏ hơn, ổn định ở mọi hướng hoặc generalization tốt hơn. Cặp Cat train[21739]–Dog train[28144] được chọn cho Scene 08 có PMR ngoài hai lớp nguồn ERM 52/101, Mixup 0/101; PTV L1 ERM≈3.900, Mixup≈2.495 và peak step của Mixup nhỏ hơn. Các kết quả này thuộc cặp minh họa được chủ ý chọn; gap giảm cũng không đồng nghĩa test error luôn giảm. | Scene 08 dùng inference JSON thực tế và ghi rõ phạm vi một cặp training; tại lời về unrelated class highlight Deer thực sự thắng ở lambda 0.43. Unrelated argmax nghĩa là ngoài Cat/Dog, không phải lỗi hard-label trên ảnh trộn. Không suy diễn đại diện toàn CIFAR-10, không sửa dữ liệu/narration để tạo bằng chứng. Điểm và gap Scene 09 vẫn là toy example; giữ nhãn minh họa và không dùng gap đơn lẻ để kết luận. |
| N10 | 4.3 | Nội suy quá mạnh có thể gây underfitting, phụ thuộc dữ liệu/năng lực mô hình; α lớn không tự động dẫn đến underfitting. Paper §3.1 và Discussion nêu khác biệt giữa các thiết lập. | Giữ cách nói “có thể”, minh họa một trường hợp khả dĩ, không biến thành định luật chung. |
| N11 | 5.1 | Scene 10 dùng kết quả tái lập của nhóm với hai kiến trúc và hai dataset, không hiển thị kết quả paper. | CSV thực tế, precision đầy đủ, ±1 sample SD qua seeds 0/1/2; chỉ làm tròn nhãn hai chữ số. Narration và từng hiệu ứng theo audio Scene 10 mới, giữ rate chung. |
| N12 | 5.2 | Figure 2 của paper không cung cấp bảng giá trị từng lambda trong các file nguồn đang có; không có output tái lập của nhóm được cung cấp trong yêu cầu này. | Đặc tả mặc định dùng bản dựng lại có chú thích, chưa tạo dữ liệu thực nghiệm. Chỉ vẽ đường định lượng khi có dữ liệu số hoặc digitize có ghi chú; nếu dùng kết quả nhóm, cần file kết quả và cấu hình. |
| N13 | Toàn video, nhất là ảnh CIFAR-10 | Đề môn học (mục 1.3 trang 6) yêu cầu mọi hình ảnh trong video do nhóm tự dựng, không chèn hình trực tiếp từ paper; script yêu cầu dùng hai mẫu CIFAR-10 thật. | Tự dựng toàn bộ đồ thị, icon, diagram và ảnh nội suy. Hai mẫu CIFAR-10 là dữ liệu đầu vào chứ không phải hình lấy từ paper, nhưng nên xác nhận với GV cách áp dụng yêu cầu tự dựng đối với ảnh dataset và ghi nguồn. Nếu không được phép, cần nhóm duyệt việc thay ảnh bằng minh họa tự dựng (sẽ khác chi tiết “lấy từ CIFAR-10” của script). |

## Kiểm tra trước khi giao cho người viết Manim

- [ ] Giữ cặp chính Cat train[21739]/Dog train[28144] dùng chung và đúng thứ tự ký hiệu xuyên suốt video; Scene 08 dùng cùng asset đã đối chiếu bộ inference gốc, chỉ thay các ảnh thuộc cặp mẫu chính và giữ Scene 00 dùng CIFAR-100.
- [ ] Chốt cách hiển thị ảnh X-quang minh họa, nguồn dataset, và phương án lấy số liệu Figure 2.
- [ ] Kiểm tra cache tiếng Anh và timestamp từng từ của 13 scene đang hoạt động; xác nhận audio cũ không thay đổi và hai đoạn mới Scene 06 khớp phụ đề/hiệu ứng. Người dùng tự render preview.
- [ ] Mỗi scene kết thúc với các đối tượng cần giữ sang scene sau, những đối tượng còn lại được xóa; nếu render các scene riêng, dựng lại đúng frame nối thay vì giả định Manim tự giữ state.
- [ ] Kiểm tra mảng pixel và vector label cùng lambda; tất cả các bar prediction có tổng bằng 1, biểu đồ loss/gradient có đúng ý nghĩa.
- [ ] Kiểm tra nguồn xuất hiện cùng hình/biểu đồ; Figure 2 không chứa số liệu tự tạo gắn nhãn thực nghiệm, Scene 10 khớp CSV tái lập và không chứa số paper; video 5–10 phút.

## Tài liệu đối chiếu trong dự án

- `Mixup_Scene_Specification_EN.md`: nguồn narration chính thức và ý đồ hình ảnh của bản tiếng Anh.
- `mixup.pdf`: Zhang et al., *mixup: Beyond Empirical Risk Minimization*, ICLR 2018. §2 (trang 2–4): ERM, VRM, công thức Mixup, Beta và hành vi nội suy; Figure 2 (trang 4): miss rate và gradient norm; §3.1–3.2, Figure 3(a) (trang 5): test error, thiết lập CIFAR và lưu ý underfitting; Discussion (trang 10–11): độ mạnh nội suy và generalization. URL bài báo: https://arxiv.org/abs/1710.09412.
- `ML - Course Project.pdf`: mục 1.3 (trang 5–6) — thời lượng video, tự dựng hình ảnh, nguồn tại thời điểm sử dụng, thuyết minh, phụ đề, độ phân giải và danh mục tài liệu.

- CIFAR-100: Alex Krizhevsky, Vinod Nair và Geoffrey Hinton; Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009. https://www.cs.toronto.edu/~kriz/cifar.html.
- Our experimental results (Scene 00): `Source/results/intro_element/candidates.json`, pair #1/#8/#3/#7 và `pairXX/info.json`; CIFAR-100 training set, PreAct ResNet-18, ERM seed 0. Sheet được cung cấp là `candidates.png` (không có `.webp`); chỉ dùng để đối chiếu. Nguồn ảnh/pixel, checksum và phép trung bình lưu trong `assets/cifar100/manifest.json`.
