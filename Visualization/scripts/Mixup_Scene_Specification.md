# MIXUP: BEYOND EMPIRICAL RISK MINIMIZATION

## Đặc tả chi tiết các scene dành cho Manim

**Nguồn nội dung chính:** `Scripts.md` — giữ nguyên thứ tự, ý chính, lời thuyết minh và câu chuyển tiếp bằng lời.  
**Nguồn đối chiếu:** `mixup.pdf` (Zhang et al., ICLR 2018, §2–3, Figure 2, Figure 3(a), Discussion); `ML - Course Project.pdf`, mục 1.3, trang 5–6.  
**Thời lượng mục tiêu:** 09:05 (545 giây), gồm 13 scene.  
**Phạm vi:** Đặc tả bằng lời cho người viết Manim; không phải storyboard hình ảnh, không phải mã Manim, không thay thế script gốc.

### Quy ước triển khai chung (đề xuất, không thay đổi nội dung script)

- Khung ngang 16:9, 1920×1080, nền tối trung tính, chữ sáng; ưu tiên hình ảnh và công thức, tránh hiện nguyên đoạn thuyết minh. Chỉ chừa dải gọn phía dưới đủ cho phụ đề, tận dụng phần không gian còn lại và căn giữa nội dung chính theo chiều dọc; tránh để nguồn hoặc nhãn đồ thị đè lên phụ đề. Tiêu đề/nhãn ngắn dùng tiếng Anh theo script, narration và phụ đề tiếng Việt.
- **Global Mathematical Typesetting:** Mỗi công thức toán học hoàn chỉnh phải là một cụm liền mạch, ưu tiên một `MathTex` với khoảng cách toán học tự nhiên của LaTeX. Không ghép nhiều `MathTex` bằng `arrange` với `buff` lớn, không kéo giãn các toán tử/toán hạng để lấp đầy màn hình và không chèn `\quad` hoặc `\qquad` khi không cần thiết. Khi cần highlight hoặc `TransformMatchingTex` từng thành phần, tách chúng thành substring hoặc truy cập submobject trong cùng `MathTex` khi phù hợp. Căn giữa tiêu đề, công thức và chú thích ký hiệu thành một nhóm; đặt chú thích sát ngay dưới công thức. Chuyển từ Expected Risk sang Empirical Risk bằng thay thế trực tiếp công thức ở vị trí ổn định, giữ tính liền mạch và không trình bày hai đại lượng như một đẳng thức.
- Dùng xuyên suốt màu xanh dương cho Cat/lớp A, cam cho Dog/lớp B; phân biệt thêm bằng ký hiệu hoặc chữ để không phụ thuộc riêng vào màu. Màu xám cho phương pháp ERM, xanh lá cho phương pháp Mixup (giữ đúng yêu cầu Scene 11); không dùng màu phương pháp thay cho màu lớp. Màu tím/vàng nhạt có thể dùng cho điểm nội suy hoặc lớp thứ ba khi cần.
- Chọn cố định một mẫu Cat $x_i$ và một mẫu Dog $x_j$ từ CIFAR-10 để tái sử dụng. $y_i$ là one-hot Cat, $y_j$ là one-hot Dog. Tỷ lệ $\lambda$ luôn thuộc về Cat; $1-\lambda$ thuộc về Dog. Không đảo thứ tự giữa scene. Với hai lớp trừu tượng, dùng A = Cat, B = Dog nếu cần liên kết trực quan.
- Ảnh tổng hợp phải được tính từ các mảng pixel có cùng kích thước và cùng thang đo, không chỉ đặt hai ảnh chồng lên nhau tùy ý. Giữ hai ảnh gốc bất biến; chỉ thay ảnh kết quả. Các biểu đồ, neural network, ảnh minh họa X-quang và không gian đặc trưng được tự dựng; xem ghi chú cuối file về việc sử dụng mẫu CIFAR-10.
- Khi có 10 lớp CIFAR-10, dùng thứ tự chuẩn: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck; có thể dùng nhãn rút gọn/biểu tượng với chú giải. Cat là phần tử chỉ số 3, Dog chỉ số 5 (đếm từ 0). Soft label là mục tiêu huấn luyện; biểu đồ prediction là đầu ra mô hình, phải ghi nhãn phân biệt.
- Mỗi scene có 7 mục. **Narration** được trích từ script, chỉ tách thành đoạn như bản gốc; câu chuyển tiếp có sẵn được đặt cuối narration và không thêm lời đọc mới bắt buộc. **Animation sequence** dùng thời gian tương đối tính từ đầu scene, bao gồm cả giữ hình để đọc và chuyển cảnh. **Transition** mô tả nối hình, không cộng thêm thời lượng. Những thay đổi bố cục, màu, tọa độ, số lượng điểm, kiểu animation và các ví dụ trực quan là đề xuất sản xuất, không phải kết quả thực nghiệm mới.
- Không chèn nhãn “Illustration / Minh họa” vào vùng nội dung theo Global Design Requirements. Với biểu đồ lấy từ bài báo, ghi nguồn ngay khi biểu đồ xuất hiện, dùng số liệu có nguồn, không dùng đường minh họa như kết quả thực nghiệm. Không chèn trực tiếp hình của paper.
- Các animation biến đổi nên dùng chuyển động liên tục khi có quan hệ toán học, còn đối tượng không liên quan thì làm mờ/xóa. Không cần tạo màn tiêu đề riêng trước Scene 01; tiêu đề cuối nằm trong Scene 13. Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng.

### Voiceover Requirements (Bắt buộc)

Voiceover của tất cả các scene đã được tạo sẵn và lưu trong dự án. Các yêu cầu sau áp dụng cho tất cả các scene khi triển khai, chỉnh sửa hoặc render code Manim:

- Sử dụng trực tiếp các file voiceover có sẵn tương ứng với từng scene.
- Không sử dụng `edge-tts` để tạo lại voiceover. Không tạo thêm, ghi đè hoặc chỉnh sửa các file âm thanh hiện có, trừ khi người dùng yêu cầu rõ ràng.
- Giữ nguyên toàn bộ nội dung, giọng đọc, tốc độ đọc và câu chuyển tiếp trong voiceover có sẵn.
- Kiểm tra và xác định đúng file voiceover tương ứng với scene đang triển khai hoặc chỉnh sửa.
- Tích hợp trực tiếp voiceover có sẵn vào video khi render Manim.
- Sử dụng thời lượng và các mốc thời gian thực tế của voiceover làm cơ sở để xây dựng hoặc điều chỉnh animation.
- Đồng bộ từng animation với đoạn lời thuyết minh tương ứng, không chỉ đơn thuần ghép âm thanh vào video.
- Ưu tiên sự đồng bộ giữa hình ảnh và lời thuyết minh hơn Timing dự kiến trong đặc tả scene. Nếu cần, điều chỉnh `run_time`, `wait()` và thời điểm xuất hiện của các đối tượng trực quan.
- Không tăng tốc, làm chậm hoặc cắt bỏ bất kỳ đoạn voiceover nào để ép khớp thời lượng animation.
- Tái sử dụng phụ đề và dữ liệu timestamp có sẵn nếu có. Nếu chưa có, tạo phụ đề tiếng Việt đồng bộ với voiceover hiện tại mà không tạo lại âm thanh.
- Đảm bảo video không kết thúc trước khi voiceover phát hoàn tất và không có đoạn lời thuyết minh bị cắt.
- Duy trì cấu hình bật/tắt voiceover hiện có, mặc định bật.
- Đảm bảo mỗi scene khi render độc lập đều có đầy đủ voiceover và phụ đề tương ứng.
- Tái sử dụng các thành phần xử lý voiceover dùng chung đã có trong dự án, tránh triển khai lại hoặc lặp code.
- Nếu không tìm thấy file voiceover tương ứng, báo rõ lỗi và đường dẫn cần kiểm tra. Không tự động tạo voiceover thay thế.

**Nguyên tắc ưu tiên:** Voiceover có sẵn là nguồn cố định. Animation và timeline phải được điều chỉnh để phù hợp với voiceover, không làm ngược lại.

Không được bỏ qua các yêu cầu này khi triển khai, cập nhật hoặc render lại bất kỳ scene nào, kể cả khi prompt không nhắc lại yêu cầu voiceover.

### Timeline tổng thể

| Scene | Mục trong Scripts.md | Mốc | Thời lượng |
|---|---|---|---:|
| 01 | 1.1. Empirical Risk Minimization | 00:00–00:35 | 35s |
| 02 | 1.2. Hạn chế của ERM | 00:35–01:20 | 45s |
| 03 | 2.1. Từ Data Augmentation đến Mixup | 01:20–02:05 | 45s |
| 04 | 2.2. Giới thiệu Mixup | 02:05–02:50 | 45s |
| 05 | 3.1. Input Interpolation | 02:50–03:35 | 45s |
| 06 | 3.2. Label Interpolation | 03:35–04:25 | 50s |
| 07 | 4. Controlling Mixup Strength | 04:25–05:10 | 45s |
| 08 | 5.1. Cơ chế Regularization | 05:10–06:10 | 60s |
| 09 | 5.2. Ảnh hưởng đến hành vi dự đoán | 06:10–06:55 | 45s |
| 10 | 5.3. Từ Regularization đến Generalization | 06:55–07:30 | 35s |
| 11 | 6.1. CIFAR-10 và CIFAR-100 | 07:30–08:10 | 40s |
| 12 | 6.2. Liên hệ với Regularization | 08:10–08:35 | 25s |
| 13 | 6.3. Kết luận | 08:35–09:05 | 30s |
| | **Tổng cộng** | **00:00–09:05** | **545s** |

Toàn bộ các mốc thời gian trong bảng Timeline tổng thể, Animation sequence và Timing của từng scene chỉ mang tính tham khảo. Khi triển khai hoặc chỉnh sửa scene, lấy thời lượng và timestamp của voiceover có sẵn làm cơ sở chính để điều chỉnh animation. Không bắt buộc phải giữ nguyên thời lượng dự kiến của từng scene.

---

# PHẦN 1 — EMPIRICAL RISK MINIMIZATION

## Scene 01 — 1.1. Empirical Risk Minimization

**Mốc video:** 00:00–00:35 · **Thời lượng:** 35 giây

### Objective

Giúp người xem hiểu Generalization là mục tiêu dự đoán tốt trên dữ liệu chưa thấy; phân biệt rủi ro kỳ vọng trên phân phối thật chưa biết với rủi ro thực nghiệm trên tập hữu hạn, từ đó hiểu ERM là nguyên lý tối thiểu hóa loss trung bình.

### Narration

Trong học máy, mục tiêu của chúng ta là xây dựng một mô hình có khả năng dự đoán tốt trên những dữ liệu chưa từng được quan sát. Đây chính là khả năng tổng quát hóa, hay Generalization.

Về mặt lý thuyết, chúng ta muốn tìm một mô hình có sai số kỳ vọng nhỏ nhất trên phân phối dữ liệu thực tế.

Tuy nhiên, phân phối này thường không được biết trước. Những gì chúng ta có chỉ là một tập hữu hạn các mẫu huấn luyện.

Vì vậy, thay vì tối thiểu hóa sai số kỳ vọng trên toàn bộ phân phối, chúng ta tối thiểu hóa giá trị hàm mất mát trung bình trên tập huấn luyện.

Nguyên lý này được gọi là Empirical Risk Minimization, viết tắt là ERM.

*Câu chuyển tiếp nguyên văn:*

Nhưng liệu việc đạt được sai số thấp trên tập huấn luyện có đảm bảo khả năng tổng quát hóa của mô hình hay không?

### Visual elements

- Một nhóm 6 thẻ ảnh huấn luyện (3 Cat, 3 Dog, số lượng minh họa), mỗi thẻ có nhãn; một sơ đồ neural network gồm input, hidden, output; 2 thẻ ảnh chưa thấy có khung nét đứt và nhãn dự đoán.
- Vùng elip mờ chứa nhiều điểm màu đại diện cho phân phối thật $P(X,Y)$ (không phải scatter dữ liệu thật); chú thích “Unknown distribution”. Một tập con được chọn bằng vòng sáng, giữ màu lớp gốc; các điểm còn lại mờ đi. Bản sao các điểm được chọn nằm trong khung “Training Set”, với công thức đầy đủ $D=\{(x_i,y_i)\}_{i=1}^{n}$ ngay bên dưới. Có thể thêm mũi tên nhỏ đi từ phân phối xuống tập mẫu, kèm nhãn “Sampling”.
- Hai công thức xuất hiện kế tiếp: $R(f)=\mathbb{E}_{(X,Y)\sim P}[\ell(f(X),Y)]$ và $R_{\mathrm{emp}}(f)=\frac{1}{n}\sum_{i=1}^{n}\ell(f(x_i),y_i)$. Mỗi công thức dùng một `MathTex` thống nhất với khoảng cách LaTeX tự nhiên; các substring cho phép highlight kỳ vọng, hệ số $1/n$, phép tổng và loss độc lập. Chú thích “f: model”, “ℓ: loss” ngay dưới công thức; khi hiện Empirical Risk, thêm “n: number of training samples”. Từ khóa “Generalization”, “Expected Risk”, “Empirical Risk”, “Empirical Risk Minimization (ERM)”; không có chữ “Approximation” hay mũi tên ngang giữa hai risk.

### Layout

- Mở đầu: thẻ Training Set bên trái (lưới 2×3), network ở giữa, thẻ dự đoán bên phải. Tiêu đề nhỏ ở trên; không đặt nhãn ảnh lên mặt ảnh.
- Khi chuyển sang lý thuyết, giữ bố cục hai cột: phân phối dữ liệu và Training Set ở trái, nhóm risk ở phải. Căn giữa hai nhóm theo chiều dọc trong vùng nội dung chính, tận dụng khoảng trống phía dưới dải phụ đề đã thu gọn; không hiển thị “Illustration / Minh họa”.
- Nhãn “Training Set”, khung điểm mẫu và công thức $D=\{(x_i,y_i)\}_{i=1}^{n}$ là một nhóm thống nhất; công thức $D$ nằm ngay dưới khung bên trái, không ở cột công thức risk. Tăng nhẹ khoảng cách giữa elip phân phối và nhóm Training Set để phân biệt hai vùng, đồng thời đủ chỗ cho mũi tên Sampling nhỏ nếu dùng.
- Căn giữa tiêu đề Expected Risk hoặc Empirical Risk, toàn bộ công thức và các chú thích thành một nhóm ở cột phải. Chú thích nằm gần ngay dưới công thức, với dòng số mẫu ngay dưới chú thích model/loss khi cần; không có khoảng trắng dọc quá lớn. Hệ số $1/n$, ký hiệu tổng và loss giữ khoảng cách tự nhiên trong cùng công thức.
- Mỗi thời điểm chỉ một công thức risk lớn. Giữ vị trí nhóm công thức ổn định khi chuyển từ Expected Risk sang Empirical Risk; ưu tiên giữ vị trí thành phần loss nếu bố cục cho phép. Lần lượt `FadeOut` toàn bộ công thức Expected Risk rồi `FadeIn` toàn bộ công thức Empirical Risk tại cùng vị trí, đồng thời thay tiêu đề và chú thích theo thứ tự này để tránh chồng ký tự. Có thể dùng `TransformMatchingTex` với các substring chung khi phù hợp. Không đặt dấu bằng biểu thị quan hệ giữa hai risk; ý nghĩa xấp xỉ được thể hiện qua lấy mẫu, chuyển công thức và lời thuyết minh.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–5s | Fade in lưới ảnh có nhãn, viết “Training Set”. Vẽ network từng lớp và mũi tên từ lưới đến network để giới thiệu bài toán. |
| 5–10s | Làm mờ nhóm huấn luyện; đưa hai ảnh chưa thấy đến input, highlight đường truyền rồi hiện dự đoán đúng mang tính minh họa. Hiện “Generalization” ở trên output. |
| 10–16s | Thu nhỏ rồi fade out sơ đồ. Vẽ đám điểm trong elip phân phối thật; viết $P(X,Y)$ và nhóm Expected Risk ở phải với công thức liền mạch, chú thích ngay dưới. Highlight kỳ vọng rồi loss theo lời giới thiệu lý thuyết. |
| 16–22s | Khi đọc “Tuy nhiên, phân phối này thường không được biết trước”, làm nổi bật chú thích “Unknown distribution”. Đúng câu “Những gì chúng ta có chỉ là một tập hữu hạn các mẫu huấn luyện”, chọn một số điểm bằng vòng sáng, làm mờ phần còn lại và sao chép điểm được chọn xuống khung Training Set; hiện công thức $D=\{(x_i,y_i)\}_{i=1}^{n}$ ngay bên dưới. Bỏ vòng sáng sau khi chọn, giữ màu lớp gốc của cả điểm nguồn và điểm mẫu. |
| 22–30s | Khi đọc “thay vì tối thiểu hóa sai số kỳ vọng trên toàn bộ phân phối”, highlight toán tử kỳ vọng trong Expected Risk. Đến “chúng ta tối thiểu hóa giá trị hàm mất mát trung bình”, chuyển trực tiếp công thức và tiêu đề sang Empirical Risk, highlight đồng thời $1/n$ và phép tổng; giữ công thức thành cụm thống nhất ở vị trí ổn định. Khi đọc “trên tập huấn luyện”, highlight đồng thời nhóm Training Set và thành phần $\ell(f(x_i),y_i)$, rồi trả màu lớp về gốc. Không hiện “Approximation”, mũi tên ngang hoặc đẳng thức giữa hai risk. |
| 30–35s | Khi giới thiệu tên Empirical Risk Minimization (ERM), hiện và làm nổi bật từ khóa này, giữ các điểm hữu hạn. Khi câu hỏi chuyển tiếp bắt đầu, làm mờ công thức và vùng phân phối, phóng nhẹ nhóm điểm. |

### Timing

- Timeline tuyệt đối: **00:00–00:35**; tổng **35s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Voiceover có sẵn dài **45.552s**; mốc thực tế từ word alignment trong cache: mẫu hữu hạn **20.875s**, đối chiếu kỳ vọng **25.870s**, trung bình thực nghiệm **29.150s**, loss trên tập huấn luyện **31.610s**, tên đầy đủ **34.640s**, từ viết tắt ERM **37.620s**, câu chuyển tiếp **39.5125s**. Đây là mốc dựng theo audio; các bảng thời lượng danh nghĩa vẫn dùng làm tham khảo.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Dùng đúng câu hỏi cuối narration. Giữ nhóm điểm huấn luyện làm cầu nối; chuyển vị trí của chúng thành hai cụm lớp trong Scene 02 bằng match cut, xóa ảnh/network và công thức. Không cho thấy kết quả Mixup ở thời điểm này.

---

## Scene 02 — 1.2. Hạn chế của ERM

**Mốc video:** 00:35–01:20 · **Thời lượng:** 45 giây

### Objective

Cho thấy cùng một tập hữu hạn có thể được nhiều mô hình khớp đúng nhưng dự đoán khác nhau ở vùng chưa quan sát; ERM không trực tiếp giám sát các vùng ấy, nên training error thấp không đủ để bảo đảm generalization.

### Narration

Tuy nhiên, ERM chỉ trực tiếp đánh giá hành vi của mô hình tại những mẫu huấn luyện hữu hạn.

Với những mạng nơ-ron có năng lực biểu diễn lớn, mô hình có thể đạt sai số huấn luyện rất thấp bằng cách ghi nhớ dữ liệu, thay vì học được những quy luật có khả năng tổng quát hóa.

Hãy quan sát hai mô hình sau. Cả hai đều đưa ra dự đoán chính xác tại những điểm huấn luyện.

Nhưng ở những vùng nằm giữa các điểm đó, hành vi của chúng lại hoàn toàn khác nhau.

Một mô hình thay đổi dự đoán tương đối ổn định, trong khi mô hình còn lại có thể dao động mạnh.

Điều này là do ERM không trực tiếp ràng buộc hành vi của mô hình tại những vùng chưa có mẫu huấn luyện, qua đó cho thấy một hạn chế quan trọng của ERM: khả năng dự đoán tốt trên dữ liệu huấn luyện không đảm bảo khả năng tổng quát hóa trên những dữ liệu chưa từng được quan sát.

*Câu chuyển tiếp nguyên văn:*

Vậy liệu chúng ta có thể cung cấp thêm thông tin cho mô hình về những vùng nằm giữa các mẫu huấn luyện hay không?

### Visual elements

- Hai bản sao của cùng một bộ điểm 2D, gồm hai lớp A và B với ký hiệu tròn/tam giác. Dùng khoảng 6–8 điểm mỗi lớp, có một vùng trống rõ ở giữa.
- Hai trường xác suất minh họa $p(A\mid x)$, cùng thang màu và cùng miền tọa độ: một trường chuyển màu đều; một trường có nhiều vùng đổi màu cục bộ. Đường $p(A\mid x)=0.5$ là decision boundary.
- Các vòng kiểm tra tại điểm huấn luyện; nhãn “Training points classified correctly” cho cả hai. Đường nét đứt đi qua vùng trống, một điểm dò và vùng highlight “No training samples here”.

### Layout

- Màn hình chia trái/phải bằng đường phân cách mảnh. Hai Axes cùng kích thước, cùng giới hạn và vị trí điểm tương ứng. Tiêu đề “Model 1” và “Model 2”, không gọi một bên Mixup vì cả hai đều là nghiệm có thể có của ERM.
- Dải màu xác suất nhỏ chung phía trên hai đồ thị hoặc giữa chúng. Vùng chú ý nằm giữa các cụm, không che mẫu. Từ khóa cuối nằm bên trên hai đồ thị.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Từ các điểm Scene 01, tạo bộ điểm 2D; hiện ký hiệu hai lớp và khung đánh dấu các điểm được giám sát. |
| 7–15s | Sao chép bộ điểm sang hai khung. Vẽ ranh giới đơn giản bên trái và ranh giới uốn lượn bên phải, rồi fill vùng xác suất tương ứng. |
| 15–22s | Pulse lần lượt các điểm có nhãn; hiện dấu tích tại các điểm minh họa, cả hai bên đều dự đoán đúng. Không đưa ra test accuracy. |
| 22–32s | Vẽ cùng một quỹ đạo nét đứt qua vùng không có điểm trên hai đồ thị. Di chuyển hai điểm dò đồng bộ; màu/nhãn xác suất bên trái đổi dần, bên phải đổi nhiều lần. |
| 32–40s | Giảm độ sáng các điểm ở xa, highlight vùng giữa; hiện “Unconstrained between samples” và “Low training error ≠ guaranteed generalization”. Đây là ví dụ minh họa, không phải tất cả mô hình ERM. |
| 40–45s | Giữ khoảng trống được highlight khi đọc câu hỏi chuyển tiếp, rồi fade hai ranh giới và điểm dò. |

### Timing

- Timeline tuyệt đối: **00:35–01:20**; tổng **45s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Câu hỏi chuyển tiếp giữ nguyên. Thu gọn đồ thị về một nhóm điểm rồi thay bằng thẻ ảnh Cat, mở Scene 03 với giải pháp tăng dữ liệu; không tạo điểm nội suy ngay ở scene này.

---

# PHẦN 2 — Ý TƯỞNG CỦA MIXUP

## Scene 03 — 2.1. Từ Data Augmentation đến Mixup

**Mốc video:** 01:20–02:05 · **Thời lượng:** 45 giây

### Objective

Giới thiệu Data Augmentation truyền thống và ba ý trong script: phụ thuộc bộ dữ liệu, cần kiến thức chuyên môn, thường tạo biến thể giữ nguyên lớp; dẫn tới câu hỏi kết hợp các mẫu khác lớp.

### Narration

Một cách phổ biến để cải thiện khả năng tổng quát hóa là Data Augmentation, hay tăng cường dữ liệu.

Ví dụ, bằng cách lật ngang, xoay nhẹ hoặc thay đổi kích thước một hình ảnh con mèo, chúng ta có thể tạo ra nhiều hình ảnh mới mà vẫn giữ nguyên nhãn.

Tuy nhiên, không phải phép biến đổi nào cũng phù hợp với mọi bộ dữ liệu. Việc xoay một hình ảnh con mèo 180 độ có thể không làm thay đổi nhãn của nó, nhưng phép biến đổi tương tự có thể không phù hợp với ảnh X-quang.

Do đó, Data Augmentation truyền thống thường phụ thuộc vào bộ dữ liệu và đòi hỏi kiến thức chuyên môn.

Bên cạnh đó, các phương pháp này thường chỉ tạo ra những biến thể của từng mẫu riêng lẻ mà chưa khai thác mối quan hệ giữa các mẫu thuộc những lớp khác nhau.

Vậy thay vì thiết kế các phép biến đổi riêng cho từng loại dữ liệu, tại sao chúng ta không thử kết hợp trực tiếp hai mẫu dữ liệu với nhau?

### Visual elements

- Một thẻ Cat gốc; ba bản biến đổi lật ngang, xoay nhẹ (ví dụ 15°), thay đổi kích thước (ví dụ 85% trong khung), đều mang nhãn Cat. Mũi tên từ mẫu gốc sang các biến thể, nhãn thao tác.
- Cặp thẻ Cat và ảnh X-quang sơ đồ tự dựng; mũi tên xoay 180°, dấu tích cho bài toán phân loại Cat, dấu X cho tình huống X-quang có nhãn phụ thuộc hướng. Chú thích nhỏ “orientation-sensitive task”.
- Biểu tượng chuyên gia y khoa, cụm biểu tượng phép xoay/lật/scale kèm dấu hỏi. Từ khóa “Dataset-dependent”, “Requires expert knowledge”. Cuối scene có ảnh Cat, Dog, dấu cộng, dấu bằng và dấu hỏi.

### Layout

- Giai đoạn đầu: ảnh gốc bên trái, ba biến thể thẳng hàng bên phải. Giai đoạn X-quang: hai cột cân đối, mỗi cột có ảnh trên và kết quả xoay bên dưới hoặc ngay trong cùng khung để dễ so sánh.
- Khi quay lại nhóm Cat, xếp lại thành lưới gọn ở giữa. Cuối scene chỉ còn biểu thức ảnh Cat + ảnh Dog = ? trên trục ngang; giữ Cat bên trái, Dog bên phải trước khi tái bố trí.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–10s | Hiện “Data Augmentation”; sao chép Cat và lần lượt flip, rotate nhẹ, scale; nhãn Cat hiện ngay dưới từng bản sao, không đổi theo phép biến đổi. |
| 10–20s | Fade các bản sao. Đặt Cat và X-quang cạnh nhau, cùng hiện cung xoay 180° và thực hiện xoay đồng bộ. Dấu tích xanh xuất hiện bên Cat, dấu X đỏ bên ví dụ X-quang có nhãn phụ thuộc hướng. |
| 20–28s | Giữ hai kết quả đủ lâu, viết “Dataset-dependent”; thu nhỏ chúng, hiện chuyên gia cùng dấu hỏi trên ba phép biến đổi; viết “Requires expert knowledge”. |
| 28–36s | Quay lại nhóm Cat và ba biến thể. Khoanh cả nhóm bằng một khung, pulse các nhãn Cat; làm nổi bật “Same class”. Sau đó fade ba bản sao. |
| 36–45s | Đưa Dog từ ngoài khung vào; hai thẻ di chuyển gần nhau, hiện dấu +, = và ?. Giữ dấu hỏi khi đọc câu cuối của narration. |

### Timing

- Timeline tuyệt đối: **01:20–02:05**; tổng **45s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Câu hỏi đã nằm ở đoạn cuối narration gốc, không thêm câu mới. Giữ nguyên Cat/Dog và dấu hỏi; trong Scene 04 dấu hỏi được thay bằng ảnh tổng hợp, không đổi cặp ảnh.

---

## Scene 04 — 2.2. Giới thiệu Mixup

**Mốc video:** 02:05–02:50 · **Thời lượng:** 45 giây

### Objective

Giới thiệu Mixup như nguyên lý kết hợp hai mẫu và nhãn, có thể kết hợp khác lớp, không phụ thuộc vào một phép biến đổi chuyên biệt; tạo trực giác về các mẫu nằm giữa trước khi trình bày công thức.

### Narration

Năm 2018, trong bài báo *mixup: Beyond Empirical Risk Minimization*, các tác giả đề xuất một nguyên lý học đơn giản nhưng hiệu quả, gọi là Mixup.

Thay vì tạo ra những biến thể từ từng mẫu dữ liệu riêng lẻ, Mixup tạo ra các mẫu huấn luyện mới bằng cách kết hợp hai mẫu dữ liệu, ngay cả khi chúng thuộc những lớp khác nhau.

Chẳng hạn, chúng ta có thể kết hợp một hình ảnh con mèo với một hình ảnh con chó để tạo ra một hình ảnh mang đặc điểm của cả hai.

Điểm đặc biệt là Mixup không chỉ kết hợp dữ liệu đầu vào, mà còn kết hợp cả nhãn tương ứng của chúng.

Hơn nữa, nguyên lý kết hợp tuyến tính này không đòi hỏi phải thiết kế các phép biến đổi riêng cho từng loại dữ liệu, nên có thể áp dụng cho cả hình ảnh, âm thanh và dữ liệu dạng bảng. Đây chính là tính Data-agnostic của Mixup.

Bằng cách đó, mô hình không chỉ học từ những mẫu dữ liệu ban đầu, mà còn học cách đưa ra dự đoán tại những mẫu nằm giữa chúng.

*Câu chuyển tiếp nguyên văn:*

Vậy cụ thể những dữ liệu này được tạo ra như thế nào?

### Visual elements

- Tiêu đề ngắn “mixup” và dòng nguồn “Zhang et al., ICLR 2018”. Hai ảnh gốc Cat/Dog, ảnh hỗn hợp ở giữa, hai mũi tên đi từ ảnh gốc đến ảnh kết quả.
- Nhãn Cat, Dog dưới ảnh gốc; dưới ảnh hỗn hợp là thanh nhãn kết hợp hai màu (không số, không công thức). Mũi tên riêng cho nhãn và từ “Mix”.
- Biểu tượng ảnh, waveform âm thanh, bảng dữ liệu; từ khóa “Data-agnostic”, ba mũi tên và dấu tích. Ba biểu tượng chỉ đại diện các loại dữ liệu, không ngụ ý tất cả dữ liệu đều áp dụng hiệu quả như nhau.

### Layout

- Hai ảnh gốc nằm ở trái/phải, ảnh Mixup ở trung tâm, cùng kích thước; nhãn nằm ngay bên dưới. Hai tầng mũi tên: tầng ảnh và tầng nhãn, tránh cắt qua ảnh.
- Sau khi giới thiệu nhãn, thu nhỏ nhóm ảnh lên nửa trên. “Data-agnostic” đặt giữa nửa dưới, ba biểu tượng nằm thành hàng ngang. Cuối scene đưa nhóm ảnh trở lại trung tâm.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Dấu hỏi từ Scene 03 fade out; hiện “mixup”, dòng paper nhỏ. Dịch ảnh gốc sang trái/phải để mở chỗ ở giữa. |
| 7–17s | Hai mũi tên hội tụ tại ảnh tổng hợp. Fade in ảnh thực sự được nội suy từ hai mảng pixel. Giữ nguyên ảnh gốc; thay ảnh giữa từ thiên Cat sang cân bằng rồi thiên Dog. Không hiện tỷ lệ. |
| 17–26s | Hiện nhãn Cat/Dog và hai mũi tên tầng dưới. Tạo thanh nhãn hai màu ở giữa, cập nhật tỷ lệ màu đồng thời với ảnh; viết “Mix”. Không diễn giải one-hot hay công thức sớm. |
| 26–37s | Thu nhỏ nhóm ảnh lên trên; viết “Data-agnostic”, vẽ ba mũi tên đến biểu tượng ảnh/waveform/bảng, mỗi biểu tượng xuất hiện kèm dấu tích. |
| 37–45s | Fade các biểu tượng; trở lại bộ ba ảnh, cho ảnh giữa biến đổi nhẹ để nhấn mạnh học ở giữa các mẫu. Giữ bộ ba khi đọc câu hỏi cuối. |

### Timing

- Timeline tuyệt đối: **02:05–02:50**; tổng **45s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Giữ câu chuyển tiếp gốc. Fade chữ Data-agnostic; kéo hai ảnh gốc lên vị trí chuẩn của Scene 05, giữ ảnh tổng hợp làm đối tượng đích. Scene kế bắt đầu gắn ký hiệu toán học.

---

# PHẦN 3 — CƠ CHẾ HOẠT ĐỘNG CỦA MIXUP

## Scene 05 — 3.1. Nội suy dữ liệu đầu vào – Input Interpolation

**Mốc video:** 02:50–03:35 · **Thời lượng:** 45 giây

### Objective

Giải thích cụ thể nội suy đầu vào bằng tổ hợp lồi: hệ số thuộc [0,1], cùng phép tính áp dụng cho từng pixel và từng kênh RGB; người xem thấy cách tạo đúng ảnh Mixup chứ không hiểu nhầm là ghép hai nửa ảnh.

### Narration

Để hiểu cách Mixup hoạt động, hãy sử dụng hai hình ảnh chó và mèo được lấy từ tập huấn luyện CIFAR-10, tập này gồm 10 lớp đối tượng. Hai hình ảnh này lần lượt được ký hiệu là (x\_i) và (x\_j).

Thay vì đưa riêng từng hình ảnh vào mạng nơ-ron, chúng ta sẽ kết hợp chúng thành một hình ảnh mới.

Để thực hiện điều đó, Mixup sử dụng một hệ số lambda có giá trị nằm trong khoảng từ 0 đến 1\.

Hình ảnh mới được tạo ra bằng cách nhân hình ảnh thứ nhất với lambda, nhân hình ảnh thứ hai với một trừ lambda, rồi cộng hai kết quả lại với nhau.

Giả sử lambda bằng 0.7.

Khi đó, hình ảnh mới được tạo thành từ 70% giá trị pixel của hình ảnh thứ nhất và 30% giá trị pixel của hình ảnh thứ hai.

Quá trình này được thực hiện trên từng pixel và từng kênh màu RGB tương ứng của hai hình ảnh.

Kết quả là một hình ảnh tổng hợp chứa thông tin của cả hai mẫu ban đầu.

### Visual elements

- Hai ảnh CIFAR-10 cố định 32×32 RGB, Cat $x_i$, Dog $x_j$; thẻ nhỏ “CIFAR-10 · 10 classes”. Công thức $\tilde{x}=\lambda x_i+(1-\lambda)x_j$, $0\leq\lambda\leq1$, rồi $\lambda=0.7$ và $\tilde{x}=0.7x_i+0.3x_j$.
- Hai ô zoom lấy cùng tọa độ pixel $(r,c)$ trên hai ảnh; một pixel minh họa dạng vector RGB. Ví dụ tính minh họa riêng: $(200,100,50)$ và $(100,200,150)$ cho kết quả $(170,130,80)$ với trọng số 0.7/0.3. Nếu dùng pixel của ảnh thật, đọc giá trị từ chính mảng ảnh, không gắn số minh họa này lên pixel thật khi không trùng.
- Mảng/lưới pixel đầu ra, mũi tên từ hai ảnh gốc đến ảnh kết quả; nhãn “70% / 30% pixel values”. Không chia hình thành hai vùng 70% và 30%.

### Layout

- Đặt Cat trái, Dog phải, công thức ở giữa phía trên. Ảnh kết quả ở giữa phía dưới hoặc cùng hàng khi công thức đủ chỗ. Cùng tỷ lệ hiển thị và viền cho ba ảnh.
- Khi zoom, thu nhỏ ảnh gốc lên trên; hai ô phóng to nằm trái/phải, phép tính RGB chính giữa hoặc trên một dòng phía dưới, vẫn chừa vùng phụ đề. Sau minh họa RGB, thu lại về ba ảnh ban đầu.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Hiện tên CIFAR-10, gắn $x_i$ dưới Cat và $x_j$ dưới Dog. Hiện đích ảnh mới ở giữa. |
| 7–15s | Viết công thức theo cụm $\lambda x_i$, dấu +, $(1-\lambda)x_j$; màu hệ số theo lớp. Hiện khoảng giá trị lambda, mũi tên từ từng ảnh vào hạng tương ứng. |
| 15–22s | Gắn $\lambda=0.7$, transform biểu thức thành trọng số 0.7/0.3; xuất hiện nhãn phần đóng góp 70% và 30% cạnh mũi tên. |
| 22–35s | Đánh dấu cùng vị trí pixel trên hai ảnh, zoom bằng hai cửa sổ hoặc bản sao nearest-neighbor. Hiện 3 kênh RGB, phép nhân và cộng tương ứng; highlight từng kênh R, G, B theo thứ tự. Hiện màu pixel kết quả. |
| 35–42s | Thu nhỏ ô zoom, mô phỏng phép tính áp dụng trên toàn bộ lưới bằng ánh sáng quét nhẹ; hiện ảnh kết quả thật ở giữa với lambda 0.7. |
| 42–45s | Giữ ảnh kết quả và công thức, làm mờ lưới pixel; chừa khoảng trống ngay dưới ảnh cho nhãn mới. |

### Timing

- Timeline tuyệt đối: **02:50–03:35**; tổng **45s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Không có câu chuyển tiếp riêng trong script. Giữ $\tilde{x}$ và hai ảnh gốc, thu công thức đầu vào lên cao; Scene 06 mở bằng chính câu hỏi “chúng ta nên gán nhãn gì…?” của narration mục 3.2.

---

## Scene 06 — 3.2. Nội suy nhãn – Label Interpolation

**Mốc video:** 03:35–04:25 · **Thời lượng:** 50 giây

### Objective

Giải thích vì sao không nên gán một hard label đơn lẻ cho ảnh nội suy, cách tạo soft label trên 10 lớp với cùng lambda, và việc sử dụng cặp dữ liệu–nhãn mới để huấn luyện mà không đổi kiến trúc network.

### Narration

Nhưng một câu hỏi quan trọng xuất hiện: chúng ta nên gán nhãn gì cho hình ảnh mới này?

Nếu chỉ gán nhãn Cat, chúng ta sẽ bỏ qua phần thông tin đến từ hình ảnh con chó.

Nếu chỉ gán nhãn Dog, điều đó cũng không phản ánh đúng cách hình ảnh được tạo ra.

Vì vậy, Mixup sử dụng chính hệ số lambda để kết hợp hai nhãn ban đầu.

Với lambda bằng 0.7, nhãn mới sẽ có giá trị 0.7 tại lớp Cat, 0.3 tại lớp Dog và bằng 0 tại tất cả các lớp còn lại.

Thay vì yêu cầu mô hình dự đoán chắc chắn một lớp duy nhất, chúng ta cung cấp cho nó một mục tiêu mềm, hay Soft Label.

Điều quan trọng là tỷ lệ kết hợp của dữ liệu đầu vào và tỷ lệ kết hợp của nhãn luôn được xác định bởi cùng một giá trị lambda.

Hình ảnh tổng hợp và Soft Label tương ứng sau đó được sử dụng để huấn luyện mô hình như những mẫu dữ liệu thông thường. Mixup không cần thay đổi kiến trúc mạng nơ-ron, mà chỉ thay đổi cách tạo dữ liệu đầu vào và nhãn huấn luyện.

*Câu chuyển tiếp nguyên văn:*

Nhưng tại sao chúng ta lại chọn lambda bằng 0.7? Liệu Mixup có luôn kết hợp hai mẫu theo cùng một tỷ lệ không?

### Visual elements

- Ảnh Mixup từ Scene 05, hai nhãn ứng viên Cat/Dog kèm dấu hỏi; vector $y_i=[0,0,0,1,0,0,0,0,0,0]$, $y_j=[0,0,0,0,0,1,0,0,0,0]$.
- Công thức $\tilde{y}=\lambda y_i+(1-\lambda)y_j$; $0.7y_i+0.3y_j=[0,0,0,0.7,0,0.3,0,0,0,0]$. Thanh vector 10 ô đồng kích thước, highlight Cat và Dog. Biểu đồ cột 10 lớp, y-axis 0–1, nhãn “Soft label (target)”.
- Thanh điều khiển lambda và giá trị cập nhật liên tục, ảnh Mixup cùng các cột thay đổi đồng bộ. Neural network giống Scene 01; mũi tên input $\tilde{x}$, output $f(\tilde{x})$, target $\tilde{y}$ đi vào Loss, không đưa nhãn vào input network.

### Layout

- Đầu scene ảnh hỗn hợp ở trung tâm, nhãn ứng viên hai bên. Sau đó đưa ảnh Cat/Dog lên hai góc trên, ảnh hỗn hợp nằm giữa; hai vector nhãn dưới ảnh tương ứng, công thức cộng nằm giữa phía dưới.
- Sau khi tạo soft label, chuyển vector thành chart ở nửa phải, ảnh Mixup và thanh lambda ở nửa trái. Cuối scene thu gọn chart thành thẻ target, network xuất hiện ở giữa và loss ở bên phải.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–8s | Hiện “Cat?” rồi “Dog?” dưới ảnh. Highlight phần thông tin đối lập trong ảnh và làm mờ từng lựa chọn, biểu thị hard label không phản ánh đầy đủ tỷ lệ. |
| 8–15s | Hai ảnh gốc rõ trở lại, tạo hai hàng 10 ô one-hot; hiện tên lớp tại hai ô bằng 1, các ô còn lại bằng 0. Viết công thức nội suy nhãn. |
| 15–23s | Nhân vector Cat với 0.7, Dog với 0.3 bằng đổi các ô nổi bật; cộng theo từng vị trí thành vector kết quả. Giữ các số 0 và ghi “Soft Label”. |
| 23–30s | Transform các ô vector thành cột tương ứng trên trục 0–1. Highlight Cat 0.7 và Dog 0.3, các lớp còn lại có giá trị 0. |
| 30–40s | Hiện thanh lambda, đưa từ 0.7 lên 1 rồi quét từ 1 xuống 0; hình ảnh và hai cột cập nhật chung. Tại 1 chỉ Cat; tại 0 chỉ Dog; giữ ngắn tại 0.5. Ghi lại $\lambda$ cho cả ảnh và nhãn để nhấn mạnh đồng bộ. |
| 40–47s | Thu ảnh/target thành cặp $ (\tilde{x},\tilde{y})$; đưa ảnh vào network, đầu ra và target cùng vào loss. Hiện “Same architecture”. |
| 47–50s | Fade network và loss, giữ giá trị lambda và công thức; khi đọc câu hỏi chuyển tiếp, biến thanh điều khiển thành dấu hỏi cạnh lambda. |

### Timing

- Timeline tuyệt đối: **03:35–04:25**; tổng **50s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Giữ câu chuyển tiếp gốc về lý do chọn 0.7. Di chuyển thanh lambda xuống dưới, chuẩn bị vùng đồ thị Beta ở trên; ảnh Cat/Dog vẫn dùng chung ở Scene 07.

---

# PHẦN 4 — ĐIỀU KHIỂN MỨC ĐỘ NỘI SUY

## Scene 07 — 4. Điều khiển mức độ nội suy (Controlling Mixup Strength)

**Mốc video:** 04:25–05:10 · **Thời lượng:** 45 giây

### Objective

Phân biệt lambda là tỷ lệ được lấy mẫu với alpha là siêu tham số của phân phối Beta đối xứng; trực quan hóa tác động của alpha nhỏ, bằng 1 và lớn tới mức độ trộn, kể cả giới hạn ERM khi alpha tiến về 0.

### Narration

Trong thực tế, Mixup không sử dụng một tỷ lệ kết hợp cố định.

Thay vào đó, lambda được lấy mẫu ngẫu nhiên từ một phân phối gọi là Beta Distribution, với alpha là tham số điều khiển mức độ nội suy.

Khi alpha nhỏ, những hình ảnh được tạo ra thường giống với một trong hai hình ảnh ban đầu. Khi alpha tiến về 0, Mixup dần trở về ERM.

Khi alpha bằng 1, các tỷ lệ kết hợp được lựa chọn theo phân phối đều.

Còn khi alpha lớn, hai hình ảnh có xu hướng được kết hợp với tỷ lệ gần bằng nhau hơn.

Như vậy, chỉ bằng cách thay đổi alpha, chúng ta có thể điều khiển mức độ kết hợp giữa các mẫu dữ liệu.

*Câu chuyển tiếp nguyên văn:*

Tới đây, có lẽ các bạn đã phần nào hiểu được cách Mixup tạo dữ liệu. Nhưng chúng ta lại có một thắc mắc mới, đó là: tại sao việc huấn luyện trên những hình ảnh tổng hợp như vậy lại có thể giúp mô hình tổng quát hóa tốt hơn?

### Visual elements

- Công thức $\lambda\sim\mathrm{Beta}(\alpha,\alpha)$, $\alpha>0$. Đồ thị mật độ trên trục ngang lambda 0–1, trục đứng “Density”. Ba cấu hình $\alpha=0.2,1,8$; vạch mốc 0, 0.5, 1.
- Một hàng 5–7 thẻ ảnh Mixup ứng với các lambda lấy mẫu minh họa của từng cấu hình, có nhãn lambda nhỏ. Dùng seed cố định hoặc các phân vị cố định ghi “representative quantiles”; không gọi phân vị là mẫu ngẫu nhiên. Có marker trên trục cho các lambda đang hiển thị, nếu dùng lấy mẫu thật.
- Chú thích ngắn “Near endpoints”, “Uniform”, “Near 0.5”; chữ $\alpha\to0$: “Recovers ERM”.

### Layout

- Công thức và giá trị alpha ở dải trên, đồ thị ở nửa trên giữa; ảnh Cat/Dog nhỏ ở hai đầu hàng ảnh nửa dưới. Hàng ảnh kết quả luôn cùng vị trí khi đổi alpha, để người xem so sánh.
- Giữ trục ngang chung; chọn miền y đủ nhìn đường α=1 và đỉnh α=8; nếu α=0.2 vượt giới hạn y, cắt hiển thị gần biên có ghi “density diverges near endpoints” hoặc mũi tên chỉ lên, không vẽ mật độ hữu hạn giả tại 0/1.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Xóa dấu hỏi; viết công thức Beta. Hiện alpha và lambda khác màu/kiểu chữ, vẽ trục. Hàng ảnh chưa xuất hiện cho tới khi có mẫu. |
| 7–19s | Vẽ đường alpha=0.2 dạng chữ U, đặt các marker lấy mẫu gần hai đầu (theo bộ mẫu minh họa đã chọn); tạo hàng ảnh tương ứng. Highlight các ảnh gần ảnh gốc. Hiện mũi tên $\alpha\to0$ và chữ “ERM (limit)”; không gán alpha=0 trực tiếp vào Beta. |
| 19–27s | Transform đồ thị sang đường phẳng ở mật độ 1; cập nhật marker và ảnh cho alpha=1; hiện “Uniform”, không nói các mẫu ngẫu nhiên buộc phải cách đều nhau. |
| 27–36s | Transform sang đường tập trung quanh 0.5 với alpha=8; cập nhật ảnh hầu hết cân bằng hơn. Hiện “Near 0.5”. Giữ hai ảnh gốc để đối chiếu. |
| 36–45s | Highlight giá trị alpha và dải ảnh, rồi thu gọn đồ thị; fade các thông tin phụ khi đọc câu hỏi vì sao Mixup giúp generalization. Hai ảnh gốc còn lại. |

### Timing

- Timeline tuyệt đối: **04:25–05:10**; tổng **45s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Dùng câu hỏi cuối gốc. Match cut hai ảnh Cat/Dog thành hai điểm dữ liệu A/B, biến hàng ảnh nội suy thành các chấm mờ rồi xóa để Scene 08 bắt đầu từ đúng hai mẫu gốc.

---

# PHẦN 5 — TÁC DỤNG CỦA MIXUP – REGULARIZATION

## Scene 08 — 5.1. Cơ chế regularization của Mixup

**Mốc video:** 05:10–06:10 · **Thời lượng:** 60 giây

### Objective

Làm rõ cơ chế regularization: ERM giám sát tại các điểm quan sát, còn Mixup bổ sung mục tiêu tại các điểm nội suy; những dự đoán không phù hợp với mục tiêu trung gian bị loss phạt nhiều hơn, từ đó khuyến khích hành vi gần tuyến tính mà không đổi kiến trúc.

### Narration

Để hiểu tại sao Mixup có thể cải thiện khả năng tổng quát hóa, hãy quay lại hạn chế của ERM mà chúng ta đã đề cập ở đầu video.

Giả sử chúng ta có hai điểm dữ liệu thuộc hai lớp khác nhau. Khi huấn luyện bằng ERM, mô hình chỉ cần tối thiểu hóa sai số tại hai điểm này.

Điều đó có nghĩa là tồn tại nhiều hàm dự đoán khác nhau có thể đưa ra kết quả chính xác tại hai điểm huấn luyện, nhưng lại có hành vi hoàn toàn khác nhau trong khoảng không gian giữa chúng.

Mixup giải quyết vấn đề này bằng cách tạo thêm các mẫu trung gian cùng với những nhãn được nội suy tương ứng.

Lúc này, mô hình không chỉ cần dự đoán chính xác tại hai điểm ban đầu mà còn cần đưa ra những dự đoán phù hợp với các nhãn trung gian.

Những hàm dự đoán có sự dao động mạnh hoặc sai lệch nhiều so với các mục tiêu trung gian sẽ phải chịu giá trị hàm mất mát lớn hơn.

Thông qua quá trình tối thiểu hóa hàm mất mát, Mixup khuyến khích mô hình học những hàm dự đoán có sự chuyển tiếp gần tuyến tính giữa các mẫu huấn luyện, thay vì những hành vi phức tạp không cần thiết.

Bằng cách đó, Mixup gián tiếp kiểm soát độ phức tạp của hàm mà mô hình học được mà không cần thay đổi kiến trúc mạng nơ-ron.

Đây chính là cách Mixup đóng vai trò như một phương pháp Regularization.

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

- Timeline tuyệt đối: **05:10–06:10**; tổng **60s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Không có câu chuyển tiếp riêng trong script. Giữ đoạn nội suy và thay hai điểm B/A bằng ảnh Dog/Cat tương ứng; đảo hướng hiển thị cho Scene 09 bằng cách cho lambda giảm từ 1 xuống 0 (Cat → Dog). Câu mở đầu Scene 09 tiếp nối nội dung regularization.

---

## Scene 09 — 5.2. Ảnh hưởng của Mixup đến hành vi dự đoán

**Mốc video:** 06:10–06:55 · **Thời lượng:** 45 giây

### Objective

Minh họa hai mô hình cùng kiến trúc nhận cùng một ảnh nội suy nhưng có thể cho hành vi xác suất khác nhau; Mixup khuyến khích chuyển tiếp mềm giữa hai lớp và giảm dự đoán bất thường dọc hướng nội suy.

### Narration

Vậy tác dụng Regularization này ảnh hưởng như thế nào đến hành vi dự đoán của mô hình?

Hãy xét hai mô hình có cùng kiến trúc mạng nơ-ron, một được huấn luyện bằng ERM và một được huấn luyện bằng Mixup.

Khi di chuyển từ một mẫu thuộc lớp A đến một mẫu thuộc lớp B, mô hình được huấn luyện bằng ERM có thể thay đổi dự đoán một cách đột ngột, thậm chí đưa ra dự đoán thuộc một lớp hoàn toàn không liên quan đến hai mẫu ban đầu.

Ngược lại, do được huấn luyện trên các mẫu trung gian cùng với Soft Label tương ứng, mô hình Mixup được khuyến khích tạo ra sự chuyển tiếp xác suất mượt mà hơn giữa hai lớp.

Nhờ đó, những thay đổi nhỏ của dữ liệu đầu vào dọc theo hướng nội suy ít có khả năng dẫn đến những thay đổi lớn và bất thường trong kết quả dự đoán.

Nói cách khác, Mixup không chỉ giúp mô hình học cách phân loại từng mẫu dữ liệu, mà còn giúp mô hình học cách chuyển tiếp dự đoán giữa các mẫu đó một cách ổn định hơn.

### Visual elements

- Hai panel “ERM” (xám) và “Mixup” (xanh lá); hai biểu tượng network giống hệt nhau với nhãn “Same architecture”. Hai bản sao của đúng cùng một ảnh $x(\lambda)$ tại mọi frame; ảnh gốc Cat/Dog ở hai đầu thanh lambda chung.
- Hai biểu đồ xác suất dự đoán 10 lớp, cùng thứ tự lớp, cùng giới hạn 0–1. Cat, Dog được tô theo màu lớp; ví dụ Frog (lớp không liên quan) dùng màu tím. Nhãn “Model prediction (illustrative)” ở cả hai, không gọi là soft label.
- Một chuỗi xác suất minh họa được định nghĩa trước, không phải output thực nghiệm. Ví dụ ở các lambda 1, 0.75, 0.5, 0.25, 0: ERM có thể cho các bộ (Cat, Dog, Frog) lần lượt (0.95,0.04,0.01), (0.85,0.10,0.05), (0.15,0.20,0.65), (0.05,0.93,0.02), (0.02,0.97,0.01); Mixup lần lượt (0.95,0.04,0.01), (0.73,0.25,0.02), (0.48,0.50,0.02), (0.24,0.74,0.02), (0.02,0.97,0.01). Các lớp khác bằng 0 trong ví dụ đơn giản này. Nội suy giữa các mốc theo cách liên tục, tạo vùng chuyển nhanh hơn cho ERM; tổng xác suất luôn bằng 1.
- Nhãn “Abrupt changes / Unrelated class” và “Smoother transition”; vòng sáng highlight lớp có xác suất lớn nhất, với dấu ghi “argmax” nếu cần.

### Layout

- Chia đôi màn hình thành hai panel có vị trí tương ứng: tên phương pháp ở trên, network nhỏ và ảnh ở giữa, biểu đồ 10 cột bên dưới ảnh. Thanh lambda nằm trên đường phân cách hoặc ngay trên hai panel; chỉ một giá trị dùng chung.
- Giữ các trục và cột cố định, chỉ cập nhật chiều cao cột. Hai ảnh phải đồng kích thước và cùng dữ liệu, không để chuyển động khác nhau làm sai phép so sánh.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Hiện hai network cùng kiến trúc và tên phương pháp. Fade in hai ảnh Cat giống nhau cùng chart ban đầu; hiện slider lambda=1. |
| 7–16s | Cho lambda giảm từ 1 về khoảng 0.75; ảnh thay đồng bộ, biểu đồ mỗi bên cập nhật theo dữ liệu minh họa của nó. |
| 16–25s | Tiếp tục đến quanh 0.5; bên ERM cho cột Frog tăng nhanh và trở thành argmax trong ví dụ. Dừng ngắn, highlight cột này và nhãn “Unrelated class”. Bên Mixup hai cột Cat/Dog chuyển tiếp từ từ, không ép chính xác bằng target. |
| 25–35s | Tiếp tục giảm lambda về 0; ERM có thể chuyển nhanh về Dog, Mixup tăng Dog mượt hơn. Hiện nhãn “Smoother transition” bên phải. |
| 35–41s | Lặp ngắn một đoạn lambda nhỏ quanh vùng trung gian để so sánh độ thay đổi của prediction với cùng input thay đổi nhẹ. Không diễn giải thành bảo đảm robustness ở mọi hướng. |
| 41–45s | Dừng chart và highlight hai panel; fade ảnh/network, giữ nhãn ERM/Mixup cho Scene 10. |

### Timing

- Timeline tuyệt đối: **06:10–06:55**; tổng **45s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Không có câu chuyển tiếp riêng. Hai panel giữ nguyên vị trí, biểu đồ và ảnh thu nhỏ rồi biến mất; thay bằng hai đồ thị không gian dữ liệu 2D. Scene 10 mở bằng câu hỏi về ý nghĩa của tính ổn định đối với generalization.

---

## Scene 10 — 5.3. Từ Regularization đến Generalization

**Mốc video:** 06:55–07:30 · **Thời lượng:** 35 giây

### Objective

Kết nối regularization với giảm ghi nhớ/overfitting và khả năng generalization trong trường hợp minh họa; phân biệt việc thay đổi dữ liệu với hình phạt L1/L2 trên trọng số; nhắc giới hạn underfitting khi nội suy quá mạnh.

### Narration

Vậy sự ổn định trong hành vi dự đoán có ý nghĩa gì đối với khả năng tổng quát hóa?

Bằng cách khuyến khích mô hình học những mối quan hệ đơn giản và ổn định hơn giữa các mẫu dữ liệu, Mixup có thể hạn chế hiện tượng ghi nhớ dữ liệu huấn luyện, từ đó giảm Overfitting và cải thiện Generalization.

Điểm đặc biệt là, khác với L1 hay L2 Regularization, Mixup không trực tiếp bổ sung một thành phần phạt lên trọng số của mô hình.

Thay vào đó, Mixup thực hiện Regularization bằng cách thay đổi chính dữ liệu và nhãn được sử dụng trong quá trình huấn luyện.

Tuy nhiên, nếu mức độ nội suy quá mạnh, mô hình có thể gặp khó khăn khi học những đặc điểm cần thiết của dữ liệu, dẫn đến Underfitting.

*Câu chuyển tiếp nguyên văn:*

Những phân tích trên cho chúng ta trực giác về hiệu quả của Mixup. Nhưng liệu những lợi ích này có thực sự xuất hiện trong các thực nghiệm?

### Visual elements

- Hai đồ thị 2D cùng bộ training/test points, cùng giới hạn trục, decision boundary ERM phức tạp và Mixup đơn giản hơn trong ví dụ. Training points ký hiệu đặc, test points viền rỗng; các lỗi test có dấu X nhỏ.
- Biểu đồ cột Training Error/Test Error minh họa (trục chung, không lấy số thực nghiệm); để thấy trường hợp gap nhỏ hơn đi kèm test error tốt hơn, có thể dùng các mức ERM train 0%, test 25%, Mixup train 0%, test 8.3% tương ứng cùng 12 điểm test với 3 và 1 điểm lỗi. Nếu chọn số khác, phải khớp điểm hiển thị, luôn ghi “Toy example”.
- Hai thẻ công thức: L1/L2 $J(\theta)=R_{\mathrm{emp}}(\theta)+\gamma\Omega(\theta)$, với $\Omega=\|\theta\|_1$ hoặc $\|\theta\|_2^2$ trên trọng số được regularize; Mixup $R_{\mathrm{mix}}(\theta)=\mathbb{E}[\ell(f_\theta(\tilde x),\tilde y)]$ (kỳ vọng theo cặp mẫu và lambda). Highlight penalty đối lập với cặp dữ liệu–nhãn. $\gamma$ là hệ số phạt, không trùng ký hiệu lambda của Mixup.
- Hình minh họa underfitting: một ranh giới quá đơn giản bỏ sót cả một số điểm huấn luyện, hoặc đồ thị dự đoán bị làm phẳng quá mức; từ khóa “Underfitting”.

### Layout

- Giữ hai panel như Scene 09. Ở lượt đầu, hai scatter plot nằm cạnh nhau, chú giải test/training chung; chart nhỏ xuất hiện bên dưới hoặc thay thế hai scatter plot sau khi test points được kiểm tra.
- Chuyển sang hai thẻ so sánh L1/L2 và Mixup; chỉ giữ công thức ngắn và thành phần được highlight. Lượt cuối một đồ thị underfit lớn ở giữa, giảm chữ phụ để giữ tốc độ.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–6s | Vẽ hai boundary và cùng bộ điểm huấn luyện, highlight những điểm được phân loại đúng ở cả hai ví dụ. |
| 6–13s | Thêm cùng một bộ test points vào hai panel; đánh dấu điểm sai (3/12 bên ERM, 1/12 bên Mixup nếu dùng số đề xuất). Thu các điểm thành hai cặp cột train/test, dùng dấu ngoặc chỉ Generalization Gap. |
| 13–23s | Fade scatter/chart. Chia đôi thẻ: L1/L2 hiện risk và penalty; Mixup hiện cặp $(\tilde{x},\tilde{y})$ đi vào loss, highlight rằng phần thay đổi là dữ liệu/target. |
| 23–30s | Giữ thẻ Mixup, chuyển sang ranh giới quá đơn giản, đánh dấu một số training points bị phân loại sai. Hiện “Underfitting” và ghi “Too strong interpolation (possible)”. |
| 30–35s | Fade hình underfit khi đọc câu hỏi chuyển tiếp; giữ tên ERM/Mixup và màu phương pháp để chuẩn bị biểu đồ test error thực nghiệm. |

### Timing

- Timeline tuyệt đối: **06:55–07:30**; tổng **35s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Giữ câu hỏi cuối gốc. Biến hai cột minh họa thành hai ô legend ERM/Mixup, xóa toàn bộ giá trị minh họa trước khi biểu đồ paper xuất hiện; Scene 11 phải được nhận diện rõ là kết quả thực nghiệm có nguồn.

---

# PHẦN 6 — KẾT QUẢ THỰC NGHIỆM VÀ KẾT LUẬN

## Scene 11 — 6.1. Thực nghiệm trên CIFAR-10 và CIFAR-100

**Mốc video:** 07:30–08:10 · **Thời lượng:** 40 giây

### Objective

Cung cấp bằng chứng thực nghiệm trong paper cho nhận định Mixup cải thiện test error trên CIFAR-10 và CIFAR-100 trong các thiết lập được khảo sát, không suy rộng thành luôn tốt hơn ERM.

### Narration

Để đánh giá hiệu quả của Mixup, các tác giả thực hiện nhiều thí nghiệm trên các bộ dữ liệu và kiến trúc mạng nơ-ron khác nhau.

Trên CIFAR-10 và CIFAR-100, các tác giả so sánh ERM và Mixup sử dụng ba kiến trúc mạng: PreAct ResNet-18, WideResNet và DenseNet.

Trong các thực nghiệm này, các mô hình được huấn luyện trong 200 epoch, với alpha của Mixup được đặt bằng 1\.

Hãy xét kết quả trên CIFAR-10.

Với PreAct ResNet-18, Mixup giảm tỷ lệ lỗi kiểm thử từ 5.6% xuống còn 4.2%.

Với WideResNet, tỷ lệ lỗi giảm từ 3.8% xuống còn 2.7%.

Xu hướng cải thiện tương tự cũng được quan sát trên CIFAR-100.

Điều này cho thấy Mixup mang lại lợi ích trên nhiều kiến trúc mạng khác nhau trong những thiết lập thực nghiệm được khảo sát.

### Visual elements

- Biểu đồ cột ghép nhóm theo 3 kiến trúc: PreAct ResNet-18, WideResNet-28-10, DenseNet-BC-190. Hai màu: ERM xám, Mixup xanh lá. Trục tung “Test error (%)”, bắt đầu từ 0; giá trị càng thấp càng tốt.
- Số liệu lấy từ `mixup.pdf`, Figure 3(a), trang 5: CIFAR-10: ERM/Mixup lần lượt 5.6/4.2, 3.8/2.7, 3.7/2.7; CIFAR-100: 25.6/21.1, 19.4/17.5, 19.0/16.8. Hai giá trị DenseNet và toàn bộ số CIFAR-100 được bổ sung từ chính Figure 3(a) để hoàn thiện biểu đồ theo script, không phải kết quả tái lập của nhóm.
- Thẻ “200 epochs · Mixup α=1”; nhãn số trên cột; mũi tên giảm 1.4 điểm phần trăm và 1.1 điểm phần trăm tại hai kiến trúc được đọc trong narration CIFAR-10. Nguồn: “Zhang et al., ICLR 2018, Fig. 3(a)”.

### Layout

- Biểu đồ chiếm trung tâm, tên dataset ở trên; thẻ thiết lập nhỏ phía trên chart, legend trên phải. Nguồn ở góc trái dưới vùng nội dung, phía trên phụ đề. Tên architecture dài có thể ngắt dòng; không xoay chữ quá nghiêng.
- Với CIFAR-10 dùng y-axis 0–7%, CIFAR-100 0–30% hoặc miền phù hợp, hiện lại trục và giá trị khi chuyển; không cho người xem so trực tiếp chiều cao cột giữa hai thang đo mà không chú thích. Giữ trật tự các kiến trúc và màu phương pháp.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–8s | Hiện tên dataset CIFAR-10/CIFAR-100, ba architecture, thông tin 200 epochs/α=1 và nguồn. Dựng trục CIFAR-10 và legend. |
| 8–15s | Grow các cột ERM từ baseline 0, hiện giá trị trên đầu cột. Sau đó grow cột Mixup cạnh từng cột ERM, giữ hai bộ giá trị rõ ràng. |
| 15–25s | Highlight nhóm ResNet rồi WideResNet theo lời đọc; làm nổi bật cặp 5.6→4.2 và 3.8→2.7 bằng mũi tên giảm; nhóm DenseNet vẫn có đầy đủ số liệu nhưng không thêm lời đọc. |
| 25–34s | Fade các cột cũ, cập nhật tiêu đề và trục CIFAR-100, grow cột ERM rồi Mixup theo cùng thứ tự. Hiện cả ba cặp số và làm nổi bật xu hướng. |
| 34–40s | Giữ kết quả và nguồn; pulse các cột Mixup thấp hơn trong ba nhóm, rồi fade chart để chuyển sang các đường cong của Figure 2. |

### Timing

- Timeline tuyệt đối: **07:30–08:10**; tổng **40s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Không có câu chuyển tiếp riêng. Giữ màu và legend phương pháp, thay biểu đồ cột bằng trục lambda; nguồn Figure 3(a) phải biến mất rồi đổi thành Figure 2 khi biểu đồ mới xuất hiện.

---

## Scene 12 — 6.2. Liên hệ với tác dụng Regularization

**Mốc video:** 08:10–08:35 · **Thời lượng:** 25 giây

### Objective

Liên hệ trực giác regularization ở Phần 5 với bằng chứng của paper: trên các điểm nội suy được khảo sát, Mixup có ít prediction miss hơn và norm gradient loss đối với input nhỏ hơn so với ERM.

### Narration

Các tác giả còn khảo sát hành vi dự đoán của hai mô hình tại những điểm nằm giữa các mẫu huấn luyện.

Kết quả cho thấy mô hình được huấn luyện bằng Mixup ít đưa ra các dự đoán thuộc những lớp không liên quan đến hai mẫu đang được kết hợp hơn.

Đồng thời, độ lớn gradient của hàm mất mát đối với đầu vào cũng nhỏ hơn tại những điểm trung gian được khảo sát.

Những kết quả này củng cố trực giác rằng Mixup có thể giúp mô hình hành xử ổn định hơn giữa các mẫu dữ liệu.

### Visual elements

- Hai đồ thị tự dựng lại từ Figure 2, trang 4 của `mixup.pdf`: (a) Prediction miss rate (%) theo lambda; (b) gradient norm $\|\nabla_x\ell\|$ theo lambda. Cùng trục x 0–1, trục y có đơn vị phù hợp: % miss và norm, không dùng nhãn accuracy hoặc gradient theo trọng số.
- Đường ERM và Mixup; legend chung xám/xanh lá theo quy ước dự án. Theo hình gốc, hai đường của mỗi biểu đồ tăng lên ở vùng giữa và giảm về hai đầu; Mixup thấp hơn ERM rõ ở vùng giữa. Định nghĩa miss: $\arg\max_k f_k(x)\notin\{\arg\max_k y_{i,k},\arg\max_k y_{j,k}\}$ (lớp dự đoán không thuộc hai lớp gốc). Nhãn nguồn “Zhang et al., ICLR 2018, Fig. 2”.
- Dữ liệu đường cong: nếu chưa có dữ liệu số gốc, digitize từ hình gốc và ghi “Approx. digitized from Fig. 2” hoặc ghi “Qualitative redraw of Fig. 2” nếu chỉ dựng lại xu hướng. Không ghi các số chi tiết tự suy diễn. Nếu dùng kết quả tái lập của nhóm theo lựa chọn của script, thay toàn bộ dữ liệu đường bằng file số thực tế, ghi nguồn nhóm và cấu hình thực nghiệm; không trộn hai nguồn mà không có chú giải.

### Layout

- Hai chart ngang bằng nhau, trái miss rate, phải gradient norm; cùng chiều dài trục lambda, vạch 0, 0.25, 0.5, 0.75, 1. Dùng dải highlight nhẹ ở vùng lambda giữa trên cả hai. Nguồn ở dưới chart, nằm trên phụ đề.
- Tránh đưa công thức định nghĩa miss và gradient quá lớn; chỉ xuất hiện chú giải ngắn theo thời điểm được nói. Hai panel cùng có nhãn ERM/Mixup để người xem nhận ra sự tương ứng.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–6s | Dựng hai trục, nguồn, legend. Hiện hai mẫu đầu mút và một đường nối nhỏ phía trên nếu còn chỗ. |
| 6–13s | Vẽ hai đường miss rate bên trái từ 0 đến 1, highlight vùng giữa; hiện chú thích ngắn “Miss = prediction outside the two source classes”. |
| 13–20s | Vẽ hai đường gradient norm bên phải; highlight độ thấp hơn ở vùng giữa. Chú thích “Gradient w.r.t. input”. Không nói gradient nhỏ chứng minh ổn định trong mọi tình huống. |
| 20–25s | Giữ hai chart đủ để thấy xu hướng; highlight chung vùng nội suy; fade chart nhưng giữ nguồn đến khi chart biến mất. |

### Timing

- Timeline tuyệt đối: **08:10–08:35**; tổng **25s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Không có câu chuyển tiếp riêng. Các đường cong fade out; hai ảnh Cat/Dog xuất hiện trở lại ở đúng vị trí quen thuộc. Scene 13 bắt đầu tóm tắt bằng narration gốc.

---

## Scene 13 — 6.3. Kết luận

**Mốc video:** 08:35–09:05 · **Thời lượng:** 30 giây

### Objective

Khép lại câu chuyện bằng ý tưởng học từ sự kết hợp của các mẫu, nội suy đồng thời đầu vào và nhãn, khuyến khích dự đoán ổn định mà không đổi kiến trúc; nhấn mạnh thông điệp cuối và ghi nguồn.

### Narration

Như vậy, Mixup xuất phát từ một ý tưởng rất đơn giản.

Thay vì chỉ học từ những mẫu dữ liệu có sẵn, hãy để mô hình học thêm từ những sự kết hợp giữa chúng.

Bằng cách nội suy đồng thời dữ liệu đầu vào và nhãn, Mixup mở rộng tập hợp những tình huống mà mô hình được huấn luyện, đồng thời khuyến khích các dự đoán ổn định hơn giữa các mẫu.

Không cần thay đổi kiến trúc mạng nơ-ron, Mixup vẫn có thể đóng vai trò như một phương pháp regularization hiệu quả.

Và đôi khi, để một mô hình học tốt hơn, điều chúng ta cần thay đổi không phải là bản thân mô hình, mà là cách chúng ta cho mô hình nhìn thấy dữ liệu.

### Visual elements

- Hai ảnh Cat/Dog đã dùng xuyên suốt, hàng ảnh nội suy ở các lambda 1, 0.75, 0.5, 0.25, 0 (hoặc 7 mốc nếu bố cục đủ chỗ), thẻ nhãn kết hợp nhỏ dưới ảnh nếu cần.
- Đoạn nối và các điểm dữ liệu trung gian có màu thay đổi theo tỷ lệ hai lớp; hai công thức $\tilde{x}=\lambda x_i+(1-\lambda)x_j$ và $\tilde{y}=\lambda y_i+(1-\lambda)y_j$.
- Network đơn giản tái sử dụng từ Scene 01, nếu đủ chỗ chỉ hiện biểu tượng nhỏ để liên kết thông điệp “Same architecture”. Tiêu đề kết: “MIXUP” và “Beyond Empirical Risk Minimization”.
- Thẻ tài liệu tham khảo: Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz. mixup: Beyond Empirical Risk Minimization. ICLR 2018. arXiv:1710.09412. Thêm nguồn CIFAR-10 nếu dùng dữ liệu: ghi rõ nguồn dữ liệu và URL hoặc thông tin trích dẫn đầy đủ theo bộ dữ liệu thực dùng. Các nguồn khác phát sinh (nếu có) bổ sung vào danh mục cuối hoặc mô tả video.

### Layout

- Đặt Cat bên trái, Dog bên phải; các ảnh hỗn hợp cách đều ở giữa trên cùng một hàng. Khi chuyển thành điểm, giữ trật tự từ Cat đến Dog và đưa đoạn nối lên nửa trên, hai công thức lớn ở nửa dưới vùng nội dung.
- Kết thúc: tiêu đề chính căn giữa, phụ đề tiếng Anh ngay dưới; thông tin bài báo cỡ nhỏ nhưng đọc được dưới tiêu đề. Nếu danh mục dài, dành màn hình riêng hoặc đưa danh mục đầy đủ vào mô tả video như yêu cầu môn học, không ép toàn bộ vào một frame.

### Animation sequence

| Thời gian | Hình ảnh và chuyển động theo narration |
|---|---|
| 0–7s | Fade in hai ảnh gốc. Tạo các ảnh nội suy lần lượt từ Cat đến Dog bằng cách copy từ vị trí hai đầu và biến thành ảnh pixel tương ứng. |
| 7–13s | Thu nhỏ từng thẻ ảnh thành chấm theo đúng trật tự trên đoạn nối; highlight các điểm ở giữa. Giữ hai đầu để người xem nhận ra ý nghĩa. |
| 13–20s | Viết hai công thức cốt lõi; pulse lambda và 1−lambda đồng thời ở hai công thức. Nếu dùng network, hiện nhỏ kèm nhãn “Same architecture”, sau đó fade. |
| 20–26s | Khi đọc thông điệp cuối, làm mờ phần đồ thị, giữ hai điểm/ảnh gốc và một dải điểm trung gian ngắn, transform thành bố cục tiêu đề “MIXUP”. |
| 26–30s | Hiện subtitle “Beyond Empirical Risk Minimization”, thông tin bài báo và nguồn; giữ cuối frame. Không chèn lời đọc mới bắt buộc. |

### Timing

- Timeline tuyệt đối: **08:35–09:05**; tổng **30s**. Các mốc tương đối trong bảng trên đã bao gồm xuất hiện, biến đổi, giữ hình và chuyển cảnh.
- Sử dụng voiceover có sẵn để xác định thời lượng thực tế và điều chỉnh ranh giới các animation beat sao cho đồng bộ với từng đoạn lời thuyết minh tương ứng. Cập nhật timeline nếu thời lượng thực tế khác với thời lượng dự kiến.

### Transition

Đây là scene cuối; không có scene kế tiếp. Giữ end card đến hết timeline rồi fade hoặc hard cut sang đen. Thời gian đọc danh mục nguồn còn ngắn, cần kiểm tra khi ghép âm thanh; xem ghi chú timing.

---

# Ghi chú cần xác nhận trước khi triển khai (không sửa nội dung gốc)

Các ghi chú dưới đây tách riêng khỏi 13 scene. Những nhận định kỹ thuật có mục đích tránh diễn đạt hoặc dựng hình gây hiểu nhầm; không có ghi chú nào được tự động thay thế lời thuyết minh trong `Scripts.md`.

| ID | Vị trí | Điểm cần lưu ý | Đề xuất xử lý |
|---|---|---|---|
| N01 | Đầu file và các tiêu đề phần; Phần 5 | Thời lượng ở đầu file và một số tiêu đề phần còn trống. Tiêu đề Phần 5 ghi 05:45–07:25 (100s), nhưng bảng cuối ghi 05:10–07:30 (140s). | Sử dụng bảng phân bổ cuối file làm timeline tham khảo. Timeline thực tế được xác định dựa trên voiceover có sẵn. Nếu đồng ý, cập nhật các trường trống và mốc Phần 5 trong script. |
| N02 | Toàn bộ; đặc biệt 2.2, 5.1–5.3, 6.3 | Timeline 9:05 nằm trong giới hạn 5–10 phút của đề. Tuy nhiên narration dài và một số scene có nhiều thao tác; Voiceover của tất cả các scene đã được tạo sẵn. Cần kiểm tra thời lượng thực tế và đồng bộ animation tương ứng. Scene 10 chỉ 35s cho cả test points, gap, L1/L2 và underfitting. Scene 13 chỉ còn khoảng 4s cho end card. | Sử dụng trực tiếp voiceover có sẵn, xác định duration và timestamp của từng đoạn lời thuyết minh để điều chỉnh animation. Ưu tiên dùng animation đồng thời với lời đọc, tránh lặp/hold không cần thiết. Nếu phải kéo dài, cập nhật bảng và vẫn giữ dưới 10 phút; không tự cắt lời gốc. Nguồn đầy đủ có thể để trong mô tả video theo đề. |
| N03 | 1.1 | Expected Risk và Empirical Risk không bằng nhau nói chung; empirical risk là đại lượng xấp xỉ dựa trên dữ liệu huấn luyện. Mỗi công thức phải được trình bày liền mạch theo Global Mathematical Typesetting. | Xóa chữ “Approximation” và mũi tên ngang; chuyển trực tiếp Expected Risk sang Empirical Risk bằng `FadeOut` rồi `FadeIn` toàn bộ công thức tại cùng vị trí, tránh chồng ký tự. `TransformMatchingTex` là tùy chọn cho các substring chung khi phù hợp; vẫn dùng substring trong cùng `MathTex` để highlight độc lập. Không đặt dấu bằng giữa hai risk. Thể hiện ý nghĩa xấp xỉ qua lấy mẫu xuống Training Set, công thức $D$ dưới khung và narration; đồng bộ highlight kỳ vọng, $1/n$ cùng phép tổng, rồi Training Set cùng loss theo đúng các cụm lời đọc. |
| N04 | 1.2 và 5.1 | Decision boundary (ranh giới) khác trường xác suất/hàm dự đoán. Một boundary uốn lượn không tự động có nghĩa mọi dự đoán dao động mạnh; ERM cũng không luôn gây overfitting. | Dựng trường xác suất, điểm dò và contour 0.5 trong Scene 02; ở Scene 08 trục đứng là xác suất, không gọi các đường là boundary. Ghi “Illustration”. |
| N05 | 2.1 | Ví dụ xoay ảnh X-quang 180° phụ thuộc nhiệm vụ/nhãn và hướng ảnh; không nên dùng dấu X để kết luận mọi ảnh X-quang xoay đều sai. | Giữ nguyên narration “có thể không phù hợp”; thêm chú thích “orientation-sensitive task” ở ví dụ minh họa. |
| N06 | 2.2, 3.1, 3.2 | “Hai hình ảnh chó và mèo … lần lượt ký hiệu $x_i$ và $x_j$” ở 3.1 có thể khiến hiểu $x_i$ là Dog, trong khi 3.2 cho Cat=0.7 và Dog=0.3 với lambda=0.7. | Đặc tả chọn $x_i$=Cat, $x_j$=Dog để khớp 3.2; không sửa narration. Nên đổi thứ tự từ “chó và mèo” thành “mèo và chó” ở câu đầu 3.1 nếu nhóm duyệt. |
| N07 | 3.1–3.2 | “70% giá trị pixel” không phải 70% số pixel, diện tích ảnh hoặc độ giống ngữ nghĩa. Soft label cũng là mục tiêu được xây dựng từ tỷ lệ trộn, không phải xác suất thật đã biết của ảnh. | Giữ phép tính theo từng RGB, không dùng mask cắt ảnh; ghi “target” cho soft label và “prediction” cho đầu ra. |
| N08 | 4 | Beta(α,α) chỉ định nghĩa với α>0; α=0 là giới hạn, không phải cấu hình phân phối hợp lệ. Với α<1 mật độ phân kỳ gần hai biên; α=1 là mật độ đều chứ không bảo đảm các mẫu hữu hạn cách đều. | Vẽ trên miền mở (0,1) ở hai biên, chú thích giới hạn. Dùng một seed hoặc phân vị ghi rõ để hình ảnh phù hợp với đồ thị. |
| N09 | 5.1 | Soft cross-entropy thường không bằng 0 tại dự đoán khớp soft target; loss tối thiểu tại target nhưng có thể dương. Độ chênh xác suất trong hình chỉ biểu thị mismatch, không phải giá trị CE. Mixup khuyến khích gần tuyến tính, không bắt buộc mô hình là hàm tuyến tính toàn cục. | Không gắn “Loss=0” ở các soft target; dùng mức loss tương đối và tách đoạn chênh lệch khỏi hàm loss. Việc fade các đường là hình ảnh ẩn dụ. |
| N10 | 5.2–5.3 | Xác suất Mixup không bắt buộc đúng bằng lambda; giảm dao động dọc hướng nội suy không bảo đảm ổn định ở mọi hướng hoặc tổng quát hóa tốt hơn trong mọi thiết lập. Gap giảm cũng không đồng nghĩa test error luôn giảm. | Các số xác suất ở Scene 09 và điểm/giá trị gap ở Scene 10 là minh họa, phải ghi rõ. Chọn trường hợp có test error thấp hơn, không dùng gap đơn lẻ để kết luận. |
| N11 | 5.3 | Nội suy quá mạnh có thể gây underfitting, phụ thuộc dữ liệu/năng lực mô hình; α lớn không tự động dẫn đến underfitting. Paper §3.1 và Discussion nêu khác biệt giữa các thiết lập. | Giữ cách nói “có thể”, minh họa một trường hợp khả dĩ, không biến thành định luật chung. |
| N12 | 6.1 | Script chỉ đọc hai cặp số CIFAR-10, nhưng định hướng yêu cầu 3 kiến trúc và cả CIFAR-100. | Đã bổ sung đủ số liệu từ Figure 3(a), trang 5, vào đặc tả visual; giữ nguyên lời đọc. Các mức giảm 1.4 và 1.1 là điểm phần trăm, không phải tỷ lệ phần trăm tương đối. |
| N13 | 6.2 | Figure 2 của paper không cung cấp bảng giá trị từng lambda trong các file nguồn đang có; không có output tái lập của nhóm được cung cấp trong yêu cầu này. | Đặc tả mặc định dùng bản dựng lại có chú thích, chưa tạo dữ liệu thực nghiệm. Chỉ vẽ đường định lượng khi có dữ liệu số hoặc digitize có ghi chú; nếu dùng kết quả nhóm, cần file kết quả và cấu hình. |
| N14 | Toàn video, nhất là ảnh CIFAR-10 | Đề môn học (mục 1.3 trang 6) yêu cầu mọi hình ảnh trong video do nhóm tự dựng, không chèn hình trực tiếp từ paper; script yêu cầu dùng hai mẫu CIFAR-10 thật. | Tự dựng toàn bộ đồ thị, icon, diagram và ảnh nội suy. Hai mẫu CIFAR-10 là dữ liệu đầu vào chứ không phải hình lấy từ paper, nhưng nên xác nhận với GV cách áp dụng yêu cầu tự dựng đối với ảnh dataset và ghi nguồn. Nếu không được phép, cần nhóm duyệt việc thay ảnh bằng minh họa tự dựng (sẽ khác chi tiết “lấy từ CIFAR-10” của script). |

## Kiểm tra trước khi giao cho người viết Manim

- [ ] Chốt đúng một cặp Cat/Dog và đúng thứ tự ký hiệu; lưu cùng mảng ảnh gốc để tất cả các scene dùng lại.
- [ ] Chốt cách hiển thị ảnh X-quang minh họa, nguồn dataset, và phương án lấy số liệu Figure 2.
- [ ] Kiểm tra voiceover có sẵn của từng scene, xác định thời lượng và timestamp, đồng bộ animation và phụ đề. Không tạo lại voiceover.
- [ ] Mỗi scene kết thúc với các đối tượng cần giữ sang scene sau, những đối tượng còn lại được xóa; nếu render các scene riêng, dựng lại đúng frame nối thay vì giả định Manim tự giữ state.
- [ ] Kiểm tra mảng pixel và vector label cùng lambda; tất cả các bar prediction có tổng bằng 1, biểu đồ loss/gradient có đúng ý nghĩa.
- [ ] Kiểm tra nguồn xuất hiện cùng hình/biểu đồ; Figure 2 không chứa số liệu tự tạo gắn nhãn thực nghiệm, Figure 3(a) khớp paper; video 5–10 phút.

## Tài liệu đối chiếu trong dự án

- `Scripts.md`: mục 1.1–6.3, bảng phân bổ thời gian cuối file — nguồn chính cho narration, thứ tự và mục tiêu hình ảnh.
- `mixup.pdf`: Zhang et al., *mixup: Beyond Empirical Risk Minimization*, ICLR 2018. §2 (trang 2–4): ERM, VRM, công thức Mixup, Beta và hành vi nội suy; Figure 2 (trang 4): miss rate và gradient norm; §3.1–3.2, Figure 3(a) (trang 5): test error, thiết lập CIFAR và lưu ý underfitting; Discussion (trang 10–11): độ mạnh nội suy và generalization. URL bài báo: https://arxiv.org/abs/1710.09412.
- `ML - Course Project.pdf`: mục 1.3 (trang 5–6) — thời lượng video, tự dựng hình ảnh, nguồn tại thời điểm sử dụng, thuyết minh, phụ đề, độ phân giải và danh mục tài liệu.
