# **MIXUP: BEYOND EMPIRICAL RISK MINIMIZATION**

**Thời lượng dự kiến:**  phút  
**Phong cách:** Mathematical Animation – Visual Storytelling  
**Công cụ trực quan hóa:** Manim  
**Bài báo:** mixup: Beyond Empirical Risk Minimization – ICLR 2018

---

# **PHẦN 1\. EMPIRICAL RISK MINIMIZATION (ERM)**

**Thời gian:** 

### **1.1. Empirical Risk Minimization**

**Lời thuyết minh:**

Trong học máy, mục tiêu của chúng ta là xây dựng một mô hình có khả năng dự đoán tốt trên những dữ liệu chưa từng được quan sát. Đây chính là khả năng tổng quát hóa, hay Generalization.

Về mặt lý thuyết, chúng ta muốn tìm một mô hình có sai số kỳ vọng nhỏ nhất trên phân phối dữ liệu thực tế.

Tuy nhiên, phân phối này thường không được biết trước. Những gì chúng ta có chỉ là một tập hữu hạn các mẫu huấn luyện.

Vì vậy, thay vì tối thiểu hóa sai số kỳ vọng trên toàn bộ phân phối, chúng ta tối thiểu hóa giá trị hàm mất mát trung bình trên tập huấn luyện.

Nguyên lý này được gọi là Empirical Risk Minimization, viết tắt là ERM.

**Định hướng trực quan hóa:**

* Hiển thị một số hình ảnh chó và mèo trong tập huấn luyện.  
* Đưa các hình ảnh chưa từng xuất hiện trong quá trình huấn luyện vào Neural Network để minh họa khả năng Generalization.  
* Biểu diễn phân phối dữ liệu thực tế bằng một vùng chứa nhiều điểm dữ liệu.  
* Hiển thị công thức Expected Risk.  
* Lấy ra một tập hữu hạn các điểm để tạo thành Training Set và làm mờ những điểm còn lại.  
* Chuyển đổi từ công thức Expected Risk sang công thức Empirical Risk.  
* Làm nổi bật từ khóa **Empirical Risk Minimization (ERM)**.

**Câu chuyển tiếp:**

Nhưng liệu việc đạt được sai số thấp trên tập huấn luyện có đảm bảo khả năng tổng quát hóa của mô hình hay không? 

### **1.2. Hạn chế của ERM**

**Lời thuyết minh:**

Tuy nhiên, ERM chỉ trực tiếp đánh giá hành vi của mô hình tại những mẫu huấn luyện hữu hạn.

Với những mạng nơ-ron có năng lực biểu diễn lớn, mô hình có thể đạt sai số huấn luyện rất thấp bằng cách ghi nhớ dữ liệu, thay vì học được những quy luật có khả năng tổng quát hóa.

Hãy quan sát hai mô hình sau. Cả hai đều đưa ra dự đoán chính xác tại những điểm huấn luyện.

Nhưng ở những vùng nằm giữa các điểm đó, hành vi của chúng lại hoàn toàn khác nhau.

Một mô hình thay đổi dự đoán tương đối ổn định, trong khi mô hình còn lại có thể dao động mạnh.

Điều này là do ERM không trực tiếp ràng buộc hành vi của mô hình tại những vùng chưa có mẫu huấn luyện, qua đó cho thấy một hạn chế quan trọng của ERM: khả năng dự đoán tốt trên dữ liệu huấn luyện không đảm bảo khả năng tổng quát hóa trên những dữ liệu chưa từng được quan sát. 

**Định hướng trực quan hóa:**

* Vẽ một bài toán phân loại đơn giản với hai lớp dữ liệu.  
* Minh họa hai mô hình cùng phân loại đúng các điểm huấn luyện.  
* Một mô hình có sự chuyển tiếp dự đoán mượt mà.  
* Mô hình còn lại có sự thay đổi dự đoán phức tạp giữa các điểm.  
* Làm nổi bật những vùng không chứa mẫu huấn luyện.

**Câu chuyển tiếp:**

Vậy liệu chúng ta có thể cung cấp thêm thông tin cho mô hình về những vùng nằm giữa các mẫu huấn luyện hay không?

---

# **PHẦN 2\. Ý TƯỞNG CỦA MIXUP**

**Thời gian:** 

### **2.1. Từ Data Augmentation đến Mixup**

**Lời thuyết minh:**

Một cách phổ biến để cải thiện khả năng tổng quát hóa là Data Augmentation, hay tăng cường dữ liệu.

Ví dụ, bằng cách lật ngang, xoay nhẹ hoặc thay đổi kích thước một hình ảnh con mèo, chúng ta có thể tạo ra nhiều hình ảnh mới mà vẫn giữ nguyên nhãn.

Tuy nhiên, không phải phép biến đổi nào cũng phù hợp với mọi bộ dữ liệu. Việc xoay một hình ảnh con mèo 180 độ có thể không làm thay đổi nhãn của nó, nhưng phép biến đổi tương tự có thể không phù hợp với ảnh X-quang.

Do đó, Data Augmentation truyền thống thường phụ thuộc vào bộ dữ liệu và đòi hỏi kiến thức chuyên môn.

Bên cạnh đó, các phương pháp này thường chỉ tạo ra những biến thể của từng mẫu riêng lẻ mà chưa khai thác mối quan hệ giữa các mẫu thuộc những lớp khác nhau.

Vậy thay vì thiết kế các phép biến đổi riêng cho từng loại dữ liệu, tại sao chúng ta không thử kết hợp trực tiếp hai mẫu dữ liệu với nhau?

**Định hướng trực quan hóa:**

* Hiển thị một hình ảnh con mèo và tạo các phiên bản lật ngang, xoay nhẹ và thay đổi kích thước.  
* Hiển thị nhãn Cat bên dưới tất cả các hình ảnh.  
* Đặt hình ảnh con mèo và ảnh X-quang ở hai bên màn hình.  
* Thực hiện cùng một phép xoay 180 độ trên cả hai hình ảnh, kèm dấu tích xanh và dấu X đỏ tương ứng trong bài toán đang xét.  
* Làm nổi bật từ khóa **Dataset-dependent**.  
* Hiển thị biểu tượng chuyên gia y khoa cùng các phép biến đổi kèm dấu hỏi.  
* Làm nổi bật từ khóa **Requires expert knowledge**.  
* Quay trở lại các hình ảnh biến thể của con mèo, làm nổi bật việc tất cả đều thuộc cùng một lớp.  
* Đưa hình ảnh con chó vào màn hình và di chuyển hai hình ảnh lại gần nhau.  
* Hiển thị: \[Hình mèo\] \+ \[Hình chó\] \= ?

### **2.2. Giới thiệu Mixup**

**Lời thuyết minh:**

Năm 2018, trong bài báo *mixup: Beyond Empirical Risk Minimization*, các tác giả đề xuất một nguyên lý học đơn giản nhưng hiệu quả, gọi là Mixup.

Thay vì tạo ra những biến thể từ từng mẫu dữ liệu riêng lẻ, Mixup tạo ra các mẫu huấn luyện mới bằng cách kết hợp hai mẫu dữ liệu, ngay cả khi chúng thuộc những lớp khác nhau.

Chẳng hạn, chúng ta có thể kết hợp một hình ảnh con mèo với một hình ảnh con chó để tạo ra một hình ảnh mang đặc điểm của cả hai.

Điểm đặc biệt là Mixup không chỉ kết hợp dữ liệu đầu vào, mà còn kết hợp cả nhãn tương ứng của chúng.

Hơn nữa, nguyên lý kết hợp tuyến tính này không đòi hỏi phải thiết kế các phép biến đổi riêng cho từng loại dữ liệu, nên có thể áp dụng cho cả hình ảnh, âm thanh và dữ liệu dạng bảng. Đây chính là tính Data-agnostic của Mixup.

Bằng cách đó, mô hình không chỉ học từ những mẫu dữ liệu ban đầu, mà còn học cách đưa ra dự đoán tại những mẫu nằm giữa chúng.

**Định hướng trực quan hóa:**

* Hiển thị hai hình ảnh chó và mèo ở hai bên màn hình.  
* Tạo một hình ảnh Mixup ở giữa bằng cách nội suy giá trị pixel tương ứng của hai hình ảnh gốc.  
* Giữ nguyên hai hình ảnh gốc trên màn hình để người xem dễ dàng nhận ra nguồn gốc của hình ảnh tổng hợp.  
* Cho hình ảnh ở giữa thay đổi liên tục từ thiên về mèo, đến cân bằng, rồi thiên về chó (chưa hiển thị số liệu hay công thức).  
* Sử dụng các mũi tên kèm từ khóa **Mix** để minh họa việc kết hợp đồng thời hai mẫu dữ liệu và hai nhãn tương ứng.  
* Hiển thị từ khóa **Data-agnostic**, từ đó tạo ba mũi tên hướng đến các biểu tượng đại diện cho dữ liệu hình ảnh, âm thanh và dữ liệu dạng bảng, kèm dấu tích xanh.  
* Chuyển sang phần 3 để giải thích cụ thể cách thực hiện phép nội suy trên từng pixel và từng phần tử của vector nhãn.

**Câu chuyển tiếp:**

Vậy cụ thể những dữ liệu này được tạo ra như thế nào? 

---

# **PHẦN 3\. CƠ CHẾ HOẠT ĐỘNG CỦA MIXUP**

**Thời gian:** 

### **3.1. Nội suy dữ liệu đầu vào – Input Interpolation**

**Lời thuyết minh:**

Để hiểu cách Mixup hoạt động, hãy sử dụng hai hình ảnh chó và mèo được lấy từ tập huấn luyện CIFAR-10, tập này gồm 10 lớp đối tượng. Hai hình ảnh này lần lượt được ký hiệu là (x\_i) và (x\_j).

Thay vì đưa riêng từng hình ảnh vào mạng nơ-ron, chúng ta sẽ kết hợp chúng thành một hình ảnh mới.

Để thực hiện điều đó, Mixup sử dụng một hệ số lambda có giá trị nằm trong khoảng từ 0 đến 1\.

Hình ảnh mới được tạo ra bằng cách nhân hình ảnh thứ nhất với lambda, nhân hình ảnh thứ hai với một trừ lambda, rồi cộng hai kết quả lại với nhau.

Giả sử lambda bằng 0.7.

Khi đó, hình ảnh mới được tạo thành từ 70% giá trị pixel của hình ảnh thứ nhất và 30% giá trị pixel của hình ảnh thứ hai.

Quá trình này được thực hiện trên từng pixel và từng kênh màu RGB tương ứng của hai hình ảnh.

Kết quả là một hình ảnh tổng hợp chứa thông tin của cả hai mẫu ban đầu.

**Định hướng trực quan hóa:**

* Sử dụng lại hai hình ảnh chó và mèo từ phần 2\.  
* Hiển thị ký hiệu ${x}_{i}$ và ${x}_{j}$ dưới hai hình ảnh.  
* Hiển thị công thức nội suy đầu vào:  
  $\tilde{x}=\lambda {x}_{i}+(1-\lambda ){x}_{j}$  
* Thay giá trị $\lambda =0.7$ vào công thức.  
* Phóng to một vùng pixel để minh họa phép tính trên các kênh màu RGB.  
* Kết hợp hai hình ảnh thành ảnh Mixup thực tế.

### **3.2. Nội suy nhãn – Label Interpolation**

**Lời thuyết minh:**

Nhưng một câu hỏi quan trọng xuất hiện: chúng ta nên gán nhãn gì cho hình ảnh mới này?

Nếu chỉ gán nhãn Cat, chúng ta sẽ bỏ qua phần thông tin đến từ hình ảnh con chó.

Nếu chỉ gán nhãn Dog, điều đó cũng không phản ánh đúng cách hình ảnh được tạo ra.

Vì vậy, Mixup sử dụng chính hệ số lambda để kết hợp hai nhãn ban đầu.

Với lambda bằng 0.7, nhãn mới sẽ có giá trị 0.7 tại lớp Cat, 0.3 tại lớp Dog và bằng 0 tại tất cả các lớp còn lại.

Thay vì yêu cầu mô hình dự đoán chắc chắn một lớp duy nhất, chúng ta cung cấp cho nó một mục tiêu mềm, hay Soft Label.

Điều quan trọng là tỷ lệ kết hợp của dữ liệu đầu vào và tỷ lệ kết hợp của nhãn luôn được xác định bởi cùng một giá trị lambda.

Hình ảnh tổng hợp và Soft Label tương ứng sau đó được sử dụng để huấn luyện mô hình như những mẫu dữ liệu thông thường. Mixup không cần thay đổi kiến trúc mạng nơ-ron, mà chỉ thay đổi cách tạo dữ liệu đầu vào và nhãn huấn luyện. 

**Định hướng trực quan hóa:**

* Hiển thị vector One-Hot của Cat và Dog.  
* Thực hiện phép nhân lần lượt với 0.7 và 0.3.  
* Cộng hai vector để tạo Soft Label.  
* Chuyển vector nhãn thành biểu đồ cột của 10 lớp.  
* Làm nổi bật hai cột Cat \= 0.7 và Dog \= 0.3.  
* Cho lambda thay đổi từ 1 xuống 0\.  
* Hình ảnh Mixup và Soft Label thay đổi đồng thời.

**Câu chuyển tiếp:**

Nhưng tại sao chúng ta lại chọn lambda bằng 0.7? Liệu Mixup có luôn kết hợp hai mẫu theo cùng một tỷ lệ không?

---

# **PHẦN 4\. Điều khiển mức độ nội suy (Controlling Mixup Strength)**

**Thời gian: 45 giây**

### **Lời thuyết minh:**

Trong thực tế, Mixup không sử dụng một tỷ lệ kết hợp cố định.

Thay vào đó, lambda được lấy mẫu ngẫu nhiên từ một phân phối gọi là Beta Distribution, với alpha là tham số điều khiển mức độ nội suy.

Khi alpha nhỏ, những hình ảnh được tạo ra thường giống với một trong hai hình ảnh ban đầu. Khi alpha tiến về 0, Mixup dần trở về ERM.

Khi alpha bằng 1, các tỷ lệ kết hợp được lựa chọn theo phân phối đều.

Còn khi alpha lớn, hai hình ảnh có xu hướng được kết hợp với tỷ lệ gần bằng nhau hơn.

Như vậy, chỉ bằng cách thay đổi alpha, chúng ta có thể điều khiển mức độ kết hợp giữa các mẫu dữ liệu.

**Định hướng trực quan hóa:**

* Hiển thị công thức lấy mẫu Lambda.  
* Vẽ đồ thị Beta Distribution ở nửa trên màn hình.  
* Hiển thị chuỗi ảnh Mixup ở nửa dưới màn hình.  
* Cho Alpha lần lượt thay đổi từ 0.2 sang 1 rồi sang 8, đồng thời cập nhật đồ thị và các hình ảnh tương ứng.  
* Chuyển trực tiếp sang phần Regularization.

**Câu chuyển tiếp:**

Tới đây, có lẽ các bạn đã phần nào hiểu được cách Mixup tạo dữ liệu. Nhưng chúng ta lại có một thắc mắc mới, đó là: tại sao việc huấn luyện trên những hình ảnh tổng hợp như vậy lại có thể giúp mô hình tổng quát hóa tốt hơn?

---

# **PHẦN 5\. TÁC DỤNG CỦA MIXUP – REGULARIZATION**

**Thời gian: 05:45 – 07:25**

### **5.1. Cơ chế regularization của Mixup**

**Lời thuyết minh:**

Để hiểu tại sao Mixup có thể cải thiện khả năng tổng quát hóa, hãy quay lại hạn chế của ERM mà chúng ta đã đề cập ở đầu video.

Giả sử chúng ta có hai điểm dữ liệu thuộc hai lớp khác nhau. Khi huấn luyện bằng ERM, mô hình chỉ cần tối thiểu hóa sai số tại hai điểm này.

Điều đó có nghĩa là tồn tại nhiều hàm dự đoán khác nhau có thể đưa ra kết quả chính xác tại hai điểm huấn luyện, nhưng lại có hành vi hoàn toàn khác nhau trong khoảng không gian giữa chúng.

Mixup giải quyết vấn đề này bằng cách tạo thêm các mẫu trung gian cùng với những nhãn được nội suy tương ứng.

Lúc này, mô hình không chỉ cần dự đoán chính xác tại hai điểm ban đầu mà còn cần đưa ra những dự đoán phù hợp với các nhãn trung gian.

Những hàm dự đoán có sự dao động mạnh hoặc sai lệch nhiều so với các mục tiêu trung gian sẽ phải chịu giá trị hàm mất mát lớn hơn.

Thông qua quá trình tối thiểu hóa hàm mất mát, Mixup khuyến khích mô hình học những hàm dự đoán có sự chuyển tiếp gần tuyến tính giữa các mẫu huấn luyện, thay vì những hành vi phức tạp không cần thiết.

Bằng cách đó, Mixup gián tiếp kiểm soát độ phức tạp của hàm mà mô hình học được mà không cần thay đổi kiến trúc mạng nơ-ron.

Đây chính là cách Mixup đóng vai trò như một phương pháp Regularization.

**Định hướng trực quan hóa:**

* Hiển thị hai điểm dữ liệu thuộc hai lớp khác nhau.  
* Vẽ lần lượt nhiều đường dự đoán khác nhau cùng đi qua hai điểm.  
* Làm nổi bật việc tất cả các đường đều đáp ứng mục tiêu tại hai mẫu huấn luyện.  
* Tạo thêm các mẫu trung gian bằng Mixup.  
* Hiển thị các Soft Label tương ứng với từng mẫu.  
* Minh họa khoảng cách giữa dự đoán của mỗi đường cong và các mục tiêu trung gian.  
* Hiển thị Loss của những đường dự đoán sai lệch nhiều.  
* Làm mờ dần những đường có Loss lớn và giữ lại đường có hành vi gần tuyến tính.  
* Hiển thị từ khóa **Regularization**.

### **5.2. Ảnh hưởng của Mixup đến hành vi dự đoán**

**Lời thuyết minh:**

Vậy tác dụng Regularization này ảnh hưởng như thế nào đến hành vi dự đoán của mô hình?

Hãy xét hai mô hình có cùng kiến trúc mạng nơ-ron, một được huấn luyện bằng ERM và một được huấn luyện bằng Mixup.

Khi di chuyển từ một mẫu thuộc lớp A đến một mẫu thuộc lớp B, mô hình được huấn luyện bằng ERM có thể thay đổi dự đoán một cách đột ngột, thậm chí đưa ra dự đoán thuộc một lớp hoàn toàn không liên quan đến hai mẫu ban đầu.

Ngược lại, do được huấn luyện trên các mẫu trung gian cùng với Soft Label tương ứng, mô hình Mixup được khuyến khích tạo ra sự chuyển tiếp xác suất mượt mà hơn giữa hai lớp.

Nhờ đó, những thay đổi nhỏ của dữ liệu đầu vào dọc theo hướng nội suy ít có khả năng dẫn đến những thay đổi lớn và bất thường trong kết quả dự đoán.

Nói cách khác, Mixup không chỉ giúp mô hình học cách phân loại từng mẫu dữ liệu, mà còn giúp mô hình học cách chuyển tiếp dự đoán giữa các mẫu đó một cách ổn định hơn.

**Định hướng trực quan hóa:**

* Chia màn hình thành hai bên: ERM và Mixup.  
* Sử dụng cùng hai hình ảnh mèo và chó từ phần 3\.  
* Tạo một chuỗi ảnh nội suy khi λ thay đổi liên tục.  
* Bên dưới mỗi hình ảnh, hiển thị biểu đồ xác suất dự đoán của mô hình.  
* Với ERM: minh họa xác suất dự đoán thay đổi đột ngột, có thể xuất hiện dự đoán thuộc lớp không liên quan.  
* Với Mixup: minh họa xác suất của hai lớp thay đổi mượt mà hơn.  
* Làm nổi bật sự khác biệt về tính ổn định giữa hai mô hình.

### **5.3. Từ Regularization đến Generalization**

**Lời thuyết minh:**

Vậy sự ổn định trong hành vi dự đoán có ý nghĩa gì đối với khả năng tổng quát hóa?

Bằng cách khuyến khích mô hình học những mối quan hệ đơn giản và ổn định hơn giữa các mẫu dữ liệu, Mixup có thể hạn chế hiện tượng ghi nhớ dữ liệu huấn luyện, từ đó giảm Overfitting và cải thiện Generalization.

Điểm đặc biệt là, khác với L1 hay L2 Regularization, Mixup không trực tiếp bổ sung một thành phần phạt lên trọng số của mô hình.

Thay vào đó, Mixup thực hiện Regularization bằng cách thay đổi chính dữ liệu và nhãn được sử dụng trong quá trình huấn luyện.

Tuy nhiên, nếu mức độ nội suy quá mạnh, mô hình có thể gặp khó khăn khi học những đặc điểm cần thiết của dữ liệu, dẫn đến Underfitting.

**Định hướng trực quan hóa:**

* Hiển thị hai ranh giới phân lớp của mô hình ERM và Mixup trong không gian dữ liệu 2D.  
* Cho thấy cả hai mô hình đều có thể phân loại tốt các điểm huấn luyện.  
* Đưa thêm các điểm dữ liệu kiểm thử chưa từng xuất hiện.  
* Minh họa trường hợp mô hình ERM mắc nhiều lỗi hơn mô hình Mixup.  
* Hiển thị biểu đồ Training Error và Test Error để minh họa Generalization Gap.  
* Chia màn hình thành hai bên để so sánh Regularization truyền thống và Mixup:  
  * L1/L2 Regularization: bổ sung thành phần phạt vào hàm mục tiêu.  
  * Mixup: thay đổi dữ liệu đầu vào và nhãn huấn luyện.  
* Minh họa trường hợp nội suy quá mạnh khiến mô hình không học được đầy đủ các đặc điểm của dữ liệu.  
* Hiển thị từ khóa **Underfitting**.

**Câu chuyển tiếp:**

Những phân tích trên cho chúng ta trực giác về hiệu quả của Mixup. Nhưng liệu những lợi ích này có thực sự xuất hiện trong các thực nghiệm? 

---

# **PHẦN 6\. KẾT QUẢ THỰC NGHIỆM VÀ KẾT LUẬN**

**Thời gian:**

**6.1. Thực nghiệm trên CIFAR-10 và CIFAR-100**

**Lời thuyết minh:**

Để đánh giá hiệu quả của Mixup, các tác giả thực hiện nhiều thí nghiệm trên các bộ dữ liệu và kiến trúc mạng nơ-ron khác nhau.

Trên CIFAR-10 và CIFAR-100, các tác giả so sánh ERM và Mixup sử dụng ba kiến trúc mạng: PreAct ResNet-18, WideResNet và DenseNet.

Trong các thực nghiệm này, các mô hình được huấn luyện trong 200 epoch, với alpha của Mixup được đặt bằng 1\.

Hãy xét kết quả trên CIFAR-10.

Với PreAct ResNet-18, Mixup giảm tỷ lệ lỗi kiểm thử từ 5.6% xuống còn 4.2%.

Với WideResNet, tỷ lệ lỗi giảm từ 3.8% xuống còn 2.7%.

Xu hướng cải thiện tương tự cũng được quan sát trên CIFAR-100.

Điều này cho thấy Mixup mang lại lợi ích trên nhiều kiến trúc mạng khác nhau trong những thiết lập thực nghiệm được khảo sát.

**Định hướng trực quan hóa:**

* Tạo biểu đồ cột so sánh Test Error.  
* Sử dụng màu xám cho ERM và màu xanh lá cho Mixup.  
* Các cột ERM xuất hiện trước, sau đó đến Mixup.  
* Làm nổi bật mức giảm Test Error.  
* Chuyển từ CIFAR-10 sang CIFAR-100.  
* Ghi nguồn: Zhang et al., ICLR 2018, Figure 3(a).

### **6.2. Liên hệ với tác dụng Regularization**

**Lời thuyết minh:**

Các tác giả còn khảo sát hành vi dự đoán của hai mô hình tại những điểm nằm giữa các mẫu huấn luyện.

Kết quả cho thấy mô hình được huấn luyện bằng Mixup ít đưa ra các dự đoán thuộc những lớp không liên quan đến hai mẫu đang được kết hợp hơn.

Đồng thời, độ lớn gradient của hàm mất mát đối với đầu vào cũng nhỏ hơn tại những điểm trung gian được khảo sát.

Những kết quả này củng cố trực giác rằng Mixup có thể giúp mô hình hành xử ổn định hơn giữa các mẫu dữ liệu.

**Định hướng trực quan hóa:**

* Dựng lại biểu đồ Prediction Miss Rate theo lambda.  
* Dựng lại biểu đồ Gradient Norm theo lambda.  
* So sánh đường ERM và Mixup.  
* Ghi nguồn: Zhang et al., ICLR 2018, Figure 2\.  
* Nếu sử dụng kết quả tái lập của nhóm, ghi rõ nguồn và cấu hình thực nghiệm tương ứng.

### **6.3. Kết luận**

**Lời thuyết minh:**

Như vậy, Mixup xuất phát từ một ý tưởng rất đơn giản.

Thay vì chỉ học từ những mẫu dữ liệu có sẵn, hãy để mô hình học thêm từ những sự kết hợp giữa chúng.

Bằng cách nội suy đồng thời dữ liệu đầu vào và nhãn, Mixup mở rộng tập hợp những tình huống mà mô hình được huấn luyện, đồng thời khuyến khích các dự đoán ổn định hơn giữa các mẫu.

Không cần thay đổi kiến trúc mạng nơ-ron, Mixup vẫn có thể đóng vai trò như một phương pháp regularization hiệu quả.

Và đôi khi, để một mô hình học tốt hơn, điều chúng ta cần thay đổi không phải là bản thân mô hình, mà là cách chúng ta cho mô hình nhìn thấy dữ liệu.

**Định hướng trực quan hóa:**

* Quay trở lại hai hình ảnh Cat và Dog từ đầu video.  
* Tạo một chuỗi các hình ảnh nội suy với nhiều giá trị lambda.  
* Chuyển các hình ảnh này thành những điểm dữ liệu trung gian.  
* Hiển thị lại hai công thức cốt lõi của Mixup.  
* Kết thúc bằng tiêu đề:

MIXUP  
Beyond Empirical Risk Minimization

* Hiển thị thông tin bài báo và danh mục tài liệu tham khảo.

**Phân bổ thời gian chi tiết cho từng mục**

| Phần / Mục | Thời lượng | Mốc thời gian |
| ----- | ----- | ----- |
| **PHẦN 1\. EMPIRICAL RISK MINIMIZATION** | **1m20s** | **00:00 – 01:20** |
| 1.1. Empirical Risk Minimization | 35s | 00:00 – 00:35 |
| 1.2. Hạn chế của ERM | 45s | 00:35 – 01:20 |
| **PHẦN 2\. Ý TƯỞNG CỦA MIXUP** | **1m30s** | **01:20 – 02:50** |
| 2.1. Từ Data Augmentation đến Mixup | 45s | 01:20 – 02:05 |
| 2.2. Giới thiệu Mixup | 45s | 02:05 – 02:50 |
| **PHẦN 3\. CƠ CHẾ HOẠT ĐỘNG CỦA MIXUP** | **1m35s** | **02:50 – 04:25** |
| 3.1. Nội suy dữ liệu đầu vào – Input Interpolation | 45s | 02:50 – 03:35 |
| 3.2. Nội suy nhãn – Label Interpolation | 50s | 03:35 – 04:25 |
| **PHẦN 4\. ĐIỀU KHIỂN MỨC ĐỘ NỘI SUY** | **45s** | **04:25 – 05:10** |
| **PHẦN 5\. TÁC DỤNG CỦA MIXUP – REGULARIZATION** | **2m20s** | **05:10 – 07:30** |
| 5.1. Cơ chế Regularization của Mixup | 60s | 05:10 – 06:10 |
| 5.2. Ảnh hưởng của Mixup đến hành vi dự đoán | 45s | 06:10 – 06:55 |
| 5.3. Từ Regularization đến Generalization | 35s | 06:55 – 07:30 |
| **PHẦN 6\. KẾT QUẢ THỰC NGHIỆM VÀ KẾT LUẬN** | **1m35s** | **07:30 – 09:05** |
| 6.1. Thực nghiệm trên CIFAR-10 và CIFAR-100 | 40s | 07:30 – 08:10 |
| 6.2. Liên hệ với tác dụng Regularization | 25s | 08:10 – 08:35 |
| 6.3. Kết luận | 30s | 08:35 – 09:05 |
| **TỔNG CỘNG** | **9m05s** | **00:00 – 09:05** |

