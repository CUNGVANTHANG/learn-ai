# Tổng hợp các thuật toán Machine Learning

> Những đoạn đánh dấu 💡 là phần bổ sung thêm cho dễ hiểu.

## Mục lục

1. [Giới thiệu: 4 nhóm thuật toán](#1-giới-thiệu-4-nhóm-thuật-toán)
2. [Linear Regression — Hồi quy tuyến tính](#2-linear-regression--hồi-quy-tuyến-tính)
3. [Polynomial Regression — Hồi quy đa thức](#3-polynomial-regression--hồi-quy-đa-thức)
4. [Overfitting — Quá khớp](#4-overfitting--quá-khớp)
5. [Regularization — Chính quy hóa](#5-regularization--chính-quy-hóa)
6. [Logistic Regression](#6-logistic-regression)
7. [Multinomial Logistic Regression](#7-multinomial-logistic-regression)
8. [Bayes Theorem và Naive Bayes](#8-bayes-theorem-và-naive-bayes)
9. [Decision Tree — Cây quyết định](#9-decision-tree--cây-quyết-định)
10. [Random Forest — Rừng ngẫu nhiên](#10-random-forest--rừng-ngẫu-nhiên)
11. [Support Vector Machine (SVM)](#11-support-vector-machine-svm)
12. [K-Nearest Neighbors (KNN)](#12-k-nearest-neighbors-knn)
13. [Ensemble Learning — Bagging, Boosting, Voting, Stacking](#13-ensemble-learning--học-tổng-hợp)
14. [K-means Clustering](#14-k-means-clustering)
15. [PCA — Principal Component Analysis](#15-pca--principal-component-analysis)
16. [Tóm tắt](#16-tóm-tắt)
17. [Bảng thuật ngữ](#17-bảng-thuật-ngữ)

---

## 1. Giới thiệu: 4 nhóm thuật toán

Xin chào các bạn. Trong bài này chúng ta sẽ đi qua **tất cả các thuật toán trong Machine Learning, từ cơ bản đến nâng cao**: từ những thuật toán xuất hiện trong hầu hết các tutorial về Machine Learning, cho đến những thuật toán nâng cao ít phổ biến hơn. Với mỗi thuật toán, ta sẽ cố gắng giải thích theo cách đơn giản và dễ hiểu nhất.

- Nếu bạn **đang học AI, data, Machine Learning**, hãy xem bài này như một bài **hệ thống hóa kiến thức**.
- Nếu bạn **trái ngành, chưa từng tiếp xúc với AI**, hãy xem nó như một bài **giới thiệu** các thuật toán.

Các thuật toán sẽ được chia thành **bốn nhóm chính**:

<p align="center">
  <img src="assets/machine-learning/gif/ml-4-nhom.gif" alt="Bốn nhóm thuật toán: Regression, Classification, Both (Supervised) và Unsupervised" width="760">
</p>

1. **Regression** (hồi quy): các thuật toán cho bài toán mà mô hình phải dự đoán **giá trị liên tục**, ví dụ giá nhà, mức lương.
2. **Classification** (phân loại): các thuật toán cho bài toán mà mô hình phải dự đoán **giá trị rời rạc**, ví dụ email này là spam hay không, ảnh này là chó hay mèo.
3. **Both** (cả hai): các thuật toán có thể dùng cho **cả hai bài toán trên**.
4. **Unsupervised Learning** (học không giám sát): các thuật toán mà mô hình phải học từ dữ liệu **không được đánh nhãn**.

### Regression khác Classification thế nào?

Điểm khác nhau nằm ở **kiểu của đầu ra**. Bên trái, mô hình dự đoán giá nhà: đầu ra là **một con số bất kỳ** trên trục Y (0.66, 0.67, 0.671…), tức giá trị **liên tục**. Bên phải, mô hình phân loại email: đầu ra chỉ có thể là **một trong vài nhãn có sẵn** (spam hoặc không spam), tức giá trị **rời rạc**.

![Regression: số liên tục; Classification: nhãn rời rạc](assets/machine-learning/image/09-regression-vs-classification.png)

### Supervised và Unsupervised khác thế nào?

Ba nhóm đầu đều nằm trong mảng **Supervised Learning** (học có giám sát). Ở đó ta huấn luyện mô hình bằng **dữ liệu có đánh nhãn**, tức dữ liệu mà ta đã biết sẵn đáp án (con này là mèo, con kia là chó). Nhóm thứ tư thì ngược lại: dữ liệu **không có nhãn**, mô hình phải tự tìm ra cấu trúc trong dữ liệu, ví dụ tự gom các điểm gần nhau thành nhóm.

![Dữ liệu có nhãn và không nhãn](assets/machine-learning/image/10-supervised-vs-unsupervised.png)

Tóm gọn bốn nhóm trong một sơ đồ:

![Bản đồ 4 nhóm thuật toán](assets/machine-learning/image/01-ml-map-4-nhom.png)

> 💡 **Liên tục và rời rạc khác nhau thế nào?** Giá trị *liên tục* là con số có thể nhận vô số giá trị (12.5 triệu, 12.51 triệu…). Giá trị *rời rạc* chỉ được chọn trong một tập hữu hạn (class 0, class 1, class 2…).

Trước hết ta đi qua 6 thuật toán đầu tiên (mục 2 đến mục 7). Chúng không đứng rời rạc: mỗi thuật toán ra đời để **khắc phục hạn chế của thuật toán trước**. Hãy giữ sơ đồ này trong đầu khi đọc tiếp:

![Dòng chảy ý tưởng giữa các thuật toán](assets/machine-learning/image/02-dong-chay-y-tuong.png)

---

## 2. Linear Regression — Hồi quy tuyến tính

Đầu tiên ta đến với **Linear Regression**, tiếng Việt gọi là **hồi quy tuyến tính**. Đây là một trong những thuật toán Machine Learning **cơ bản nhất** dành cho bài toán hồi quy.

<p align="center">
  <img src="assets/machine-learning/image/00-linear-regression-scatter.png" alt="Các điểm dữ liệu (xanh) và đường thẳng hồi quy (đỏ)" width="560">
</p>

*Các chấm xanh là dữ liệu. Đường đỏ là đường thẳng mà Linear Regression tìm ra để đi gần tất cả các điểm nhất.*

### Ý tưởng

Trong Linear Regression, mô hình sẽ cố gắng tìm ra **mối quan hệ tuyến tính** có thể tồn tại giữa một hay nhiều **đầu vào X** và **đầu ra y**.

Thế nào là mối quan hệ tuyến tính? Đó là mối quan hệ **bậc một**. Hồi cấp hai ta đã học hàm số bậc nhất:

$$y = ax + b$$

Đây chính là một ví dụ về quan hệ tuyến tính giữa biến x và biến y. Nhờ nó, thuật toán có thể **dự đoán giá trị của y dựa vào các giá trị đầu vào X**.

Hai số **a** và **b** là thứ mô hình phải tìm. `a` là **độ dốc** của đường thẳng, `b` là **điểm cắt trục Y**. Có vô số đường thẳng, nhưng ta cần đúng một đường: đường nằm **sát tất cả các điểm dữ liệu nhất** (vòng đứt vàng trong hình dưới).

![Tìm a, b để đường thẳng gần mọi điểm nhất](assets/machine-learning/image/14-line-a-b.png)

### Simple và Multiple

- Nếu chỉ có **một** đầu vào X: đó là **Simple Linear Regression**. Mối quan hệ được mô phỏng bằng **một đường thẳng** trong không gian hai chiều.
- Nếu có **nhiều hơn một** đầu vào X: đó là **Multiple Linear Regression**. Với hai đầu vào, mô hình là **một mặt phẳng** trong không gian ba chiều; với nhiều đầu vào hơn nữa, đó là một siêu phẳng.

![Simple: đường thẳng. Multiple: mặt phẳng](assets/machine-learning/image/11-simple-vs-multiple.png)

### Cách gọi tên X và y

Người ta có nhiều tên khác nhau để gọi đầu vào X và đầu ra y. Hãy nhìn vào hình động: vòng tròn cam lần lượt chỉ vào trục X rồi trục Y.

| | Tiếng Anh | Tiếng Việt |
|---|---|---|
| **x** | independent variable, hoặc **feature** | biến độc lập, hoặc **đặc trưng** |
| **y** | dependent variable, hoặc **target** | biến phụ thuộc, hoặc **mục tiêu** |

Vì sao y được gọi là *biến phụ thuộc*? Vì muốn dự đoán được giá trị của y, ta **phải phụ thuộc vào** các biến đầu vào X.

<p align="center">
  <img src="assets/machine-learning/gif/linear-regression-x-y.gif" alt="Khoanh tròn X (independent variable, feature) và Y (dependent variable, target)" width="560">
</p>

*Hình động: vòng tròn cam lần lượt chỉ vào trục **X** (độc lập, đặc trưng, đầu vào đã biết) và trục **Y** (phụ thuộc, mục tiêu, giá trị cần dự đoán).*

### Ví dụ thực tế

Chỉ với thuật toán đơn giản này, ta đã giải quyết được rất nhiều bài toán thực tế. Với **simple linear regression**:

- Dựa vào **số năm kinh nghiệm** để dự đoán **mức lương** của một nhân viên: kinh nghiệm càng nhiều, lương càng cao.
- Dựa vào **diện tích** căn nhà để dự đoán **giá** căn nhà: nhà càng rộng, giá càng cao.

![Hai ví dụ cho Simple Linear Regression](assets/machine-learning/image/12-examples-simple.png)

Nâng cao hơn một chút, với **multiple linear regression**, ta cho nhiều đầu vào cùng "ngắm" vào một mục tiêu:

- Dựa vào **số năm kinh nghiệm *và* trình độ học vấn** để dự đoán mức lương. Hai yếu tố này như hai mũi phi tiêu cùng nhắm vào hồng tâm `salary`.
- Dựa vào **diện tích *và* số tầng** để dự đoán giá nhà.

![Hai ví dụ cho Multiple Linear Regression](assets/machine-learning/image/13-examples-multiple.png)

### Huấn luyện rồi dự đoán

Quy trình gồm hai bước:

1. **Huấn luyện:** dùng dữ liệu có đánh nhãn để tìm ra **đường thẳng tối ưu** thông qua các hệ số `a` và `b`, sao cho đường thẳng có **khoảng cách trung bình đến tất cả các điểm dữ liệu là nhỏ nhất**.
2. **Dự đoán:** dùng mô hình đã huấn luyện cho những điểm dữ liệu mới, tức điểm mà ta đã biết x nhưng chưa biết y.

Lấy ví dụ bài toán "từ số năm kinh nghiệm dự đoán mức lương". Giả sử sau khi huấn luyện, ta tìm được đường thẳng tối ưu là:

$$y = 2x + 8$$

Bây giờ có một nhân viên mới với **2 năm kinh nghiệm**. Ta thay vào phương trình:

$$y = 2 \times 2 + 8 = 12 \text{ (triệu đồng)}$$

<p align="center">
  <img src="assets/machine-learning/gif/linear-regression.gif" alt="Đường thẳng dần khớp dữ liệu rồi dự đoán lương cho nhân viên 2 năm kinh nghiệm" width="720">
</p>

*Hình động: đường đỏ dịch chuyển dần về vị trí tối ưu. Các vạch đỏ mờ là sai số giữa đường thẳng và từng điểm dữ liệu, và MSE giảm dần. Khi đã khớp, ta dùng đường thẳng để dự đoán cho nhân viên mới (x = 2 → y = 12).*

### Trường hợp tổng quát

Vừa rồi là trường hợp đơn giản nhất với một đầu vào X. Tổng quát hơn, khi có **n đầu vào** $x_1, x_2, x_3, \dots, x_n$, bài toán trở thành:

$$y = w_0 + w_1x_1 + w_2x_2 + w_3x_3 + \dots + w_nx_n$$

Các $w$ gọi là **trọng số** (weight): hệ số đi kèm mỗi đặc trưng. Trọng số càng lớn (về giá trị tuyệt đối) thì đặc trưng đi kèm càng ảnh hưởng nhiều đến dự đoán cuối cùng. Còn $w_0$ chính là `b` trong $y = ax + b$.

### Hàm mất mát: MSE

Có một điểm cần chú ý: dù là simple hay multiple linear regression, **loss function** (hàm mất mát) thường được sử dụng đều là **Mean Squared Error (MSE)**. Nghĩa là mô hình sẽ tập trung **tối thiểu hóa trung bình của bình phương sai số** giữa giá trị thực tế và giá trị dự đoán.

![Công thức MSE: Mean, Error, Squared](assets/machine-learning/image/04-mse-formula.png)

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(Y_i - \hat{Y}_i\right)^2$$

Đọc công thức từ trong ra ngoài: lấy **sai số** (Error) giữa giá trị thực $Y_i$ và giá trị dự đoán $\hat{Y}_i$, **bình phương** (Squared) lên, rồi lấy **trung bình** (Mean) trên tất cả $n$ điểm dữ liệu.

**Ví dụ tính tay.** Với đường $y = 2x + 8$ và 4 điểm dữ liệu như hình, ta lần lượt tính sai số, bình phương, rồi lấy trung bình:

![Tính MSE từng bước với 4 điểm dữ liệu](assets/machine-learning/image/15-mse-worked-example.png)

> 💡 Nhiều người đọc nhầm thành "mean square root", nhưng đúng ra là **Mean Squared Error**. Chữ "Root" (căn bậc hai) chỉ xuất hiện ở biến thể RMSE.
>
> Phải bình phương vì hai lý do: (1) sai số âm và sai số dương không triệt tiêu lẫn nhau, (2) sai số lớn bị phạt nặng hơn.

### Khi nào Linear Regression đủ dùng, khi nào không?

Linear Regression là thuật toán **đơn giản, dễ hiểu**, và trong nhiều trường hợp nó rất phù hợp với những bộ dữ liệu đơn giản, tức bộ dữ liệu mà mối quan hệ giữa đầu vào và đầu ra **là quan hệ tuyến tính**.

Nhưng với những bộ dữ liệu phức tạp hơn, nó sẽ bộc lộ hạn chế. Khi mối quan hệ giữa x và y phức tạp hơn, việc cố gắng tìm một **đường thẳng** đi gần tất cả các điểm dữ liệu là **bất khả thi**: đường đỏ không đủ tốt, đường tím cũng vậy (hình bên trái). Lúc này ta cần những thuật toán khác, có thể học được những mối quan hệ phức tạp hơn giữa x và y. Và cái tên đầu tiên ta gặp chính là **Polynomial Regression** (hình bên phải).

![Linear không đủ tốt, Polynomial uốn cong theo dữ liệu](assets/machine-learning/chart/linear-vs-polynomial.png)

---

## 3. Polynomial Regression — Hồi quy đa thức

**Polynomial Regression** (hồi quy đa thức) có thể coi là **phiên bản mở rộng của Linear Regression**. Ở vế phải của phương trình, ta không chỉ có hạng tử bậc một, mà còn có cả hạng tử **bậc hai, bậc ba, … cho đến bậc n** của biến x:

$$y = w_0 + w_1x + w_2x^2 + w_3x^3 + \dots + w_nx^n = \sum_{i=0}^{n} w_i x^i$$

Thuật toán được đặc trưng bởi giá trị **n**, là **bậc cao nhất** của biến x. Khi sử dụng, **chính ta phải quyết định n bằng bao nhiêu**.

<p align="center">
  <img src="assets/machine-learning/gif/linear-to-polynomial.gif" alt="Đường thẳng được uốn cong thành đường đa thức để khớp dữ liệu" width="720">
</p>

*Hình động: cùng một bộ dữ liệu cong. Đường thẳng không đủ tốt, nhưng khi thêm các hạng tử bậc cao, đường đỏ uốn cong và bám sát dữ liệu.*

Bậc n càng lớn thì đường cong càng "mềm dẻo" và càng uốn được nhiều chỗ:

![Cùng một bộ dữ liệu, thử các bậc n = 1, 2, 3, 9](assets/machine-learning/chart/polynomial-degrees.png)

### ⚠️ Đừng nhầm công thức của Multiple Linear và Polynomial

Hai công thức này nhìn rất giống nhau, nhưng chúng **khác nhau** (dấu ≠ đỏ ở giữa hình):

![Multiple Linear Regression khác Polynomial Regression ở vị trí của chỉ số i](assets/machine-learning/image/05-multiple-vs-polynomial.png)

- Trong **Multiple Linear Regression**, chỉ số của x nằm **ở phía dưới** (*subscript*). Chỉ số này dùng để **phân biệt các biến đầu vào X khác nhau**: $x_1$ là đặc trưng thứ nhất, $x_2$ là đặc trưng thứ hai…
- Trong **Polynomial Regression**, chỉ số của x nằm **ở phía trên** (*superscript*). Lúc này nó nói về **bậc (số mũ)** của chính biến x tương ứng: $x^2$ là x bình phương, $x^3$ là x lập phương…

> 💡 Về bản chất, Polynomial Regression vẫn là Linear Regression: nó **tuyến tính theo các trọng số w**. Ta chỉ tạo thêm đặc trưng mới ($x^2, x^3, \dots$) rồi đưa vào một mô hình tuyến tính. Vì vậy trong scikit-learn người ta ghép `PolynomialFeatures` với `LinearRegression`.

---

## 4. Overfitting — Quá khớp

Trong Machine Learning có một hiện tượng thường xảy ra khi **độ phức tạp của mô hình lớn hơn rất nhiều so với độ phức tạp của dữ liệu**. Hiện tượng này gọi là **overfitting**.

### Ví dụ

Giả sử ta có một bộ dữ liệu chỉ có **6 data point** (6 điểm dữ liệu, các vòng tròn xanh), và muốn huấn luyện **hai mô hình** trên bộ dữ liệu này. Cả hai đều là Polynomial Regression:

- Một mô hình có bậc cao nhất là **bậc 2** (đường màu **vàng**, `n = 2`).
- Một mô hình có bậc cao nhất là **bậc 10** (đường màu **đỏ**, `n = 10`).

![Overfitting: đường bậc 2 (vàng) và bậc 10 (đỏ) trên 6 điểm dữ liệu](assets/machine-learning/chart/overfitting-bac2-vs-bac10.png)

*Hình minh họa: đường đỏ dao động mạnh giữa các điểm để đi qua tất cả.*

Nhìn đường đầu tiên (đường vàng): nó không đi qua chính xác tất cả các điểm dữ liệu, nhưng đi tương đối **gần** chúng. Tức là sai số ở mức **chấp nhận được**.

Còn đường đỏ, tương ứng với hàm bậc 10, thì đi qua **tất cả** các điểm dữ liệu một cách hoàn hảo. Nhưng nó có một vấn đề: nó **quá phức tạp**, uốn lên uốn xuống rất mạnh giữa các điểm.

Nếu so sánh, với dữ liệu đang có thì sai số của đường đỏ **nhỏ hơn** đường vàng. Tuy nhiên, trong tương lai, khi có những điểm dữ liệu **mới**, khả năng cao là **đường vàng sẽ dự đoán chính xác hơn đường đỏ**. Một hàm bậc cao, nói rộng ra là một thuật toán hay mô hình phức tạp như đường đỏ, chính là ví dụ điển hình của **overfitting**.

Đặt ba mức độ phức tạp cạnh nhau sẽ thấy rõ:

![Underfitting, vừa phải, overfitting](assets/machine-learning/chart/underfit-good-overfit.png)

<p align="center">
  <img src="assets/machine-learning/gif/overfitting.gif" alt="Tăng bậc đa thức từ 1 đến 10: sai số huấn luyện về 0 nhưng sai số dữ liệu mới tăng" width="780">
</p>

*Hình động: tăng dần bậc đa thức từ 1 đến 10. Từ bậc 5 trở đi, đường cong đi qua mọi điểm huấn luyện (sai số xanh ≈ 0) nhưng sai số trên dữ liệu mới (đỏ) tăng vọt. Các chấm xám nhỏ là dữ liệu mới. Số liệu do mình tạo để minh họa.*

### Nói cho dễ hiểu

Overfitting nghĩa là: trong quá trình **huấn luyện**, thuật toán có thể có độ chính xác rất cao (sai số thấp) trên dữ liệu huấn luyện. Nhưng khi **triển khai** thật và phải đối mặt với dữ liệu mới, độ chính xác lại rất thấp (sai số lớn).

Nó giống hồi học phổ thông: nếu trong quá trình học ta chỉ **học vẹt**, ta có thể được điểm rất cao khi làm bài tập. Nhưng đến lúc đi thi, gặp những bài toán mới, ta lại bị điểm rất thấp.

![Học vẹt: điểm ôn bài cao, điểm đi thi thấp](assets/machine-learning/chart/hoc-vet-vs-hieu-bai.png)

### Cách khắc phục

Để khắc phục, ta cần tìm cách làm sao trong quá trình huấn luyện mô hình, ta có thể **đồng thời**:

1. **tối thiểu hóa sai số** giữa giá trị dự đoán và giá trị thực tế, **và**
2. **kiểm soát, tối thiểu hóa độ phức tạp** của mô hình.

Các kỹ thuật như vậy được gọi chung là **Regularization** (chính quy hóa).

> 💡 Tình huống ngược lại là **underfitting** (chưa khớp): mô hình quá đơn giản nên sai số cao ngay cả trên dữ liệu huấn luyện (hình đầu tiên bên trái ở trên).

---

## 5. Regularization — Chính quy hóa

Để hiểu Regularization hoạt động thế nào, hãy nhìn vào công thức dưới đây.

![Cost function = Loss + L2 weight penalty](assets/machine-learning/image/06-regularization-cost-function.png)

### Hai thành phần của hàm chi phí

Thông thường khi huấn luyện một mô hình, đối tượng ta muốn **tối thiểu hóa** là **loss function** (hàm mất mát). Trong công thức này:

- **m** thể hiện số lượng **data point** (số điểm dữ liệu) trong bộ dữ liệu.
- **n** thể hiện số lượng **biến đầu vào X** dùng để dự đoán biến đầu ra y. Như trong ví dụ này ta có mô hình linear regression: nếu `n = 1` thì đó là simple linear regression, còn `n ≥ 2` thì là multiple linear regression.
- Các trọng số **wⱼ** đóng vai trò là các hệ số đi kèm với các biến đầu vào X.

Để loss function có giá trị bé, các trọng số $w_j$ có xu hướng **lớn lên**, nói khác đi là mô hình sẽ trở nên **phức tạp**. Để ngăn chặn, để kiềm chế độ lớn của các trọng số (cũng chính là kiềm chế độ phức tạp của mô hình), ta **thêm vào một thành phần thứ hai** gọi là **regularization term**:

$$J(w) = \underbrace{\frac{1}{m}\sum_{i=1}^{m}\left(y^{(i)} - \hat{y}^{(i)}\right)^2}_{\text{Loss}} \;+\; \underbrace{\lambda \sum_{j=1}^{n} w_j^2}_{\text{Regularization term}}$$

**λ (lambda)** thể hiện **tầm quan trọng** của thành phần thứ hai này. λ càng lớn thì regularization term càng quan trọng, hay như trên hình: *higher the value of λ, higher the penalty* (λ càng cao, mức phạt càng nặng).

### Điểm cân bằng

Hai thành phần **loss** và **regularization** rõ ràng là **đối nghịch nhau**. Hãy theo dõi mũi tên đỏ (Loss) và mũi tên xanh (Regularization) trong hình động:

- Nếu các trọng số $w_j$ **lớn**: thành phần thứ nhất (loss) **bé**, nhưng thành phần thứ hai (regularization) **lớn**.
- Nếu các trọng số $w_j$ **bé**: thành phần thứ hai **bé**, nhưng thành phần thứ nhất **lớn**.

<p align="center">
  <img src="assets/machine-learning/gif/regularization-balance.gif" alt="Loss và Regularization đối nghịch nhau khi trọng số lớn hoặc bé" width="760">
</p>

Vậy bài toán bây giờ trở thành: **làm sao tìm được một điểm cân bằng**, một bộ trọng số $w_j$ sao cho **tổng của hai thành phần này càng bé càng tốt**.

![Loss và Regularization đối nghịch nhau; tổng nhỏ nhất ở điểm cân bằng](assets/machine-learning/chart/loss-vs-regularization.png)

*Đường cong minh họa do mình vẽ để thấy ý tưởng "đối nghịch → cân bằng".*

> 💡 **Chọn λ thế nào?** λ = 0 nghĩa là không có regularization (vẫn có thể overfit). λ quá lớn thì mô hình bị ép quá đơn giản và rơi vào **underfitting**. Trong thực tế λ thường được chọn bằng cross-validation.

### Ba kỹ thuật regularization chính

![Công thức L1 (Lasso) và L2 (Ridge)](assets/machine-learning/image/07-l1-l2-formula.png)

1. **L1 Regularization**, còn gọi là **Lasso**: thành phần regularization được tính bằng **tổng các trị tuyệt đối** của các trọng số, $\lambda\sum_j |w_j|$.
2. **L2 Regularization**, còn gọi là **Ridge**: thành phần regularization được tính bằng **tổng bình phương** của các trọng số, $\lambda\sum_j w_j^2$.
3. **Elastic Net**: là sự **kết hợp** của Lasso và Ridge.

Hình dưới cho thấy mỗi kỹ thuật "giam" các trọng số trong một vùng khác nhau: hình tròn (Ridge), hình thoi (Lasso), hình thoi cong (Elastic Net). Các đường elip xanh là đường đồng mức của Loss; nghiệm là nơi elip chạm vào vùng ràng buộc. Hình thoi có **đỉnh nhọn nằm trên trục**, nên rất dễ chạm đúng đỉnh và cho một trọng số bằng 0. Đó là lý do Lasso loại được đặc trưng, còn Ridge thì không.

![Hình học của Ridge, Lasso, Elastic Net](assets/machine-learning/chart/elastic-net-geometry.png)

### Lasso khác Ridge ở đâu?

Hình bên dưới so sánh giá trị của các trọng số. Bên trái là các trọng số trong mô hình linear regression **trước khi** áp dụng regularization (**Normal**). Tiếp theo là sau khi áp dụng **Lasso**, rồi sau khi áp dụng **Ridge**. Trọng số nào càng lớn, tương ứng đoạn thẳng càng dài, thì đặc trưng (biến x) đi kèm trọng số đó càng ảnh hưởng nhiều đến dự đoán cuối cùng.

![Trọng số: Normal, Lasso, Ridge](assets/machine-learning/chart/normal-lasso-ridge.png)

**Lasso** có xu hướng **ép giá trị của một vài trọng số về 0**. Khi đó các đặc trưng tương ứng sẽ **không còn ảnh hưởng gì** đến dự đoán cuối cùng nữa. Như trong ví dụ này, sau khi áp dụng Lasso, trọng số thứ nhất và trọng số thứ năm trở về 0 (các vòng tròn xanh), nên hai đặc trưng đó không còn một chút đóng góp nào vào dự đoán của mô hình. Nhờ vậy, Lasso thường được dùng trong **Feature Selection** (chọn lọc đặc trưng).

Ở một chiều hướng khác, **Ridge** có xu hướng **làm giảm độ lớn của tất cả các trọng số**. Điều đó có nghĩa là ta làm giảm ảnh hưởng của mọi đặc trưng đến dự đoán cuối cùng, nhưng **không loại bỏ hoàn toàn** bất kỳ đặc trưng nào.

<p align="center">
  <img src="assets/machine-learning/gif/lasso-ridge-lambda.gif" alt="Tăng λ: Lasso ép trọng số về 0, Ridge co nhỏ đều" width="780">
</p>

*Hình động: tăng dần λ. Bên trái, Lasso lần lượt đưa các trọng số nhỏ về đúng 0 (vòng tròn xanh). Bên phải, Ridge chỉ co nhỏ tất cả theo tỉ lệ. Nét đứt xám là trọng số ban đầu. Số liệu do mình tạo để minh họa.*

### Áp dụng vào đâu?

Trong Machine Learning, ta có thể áp dụng các kỹ thuật regularization này vào **nhiều thuật toán khác nhau**, cả bài toán **regression** lẫn **classification**, để giảm thiểu nguy cơ bị overfitting.

### ⚠️ Cẩn thận với cách đặt tên trong scikit-learn

Về nguyên tắc, *lasso*, *ridge* hay *elastic net* là những cái tên chỉ **kỹ thuật regularization**. Tuy nhiên, trong thư viện **scikit-learn**, người ta lại dùng chính những cái tên này để chỉ việc **kết hợp thuật toán linear regression với kỹ thuật regularization tương ứng**:

- Class `Lasso` = Linear Regression + Lasso.
- Class `Ridge` = Linear Regression + Ridge.
- Class `ElasticNet` = Linear Regression + cả Lasso và Ridge.

```python
from sklearn.linear_model import Lasso, Ridge, ElasticNet

lasso = Lasso(alpha=0.1)         # alpha chính là λ trong công thức
ridge = Ridge(alpha=1.0)
enet  = ElasticNet(alpha=0.1, l1_ratio=0.5)   # l1_ratio: tỉ lệ L1 so với L2

lasso.fit(X_train, y_train)
```

> 💡 Tham số `alpha` trong sklearn chính là **λ**. Nên **chuẩn hóa (scale) dữ liệu** trước khi dùng, vì regularization phạt theo độ lớn của trọng số nên rất nhạy với thang đo của các đặc trưng.

---

## 6. Logistic Regression

Vừa rồi ta đã đi qua các thuật toán dành cho bài toán **hồi quy**. Bây giờ ta sang các thuật toán dành cho bài toán **phân loại** (classification).

### Từ Linear Regression đến phân loại

Trước hết hãy nhìn lại thuật toán cơ bản mà ta học ở đầu bài là Linear Regression. Về lý thuyết, dự đoán của mô hình, tức giá trị y, nằm trong khoảng từ **âm vô cùng đến dương vô cùng**, không có giới hạn nào cả:

$$y \in (-\infty, +\infty)$$

Giờ câu hỏi là: nếu ta muốn áp dụng thuật toán này vào bài toán **binary classification** (phân loại nhị phân, chỉ có **hai class**) thì phải làm thế nào? Hình bên trái cho thấy vấn đề: đường thẳng có thể cho ra giá trị lớn hơn 1 hoặc nhỏ hơn 0, trong khi nhãn chỉ là 0 hoặc 1.

Một cách là: tìm cách **ánh xạ** giá trị output của linear regression, đang nằm trong $(-\infty, +\infty)$, thành một giá trị mới nằm trong khoảng **từ 0 đến 1** (hình bên phải):

$$(-\infty, +\infty) \longrightarrow (0, 1)$$

![Từ đường thẳng không giới hạn sang đường sigmoid trong (0, 1)](assets/machine-learning/chart/linear-to-sigmoid.png)

Sau đó ta đặt ra một **giá trị ngưỡng** (threshold), ví dụ **0.5**:

- Nếu giá trị sau khi ánh xạ **lớn hơn hoặc bằng ngưỡng** → kết luận là **class 1**.
- Nếu **nhỏ hơn ngưỡng** → kết luận là **class 0**.

Đây cũng chính là ý tưởng của thuật toán **Logistic Regression**.

### Hàm sigmoid

Trong Logistic Regression, sau khi input đi qua linear regression và tạo ra output, output đó được cho đi qua tiếp một hàm gọi là **hàm sigmoid**:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Hàm sigmoid nhận input z là một giá trị bất kỳ trong $(-\infty, +\infty)$ và tạo ra output là một giá trị nằm trong khoảng **(0, 1)**.

![Đồ thị hàm sigmoid](assets/machine-learning/chart/sigmoid-function.png)

Quay lại bài toán của ta: input của hàm sigmoid chính là output của linear regression, tức $z = ax + b$. Do đó output của cả mô hình là:

$$\hat{p} = \sigma(ax + b) = \frac{1}{1 + e^{-(ax + b)}}$$

Trên dữ liệu thật, các điểm class 0 nằm ở mức y = 0, các điểm class 1 nằm ở mức y = 1, và đường cong đỏ chính là $\sigma(ax+b)$:

![Logistic Regression: đường sigmoid và ngưỡng 0.5](assets/machine-learning/chart/sigmoid-logistic.png)

### Ví dụ: một điểm dữ liệu mới

Đặt ngưỡng bằng 0.5. Giả sử bây giờ ta có một điểm dữ liệu và cho nó đi qua thuật toán Logistic Regression. Về bản chất, ta cho nó đi qua **linear regression trước**, rồi cho đi qua tiếp **hàm sigmoid**, và tạo ra output là **0.85**.

Ta so sánh 0.85 với ngưỡng 0.5: thấy **0.85 lớn hơn 0.5**, do đó ta kết luận điểm dữ liệu này thuộc về **class số 1**.

![Điểm mới cho σ = 0.85, lớn hơn ngưỡng 0.5, nên thuộc Class 1](assets/machine-learning/chart/logistic-example-085.png)

<p align="center">
  <img src="assets/machine-learning/gif/logistic-regression.gif" alt="Điểm dữ liệu mới đi qua ax+b, sigmoid rồi so với ngưỡng 0.5" width="720">
</p>

*Hình động: điểm đầu tiên cho σ = 0.85 > 0.5 → Class 1; điểm thứ hai cho σ = 0.20 < 0.5 → Class 0.*

> 💡 Hàm sigmoid có $\sigma(0) = 0.5$. Với ngưỡng 0.5, ranh giới giữa hai class chính là nơi $ax + b = 0$. Output của sigmoid có thể hiểu như **xác suất** thuộc class 1. Còn ngưỡng 0.5 chỉ là mặc định, có thể đổi tùy bài toán (ví dụ muốn "bắt nhầm còn hơn bỏ sót" thì hạ ngưỡng xuống).

### ⚠️ Một điểm cần lưu ý

> Mặc dù tên của thuật toán có chữ **regression**, **Logistic Regression lại là thuật toán dành cho bài toán classification** (phân loại), không phải hồi quy.

### Dùng trong scikit-learn

Trong scikit-learn có một class cùng tên là `LogisticRegression`. Nếu muốn kết hợp Logistic Regression với các kỹ thuật regularization như Lasso, Ridge hay Elastic Net, ta dùng tham số **`penalty`**, và chỉ ra penalty là `"l1"`, `"l2"` hay `"elasticnet"`. **Mặc định** thì Logistic Regression được kết hợp với **L2 (Ridge)**.

```python
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(penalty="l2")   # mặc định là L2
clf.fit(X_train, y_train)
clf.predict_proba(X_new)                 # xác suất cho từng class
```

> 💡 Độ mạnh của regularization ở `LogisticRegression` điều khiển bằng tham số **`C` = nghịch đảo của λ**: `C` càng **nhỏ** thì regularization càng **mạnh**. Ngược chiều với `alpha` của `Lasso/Ridge`.

---

## 7. Multinomial Logistic Regression

Vừa rồi ta áp dụng Logistic Regression để giải quyết bài toán **binary classification**, tức bài toán chỉ có hai class. Vậy nếu bài toán phân loại có **nhiều hơn hai class** thì sao? Lúc này ta có một phiên bản mở rộng gọi là **Multinomial Logistic Regression**.

![Dữ liệu 2 class dùng 1 phương trình; 4 class dùng 4 phương trình](assets/machine-learning/chart/binary-vs-multiclass-data.png)

### So sánh hai thuật toán

Hình dưới đặt hai thuật toán cạnh nhau: bên trái là Logistic Regression cho binary classification, bên phải là Multinomial Logistic Regression khi có nhiều hơn hai class.

![Logistic Regression và Multinomial Logistic Regression](assets/machine-learning/image/03-logistic-vs-multinomial.png)

**Khác biệt thứ nhất: số phương trình.**
Trong Logistic Regression ta chỉ có **duy nhất một** phương trình là $ax + b$. Còn trong Multinomial Logistic Regression ta có **K phương trình khác nhau**, với K là số lượng class. Ví dụ ở đây có 4 class thì ta có 4 phương trình:

$$a_1x + b_1,\quad a_2x + b_2,\quad a_3x + b_3,\quad a_4x + b_4$$

**Khác biệt thứ hai: hàm kích hoạt.**
Nếu trong Logistic Regression ta dùng hàm **sigmoid** (rồi so với ngưỡng 0.5), thì trong Multinomial Logistic Regression ta dùng hàm **softmax**, sau đó chọn class có giá trị lớn nhất (`max()`).

### Hàm softmax

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Tác dụng của hàm softmax là ánh xạ **input là một vector** với các phần tử có giá trị trong $(-\infty, +\infty)$ thành **một vector output** có các phần tử là giá trị nằm trong khoảng **từ 0 đến 1**, và **tổng của các phần tử này đúng bằng 1**.

![Softmax: từ vector điểm thô sang vector xác suất](assets/machine-learning/image/08-softmax-layer.png)

Nhờ đặc điểm này, output của hàm softmax thường được diễn giải như **xác suất mà mô hình dự đoán cho từng class**. Như trong ví dụ trên (năm class), mô hình dự đoán rằng điểm dữ liệu có khả năng **2% thuộc về class số 1, 90% thuộc về class số 2, 5% thuộc về class số 3, 1% thuộc về class số 4 và 2% thuộc về class số 5**. Tương tự Logistic Regression, trong Multinomial Logistic Regression ta cũng chọn phần tử có **giá trị lớn nhất** (class số 2, vì điểm 5.1 cao nhất) làm dự đoán cuối cùng.

**Tính từng bước.** Bước 1: lấy $e^{z}$ cho từng phần tử (luôn dương). Bước 2: cộng tất cả lại được 181.73. Bước 3: chia từng $e^{z}$ cho tổng đó, ta được xác suất.

![Softmax tính từng bước từ vector 1.3, 5.1, 2.2, 0.7, 1.1](assets/machine-learning/image/16-softmax-steps.png)

<p align="center">
  <img src="assets/machine-learning/gif/softmax.gif" alt="Tăng điểm của Class 2 thì xác suất của nó tăng, các class khác giảm, tổng luôn bằng 1" width="720">
</p>

*Hình động: nâng dần điểm thô của Class 2 từ −1 đến 5.1. Xác suất của Class 2 tăng lên, các class còn lại tự động bị "nhường" bớt, và tổng luôn bằng 1.*

> 💡 **Sigmoid là trường hợp riêng của softmax khi K = 2**, nên Multinomial Logistic Regression đúng là "phiên bản mở rộng" của Logistic Regression. Khi dùng class `LogisticRegression` của scikit-learn, nếu bộ dữ liệu có nhiều hơn hai class thì nó sẽ **tự động chuyển sang multinomial**.

---

## 8. Bayes Theorem và Naive Bayes

Trước khi đến với thuật toán tiếp theo, ta hãy nói về một định lý vô cùng quan trọng trong lý thuyết xác suất, được ứng dụng rất rộng rãi trong data và Machine Learning. Đó là **định lý Bayes** (Bayes Theorem).

### Định lý Bayes

Định lý Bayes giúp ta tính được xác suất xảy ra một sự kiện nào đó, **biết rằng một sự kiện khác đã xảy ra rồi**. Cụ thể, nếu ký hiệu hai sự kiện là A và B thì xác suất để xảy ra A, biết rằng B đã xảy ra rồi, bằng xác suất xảy ra B biết rằng A đã xảy ra rồi, nhân với xác suất xảy ra A, rồi chia cho xác suất xảy ra B:

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

![Định lý Bayes](assets/machine-learning/image/17-bayes-theorem.png)

### Bài toán: phân loại cảm xúc của một đoạn text

Bây giờ quay lại với bài toán **binary classification** (chỉ có hai class). Giả sử ta muốn xây dựng một mô hình để phân loại xem một đoạn text đầu vào có ý nghĩa **tích cực** (positive) hay **tiêu cực** (negative).

Ví dụ đoạn text đầu vào là *"You are pretty annoying"*, tiếng Việt nghĩa là *"Mày khá là phiền phức"*. Về bản chất, đoạn text được tạo thành từ **các từ riêng lẻ**. Ta sẽ xem xét một cách tiếp cận: nếu một đoạn text chứa các từ `you`, `are`, `pretty`, `annoying` thì xác suất đoạn text này mang ý nghĩa tích cực là bao nhiêu phần trăm, và xác suất mang ý nghĩa tiêu cực là bao nhiêu phần trăm?

![Phân loại cảm xúc: words đi vào Classifier, ra Positive hoặc Negative](assets/machine-learning/image/18-nb-sentence.png)

Rõ ràng thứ ta cần tính là **xác suất có điều kiện**, nên ta dựa vào định lý Bayes:

$$P(\text{Positive} \mid \text{words}) = \frac{P(\text{words} \mid \text{Positive})\,P(\text{Positive})}{P(\text{words})}$$

Thành phần đầu tiên ở vế phải có thể viết đầy đủ là $P(\text{you, are, pretty, annoying} \mid \text{Positive})$. Dựa vào định lý Bayes một lần nữa, ta khai triển xác suất này thành tích của bốn thành phần:

1. xác suất đoạn text có từ **you**, biết nó có ý nghĩa tích cực,
2. nhân với xác suất có từ **are**, biết nó có từ *you* và có ý nghĩa tích cực,
3. nhân với xác suất có từ **pretty**, biết nó có các từ *you, are* và có ý nghĩa tích cực,
4. nhân với xác suất có từ **annoying**, biết nó có các từ *you, are, pretty* và có ý nghĩa tích cực.

Bốn thành phần này, ngoại trừ thành phần đầu tiên, **khá khó để tính**.

### Giả thuyết "ngây thơ" (naive)

Để việc tính toán dễ dàng hơn, ta chèn thêm một **giả thuyết**: trong một đoạn text bất kỳ, nếu ta **đã biết** đoạn text này thuộc class nào (positive hay negative) thì xác suất để các từ khác nhau xuất hiện là **hoàn toàn độc lập với nhau**.

Tất nhiên điều này **không phản ánh đúng thực tế**, vì trong một đoạn text, việc các từ xuất hiện có ảnh hưởng và quan hệ qua lại với nhau, không thể hoàn toàn độc lập. Tuy nhiên giả thuyết này làm cho việc tính toán trở nên **dễ dàng hơn rất nhiều**. Từ đó ta có thuật toán **Naive Bayes** ("naive" nghĩa là "ngây thơ").

Nhờ giả thuyết độc lập, vế bên phải được viết đơn giản hơn: bằng xác suất của từ *you* nhân xác suất của từ *are* nhân xác suất của từ *pretty* nhân xác suất của từ *annoying*, **mỗi xác suất đều chỉ cần biết class**:

$$P(\text{words} \mid \text{Pos}) = P(\text{you} \mid \text{Pos}) \times P(\text{are} \mid \text{Pos}) \times P(\text{pretty} \mid \text{Pos}) \times P(\text{annoying} \mid \text{Pos})$$

![Từ Bayes Theorem đến Naive Bayes: các từ được coi là độc lập](assets/machine-learning/image/19-naive-bayes-chain.png)

Công thức này dễ tính toán hơn rất nhiều so với công thức ban đầu.

**Ví dụ số.** Giả sử từ dữ liệu huấn luyện, ta đã đếm được xác suất xuất hiện của từng từ trong mỗi class (các số dưới đây là số giả định để minh họa). Ta nhân bốn xác suất của mỗi class lại với nhau rồi chuẩn hóa. Từ *annoying* hiếm gặp trong các đoạn tích cực nhưng thường gặp trong các đoạn tiêu cực, nên kết quả nghiêng hẳn về **Negative**:

![Ví dụ số: nhân các xác suất của từng từ rồi chuẩn hóa](assets/machine-learning/image/32-nb-numeric-example.png)

> 💡 Hai class đều có chung mẫu số $P(\text{words})$, nên khi chỉ cần **so sánh** hai class, ta có thể bỏ qua nó. Chỉ cần so sánh tích ở tử số rồi chuẩn hóa như hình trên.

### Ba biến thể của Naive Bayes

Dựa vào đặc điểm và tính chất khác nhau của các đặc trưng (các biến đầu vào X), ta có các biến thể khác nhau của Naive Bayes:

- Nếu input đầu vào là các **biến rời rạc**, ví dụ các từ trong ví dụ trước, và giá trị của chúng được xác định bằng **số lần chúng xuất hiện** trong đoạn text, ta có **Multinomial Naive Bayes**.
- Nếu giá trị của từ được xác định không phải dựa trên việc chúng xuất hiện bao nhiêu lần, mà dựa trên việc chúng **có xuất hiện hay không**, ta có **Bernoulli Naive Bayes**.
- Nếu input đầu vào là **biến liên tục** và ta có thêm giả thuyết về **phân phối chuẩn**, ta có **Gaussian Naive Bayes**.

Hình dưới lấy câu *"The boy knows the boy sitting next to the table"* làm ví dụ cho hai biến thể đầu, và hai đường cong hình chuông cho biến thể thứ ba:

![Multinomial, Bernoulli và Gaussian Naive Bayes](assets/machine-learning/image/20-nb-variants.png)

Cả ba phiên bản đều có class tương ứng trong scikit-learn:

```python
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB

clf = MultinomialNB()      # đếm số lần xuất hiện
clf = BernoulliNB()        # có / không xuất hiện
clf = GaussianNB()         # đặc trưng liên tục, phân phối chuẩn
clf.fit(X_train, y_train)
```

> 💡 Nếu một từ chưa từng xuất hiện trong một class thì xác suất bằng 0 sẽ "xóa sạch" cả tích. Trong thực tế người ta cộng thêm một hằng số nhỏ (làm mượt Laplace), tham số `alpha` của `MultinomialNB`.

---

## 9. Decision Tree — Cây quyết định

Từ đầu bài cho đến giờ, ta mới đi qua các thuật toán dành cho bài toán hồi quy hoặc cho bài toán phân loại. Bây giờ ta sẽ tìm hiểu các thuật toán có thể áp dụng **cho cả hai bài toán**. Đầu tiên là một thuật toán có thể coi là **dễ trực quan hóa và dễ giải thích nhất** trong Machine Learning: **Decision Tree**, tiếng Việt gọi là **cây quyết định**.

### Cấu trúc của cây

Decision Tree về cơ bản có cấu trúc dạng cây. Nó được tạo thành từ các **Decision Node** (nút quyết định) và các **Leaf Node** (nút lá). Trong tất cả các Decision Node có một nút đặc biệt là **Root Node**, là gốc của toàn bộ cây.

![Cấu trúc của Decision Tree: Root Node, Decision Node, Leaf Node](assets/machine-learning/image/21-decision-tree-structure.png)

Decision Tree được đặc biệt yêu thích để giải thích thuật toán cho những người trái ngành, vì nó rất **trực quan và dễ hiểu**. Ví dụ, đây là một cây quyết định dùng để dự đoán hoặc gợi ý xem một công ty có nên nhận các ứng viên hay không, dựa vào profile của họ. Với mỗi ứng viên, ta dựa vào các thông tin như: có bằng đại học hay không, nếu có thì có bằng giỏi hay không, có chứng chỉ ngoại ngữ (IELTS) hay không, có kinh nghiệm làm việc hay không.

![Cây quyết định chọn ứng viên](assets/machine-learning/image/22-decision-tree-hiring.png)

*Các số vàng và hồng cạnh mỗi nút là số lượng ứng viên đi vào từng nhánh (Yes / No), và ở nút lá là số người công ty đã nhận (vàng) và đã từ chối (hồng).*

### Quá trình huấn luyện: xây cây từng bước

Để có được một cây như vậy, ta đã phải trải qua quá trình huấn luyện với dữ liệu có đánh nhãn. Quá trình này diễn ra như thế nào? Hãy lấy một ví dụ.

Giả sử ta có bộ dữ liệu về **1000 ứng viên** đã từng ứng tuyển vào công ty. Với mỗi ứng viên, ta có các thông tin như: có bằng đại học hay không (nếu có thì bằng gì), có chứng chỉ ngoại ngữ hay không, có kinh nghiệm làm việc hay không, và ta cũng biết công ty **đã nhận hay đã từ chối** họ. Ta dựa vào danh sách này để xây dựng cây, nhằm dự đoán hoặc gợi ý trong tương lai khi có ứng viên mới.

Trong quá trình xây dựng cây, ta sẽ phải **liên tục đặt các câu hỏi** và **phân nhánh các điểm dữ liệu** (ở đây là các ứng viên) dựa vào kết quả của câu hỏi:

1. **Câu hỏi đầu tiên:** ứng viên có bằng đại học hay không? Nếu có 600 người có bằng và 400 người không, ta phân 600 người sang nhánh trái và 400 người sang nhánh phải.
2. Đi tiếp vào nhánh **có bằng đại học**, ta đặt câu hỏi thứ hai: họ có bằng giỏi hay không? Trong 600 người, có 100 người bằng giỏi và 500 người không. Ta phân 500 người không bằng giỏi sang nhánh trái và 100 người bằng giỏi sang nhánh phải.
3. Nhìn vào danh sách, ta thấy trong 100 người có bằng đại học **và** bằng giỏi, công ty nhận cả 100 và không từ chối ai. Tỉ lệ 100 nhận / 0 từ chối rất **lệch**, nên trong tương lai, ai có bằng đại học và bằng giỏi ta sẽ gợi ý **nhận** luôn.
4. Với nhánh có bằng đại học nhưng không phải bằng giỏi (500 người), nếu tỉ lệ nhận / từ chối rất lệch (ví dụ nhận 450, từ chối 50, hoặc ngược lại nhận 20, từ chối 480) thì ta cũng có thể quyết định luôn. Còn nếu **chưa quá lệch** thì ta tiếp tục đặt thêm câu hỏi, ví dụ: ứng viên có chứng chỉ IELTS hay không? Trong 500 người, có 200 người có và 300 người không, ta lại phân nhánh tiếp.

<p align="center">
  <img src="assets/machine-learning/gif/decision-tree-build.gif" alt="Cây quyết định được xây dựng từng bước" width="760">
</p>

Ở mỗi nhánh, ta phải cân nhắc: **tiếp tục phân nhánh** (đặt thêm câu hỏi) hay **đưa ra quyết định luôn**. Nếu muốn quyết định luôn, ta dùng **quy tắc đa số**. Rất đơn giản: ví dụ trong 200 người có chứng chỉ IELTS, có 120 người công ty nhận và 80 người công ty từ chối. Vì 120 lớn hơn 80, nên ta quyết định **nhận**. Tức là trong tương lai, ứng viên có bằng đại học nhưng không phải bằng giỏi, mà có chứng chỉ IELTS, thì ta sẽ nhận.

Trong thực tế, việc xây dựng cây dựa vào rất nhiều yếu tố, ví dụ:

- **độ sâu tối đa** của cây là bao nhiêu,
- mỗi nút lá muốn có **tối thiểu bao nhiêu phần tử**,
- **độ lệch tối thiểu** giữa các class tại nút lá khi đưa ra quyết định. Độ lệch càng lớn càng tốt, vì có nghĩa là ta rất chắc chắn về dự đoán. Trong cây trên, các nút lá như `100 / 0` hay `50 / 250` là rất tốt, còn `120 / 80` hay `100 / 200` thì chưa tốt lắm.

### Chọn feature nào để đặt câu hỏi? Gini Impurity

Một câu hỏi nữa cần trả lời: trong quá trình xây dựng cây, ở **mỗi Decision Node**, ta phải chọn **feature (đặc trưng) nào** để đặt câu hỏi và phân nhánh dữ liệu. Ví dụ, tại nút gốc, vì sao ta chọn câu hỏi "có bằng đại học hay không" mà không phải "có IELTS hay không" hay "có kinh nghiệm hay không"?

Một cách tổng quát, tại mỗi Decision Node ta chọn feature sao cho nó **phân tách dữ liệu càng lệch càng tốt**. Có nhiều cách để đánh giá độ lệch này. Một trong những cách phổ biến và được sử dụng rộng rãi nhất là **Gini Impurity**:

$$\text{Gini} = 1 - \sum_{i=1}^{C} (p_i)^2$$

Trong công thức này, $C$ là tổng số class (trong ví dụ hiện tại $C = 2$) và $p_i$ là xác suất để một phần tử thuộc về class $i$.

- Nếu một feature giúp phân chia một nút càng **lệch** thì Gini Impurity càng **thấp**.
- Nếu một feature làm cho một nút bị phân chia **đều** thì Gini Impurity sẽ **cao**.
- Gini Impurity thấp nhất là **0** và cao nhất là **0.5** (với 2 class). **Càng thấp càng tốt, càng cao càng tồi.**

**Ví dụ.** Ta có bộ dữ liệu về **14 người** đã từng đến ngân hàng vay tiền; có người được cho vay, có người không. Với mỗi người ta biết: tuổi, thu nhập, có phải sinh viên hay không, và chỉ số tín dụng. Hãy đánh giá Gini Impurity của từng feature.

Với feature **Age**, ta có ba nhóm: trẻ tuổi, trung tuổi và lớn tuổi.

- **Trẻ tuổi:** 5 người, trong đó 2 người được cho vay và 3 người không. Xác suất cho vay là 40%, không cho vay là 60%. Gini $= 1 - (0.4^2 + 0.6^2) = 0.48$. Giá trị này gần 0.5 nên khá tồi, vì nó phân chia khá đều.
- **Trung tuổi:** 4 người, cả 4 đều được cho vay. Xác suất cho vay là 100%, không cho vay là 0%. Gini $= 1 - (1^2 + 0^2) = 0$. Đây là giá trị **tốt nhất** có thể có.
- **Lớn tuổi:** 5 người, 3 người được vay và 2 người không. Tương tự nhóm trẻ tuổi, Gini cũng bằng $0.48$.

Gini của cả feature **Age** là **trung bình có trọng số** của các nhánh con:

$$\text{Gini}_{\text{Age}} = \frac{0.48 \times 5 + 0 \times 4 + 0.48 \times 5}{14} = 0.343$$

Ta làm tương tự cho các feature còn lại, rồi so sánh tất cả. **Feature nào có Gini Impurity thấp nhất thì được chọn.** Ở đây feature **Age (0.343)** thấp hơn Income (0.440), Student (0.367) và Credit Rating (0.429), nên Age được chọn.

![Gini Impurity của bốn feature, Age thấp nhất](assets/machine-learning/image/23-gini-bank-example.png)

Ngoài Gini Impurity, ta cũng có thể dùng các chỉ số khác, ví dụ **Entropy**, để quyết định ở mỗi Decision Node feature nào là tốt nhất:

$$\text{Entropy} = \sum_{i=1}^{C} -p_i \log_2(p_i)$$

Hình dưới so sánh hai chỉ số. Cả hai đều bằng 0 khi nút "thuần" (toàn một class) và cao nhất khi hai class chia đều:

![Công thức và đồ thị Gini Impurity, Entropy](assets/machine-learning/chart/gini-entropy.png)

### Ưu điểm, nhược điểm

Ngoài ưu điểm là **dễ hiểu và trực quan**, Decision Tree cũng có một vài nhược điểm:

1. **Rất dễ bị overfitting**, đặc biệt khi cây quá sâu, có quá nhiều level.
2. Chỉ một vài **thay đổi nhỏ** trong dữ liệu cũng có thể dẫn đến một thay đổi rất lớn trong cấu trúc của toàn bộ cây.

Decision Tree về lý thuyết áp dụng được cho cả classification lẫn regression. Tuy nhiên trong thực tế, người ta **ít khi dùng Decision Tree cho bài toán regression**, vì rất khó tìm được một điểm cân bằng giữa việc mô hình bị overfitting và mô hình bị underfitting.

### Underfitting là gì?

**Underfitting** là hiện tượng **đối lập** với overfitting. Trong underfitting, dữ liệu quá phức tạp trong khi mô hình lại quá đơn giản, nên mô hình không đủ khả năng tổng quát hóa xu hướng của dữ liệu:

![Underfitting (đường quá đơn giản) và Overfitting (đường quá phức tạp)](assets/machine-learning/chart/underfit-overfit-classification.png)

Trong scikit-learn, Decision Tree có hai class cho hai bài toán:

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

clf = DecisionTreeClassifier(max_depth=4, criterion="gini")   # hoặc "entropy"
reg = DecisionTreeRegressor(max_depth=4)
```

> 💡 `max_depth` chính là "độ sâu tối đa của cây": giới hạn nó là cách đơn giản nhất để chống overfitting.

---

## 10. Random Forest — Rừng ngẫu nhiên

Dù là cho bài toán classification hay regression, một Decision Tree **dùng đơn lẻ** thường có độ chính xác không cao. Vì vậy trong thực tế, người ta thường tìm cách **kết hợp nhiều Decision Tree lại với nhau** để tăng độ chính xác. Một trong những thuật toán nổi tiếng nhất đi theo hướng tiếp cận này là **Random Forest**, tiếng Việt gọi là **rừng ngẫu nhiên**.

Random Forest kết hợp nhiều Decision Tree lại với nhau. Mỗi Decision Tree sẽ cho dự đoán của riêng mình, và Random Forest sẽ **tổng hợp** tất cả các dự đoán này để cho ra dự đoán cuối cùng. Cách tổng hợp cụ thể tùy vào bài toán:

- **Classification:** dùng **majority vote**. Class nào được **đa số** các cây bình chọn thì là dự đoán cuối cùng. Ví dụ ở đây ta áp dụng Random Forest vào bài toán phân loại chó và mèo: ba cây chọn "chó", một cây chọn "mèo" nên kết quả là **chó**.
- **Regression:** dùng **averaging**, tức tính **giá trị trung bình** dự đoán của tất cả các cây. Ví dụ áp dụng vào bài toán dự đoán nhiệt độ ngoài trời, bốn cây dự đoán 29°C, 31°C, 30°C, 32°C, nên kết quả là 30.5°C.

![Random Forest: majority vote cho classification, averaging cho regression](assets/machine-learning/image/24-random-forest-flow.png)

### Làm sao để mỗi cây khác nhau? Bootstrapping

Có một điểm cần chú ý. Để việc kết hợp nhiều Decision Tree thực sự có ý nghĩa, **mỗi cây cần được huấn luyện trên một bộ dữ liệu khác nhau**. Vì sao? Nếu huấn luyện tất cả các cây trên cùng một bộ dữ liệu thì chúng sẽ học theo cách giống nhau và cho ra dự đoán giống hệt nhau. Lúc đó, kết hợp nhiều cây cũng không khác gì chỉ dùng duy nhất một cây.

Để có được các bộ dữ liệu khác nhau, ta dùng một kỹ thuật gọi là **bootstrapping**. Về bản chất, đây là phương pháp **lấy mẫu có hoàn lại** từ bộ dữ liệu gốc: ta lấy mẫu có hoàn lại nhiều lần để tạo ra nhiều bộ dữ liệu con khác nhau, mỗi bộ dữ liệu con được dùng để huấn luyện một Decision Tree. Hình động dưới đây minh họa việc tạo bốn tập con từ tập dữ liệu gốc: để ý một điểm có thể được chọn nhiều lần, hoặc không được chọn lần nào.

<p align="center">
  <img src="assets/machine-learning/gif/bootstrapping.gif" alt="Bootstrapping: lấy mẫu có hoàn lại để tạo 4 tập dữ liệu con" width="720">
</p>

### Làm sao để các cây còn đa dạng hơn? Chọn feature ngẫu nhiên

Để tăng sự đa dạng giữa các cây, ngoài việc mỗi cây chỉ được huấn luyện với một bộ dữ liệu con, còn một điểm nữa cần chú ý: trong quá trình huấn luyện, tại mỗi Decision Node, ta **không được phép chọn feature tốt nhất trong toàn bộ các feature**, mà chỉ được chọn feature tốt nhất trong **một tập con các feature**.

Ví dụ ta có bốn feature khác nhau. Nếu xây dựng một Decision Tree đơn lẻ bình thường, tại mỗi Decision Node ta được chọn feature tốt nhất trong cả bốn feature. Nhưng nếu đang xây dựng cây số 3 trong Random Forest, thì tại mỗi Decision Node ta **chỉ được chọn feature tốt nhất trong ba feature ngẫu nhiên** mà thôi. Điều này làm tăng sự đa dạng giữa các cây, và từ đó làm đa dạng các dự đoán của chúng.

![Decision Tree đơn lẻ chọn trong 4 feature; cây trong Random Forest chỉ chọn trong 3 feature ngẫu nhiên](assets/machine-learning/image/25-random-forest-features.png)

### Ưu điểm, nhược điểm

Nhìn chung, so với Decision Tree, Random Forest thường có **độ chính xác cao hơn** và **ít có nguy cơ bị overfitting hơn**. Đây là một trong những thuật toán được rất nhiều người yêu thích trong Machine Learning.

Ngược lại, Random Forest có **tính giải thích thấp hơn** Decision Tree. *Tính giải thích* hiểu một cách đơn giản là: sau khi mô hình đưa ra dự đoán cuối cùng, ta có thể **quay ngược lại để giải thích vì sao** mô hình lại đưa ra dự đoán như vậy. Decision Tree có tính giải thích rất cao, vì ta đi theo đường từ Root Node đến Leaf Node là giải thích được. Còn Random Forest, vì nó kết hợp dự đoán của nhiều cây, nên việc giải thích khó khăn hơn rất nhiều. Ngoài ra Random Forest cũng tiêu tốn **nhiều tài nguyên tính toán và thời gian hơn**, vì phải huấn luyện nhiều Decision Tree cùng một lúc.

```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

clf = RandomForestClassifier(n_estimators=100)   # số cây trong rừng
reg = RandomForestRegressor(n_estimators=100)
```

---

## 11. Support Vector Machine (SVM)

Bây giờ ta sẽ tìm hiểu một trong những thuật toán có thể coi là **phức tạp nhất** trong số các thuật toán Machine Learning cơ bản: **Support Vector Machine**.

### Đường phân cách tối ưu, margin và support vector

Với bài toán phân loại, mục tiêu của SVM là tìm ra **một đường phân cách tốt nhất** để chia các điểm dữ liệu thuộc các class khác nhau trong không gian đa chiều. Ví dụ ở đây ta có bài toán binary classification với hai class: **hình tròn** và **hình sao** trong không gian hai chiều.

Đường phân cách tối ưu là **đường thẳng nằm ở giữa**. Nó tối ưu vì thỏa mãn hai điều kiện:

1. Nó **cách đều** các điểm gần nhất thuộc hai class. Khoảng cách này gọi là **margin**, tiếng Việt gọi là **lề**.
2. **Margin** mà đường phân cách tối ưu này tạo ra là **tối đa**.

Trong SVM, các điểm dữ liệu thuộc về các class mà **gần đường phân cách tối ưu nhất** được gọi là **support vector** (vector hỗ trợ). Vì sao gọi là support vector? Vì chúng chính là những thành phần **quyết định vị trí**, hay nói chính xác hơn là quyết định **công thức** của đường phân cách tối ưu. Ví dụ trong không gian hai chiều, đường phân cách tối ưu có công thức $y = ax + b$ thì các support vector sẽ quyết định xem $a$ và $b$ bằng bao nhiêu.

<p align="center">
  <img src="assets/machine-learning/gif/svm-margin.gif" alt="SVM: đường phân cách tối ưu, margin và support vector" width="680">
</p>

![Support vector là các điểm được khoanh đỏ, nằm sát margin](assets/machine-learning/chart/svm-support-vectors.png)

Các đường phân cách được gọi là **hyperplane**, tiếng Việt gọi là **siêu phẳng**; đường phân cách tối ưu gọi là **optimal hyperplane**, **siêu phẳng tối ưu**. Hình dạng của siêu phẳng tùy thuộc vào không gian nó đang nằm. Chú ý: **số chiều của siêu phẳng bao giờ cũng kém số chiều của không gian là một**. Trong không gian hai chiều, siêu phẳng là một đường thẳng (1 chiều). Trong không gian ba chiều, siêu phẳng là một mặt phẳng (2 chiều).

![Siêu phẳng: đường thẳng trong 2D, mặt phẳng trong 3D](assets/machine-learning/chart/svm-hyperplane.png)

### Hai thách thức và cách giải quyết

Trong các bộ dữ liệu thực tế, SVM phải đối mặt với hai thách thức.

**Thách thức 1: không phải lúc nào cũng tìm được đường phân cách hoàn hảo.** Không phải lúc nào SVM cũng có thể tìm được một đường phân cách tối ưu để phân chia **hoàn hảo** tất cả các điểm dữ liệu mà không sai sót một chút nào. Để giải quyết, trong quá trình xây dựng và huấn luyện SVM, ta thiết lập một **hyperparameter** (siêu tham số) gọi là **C**. Giá trị này là cái **ngưỡng** mà ta chấp nhận: SVM của ta sẽ có **một vài phân loại sai**, miễn là dưới ngưỡng này là được.

![Hyperparameter C: chấp nhận phân loại sai thì margin rộng hơn](assets/machine-learning/chart/svm-hyperparameter-c.png)

> 💡 Trong scikit-learn, `C` hoạt động như một mức "phạt" cho điểm bị phân loại sai: `C` **càng lớn** thì càng ít chấp nhận sai (margin hẹp, dễ overfit); `C` **càng nhỏ** thì chấp nhận sai nhiều hơn (margin rộng).

**Thách thức 2: dữ liệu không phân chia tuyến tính được.** Không phải lúc nào dữ liệu cũng có thể được phân chia một cách **tuyến tính**. Nghĩa là, ví dụ trong không gian hai chiều, không phải lúc nào ta cũng kẻ được một đường thẳng để phân chia các điểm dữ liệu về hai phía. Lúc này, người ta áp dụng một kỹ thuật gọi là **kernel trick** để đưa dữ liệu từ **không gian ít chiều lên không gian nhiều chiều hơn**. Trong không gian nhiều chiều này, dữ liệu có thể dễ dàng được phân chia một cách tuyến tính hơn.

Như trong ví dụ này: ở không gian gốc (hai chiều), dữ liệu không thể được phân chia tuyến tính. Ta dùng kernel trick đưa nó lên không gian **ba chiều**, và ở đó dữ liệu có thể được phân chia tuyến tính thông qua **một mặt phẳng**.

![Kernel trick: từ không gian 2 chiều lên 3 chiều để chia bằng một mặt phẳng](assets/machine-learning/chart/svm-kernel-trick.png)

Hình trên là sơ đồ ý tưởng. Dưới đây là một ví dụ cụ thể với dữ liệu thật: hai class xếp thành hai vòng đồng tâm nên không thể chia bằng một đường thẳng. Nếu ta "nâng" mỗi điểm lên độ cao $z = x_1^2 + x_2^2$ thì các điểm ở xa tâm bị nâng cao hơn các điểm ở gần tâm, và một mặt phẳng nằm ngang chia được hai class.

![Ví dụ cụ thể: nâng dữ liệu lên 3 chiều bằng z = x₁² + x₂²](assets/machine-learning/chart/svm-kernel-lift.png)

Còn **kernel trick là gì**, vì sao nó giúp tăng chiều dữ liệu, và vì sao sau khi tăng chiều ta lại phân chia dữ liệu tuyến tính dễ dàng hơn? Thật ra đây cũng là một kỹ thuật khá phức tạp và trong vài câu rất khó để giải thích tường minh, nên mình sẽ để dành riêng cho một bài viết khác.

### Ưu điểm, nhược điểm

SVM là một thuật toán có **hiệu năng rất cao** và làm việc đặc biệt tốt với **dữ liệu nhiều chiều**, vì bản thân thuật toán đã đưa dữ liệu từ không gian ít chiều lên không gian nhiều chiều. Tuy nhiên SVM cũng có thể trở nên **rất chậm** khi áp dụng lên những bộ dữ liệu có quá nhiều data point.

```python
from sklearn.svm import SVC, SVR

clf = SVC(C=1.0, kernel="rbf")   # phân loại
reg = SVR(C=1.0, kernel="rbf")   # hồi quy
```

---

## 12. K-Nearest Neighbors (KNN)

Sau khi vừa tìm hiểu một thuật toán rất phức tạp như SVM, bây giờ ta đến với một thuật toán rất đơn giản, thậm chí có thể coi là **đơn giản bậc nhất** trong Machine Learning: **K-Nearest Neighbors**, hay **K người hàng xóm gần nhất**.

### KNN khác các thuật toán trước ở điểm nào?

Tất cả các thuật toán ta tìm hiểu từ đầu đến giờ đều tuân theo một **mô-típ chung**: ta cần dùng một **training data** (bộ dữ liệu huấn luyện) để huấn luyện mô hình, nhằm tìm ra một **đường phân cách** giúp phân chia các điểm dữ liệu thuộc các class khác nhau về các phía khác nhau của đường này. Tùy thuật toán, đường phân cách có những hình dạng khác nhau: đường thẳng, đường cong, đường gấp khúc, mặt phẳng, hoặc nhiều hình dạng khác. Sau quá trình huấn luyện, ta tìm được công thức của đường phân cách, và trong tương lai dùng nó để **dự đoán class** cho các điểm dữ liệu mới chưa từng thấy.

![Mô-típ chung của các thuật toán trước: huấn luyện để tìm đường phân cách](assets/machine-learning/chart/all-algorithms-boundary.png)

Nhưng với KNN, ta đi theo một hướng tiếp cận **hoàn toàn khác**: **hoàn toàn không có quá trình huấn luyện**. Thay vào đó, tất cả các data point của bộ dữ liệu huấn luyện được **dùng trực tiếp** trong quá trình đem mô hình đi dự đoán cho các điểm dữ liệu mới.

### KNN dự đoán như thế nào?

Ví dụ ở đây ta vẫn có hai class: hình tròn và hình sao, và một điểm dữ liệu mới (điểm hình vuông). Ta cần dự đoán điểm hình vuông này thuộc class nào. Để áp dụng KNN:

1. **Xác định K bằng bao nhiêu.** Thường người ta chọn K là **số lẻ**, như 3 hoặc 5. Ở đây ta chọn K = 3.
2. **Tìm K điểm dữ liệu gần điểm dữ liệu mới nhất.**
3. Đánh giá xem trong K điểm đó, **đa số** thuộc về class nào, thì gán class này cho điểm dữ liệu mới. Trong ví dụ này, điểm dữ liệu mới được gán cho class hình tròn.

<p align="center">
  <img src="assets/machine-learning/gif/knn-classification.gif" alt="KNN: tìm 3 láng giềng gần nhất rồi chọn class theo đa số" width="560">
</p>

### Chọn K như thế nào?

Trong các bài toán thực tế, việc lựa chọn số K phù hợp là **vô cùng quan trọng**. Vì nếu K **bé quá** thì thuật toán sẽ dễ bị **overfitting**, còn nếu K **lớn quá** thì thuật toán sẽ dễ bị **underfitting**.

![K = 1 (overfitting), K = 9 (vừa), K = 81 (underfitting)](assets/machine-learning/chart/knn-k-values.png)

### KNN cho bài toán Regression

Nếu trong bài toán classification ta áp dụng quy tắc **majority vote**, thì trong bài toán regression ta áp dụng quy tắc **averaging**, tức là tính **trung bình** các giá trị của các điểm dữ liệu gần nhất. Nói chung tương tự như Random Forest. Ví dụ dưới đây, ba láng giềng gần nhất có giá trị 40, 35 và 37, nên dự đoán cho điểm mới là trung bình của chúng:

![KNN Regression: lấy trung bình giá trị của K láng giềng](assets/machine-learning/chart/knn-regression.png)

### Ưu điểm, nhược điểm

Ưu điểm của KNN là **dễ hiểu, trực quan và dễ giải thích kết quả**. Nhưng nhược điểm là nó sẽ **vô cùng chậm với những bộ dữ liệu lớn**, những bộ dữ liệu có rất nhiều data point. Vì với mỗi điểm dữ liệu mới muốn dự đoán, ta phải tính khoảng cách từ điểm này đến **tất cả** các điểm dữ liệu đang có trong bộ dữ liệu huấn luyện. Nếu chỉ có vài data point thì không sao, nhưng nếu có vài trăm nghìn hay thậm chí vài triệu data point thì điều này sẽ vô cùng tốn tài nguyên và thời gian tính toán.

```python
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

clf = KNeighborsClassifier(n_neighbors=5)
reg = KNeighborsRegressor(n_neighbors=5)
```

---

## 13. Ensemble Learning — Học tổng hợp

Từ đầu bài đến giờ, ta thấy hầu hết các thuật toán đã tìm hiểu đều là các thuật toán **đơn lẻ**. Chỉ có một ngoại lệ duy nhất là **Random Forest**, khi nó kết hợp nhiều Decision Tree lại với nhau. Cách tiếp cận **kết hợp nhiều mô hình đơn giản có độ chính xác thấp thành một mô hình phức tạp có độ chính xác cao**, hay nói cách khác là **lấy số lượng đổi lấy chất lượng**, là một cách tiếp cận vô cùng thú vị trong Machine Learning. Cách tiếp cận này được gọi là **Ensemble Learning**, hay **phương pháp học tổng hợp**.

Cách tiếp cận này dựa trên một nhận định được thừa nhận rộng rãi: **việc kết hợp nhiều mô hình lại với nhau sẽ tốt hơn việc dùng các mô hình đơn lẻ**. Trong Ensemble Learning, ta có bốn kiểu chính: **Bagging**, **Boosting**, **Voting** và **Stacking**. Ta sẽ lần lượt tìm hiểu từng kiểu.

![Ensemble Learning: nhiều mô hình đơn giản kết hợp thành một mô hình mạnh](assets/machine-learning/image/26-ensemble-overview.png)

### 13.1 Bagging

Thực ra trong bài này ta đã làm quen với Bagging thông qua ví dụ **Random Forest** rồi. Trong Bagging, mục tiêu là **huấn luyện nhiều mô hình con khác nhau**. Các mô hình con này thường **cùng một loại**, ví dụ như trong Random Forest thì chúng đều là Decision Tree. Các mô hình con này thường được gọi là **weak models** (mô hình yếu), thường có độ chính xác không cao và dễ bị overfitting.

Mỗi mô hình con được huấn luyện trên **một bộ dữ liệu con khác nhau**, được lấy mẫu từ bộ dữ liệu gốc thông qua phương pháp **bootstrapping** (lấy mẫu có hoàn lại).

Có một điểm cần chú ý: trong Bagging nói chung, cũng như trong Random Forest nói riêng, việc các mô hình con bị overfitting trên các tập dữ liệu con của chúng, hay nói cách khác là các mô hình con có **low bias nhưng high variance**, là chuyện hoàn toàn bình thường và là thứ ta đã lường trước. Sau khi kết hợp dự đoán của các mô hình con lại với nhau, thông qua **majority vote** (nếu là classification) hoặc **averaging** (nếu là regression), ta nâng cao được độ chính xác và đồng thời **làm giảm variance** của mô hình.

![Bagging: các mô hình con học song song trên các tập con khác nhau](assets/machine-learning/image/27-bagging.png)

```python
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
```

### 13.2 Boosting

Boosting cũng giống Bagging ở ý tưởng: kết hợp nhiều mô hình con (thường cùng một loại) để cải thiện độ chính xác. Nhưng **sự khác biệt** là: nếu trong Bagging ta kết hợp các mô hình con **song song, ngang hàng**, thì trong Boosting ta kết hợp chúng **tuần tự**.

Trong Boosting, **tất cả** các mô hình con đều được huấn luyện trên **toàn bộ** tập dữ liệu, chứ không phải mỗi mô hình một tập con như Bagging. Ý tưởng của Boosting là: **các mô hình sau sẽ tập trung nhiều hơn vào các điểm dữ liệu mà mô hình trước dự đoán sai**.

Nói cụ thể:

1. Mô hình đầu tiên được huấn luyện với toàn bộ tập dữ liệu, rồi đưa dự đoán cho từng điểm. Trong số đó có dự đoán đúng và dự đoán sai.
2. Mô hình thứ hai cũng được huấn luyện với toàn bộ tập dữ liệu, nhưng **tập trung hơn** vào những điểm mà mô hình đầu tiên dự đoán sai.
3. Cứ áp dụng tuần tự như vậy cho đến mô hình cuối cùng.

Làm sao để mô hình sau tập trung hơn vào các điểm mô hình trước dự đoán sai? Rất dễ: mô hình sau sẽ gán **trọng số cao hơn** cho những điểm dữ liệu mà mô hình trước dự đoán sai, và ngược lại gán trọng số **thấp hơn** cho những điểm mà mô hình trước đã dự đoán đúng rồi. Thông thường, trong Boosting, các mô hình sau có độ chính xác cao hơn các mô hình trước.

<p align="center">
  <img src="assets/machine-learning/gif/boosting.gif" alt="Boosting: điểm bị dự đoán sai được tăng trọng số cho mô hình sau" width="680">
</p>

*Hình động: điểm càng to thì trọng số càng lớn. Các điểm khoanh đỏ là điểm mô hình vừa dự đoán sai, nên ở vòng sau chúng to hơn. Dữ liệu là số liệu mình tạo để minh họa.*

![Boosting: các mô hình nối tiếp nhau, mô hình sau tập trung vào lỗi sai của mô hình trước](assets/machine-learning/image/28-boosting-flow.png)

Cuối cùng khi kết hợp dự đoán của các mô hình lại với nhau:

- **Classification:** vẫn theo quy tắc **majority vote**: class nào được đa số các mô hình con dự đoán sẽ là dự đoán cuối cùng.
- **Regression:** dùng **averaging**, nhưng averaging ở đây khác một chút so với Bagging. Trong Bagging, trung bình là trung bình **không trọng số**, nghĩa là các mô hình con hoàn toàn **bình đẳng** trong việc đóng góp ra dự đoán cuối cùng. Ngược lại, trong Boosting, trung bình là trung bình **có trọng số**: các mô hình con có **trọng số khác nhau**, tầm quan trọng khác nhau. Các mô hình con đầu tiên có độ chính xác thấp hơn thì thường có trọng số bé hơn, và ngược lại các mô hình con cuối có độ chính xác cao hơn thì thường có trọng số lớn hơn. Có thể hiểu đơn giản là **trọng số của mô hình con tỉ lệ thuận với độ chính xác** của nó.

Nếu các thuật toán trong Bagging nâng cao độ chính xác thông qua việc **làm giảm variance**, thì các thuật toán trong Boosting nâng cao độ chính xác thông qua việc **làm giảm bias**.

Đối với Boosting, ngoài các class tương ứng trong scikit-learn, ta có một **thư viện riêng tên là XGBoost** để thực hiện các thuật toán trong nhóm Boosting. Thư viện này đủ rộng để dành riêng cho một bài khác.

### 13.3 Voting

Voting cũng giống Bagging ở việc nó kết hợp nhiều mô hình con **song song, ngang hàng nhau**. Tuy nhiên giữa Voting và Bagging có **hai điểm khác biệt chính**:

1. Nếu trong Bagging các mô hình con thường thuộc **cùng một loại** (ví dụ đều là Decision Tree), thì trong Voting các mô hình con thuộc **các loại khác nhau**. Ví dụ: một mô hình con là Logistic Regression, một là Support Vector Machine, và một là KNN.
2. Nếu trong Bagging các mô hình con được huấn luyện trên các **bộ dữ liệu con khác nhau**, thì trong Voting **tất cả** các mô hình con đều được huấn luyện trên **cùng một bộ dữ liệu gốc**. Về điểm này, Voting giống Boosting.

Trong Voting, người ta chia làm hai loại: **Hard Voting** và **Soft Voting**. Ví dụ với bài toán classification:

- **Hard Voting:** mỗi mô hình con đưa ra dự đoán về **class** của riêng mình, rồi ta tổng hợp các dự đoán này theo **majority vote**.
- **Soft Voting:** mỗi mô hình con, thay vì đưa ra dự đoán cụ thể là class nào, sẽ đưa ra dự đoán dưới dạng **xác suất**. Tức là nó dự đoán input đầu vào này có xác suất bao nhiêu phần trăm thuộc về class số 1, bao nhiêu phần trăm thuộc về class số 2. Cuối cùng ta tổng hợp bằng cách **cộng tổng xác suất** của mỗi class; class nào có tổng xác suất lớn hơn thì được chọn làm dự đoán cuối cùng.

![Hard Voting: 3 phiếu cho hình tròn thắng 2 phiếu hình sao. Soft Voting: cộng xác suất, hình sao 295% thắng hình tròn 205%](assets/machine-learning/image/29-voting.png)

Ví dụ ở Soft Voting: nếu chỉ đếm phiếu, hình tròn thắng 3-2. Nhưng khi cộng xác suất, các mô hình "chắc chắn" (như mô hình dự đoán 90% hình sao) đóng góp nhiều hơn, nên tổng cuối cùng nghiêng về hình sao (295% so với 205%). Đó là lý do Soft Voting thường được ưu tiên khi các mô hình đều cho được xác suất.

```python
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

vote = VotingClassifier(
    estimators=[("lr", LogisticRegression()), ("svm", SVC(probability=True)), ("knn", KNeighborsClassifier())],
    voting="soft",          # hoặc "hard"
)
```

### 13.4 Stacking

Cuối cùng ta đến với **Stacking**. Trong Stacking, ta huấn luyện nhiều mô hình, và các mô hình này được chia ra làm **hai nhóm**:

- **Base models:** thuộc về nhiều loại khác nhau.
- **Meta model:** chỉ bao gồm **một model duy nhất**.

![Stacking: dự đoán của các base model được meta model kết hợp bằng các trọng số w](assets/machine-learning/image/30-stacking.png)

Cách các mô hình trong Stacking được huấn luyện như sau:

1. Đầu tiên, chia bộ dữ liệu gốc ban đầu thành hai bộ: **bộ train** và **bộ validation**.
2. Huấn luyện toàn bộ các **base model** với bộ train.
3. Sau khi các base model được huấn luyện xong, đem chúng đi **dự đoán với bộ validation**.
4. Các dự đoán của base model trên bộ validation được sử dụng làm **input để huấn luyện meta model**. Với input này, meta model sẽ học cách **kết hợp dự đoán của các base model** để đưa ra dự đoán cuối cùng.

![Bốn bước huấn luyện Stacking](assets/machine-learning/image/31-stacking-training.png)

Meta model không nhất thiết phải là những mô hình rất phức tạp, nó có thể là những mô hình rất **đơn giản**. Ví dụ trong bài toán classification, meta model có thể là **Logistic Regression**. Như trong ví dụ có năm base model: mỗi base model đưa ra dự đoán riêng cho bộ validation, những dự đoán này được coi là input đầu vào của meta model, ví dụ $x_1, x_2, x_3, x_4, x_5$. Meta model sẽ tìm cách kết hợp các dự đoán này để đưa ra dự đoán cuối cùng. Nếu meta model là Logistic Regression thì nó kết hợp dưới dạng:

$$y = x_1w_1 + x_2w_2 + x_3w_3 + x_4w_4 + x_5w_5 + w_0$$

rồi kết quả này được cho đi qua **hàm sigmoid** để đưa ra dự đoán.

```python
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression

stack = StackingClassifier(estimators=base_models, final_estimator=LogisticRegression())
```

### So sánh bốn kiểu Ensemble

| | **Bagging** | **Boosting** | **Voting** | **Stacking** |
|---|---|---|---|---|
| Cách kết hợp | song song | **tuần tự** | song song | meta model học cách kết hợp |
| Loại mô hình con | cùng loại | cùng loại | **khác loại** | khác loại (base) + 1 meta |
| Dữ liệu huấn luyện | mỗi mô hình một **tập con** (bootstrapping) | **toàn bộ** dữ liệu, tăng trọng số điểm bị sai | **cùng** bộ dữ liệu gốc | base: bộ train; meta: dự đoán trên bộ validation |
| Dự đoán cuối cùng | majority vote / averaging (không trọng số) | majority vote / averaging **có trọng số** | hard: majority vote · soft: cộng xác suất | meta model |
| Nâng cao độ chính xác bằng | giảm **variance** | giảm **bias** | — | — |

### Ưu điểm, nhược điểm chung

Vừa rồi ta đã đi qua bốn kiểu khác nhau trong Ensemble Learning. Tất cả các kiểu này đều có chung một **ưu điểm**: chúng có **độ chính xác cao hơn** so với các mô hình đơn lẻ. Ngược lại, chúng cũng có hai **nhược điểm lớn**:

1. Chúng **rất chậm**, vì ta phải huấn luyện nhiều mô hình con.
2. Chúng có **độ giải thích rất thấp** so với các mô hình đơn lẻ.

---

## 14. K-means Clustering

Tất cả các thuật toán ta tìm hiểu từ đầu bài đến giờ đều là các thuật toán **học có giám sát**, khi ta huấn luyện mô hình với dữ liệu **có đánh nhãn**. Bây giờ ta sẽ tìm hiểu các thuật toán **học không giám sát**, khi ta phải huấn luyện mô hình với dữ liệu **không được đánh nhãn**.

Đầu tiên là **K-means Clustering**, một thuật toán học không giám sát vô cùng phổ biến. Mục tiêu của K-means Clustering là phân các điểm dữ liệu thành **K cụm** khác nhau, sao cho các điểm dữ liệu trong **cùng một cụm** thì tương đồng với nhau, và các điểm dữ liệu trong cụm này thì **khác biệt nhiều** với các điểm dữ liệu trong cụm khác.

![K-means với K = 3: ba cụm điểm dữ liệu](assets/machine-learning/chart/kmeans-3-clusters.png)

Hãy minh họa thuật toán K-means với **K = 2**:

1. **Bước 1:** chọn ngẫu nhiên **hai điểm** trong không gian làm **điểm trung tâm** (tâm cụm).
2. **Bước 2:** gắn các điểm dữ liệu vào một trong hai cụm này, tùy thuộc chúng **gần điểm trung tâm của cụm nào hơn**.
3. **Bước 3:** **tính toán lại** tọa độ điểm trung tâm của mỗi cụm, dựa vào việc tính **tọa độ trung bình** của tất cả các điểm dữ liệu thuộc cụm đó.
4. Lặp đi lặp lại **bước 2 và bước 3** cho đến khi các điểm trung tâm của các cụm **không còn thay đổi vị trí đáng kể nữa**, hoặc đến khi các điểm dữ liệu **không còn thay đổi cụm** nữa.

<p align="center">
  <img src="assets/machine-learning/gif/kmeans.gif" alt="K-means với K = 2: chọn tâm, gắn điểm vào cụm, tính lại tâm, lặp lại" width="680">
</p>

Chín bước đầu tiên, theo thứ tự từ trái sang phải, từ trên xuống dưới (điểm X vàng là tâm cụm; đường tím là ranh giới giữa hai cụm). Tâm cụm dịch chuyển dần rồi ổn định:

![Các vòng lặp của K-means](assets/machine-learning/chart/kmeans-iterations.png)

K-means Clustering là một thuật toán **vô cùng cơ bản** trong học không giám sát. Nó có một vài **ưu điểm**: dễ hiểu, dễ sử dụng và dễ khái quát hóa. Tuy nhiên nó cũng có một vài **khó khăn**:

1. Việc **chọn số K tối ưu** không hề dễ một chút nào.
2. Nếu các điểm trung tâm của các cụm được **khởi tạo không tốt** thì nó sẽ dẫn đến kết quả tồi, hoặc khiến cho thuật toán **hội tụ rất chậm**.

```python
from sklearn.cluster import KMeans

km = KMeans(n_clusters=2, n_init=10)
labels = km.fit_predict(X)       # nhãn cụm cho từng điểm
centers = km.cluster_centers_    # tọa độ các tâm cụm
```

---

## 15. PCA — Principal Component Analysis

Cuối cùng ta đến với một thuật toán **giảm chiều dữ liệu**: thuật toán giúp ta biến đổi các bộ dữ liệu phức tạp có **nhiều chiều** thành dạng đơn giản **ít chiều** hơn. Đây cũng là thuật toán rất hay được sử dụng trong **trực quan hóa dữ liệu**, khi ta phải biến đổi dữ liệu từ $n$ chiều về hai hoặc ba chiều để có thể trực quan hóa. Thuật toán này là **Principal Component Analysis**, viết tắt là **PCA**.

Hiểu một cách đơn giản, ý tưởng của PCA là:

1. **Biến đổi** dữ liệu từ không gian gốc ban đầu sang một không gian mới. Ví dụ ở đây không gian gốc có các trục là $x_0, x_1, x_2$, và không gian mới có các trục là các mũi tên xanh lá, xanh nước biển và đỏ (PC1, PC2, PC3), sao cho trong không gian mới này, **độ phân tán của dữ liệu là tối đa** theo các trục.
2. **Sắp xếp** các trục trong không gian mới theo thứ tự **giảm dần** của độ phân tán dữ liệu.
3. Cuối cùng, **chọn và giữ lại $k$ trục** có độ phân tán dữ liệu lớn nhất.

![PCA: từ dữ liệu 3 chiều giữ lại 2 trục có độ phân tán lớn nhất](assets/machine-learning/chart/pca-3d-to-2d.png)

Để thấy "độ phân tán lớn nhất" nghĩa là gì, hãy nhìn hình động 2 chiều dưới đây: ta thử chiếu dữ liệu lên một trục đang xoay. Ở mỗi góc, độ phân tán của các điểm sau khi chiếu (đồ thị bên phải) khác nhau, và PCA chọn trục ứng với góc có độ phân tán **lớn nhất** làm trục thứ nhất (PC1).

<p align="center">
  <img src="assets/machine-learning/gif/pca-projection.gif" alt="PCA: xoay trục chiếu để tìm hướng có độ phân tán lớn nhất" width="760">
</p>

PCA là một thuật toán khá phức tạp (phần toán phía sau cần một bài riêng để giảng cặn kẽ), ở đây ta chỉ nắm ý tưởng chính.

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_2d = pca.fit_transform(X)            # từ n chiều về 2 chiều
print(pca.explained_variance_ratio_)   # tỉ lệ phương sai mỗi trục giữ lại
```

---

## 16. Tóm tắt

| Thuật toán | Nhóm | Ý tưởng cốt lõi | Lưu ý |
|---|---|---|---|
| **Linear Regression** | Regression | đường thẳng $y = ax + b$ gần mọi điểm nhất (loss = MSE) | chỉ học được quan hệ tuyến tính |
| **Polynomial Regression** | Regression | thêm hạng tử bậc cao $x^2, \dots, x^n$ | bậc cao → overfitting |
| **Regularization** (Lasso, Ridge, Elastic Net) | kỹ thuật bổ trợ | phạt độ lớn trọng số để kiềm chế độ phức tạp | Lasso: ép về 0 · Ridge: co đều |
| **Logistic Regression** | Classification | linear → sigmoid → so với ngưỡng 0.5 | tên có "regression" nhưng là phân loại |
| **Multinomial Logistic Regression** | Classification | K phương trình → softmax → chọn class lớn nhất | tổng xác suất = 1 |
| **Naive Bayes** | Classification | định lý Bayes + giả thuyết các đặc trưng độc lập | Multinomial / Bernoulli / Gaussian |
| **Decision Tree** | Cả hai | chuỗi câu hỏi, chọn feature theo Gini / Entropy | dễ giải thích, dễ overfitting |
| **Random Forest** | Cả hai | nhiều cây, bootstrapping + feature ngẫu nhiên, majority vote / averaging | chính xác hơn, khó giải thích hơn |
| **Support Vector Machine** | Cả hai | siêu phẳng với margin tối đa; `C`; kernel trick | tốt với dữ liệu nhiều chiều, chậm khi quá nhiều điểm |
| **K-Nearest Neighbors** | Cả hai | không huấn luyện; K láng giềng gần nhất bỏ phiếu / lấy trung bình | chậm với dữ liệu lớn; chọn K quan trọng |
| **Ensemble** (Bagging, Boosting, Voting, Stacking) | Cả hai | kết hợp nhiều mô hình | chính xác hơn nhưng chậm, khó giải thích |
| **K-means Clustering** | Unsupervised | gom K cụm: gắn điểm vào tâm gần nhất, tính lại tâm, lặp | khó chọn K, khởi tạo ảnh hưởng kết quả |
| **PCA** | Unsupervised | giảm chiều: giữ các trục có độ phân tán lớn nhất | thường dùng để trực quan hóa |

Mạch chính cần nhớ:

1. Linear Regression chỉ vẽ được **đường thẳng** → dùng **Polynomial** để uốn cong.
2. Uốn cong quá mức thì **overfitting** → dùng **Regularization** để kiềm chế độ phức tạp.
3. **Lasso** ép trọng số về 0 (chọn đặc trưng), **Ridge** co đều mọi trọng số.
4. Muốn phân loại thì thêm **sigmoid** vào Linear Regression, tức **Logistic Regression**. Nhiều hơn 2 class thì dùng **K phương trình + softmax**.
5. **Naive Bayes** phân loại bằng xác suất, nhờ giả thuyết "các đặc trưng độc lập" mà tính được dễ dàng.
6. **Decision Tree** dễ giải thích nhưng dễ overfitting → kết hợp nhiều cây thành **Random Forest**.
7. **SVM** tìm đường phân cách có margin lớn nhất, dùng **kernel trick** cho dữ liệu không tuyến tính. **KNN** không huấn luyện, chỉ nhìn các láng giềng.
8. Kết hợp nhiều mô hình là **Ensemble**: **Bagging** (song song, giảm variance), **Boosting** (tuần tự, giảm bias), **Voting** (khác loại, cùng dữ liệu), **Stacking** (meta model học cách kết hợp).
9. Không có nhãn thì dùng **K-means** (gom cụm) và **PCA** (giảm chiều).

---

## 17. Bảng thuật ngữ

| English | Tiếng Việt | Ghi chú nhanh |
|---|---|---|
| Supervised / Unsupervised learning | Học có / không giám sát | có nhãn / không nhãn |
| Regression | Hồi quy | dự đoán giá trị liên tục |
| Classification | Phân loại | dự đoán giá trị rời rạc |
| Binary classification | Phân loại nhị phân | chỉ 2 class |
| Feature / independent variable | Đặc trưng / biến độc lập | đầu vào **X** |
| Target / dependent variable | Mục tiêu / biến phụ thuộc | đầu ra **y** |
| Data point | Điểm dữ liệu | một dòng dữ liệu |
| Weight | Trọng số | hệ số $w_j$ đi kèm đặc trưng |
| Loss function | Hàm mất mát | đo mức sai của mô hình |
| MSE (Mean Squared Error) | Trung bình bình phương sai số | loss của linear regression |
| Overfitting / Underfitting | Quá khớp / Chưa khớp | học vẹt / quá đơn giản |
| Bias / Variance | Độ chệch / Phương sai | mô hình yếu: low bias, high variance |
| Regularization | Chính quy hóa | kiềm chế độ phức tạp của mô hình |
| Lasso (L1) · Ridge (L2) | — | ép về 0 · co nhỏ đều |
| Feature selection | Chọn lọc đặc trưng | loại bỏ đặc trưng không cần |
| Sigmoid · Softmax | Hàm sigmoid · Hàm softmax | ánh xạ về (0, 1) · ánh xạ vector thành xác suất, tổng = 1 |
| Threshold | Ngưỡng | thường 0.5 |
| Bayes Theorem | Định lý Bayes | xác suất có điều kiện |
| Naive Bayes | — | Bayes + giả thuyết độc lập |
| Decision Tree | Cây quyết định | Root / Decision / Leaf Node |
| Gini Impurity · Entropy | Độ "tạp" Gini · Entropy | đo độ lệch của nút (càng thấp càng tốt) |
| Majority vote · Averaging | Bỏ phiếu đa số · Lấy trung bình | cách tổng hợp dự đoán |
| Bootstrapping | Lấy mẫu có hoàn lại | tạo các tập dữ liệu con |
| Random Forest | Rừng ngẫu nhiên | nhiều Decision Tree |
| Interpretability | Tính giải thích | giải thích được vì sao ra dự đoán |
| Support Vector Machine | — | đường phân cách margin tối đa |
| Margin · Support vector | Lề · Vector hỗ trợ | khoảng cách tới điểm gần nhất · các điểm đó |
| Hyperplane | Siêu phẳng | đường (2D), mặt phẳng (3D)… |
| Hyperparameter | Siêu tham số | tham số do người dùng đặt (C, K…) |
| Kernel trick | — | tăng chiều để phân chia tuyến tính |
| K-Nearest Neighbors | K người hàng xóm gần nhất | không huấn luyện |
| Ensemble Learning | Học tổng hợp | kết hợp nhiều mô hình |
| Bagging · Boosting · Voting · Stacking | — | 4 kiểu Ensemble |
| Weak model | Mô hình yếu | độ chính xác thấp, dễ overfit |
| Base model · Meta model | Mô hình cơ sở · Mô hình tổng hợp | hai nhóm trong Stacking |
| Clustering · Centroid | Gom cụm · Tâm cụm | K-means |
| Dimensionality reduction | Giảm chiều dữ liệu | PCA |
| Principal component | Thành phần chính | trục có độ phân tán lớn |

---

<sub>Các hình trong thư mục `assets/machine-learning/` đều do mình vẽ. Số liệu trong hình là số liệu giả lập, trừ các ví dụ minh họa trong bài: y = 2x + 8 cho 2 năm kinh nghiệm ra 12 triệu; sigmoid cho 0.85 so với ngưỡng 0.5; vector softmax 1.3 / 5.1 / 2.2 / 0.7 / 1.1 ra 0.02 / 0.90 / 0.05 / 0.01 / 0.02; cây quyết định chọn ứng viên (600/400, 100/500, 200/300…); bảng Gini của 14 người vay ngân hàng (0.343 / 0.440 / 0.367 / 0.429); xác suất soft voting 60/40, 55/45, 10/90, 65/35, 15/85.</sub>
