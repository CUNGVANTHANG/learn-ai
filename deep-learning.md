# Tổng hợp các kiến trúc Deep Learning

> Nguồn: [Tổng hợp tất cả các kiến trúc Deep Learning](https://www.youtube.com/watch?v=9SXPnnhvn5o) (Việt Nguyễn AI).
> Tài liệu này hệ thống lại kiến thức theo dạng một bài hướng dẫn (tutorial), kèm hình vẽ và ảnh động.
> Các đoạn đánh dấu 💡 là phần bổ sung thêm để dễ hiểu hơn (ví dụ số, công thức, ghi chú).
> Các hình minh họa được vẽ lại bằng code, dữ liệu trong hình chỉ mang tính minh họa.

## Mục lục

1. [Giới thiệu: Deep Learning và Neural Network](#1-giới-thiệu-deep-learning-và-neural-network)
2. [Single-layer Perceptron](#2-single-layer-perceptron)
3. [Multi-layer Perceptron](#3-multi-layer-perceptron)
4. [Convolutional Neural Network (CNN)](#4-convolutional-neural-network-cnn)
5. [Recurrent Neural Network (RNN)](#5-recurrent-neural-network-rnn)
6. [LSTM và GRU](#6-lstm-và-gru)
7. [Transformer](#7-transformer)
8. [BERT, GPT và Vision Transformer](#8-bert-gpt-và-vision-transformer)
9. [Generative Adversarial Network (GAN)](#9-generative-adversarial-network-gan)
10. [Autoencoder](#10-autoencoder)
11. [Tóm tắt](#11-tóm-tắt)
12. [Bảng thuật ngữ](#12-bảng-thuật-ngữ)

---

## 1. Giới thiệu: Deep Learning và Neural Network

Nếu bạn quan tâm đến AI hay chí ít là có tìm hiểu về AI, bạn sẽ biết rằng **Deep Learning** là mảng mạnh mẽ, phổ biến và có nhiều ứng dụng nhất của AI. Đứng sau thành công của rất nhiều công cụ AI nổi tiếng mà chúng ta dùng hằng ngày (ChatGPT, DeepSeek, Gemini, Claude, Grok, …) chính là Deep Learning.

Trong Deep Learning, **Neural Network** (mạng neuron) là kiến trúc nền tảng, là trái tim của Deep Learning.

- Mạng neuron là một mô hình tính toán **lấy cảm hứng từ cách hoạt động của não bộ con người**.
- Nó được tạo thành từ các **neuron**: những đơn vị tính toán nhỏ, liên kết với nhau thành **từng lớp** (layer).
- Mỗi neuron nhận tín hiệu đầu vào từ các neuron khác, thực hiện một phép tính, rồi chuyển kết quả đầu ra cho các neuron tiếp theo.

### Một hiểu lầm phổ biến

Nhiều người khi học AI nói chung hay Deep Learning nói riêng thường lầm tưởng rằng **Neural Network là tên của một kiến trúc cụ thể**. Thực ra đó là **một khái niệm rộng, tổng quát**, bao gồm nhiều loại kiến trúc khác nhau cũng như nhiều phương thức huấn luyện khác nhau.

Hãy hình dung thế này: khi nói về Deep Learning, người ta nghĩ ngay đến Neural Network, giống như khi nói về Việt Nam người ta nghĩ ngay đến **phở**. Nhưng *phở* không phải tên của một món ăn cụ thể. Đó là một cái tên dùng chung để chỉ nhiều món khác nhau:

- Trong phở có phở xào, phở trộn, phở nước.
- Trong phở nước lại có phở bò, phở gà.
- Trong phở bò lại có phở tái, phở chín.

Tương tự, trong Deep Learning có rất nhiều kiến trúc khác nhau, và **Neural Network** là tên gọi chung cho tất cả.

![Phở và Neural Network](assets/deep-learning/image/01-pho-vs-neural-network.png)

### Các kiến trúc sẽ được giới thiệu

Bài này tổng hợp và tóm tắt tất cả các kiến trúc phổ biến trong Deep Learning:

![Bản đồ các kiến trúc](assets/deep-learning/image/02-ban-do-kien-truc.png)

| # | Kiến trúc | Điểm nhấn |
|---|---|---|
| 1 | Single-layer Perceptron | đơn giản nhất: input nối thẳng tới output |
| 2 | Multi-layer Perceptron | thêm các hidden layer và activation function |
| 3 | CNN | xử lý dữ liệu dạng lưới như ảnh |
| 4 | RNN | xử lý dữ liệu dạng chuỗi, có "trí nhớ" |
| 5 | LSTM, GRU | RNN nhớ được thông tin dài hạn |
| 6 | Transformer | self-attention, nền tảng của AI hiện đại |
| 7 | BERT, GPT, ViT | các biến thể nổi tiếng của Transformer |
| 8 | GAN | hai mạng đối đầu nhau để sinh dữ liệu |
| 9 | Autoencoder | nén dữ liệu rồi giải nén |

---

## 2. Single-layer Perceptron

Kiến trúc **cơ bản và đơn giản nhất** là Single-layer Perceptron.

- Chỉ có **duy nhất một input layer** kết nối trực tiếp với **output layer**.
- Dữ liệu đầu vào được đặt vào các nốt ở input layer, rồi được tính toán và tổng hợp ở output layer.

![Single-layer Perceptron](assets/deep-learning/image/03-single-layer-perceptron.png)

Trong ví dụ trên, input layer có ba nốt $x_1, x_2, x_3$ với các trọng số tương ứng $w_1, w_2, w_3$.

1. Đầu tiên, ở output layer ta tính **tổng có trọng số** của các input:
   $$z = x_1 w_1 + x_2 w_2 + x_3 w_3$$
2. Sau đó cho tổng này đi qua một hàm gọi là **step function**.

### Step function

Công thức rất đơn giản:

- nếu đầu vào của step function **lớn hơn 0** thì đầu ra bằng **1**;
- nếu đầu vào **nhỏ hơn hoặc bằng 0** thì đầu ra bằng **0**.

![Step function](assets/deep-learning/chart/step-function.png)

Tóm lại, step function ánh xạ kết quả của tổng có trọng số về một trong hai giá trị **0 hoặc 1**.

### Ứng dụng

Single-layer Perceptron là kiến trúc đơn giản nên thường được ứng dụng trong những bài toán đơn giản, ví dụ **binary classification** (phân loại nhị phân) với dữ liệu đầu vào đơn giản, tuyến tính.

**Ví dụ: phân loại căn hộ cao cấp hay bình dân.** Với mỗi căn hộ ta có ba thông tin: **số tầng, số phòng, diện tích**. Với mỗi căn, ta tính tổng có trọng số của ba thông tin rồi cho qua step function:

- tổng **lớn hơn 0** → output bằng **1** → căn hộ **cao cấp**;
- tổng **nhỏ hơn hoặc bằng 0** → output bằng **0** → căn hộ **bình dân**.

![Ví dụ căn hộ](assets/deep-learning/image/04-perceptron-can-ho.png)

> 💡 **Ví dụ số.** Giả sử các đặc trưng đã được chuẩn hóa (so với mức trung bình) và có trọng số $w = (0.6,\ 0.3,\ 1.0)$.
>
> - Căn hộ A: $x = (+1.2,\ -0.5,\ +0.8)$ → $z = 0.72 - 0.15 + 0.80 = 1.37 > 0$ → output **1** (cao cấp).
> - Căn hộ B: $x = (-1.0,\ +0.2,\ -0.9)$ → $z = -0.60 + 0.06 - 0.90 = -1.44 \le 0$ → output **0** (bình dân).

![Perceptron xử lý hai căn hộ](assets/deep-learning/gif/single-layer-perceptron.gif)

Tuy là một kiến trúc đơn giản và có khả năng hạn chế, nhưng nó là **kiến trúc nền tảng, cơ sở đặt nền móng** cho rất nhiều kiến trúc phức tạp hơn trong Deep Learning.

---

## 3. Multi-layer Perceptron

Tiếp theo là kiến trúc phức tạp hơn một chút: **Multi-layer Perceptron (MLP)**.

Ngoài input layer và output layer như Single-layer Perceptron, chúng ta còn có thêm các **hidden layer** (lớp ẩn). Trong ví dụ dưới là một MLP với một hidden layer.

![Multi-layer Perceptron](assets/deep-learning/image/05-multi-layer-perceptron.png)

![Tín hiệu đi qua MLP](assets/deep-learning/gif/mlp-forward.gif)

### Activation function

Có một điểm cần chú ý ở các neuron trong hidden layer: ta **không dùng step function** như trong Single-layer Perceptron mà dùng các **activation function** (hàm kích hoạt).

- Activation function thường là các hàm **phi tuyến**.
- Chúng giúp neuron học được các **đặc trưng phức tạp** thay vì chỉ học các đặc trưng đơn giản, tuyến tính.
- Một vài activation function phổ biến: **Sigmoid, Tanh, ReLU, Leaky ReLU**.

![Các activation function](assets/deep-learning/chart/activation-functions.png)

### Học đặc trưng từng bước

Việc sử dụng nhiều hidden layer giúp MLP học các đặc trưng từ dữ liệu đầu vào **dần dần, từ đơn giản đến phức tạp**:

- các hidden layer đầu tiên học và tổng hợp các đặc trưng **đơn giản**;
- các hidden layer tiếp theo học và tổng hợp các đặc trưng **phức tạp hơn**.

![Học đặc trưng theo từng lớp](assets/deep-learning/image/06-hoc-dac-trung-theo-tung-lop.png)

> 💡 Với ảnh khuôn mặt: lớp đầu phát hiện các đường nét (cạnh), lớp giữa ghép thành mắt, mũi, miệng, lớp sau ghép thành cả khuôn mặt.

### Lưu ý về tên gọi

Trong rất nhiều tài liệu, người ta thường gọi Multi-layer Perceptron với một tên khác là **Deep Neural Network**. Cách gọi này **không hoàn toàn chính xác** vì về bản chất đây là hai khái niệm khác nhau. Để giữ cho bài này đơn giản, ta không đào sâu vào sự khác biệt đó.

---

## 4. Convolutional Neural Network (CNN)

Tiếp theo là một kiến trúc vô cùng nổi tiếng: **Convolutional Neural Network** (mạng neuron tích chập), thường viết tắt là **CNN**.

- CNN là một dạng mạng neuron đặc biệt, thường dùng để xử lý **dữ liệu dạng lưới**, ví dụ **hình ảnh**.
- Thay vì phải trích xuất đặc trưng thủ công như cách truyền thống, CNN dùng **phép tính tích chập** để **tự động học** các đặc trưng nổi bật.
- CNN "nhìn" vào ảnh thông qua các **filter** (bộ lọc), từ đó học được các thông tin giúp phân loại, nhận diện đối tượng một cách hiệu quả.

![Pipeline của CNN](assets/deep-learning/image/08-cnn-pipeline.png)

### Các thành phần chính

- **Convolutional layer** (lớp tích chập)
- **Pooling layer** (lớp gộp)
- **Fully connected layer** (lớp kết nối đầy đủ)
- Ngoài ra CNN còn có thể có thêm **Batch Normalization layer** hay **Dropout layer**.

> 💡 **Phép tích chập hoạt động thế nào?** Một filter nhỏ (ví dụ $3 \times 3$) trượt trên ảnh. Tại mỗi vị trí, ta nhân từng ô của vùng ảnh với ô tương ứng của filter rồi cộng lại, được một số trong **feature map**. Hình dưới dùng filter phát hiện đường biên dọc: các số lớn xuất hiện đúng nơi ảnh chuyển từ tối sang sáng.
>
> ![Phép tích chập](assets/deep-learning/gif/cnn-convolution.gif)

### Ứng dụng

CNN hiện nay rất phổ biến trong các ứng dụng thuộc mảng **thị giác máy tính** (computer vision): nhận diện khuôn mặt, phân loại ảnh, phát hiện vật thể.

### Giống và khác Multi-layer Perceptron

**Giống nhau:** tương tự MLP, các layer đầu tiên (gần input) chịu trách nhiệm trích xuất các đặc trưng **đơn giản**, và càng về các layer sau thì càng trích xuất được các đặc trưng **phức tạp hơn**.

**Khác nhau (quan trọng nhất):** ở các layer đầu tiên, CNN dùng **convolutional layer** thay vì **fully connected layer** như MLP để trích xuất đặc trưng. Do convolutional layer sử dụng **ít tham số hơn nhiều** so với fully connected layer, nên với cùng một bài toán CNN tiết kiệm tham số hơn rất nhiều so với MLP.

![Fully connected và convolutional](assets/deep-learning/image/09-fully-connected-vs-conv.png)

> 💡 Với ảnh $1000 \times 1000$ và 1 triệu hidden unit: nối đầy đủ cần $10^{12}$ tham số. Nếu mỗi neuron chỉ nối với một ô nhỏ $10 \times 10$ thì còn khoảng 100 triệu tham số. Trên thực tế, convolutional layer còn **dùng chung một filter** cho mọi vị trí nên số tham số thậm chí còn ít hơn nữa.

Nếu convolutional neural network là kiến trúc thường dùng để giải quyết các bài toán thị giác máy tính, thì kiến trúc tiếp theo là kiến trúc cho dữ liệu dạng **chuỗi**.

---

## 5. Recurrent Neural Network (RNN)

Từ đầu đến giờ ta đã nói về Single-layer Perceptron và Multi-layer Perceptron (kiến trúc đơn giản, phù hợp với dữ liệu đơn giản, ví dụ **dữ liệu dạng bảng**), cùng với CNN (rất phù hợp để xử lý **dữ liệu dạng ảnh**).

![Loại dữ liệu và kiến trúc](assets/deep-learning/image/07-loai-du-lieu-va-kien-truc.png)

Nhưng còn một loại dữ liệu cũng vô cùng quan trọng và phổ biến trong cuộc sống hằng ngày: **dữ liệu dạng chuỗi** (sequential data), như **văn bản, giọng nói, chuỗi thời gian**.

Dữ liệu chuỗi có một đặc điểm rất quan trọng: **thông tin ở thời điểm hiện tại phụ thuộc cả vào những thông tin ở thời điểm trước đó**. Các kiến trúc như Perceptron hay CNN không được thiết kế để xử lý điều này, vì chúng coi mỗi đầu vào là một dữ liệu **độc lập**.

### RNN là gì?

**Recurrent Neural Network** (mạng neuron hồi quy, RNN) là một loại mạng neuron được thiết kế đặc biệt để **xử lý và mô hình hóa dữ liệu tuần tự**.

Điểm đặc biệt của RNN so với Perceptron hay CNN nằm ở khả năng **nhớ trạng thái trước đó** thông qua cơ chế **lan truyền theo thời gian**. Nhờ đó RNN trở thành kiến trúc quan trọng trong nhiều bài toán xử lý ngôn ngữ tự nhiên, và cũng được ứng dụng rộng rãi cho **nhận dạng giọng nói** hay **dự đoán chuỗi thời gian**.

### Đơn vị hồi quy

RNN có **một vòng lặp** trong cấu trúc, cho phép thông tin được truyền từ các bước trước đến bước hiện tại. Đây là đơn vị tính toán cơ bản của RNN, gọi là **recurrent unit** (đơn vị hồi quy):

- vòng tròn **vàng** đại diện cho **input** (dữ liệu đầu vào);
- vòng tròn **đỏ** đại diện cho **hidden state** (trạng thái ẩn).

![Đơn vị hồi quy](assets/deep-learning/image/10-rnn-recurrent-unit.png)

### Mở gói vòng lặp theo thời gian

Khi ta **mở gói** (unroll) vòng lặp của hidden state theo thời gian, RNN trở thành một **mạng sâu với các lớp chia sẻ tham số với nhau**. Điều đó có nghĩa là:

- các kết nối từ dữ liệu đầu vào đến trạng thái ẩn tại các thời điểm khác nhau có **giá trị giống nhau**;
- tương tự, các kết nối từ trạng thái ẩn trước đến trạng thái ẩn ngay sau cũng có **giá trị giống nhau**.

Nhờ sử dụng các trạng thái ẩn $h_t$ với $t = 1, 2, 3, 4, \dots$ , RNN có khả năng **ghi nhớ thông tin từ quá khứ để ảnh hưởng đến quá trình xử lý trong tương lai**.

![RNN mở gói theo thời gian](assets/deep-learning/image/11-rnn-unrolled.png)

> 💡 Dạng công thức: $h_t = f(U x_t + W h_{t-1})$. Mọi bước thời gian dùng chung cùng một bộ trọng số $U, W$.

![RNN đọc một câu](assets/deep-learning/gif/rnn-unroll.gif)

### Biến thể

Từ kiến trúc gốc ban đầu, người ta đã nghiên cứu và phát triển một vài biến thể của RNN. Hai biến thể nổi tiếng nhất là **LSTM** và **GRU**, được giới thiệu ở phần tiếp theo.

> 💡 RNN gốc là kiến trúc rất phổ biến **trước đây** để xử lý ngôn ngữ tự nhiên. Vì sao nói "trước đây"? Vì nay Transformer (mục 7) đã thay thế nó ở hầu hết các bài toán.

---

## 6. LSTM và GRU

Hai biến thể này được thiết kế nhằm khắc phục hai vấn đề mà RNN thường gặp khi xử lý chuỗi dữ liệu **dài**:

- **Vanishing Gradient** (gradient biến mất);
- **Exploding Gradient** (gradient bùng nổ).

![Vanishing và Exploding Gradient](assets/deep-learning/chart/vanishing-exploding-gradient.png)

> 💡 Khi huấn luyện, gradient được lan truyền ngược từ output về input qua nhiều bước. Nếu mỗi bước nhân gradient với một số nhỏ hơn 1 thì nó co dần về 0 (các lớp đầu gần như không học được). Nếu nhân với số lớn hơn 1 thì nó phình to lên, khiến việc huấn luyện mất ổn định.

### 6.1 Long Short-Term Memory (LSTM)

Mục đích chính của LSTM là giúp mô hình có khả năng **ghi nhớ hoặc lãng quên thông tin trong thời gian dài** khi xử lý chuỗi. LSTM dùng **ba cổng** (gate) chính để điều khiển luồng thông tin:

1. **Forget gate** (cổng quên): quyết định thông tin nào từ trạng thái cũ nên được **giữ lại hoặc bỏ đi**.
2. **Input gate** (cổng đầu vào): quyết định thông tin **mới** nào sẽ được **thêm vào** trạng thái hiện tại.
3. **Output gate** (cổng đầu ra): quyết định thông tin nào từ trạng thái ẩn sẽ được **đưa ra ngoài** để dùng cho các bước tiếp theo.

Ngoài ra LSTM còn có một thành phần vô cùng quan trọng là **cell state** (trạng thái ô nhớ): nơi lưu trữ **thông tin dài hạn**, được điều chỉnh bởi các cổng. Đây là nhân tố giúp LSTM duy trì được thông tin qua nhiều bước thời gian.

![LSTM](assets/deep-learning/image/12-lstm-cell.png)

So với RNN gốc, LSTM ghi nhớ thông tin dài hạn hiệu quả hơn, đồng thời giúp giảm thiểu vấn đề vanishing gradient nhờ cơ chế cổng.

> 💡 **Ví dụ số cho các cổng.** Mỗi cổng cho ra số từ 0 đến 1 và được nhân với thông tin: 1 là "giữ nguyên", 0 là "bỏ hoàn toàn". Hình dưới minh họa với cell state có 3 ô:
>
> ![Ba cổng của LSTM](assets/deep-learning/gif/lstm-gates.gif)
>
> Công thức: $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ và $h_t = o_t \odot \tanh(c_t)$, trong đó $g_t$ là thông tin mới dự kiến thêm vào (ứng viên) và $\odot$ là nhân từng phần tử.

### 6.2 Gated Recurrent Unit (GRU)

Ý tưởng của GRU giống LSTM nhưng thiết kế **nhỏ gọn hơn**, dùng **ít tham số hơn** mà vẫn duy trì được khả năng kiểm soát thông tin quá khứ và hiện tại. So với LSTM có ba cổng, **GRU chỉ có hai cổng**:

1. **Update gate** (cổng cập nhật): điều khiển lượng thông tin **cũ được duy trì** và thông tin **mới được thêm vào**.
2. **Reset gate** (cổng đặt lại): quyết định thông tin nào của trạng thái cũ sẽ bị **lãng quên** trước khi đưa vào tính toán trạng thái ẩn mới.

GRU kết hợp vai trò của input gate và forget gate trong LSTM thành **một cổng duy nhất** là update gate, nên tính toán ít phức tạp hơn.

![GRU](assets/deep-learning/image/13-gru-cell.png)

### So sánh nhanh

| | LSTM | GRU |
|---|---|---|
| Số cổng | 3 (forget, input, output) | 2 (update, reset) |
| Trạng thái | hidden state + cell state | chỉ hidden state |
| Tham số | nhiều hơn | ít hơn |
| Huấn luyện | chậm hơn | nhanh hơn |
| Nhớ thông tin dài hạn | hiệu quả | vẫn giữ được hiệu quả |

Tổng kết lại, cả LSTM và GRU đều là những kiến trúc RNN tiên tiến, được sử dụng rộng rãi trong các bài toán xử lý dữ liệu tuần tự như **xử lý ngôn ngữ tự nhiên, nhận dạng giọng nói, dự đoán chuỗi thời gian**. Chúng khắc phục nhược điểm lớn nhất của RNN truyền thống: **ghi nhớ thông tin dài hạn**.

---

## 7. Transformer

**Transformer** là một kiến trúc vô cùng nổi tiếng và là nền tảng của rất nhiều ứng dụng AI hiện đại ngày nay.

- Transformer được giới thiệu lần đầu trong bài báo nổi tiếng **"Attention Is All You Need"**, ra mắt năm **2017** của nhóm tác giả tại **Google Brain**.
- Sự ra đời của Transformer đánh dấu một bước tiến lớn trong lĩnh vực **xử lý ngôn ngữ tự nhiên**, khi nó vượt trội về cả hiệu quả lẫn tốc độ so với nhiều kiến trúc phổ biến trước đó, bao gồm cả RNN.
- Không chỉ dừng lại ở ngôn ngữ, Transformer ngày càng cho thấy tính linh hoạt và sức mạnh trong nhiều bài toán của **thị giác máy tính** (và cả dự báo chuỗi thời gian).

![Ứng dụng của Transformer](assets/deep-learning/image/14-transformer-ung-dung.png)

### 7.1 Kiến trúc Encoder – Decoder

Transformer được xây dựng dựa trên kiến trúc **encoder – decoder**, gồm hai thành phần chính:

- **Encoder**: chịu trách nhiệm **mã hóa đầu vào**;
- **Decoder**: chịu trách nhiệm **giải mã đầu ra**.

Cả encoder và decoder đều được tạo ra từ **nhiều layer xếp chồng lên nhau** (ký hiệu $N\times$). Tuy nhiên giữa chúng có một vài điểm khác biệt quan trọng.

![Kiến trúc Transformer](assets/deep-learning/image/15-transformer-kien-truc.png)

### 7.2 Encoder

Cấu trúc cơ bản trong mỗi lớp của encoder gồm **ba thành phần chính**:

1. **Multi-head self-attention**: cho phép mỗi token trong đầu vào **chú ý đến các token khác** trong cùng chuỗi đầu vào.
2. **Feed-forward network**: một mạng neuron gồm hai lớp, được áp dụng cho **từng vị trí (token) một cách hoàn toàn độc lập** với nhau.
3. **Add & Norm**: sau mỗi khối self-attention hoặc feed-forward network, ta kết hợp **skip connection** với **layer normalization**. Skip connection chính là ý tưởng được giới thiệu cùng với sự ra mắt của **ResNet** vào năm 2015.

![Một lớp của Encoder](assets/deep-learning/image/16-transformer-encoder-layer.png)

**Nhiệm vụ của encoder** (cụ thể hơn là các lớp trong encoder) là **trích xuất đặc trưng từ chuỗi đầu vào** (thường là một hoặc nhiều câu) để tạo ra các **hidden representation** (biểu diễn ẩn) cung cấp cho decoder.

> 💡 **Self-attention hoạt động thế nào?** Mỗi token tính ra một bộ trọng số cho tất cả các token trong câu (tổng các trọng số bằng 1), rồi lấy tổng có trọng số các thông tin đó. Ví dụ với câu "Con mèo không qua đường vì nó mệt", từ "nó" sẽ chú ý mạnh đến "mèo" nên mô hình hiểu "nó" là con mèo. Công thức: $\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right)V$.
>
> ![Self-attention](assets/deep-learning/gif/self-attention.gif)

### 7.3 Decoder

Cấu trúc của decoder hơi phức tạp hơn một chút. Mỗi layer trong decoder gồm **bốn thành phần**:

1. **Masked multi-head self-attention**: giống multi-head self-attention của encoder nhưng có thêm phần **mask** để **ẩn đi các thông tin ở những vị trí trong tương lai**. Việc này nhằm tránh cho mô hình **nhìn trước** được những từ trước khi nó tạo ra chúng.
2. **Encoder-decoder attention** (còn gọi là **cross-attention**): giúp decoder **chú ý đến các hidden state** (biểu diễn ẩn) do encoder sinh ra, kết hợp thông tin đầu ra của encoder với chuỗi đang được giải mã.
3. **Feed-forward network**.
4. **Add & Norm**: tương tự như trong encoder.

![Một lớp của Decoder](assets/deep-learning/image/17-transformer-decoder-layer.png)

**Nhiệm vụ của decoder** là **từng bước sinh ra các token đầu ra**. Quá trình này vừa dùng thông tin từ các token đã tạo (qua masked self-attention), vừa dựa trên thông tin từ encoder (qua cross-attention).

![Attention và masked attention](assets/deep-learning/chart/attention-vs-masked.png)

> 💡 Ma trận bên trái là self-attention thường: mỗi token nhìn được cả câu. Ma trận bên phải là masked self-attention: các ô phía trên đường chéo (vị trí tương lai) bị đặt bằng 0, nên token thứ $i$ chỉ nhìn thấy các token từ $1$ đến $i$.

> 💡 **Cross-attention** lấy **query** từ decoder và lấy **key, value** từ encoder. Ví dụ khi dịch "The cat likes to eat cheese." sang tiếng Đức, ở thời điểm đã sinh "Die Katze", decoder dùng query của nó để "nhìn" vào các từ phù hợp của câu gốc.
>
> ![Cross-attention](assets/deep-learning/image/18-cross-attention.png)

### 7.4 Positional encoding

Có thêm một điểm cần chú ý về kiến trúc của Transformer: vì Transformer **không xử lý dữ liệu tuần tự theo từng bước** như RNN, nên nó cần có thông tin về **vị trí (thứ tự) của các từ trong câu**.

Để làm được điều này, Transformer dùng một module gọi là **positional encoding**. Module này mã hóa vị trí của mỗi từ trong chuỗi thông qua các **hàm sin và cos có tần số khác nhau**. Nhờ vậy mô hình vẫn biết được **thứ tự và bối cảnh** của từng từ.

![Positional encoding](assets/deep-learning/chart/positional-encoding.png)

### 7.5 Vì sao Transformer phổ biến và được ưa chuộng?

Từ lần đầu ra mắt năm 2017 đến nay, có rất nhiều lý do khiến Transformer trở nên phổ biến.

**Lý do thứ nhất: khả năng song song hóa.**

- Trong RNN, quá trình tính toán mang tính **tuần tự**: phải chờ bước trước xong mới đến bước kế tiếp. Điều này khiến RNN khó tận dụng tài nguyên **GPU** ở quy mô lớn.
- Transformer xử lý **tất cả các token cùng một lúc** nhờ cơ chế self-attention, nên tận dụng được khả năng song song hóa của **GPU hay TPU**, từ đó **giảm đáng kể thời gian huấn luyện**.

![RNN tuần tự, Transformer song song](assets/deep-learning/gif/rnn-vs-transformer.gif)

**Lý do thứ hai: khả năng nắm bắt quan hệ dài hạn.**

- RNN thường gặp khó khăn khi mô hình hóa quan hệ dài giữa các từ, đặc biệt khi chuỗi văn bản quá dài. Dù LSTM hay GRU đã cải thiện hiện tượng vanishing gradient, vẫn rất khó nắm bắt đầy đủ bối cảnh khi độ dài văn bản tăng cao.
- Ở chiều ngược lại, cơ chế self-attention giúp Transformer **nhìn được toàn bộ câu trong một lượt**, tạo thuận lợi để nắm bắt quan hệ dài hạn một cách hiệu quả.

![Quan hệ dài hạn](assets/deep-learning/image/19-quan-he-dai-han.png)

Khi so sánh với RNN, Transformer đạt hiệu suất vượt trội trên rất nhiều bài toán khác nhau: **dịch máy, tóm tắt văn bản, trả lời câu hỏi, sinh văn bản**. Với tất cả những bài toán đó, Transformer đều thể hiện kết quả ấn tượng, vượt trội hơn nhiều so với RNN hay các biến thể của nó.

Dựa trên kiến trúc gốc của Transformer, sau này đã có rất nhiều kiến trúc nổi tiếng khác lần lượt ra đời, ví dụ **BERT, GPT** hay **Vision Transformer**. Tất cả đều dựa trên cơ chế self-attention, nhưng mỗi kiến trúc có cách thiết kế và mục tiêu huấn luyện riêng để phù hợp với các bài toán khác nhau.

---

## 8. BERT, GPT và Vision Transformer

![BERT và GPT](assets/deep-learning/image/20-bert-vs-gpt-kien-truc.png)

### 8.1 BERT

**BERT** (Bidirectional Encoder Representations from Transformers).

**Khác biệt chính so với Transformer:** BERT **chỉ sử dụng phần encoder** của Transformer, không dùng decoder.

**Tiền huấn luyện (pre-training)** của BERT có hai nhiệm vụ chính:

1. **Masked Language Modeling**: che đi (mask) một số token đầu vào rồi yêu cầu mô hình **đoán lại** token đó.
2. **Next Sentence Prediction**: mô hình phải đoán xem **hai đoạn văn đầu vào có phải là hai đoạn liên tiếp** nhau hay không.

![Tiền huấn luyện BERT](assets/deep-learning/image/21-bert-tien-huan-luyen.png)

Kiến trúc của BERT là **bidirectional** (hai chiều): khi học, mô hình nhìn **toàn bộ ngữ cảnh từ trái qua phải cũng như từ phải qua trái**.

### 8.2 GPT

**GPT** (Generative Pre-trained Transformer). Nếu BERT giữ lại phần encoder thì GPT làm ngược lại: **chỉ giữ lại phần decoder** của Transformer và bỏ qua phần encoder.

- Trong quá trình tiền huấn luyện, GPT được huấn luyện thực hiện **language modeling theo dạng auto-regressive** (tự hồi quy): **dự đoán token tiếp theo** dựa trên các token đứng trước đó.
- GPT được xây dựng dựa trên kiến trúc **unidirectional** (một chiều), chỉ nhìn **từ trái qua phải**.
- Ngoài ra, GPT dùng **masked self-attention** theo hướng trái–phải cho mọi lớp, thay vì self-attention đầy đủ như trong Transformer và BERT.

![BERT hai chiều, GPT một chiều](assets/deep-learning/chart/bert-bidirectional-vs-gpt-unidirectional.png)

> 💡 Ví dụ GPT sinh văn bản: với câu mở đầu "Hôm nay trời", mô hình tính xác suất cho token tiếp theo, chọn một token, nối vào câu rồi lặp lại.
>
> ![GPT sinh văn bản](assets/deep-learning/gif/gpt-generate.gif)

### BERT hay GPT?

BERT và GPT mỗi bên có thế mạnh riêng:

| | BERT | GPT |
|---|---|---|
| Thành phần Transformer | encoder | decoder |
| Hướng nhìn | hai chiều | một chiều (trái → phải) |
| Mạnh về | **hiểu** ngôn ngữ | **sinh** ngôn ngữ |
| Thường dùng cho | phân loại, gán nhãn, hỏi đáp | tạo văn bản, tạo hội thoại, viết mã |

### 8.3 Vision Transformer (ViT)

**Vision Transformer** cũng áp dụng cơ chế self-attention, nhưng áp dụng vào **ảnh** thay vì chuỗi các từ.

Cách làm:

1. **Chia nhỏ** ảnh ban đầu thành những **ảnh con** (patch).
2. **Dàn phẳng** các ảnh con này thành một **chuỗi**, như các token.
3. Cũng giống Transformer, ViT dùng **positional encoding** để giữ được thông tin về vị trí của các ảnh con trong ảnh gốc.
4. Trong kiến trúc gốc, ViT **chỉ có phần encoder**.

![Vision Transformer](assets/deep-learning/image/22-vision-transformer.png)

![Ảnh thành chuỗi token](assets/deep-learning/gif/vit-patches.gif)

Vision Transformer đánh dấu một bước chuyển quan trọng trong việc ứng dụng cơ chế self-attention từ mảng **xử lý ngôn ngữ tự nhiên** sang mảng **thị giác máy tính**.

---

## 9. Generative Adversarial Network (GAN)

**GAN** (generative adversarial network) là một kiến trúc Deep Learning vô cùng nổi tiếng với rất nhiều ứng dụng, được ra mắt lần đầu năm **2014**.

**Ý tưởng cốt lõi:** xây dựng **hai mạng neuron đối đầu nhau**:

- **Generator**: nhiệm vụ chính là **tạo ra dữ liệu giả**;
- **Discriminator**: nhiệm vụ chính là **phân biệt giữa dữ liệu giả và dữ liệu thật**.

### Ví dụ dễ hiểu

Hãy tưởng tượng có ba đối tượng:

1. **Ngân hàng Nhà nước**: nhiệm vụ là phát hành những tờ tiền **thật** để người dân sử dụng trong các hoạt động hằng ngày.
2. **Kẻ làm tiền giả**: muốn làm ra những tờ tiền giả trông giống tiền thật nhất có thể để đem đi lưu hành mà không sợ bị phát giác.
3. **Cảnh sát**: nhiệm vụ là phân biệt đâu là tờ tiền thật do Ngân hàng Nhà nước phát hành, đâu là tờ tiền giả do kẻ làm tiền giả tạo ra.

![Ví dụ ngân hàng, kẻ làm tiền giả, cảnh sát](assets/deep-learning/image/23-gan-vi-du-tien-gia.png)

Trong ba đối tượng này, **chỉ có duy nhất đối tượng đầu tiên là có công việc không thay đổi theo thời gian**. Dù là năm 2023, 2030 hay 2040, những tờ tiền Ngân hàng Nhà nước in ra vẫn giống y chang nhau.

Với hai đối tượng còn lại thì mọi chuyện phức tạp hơn:

- Kẻ làm tiền giả sẽ càng ngày càng phải cố làm ra những tờ tiền giả **tinh vi, giống thật hơn** để lừa được cảnh sát.
- Ngược lại, cảnh sát sẽ càng ngày càng phải **tinh tường hơn, có nhiều kiến thức hơn** để không bị kẻ in tiền giả lừa.

Cuộc đối đầu này diễn ra liên tục, không ngừng nghỉ, và kết quả là **cả hai đối tượng càng ngày càng giỏi hơn** trong nhiệm vụ của mình: một người cố đánh lừa đối phương, một người cố không bị đối phương đánh lừa.

- Vào thời gian đầu, những tờ tiền giả rất **thô sơ**, nhìn vô cùng khác biệt so với tiền thật, nên cảnh sát dễ dàng phát hiện.
- Dựa vào phản hồi của cảnh sát (tờ tiền giả đã bị phát hiện), kẻ làm tiền giả làm ra những tờ tiền giả **mới tinh vi hơn, khó phát hiện hơn**.
- Do đó cảnh sát càng ngày càng khó khăn hơn trong việc phân biệt tiền thật và tiền giả.

### GAN hoạt động như thế nào

Sự đối đầu giữa kẻ làm tiền giả và cảnh sát chính là cách các mô hình GAN được xây dựng và hoạt động:

- **Generator** tương ứng với **kẻ làm tiền giả**;
- **Discriminator** tương ứng với **cảnh sát**.

![Kiến trúc GAN](assets/deep-learning/image/24-gan-kien-truc.png)

Tùy bài toán cụ thể mà Generator sẽ tạo ra những dữ liệu khác nhau:

- ứng dụng **tạo ảnh khuôn mặt người**: Generator tạo ra ảnh chân dung của những người không hề tồn tại;
- ứng dụng **tạo nhân vật hoạt hình**: Generator tạo ra các nhân vật như thể được vẽ bởi các họa sĩ truyện tranh.

Dù trong ứng dụng nào, nhiệm vụ của Discriminator vẫn **không đổi**: nhận định ảnh đó là **ảnh thật** (khuôn mặt người thật, hay nhân vật truyện tranh do họa sĩ vẽ) hay là **ảnh giả** do Generator tạo ra, rồi **gửi phản hồi về cho Generator** để lần tới Generator làm tốt hơn.

Đến một lúc nào đó, khi cả Generator và Discriminator đã đủ tốt, người ta lấy **Generator ra khỏi GAN** và đem thành phần này đi **triển khai trong các ứng dụng thực tế**. Có rất nhiều ứng dụng trong AI nói chung và Deep Learning nói riêng được xây dựng dựa trên GAN, trong đó không thể không kể đến **deepfake**, ứng dụng làm mưa làm gió trong lĩnh vực AI những năm vừa qua.

> 💡 Hình dưới minh họa cuộc đối đầu trên dữ liệu một chiều: ở đầu quá trình (đường đỏ lệch xa đường xanh) Discriminator (đường vàng đứt) phân biệt dễ dàng. Khi Generator ngày càng giống dữ liệu thật, Discriminator chỉ còn đoán mò với xác suất khoảng 0.5.
>
> ![GAN huấn luyện](assets/deep-learning/gif/gan-training.gif)

---

## 10. Autoencoder

Kiến trúc cuối cùng là một kiến trúc **khá lớn tuổi** nếu so với các kiến trúc đã đề cập: **Autoencoder**.

Tương tự như Transformer, Autoencoder cũng gồm hai thành phần chính là **encoder** và **decoder**:

- **Encoder**: tiếp nhận dữ liệu đầu vào (ví dụ ảnh) và **nén** nó xuống một **không gian ẩn** (latent space) có kích thước **thấp hơn**. Encoder của Autoencoder thường được xây dựng dựa trên Multi-layer Perceptron hoặc CNN.
- **Decoder**: nhận kết quả do encoder sinh ra rồi **giải nén** kết quả này trở lại không gian gốc ban đầu để **tái tạo dữ liệu gốc**. Cấu trúc của decoder thường **đối xứng hoặc tương tự encoder nhưng theo chiều ngược lại**.

![Autoencoder](assets/deep-learning/image/25-autoencoder.png)

> 💡 Autoencoder được huấn luyện để **đầu ra giống đầu vào** nhất có thể (giảm sai số tái tạo). Vì phải đi qua "nút thắt cổ chai" có số chiều thấp, mô hình buộc phải giữ lại những thông tin quan trọng nhất của dữ liệu.
>
> ![Autoencoder tái tạo ảnh](assets/deep-learning/gif/autoencoder.gif)

### Ứng dụng

Autoencoder thường được dùng trong một vài bài toán như:

- **giảm chiều dữ liệu**;
- **phát hiện dị thường**;
- **khử nhiễu**;
- **sinh dữ liệu**.

Từng có một khoảng thời gian, đặc biệt là trước năm **2012**, Autoencoder là một kiến trúc vô cùng phổ biến trong Deep Learning. Tuy nhiên sau này, cùng với sự phát triển của Deep Learning cũng như các kiến trúc mới như GAN hay Transformer, độ phổ biến của Autoencoder bị giảm đi phần nào. Nhìn chung, với các bài toán truyền thống như **giảm chiều dữ liệu** và **phát hiện dị thường**, Autoencoder vẫn đóng vai trò nhất định.

---

## 11. Tóm tắt

| Kiến trúc | Loại dữ liệu / bài toán | Ý tưởng cốt lõi |
|---|---|---|
| **Single-layer Perceptron** | dữ liệu đơn giản, tuyến tính (phân loại nhị phân) | input nối trực tiếp output, dùng step function |
| **Multi-layer Perceptron** | dữ liệu dạng bảng | thêm hidden layer + activation function phi tuyến |
| **CNN** | ảnh (dữ liệu dạng lưới) | convolutional layer với filter, tiết kiệm tham số |
| **RNN** | dữ liệu chuỗi (văn bản, giọng nói, chuỗi thời gian) | trạng thái ẩn truyền qua các bước, chia sẻ tham số |
| **LSTM** | chuỗi dài | 3 cổng + cell state để nhớ dài hạn |
| **GRU** | chuỗi dài | 2 cổng (update, reset), nhỏ gọn hơn LSTM |
| **Transformer** | ngôn ngữ, ảnh, chuỗi thời gian | encoder–decoder, self-attention, song song hóa, positional encoding |
| **BERT** | hiểu ngôn ngữ | chỉ encoder, hai chiều, masked LM + next sentence prediction |
| **GPT** | sinh ngôn ngữ | chỉ decoder, một chiều, auto-regressive |
| **Vision Transformer** | ảnh | chia ảnh thành patch, coi như token, encoder-only |
| **GAN** | sinh dữ liệu (ảnh, nhân vật, …) | Generator đối đầu Discriminator |
| **Autoencoder** | nén dữ liệu, dị thường, khử nhiễu | encoder nén xuống latent space, decoder giải nén |

### Mạch phát triển

> 💡 Phần dưới là cách nối các kiến trúc thành một mạch để dễ nhớ.

1. **Perceptron** → thêm hidden layer thành **MLP** để học đặc trưng phi tuyến.
2. Dữ liệu là ảnh → dùng phép tích chập → **CNN**.
3. Dữ liệu là chuỗi → cần "trí nhớ" → **RNN**; chuỗi dài bị vanishing/exploding gradient → **LSTM, GRU**.
4. Muốn xử lý song song và nắm bắt quan hệ dài hạn tốt hơn → **Transformer** (self-attention), từ đó có **BERT, GPT, ViT**.
5. Hai mạng đối đầu nhau để sinh dữ liệu → **GAN**; nén rồi giải nén dữ liệu → **Autoencoder**.

> 💡 **Chọn kiến trúc nào?** Dữ liệu dạng bảng → MLP. Ảnh → CNN (hoặc ViT). Văn bản, chuỗi dài → Transformer (BERT để hiểu, GPT để sinh). Chuỗi nhỏ, tài nguyên hạn chế → LSTM/GRU. Cần sinh dữ liệu mới → GAN. Cần nén, phát hiện dị thường → Autoencoder.

---

## 12. Bảng thuật ngữ

| Thuật ngữ | Giải nghĩa |
|---|---|
| Neural Network | mạng neuron: khái niệm chung cho nhiều loại kiến trúc |
| Neuron | đơn vị tính toán nhỏ của mạng |
| Layer | lớp: tập các neuron cùng cấp |
| Input / Hidden / Output layer | lớp đầu vào / lớp ẩn / lớp đầu ra |
| Weight (trọng số) | tham số quyết định mức ảnh hưởng của mỗi đầu vào |
| Step function | hàm bậc thang: ánh xạ về 0 hoặc 1 |
| Activation function | hàm kích hoạt phi tuyến (Sigmoid, Tanh, ReLU, Leaky ReLU) |
| Binary classification | bài toán phân loại nhị phân |
| Convolution | phép tích chập: filter trượt trên ảnh |
| Filter / Kernel | bộ lọc dùng trong tích chập |
| Pooling | gộp: thu nhỏ kích thước feature map |
| Fully connected layer | lớp mà mọi neuron nối với mọi đầu vào |
| Sequential data | dữ liệu dạng chuỗi |
| Hidden state | trạng thái ẩn: "trí nhớ" của RNN |
| Vanishing / Exploding gradient | gradient biến mất / bùng nổ |
| Gate (cổng) | cơ chế điều khiển luồng thông tin (LSTM, GRU) |
| Cell state | trạng thái ô nhớ lưu thông tin dài hạn trong LSTM |
| Encoder / Decoder | bộ mã hóa / bộ giải mã |
| Self-attention | mỗi token chú ý đến các token khác trong cùng chuỗi |
| Multi-head attention | nhiều "đầu" attention chạy song song |
| Masked self-attention | self-attention che các vị trí tương lai |
| Cross-attention | decoder chú ý đến biểu diễn ẩn của encoder |
| Skip connection | kết nối tắt (ý tưởng từ ResNet) |
| Layer normalization | chuẩn hóa theo từng lớp |
| Positional encoding | mã hóa vị trí của token bằng sin/cos |
| Token | đơn vị đầu vào (từ, mảnh từ, hay ảnh con) |
| Masked Language Modeling | che token rồi đoán lại (BERT) |
| Next Sentence Prediction | đoán hai đoạn có liên tiếp không (BERT) |
| Auto-regressive | dự đoán token tiếp theo dựa vào các token trước (GPT) |
| Bidirectional / Unidirectional | hai chiều / một chiều |
| Patch | ảnh con (Vision Transformer) |
| Generator / Discriminator | mạng tạo dữ liệu giả / mạng phân biệt thật–giả (GAN) |
| Latent space | không gian ẩn chiều thấp (Autoencoder) |
