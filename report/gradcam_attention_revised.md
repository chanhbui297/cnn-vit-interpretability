# Grad-CAM và attention trong CNN–ViT

## 1. Thiết lập chung

Báo cáo khảo sát hai khía cạnh: sự khác biệt giữa **Grad-CAM** của ResNet50 và ViT-B/16, và sự thay đổi của **self-attention** trong ViT-B/16 theo độ sâu. Hai thí nghiệm cung cấp các góc nhìn bổ sung; Grad-CAM và attention weights không phải cùng một đại lượng và không được diễn giải thay thế cho nhau.

| Thành phần | Thiết lập |
| --- | --- |
| CNN | ResNet50, `IMAGENET1K_V2` |
| Vision Transformer | ViT-B/16, `IMAGENET1K_V1` |
| Preprocessing | Official weights transforms của từng model; center crop 224×224 |
| Dataset | ImageNet-1K validation; shared analysis manifest gồm 10.000 ảnh, 10 ảnh/class, seed 42 |
| E1 | 10.000 ảnh; so sánh trên cùng ảnh và vùng giao của hai official crops |
| E2 | 1.000 ảnh, một ảnh/class được chọn cố định từ analysis cohort |
| Attention blocks | Block 3, 6, 9, 12; trung bình 12 attention heads |


## 2. Experiment 1 — ResNet50 và ViT-B/16 phân bố Grad-CAM khác nhau như thế nào?

### 2.1. Mục đích

**Câu hỏi:** trên cùng một ảnh và cùng ground-truth target, ResNet50 và ViT-B/16 có khác nhau về vị trí nổi bật và hình thái phân bố Grad-CAM không?

Grad-CAM kết hợp activation maps với gradient của **ground-truth logit** để chỉ ra những vị trí có attribution dương đối với lớp đang xét. Thí nghiệm dùng bản đồ này để so sánh vị trí và hình dạng các vùng nổi bật của hai model.

### 2.2. Phương pháp

**Target layer được chọn theo đường truyền thông tin của từng model.** ResNet50 dùng output của `layer4[-1]`, tức residual block cuối trước global average pooling và classifier. Tại đây, activation vẫn giữ cấu trúc không gian 7×7 và đã đi qua toàn bộ các convolutional stages.

ViT-B/16 dùng output của `encoder.layers[-1].ln_1`, ngay trước self-attention ở transformer block cuối. Tensor gồm CLS token và 196 patch tokens; khi tạo CAM, bỏ CLS và đưa patch activations về grid 14×14. Chọn vị trí này vì patch tokens vẫn có thể truyền thông tin vào CLS qua attention cuối và ảnh hưởng đến class score. Nếu lấy patch outputs sau encoder block cuối, classifier chỉ đọc CLS nên gradient của class score đối với các patch outputs đó bằng 0. Hai target layers đều phù hợp để lấy spatial attribution gần classifier, nhưng không được xem là tương đương về chức năng.

**Target class là ground-truth của cùng ảnh.** Nhóm dùng logit trước softmax để hai CAM luôn hướng tới cùng một lớp, kể cả khi hai model dự đoán khác nhau. Trên ảnh dự đoán sai, heatmap mô tả attribution đối với lớp đúng được chỉ định, không trực tiếp giải thích vì sao model chọn lớp sai.

**Cách tạo CAM.** Gọi `A_k(i,j)` là activation tại vị trí `(i,j)` của channel `k`, và `z_c` là logit của target class:

```text
alpha_k = mean theo (i,j) của gradient dz_c / dA_k(i,j)
CAM(i,j) = ReLU(Σ_k alpha_k × A_k(i,j))
```

Trung bình gradient tạo một trọng số cho mỗi channel; tổng có trọng số kết hợp các channels thành spatial map. ReLU giữ phần dương của bản đồ, nên kết quả tập trung vào attribution dương theo công thức Grad-CAM, không mô tả các vị trí có attribution âm. Cả hai model chạy ở `eval()`, đồng thời giữ autograd để tính gradient.

**Căn chỉnh và chuẩn hóa.** Hai model dùng official transforms riêng: ResNet resize cạnh ngắn về 232, ViT về 256, sau đó cùng center crop 224×224. Do đó, hai input crops không bao phủ hoàn toàn cùng phần ảnh gốc. Nhóm ánh xạ CAM về tọa độ ảnh gốc, lấy vùng giao của hai crops và bilinear sample trên cùng grid. Grid **7×7** là phân tích chính; **14×14** là sensitivity check.

Raw CAM được giữ để phát hiện all-zero, nonfinite và các trường hợp suy biến. Khi sample/hiển thị, CAM được chia cho maximum để chuẩn hóa scale; với entropy, các giá trị tiếp tục được chia cho tổng để tạo phân bố có tổng bằng 1. Spearman và top-20% so sánh thứ hạng của các vị trí. Vì vậy, các kết quả phản ánh **phân bố tương đối trong từng CAM**, không dùng độ sáng để so độ lớn đóng góp tuyệt đối giữa hai model. Các metric so sánh chỉ dùng cặp CAM hợp lệ của cùng `image_id`; CAM lỗi/suy biến được loại và báo coverage, không thay bằng metric bằng 0.

**Phạm vi của phép so sánh.** Cùng ảnh, cùng target class, cùng vùng tọa độ và cùng grid cho phép so sánh độ nổi bật tương đối của các vùng ảnh theo một quy trình thống nhất. Alignment căn chỉnh vùng được đo; hai model vẫn nhận context khác nhau do official crops khác nhau. Ảnh hưởng của native resolution được phân tích ở mục 2.5.

### 2.3. Metrics

| Metric | Đo điều gì? | Diễn giải |
| --- | --- | --- |
| Spearman rank correlation | Hai CAM có xếp hạng độ nổi bật của các vị trí tương tự nhau không? | Trong [−1, 1]; gần 1: cùng thứ hạng; gần 0: ít tương quan đơn điệu; gần −1: thứ hạng ngược nhau. |
| Top-20% IoU | Hai tập vị trí nổi bật nhất chồng lấp đến mức nào? | `intersection / union`, trong [0, 1]. |
| Normalized CAM Entropy | Attribution phân bố tập trung hay đồng đều? | Chuẩn hóa CAM thành phân bố không âm có tổng 1, tính `−Σ p log(p) / log(N)`. Gần 0: tập trung; gần 1: đồng đều. |
| Number of Connected Components | Top-20% CAM có bao nhiêu cụm tách biệt? | Số cụm liên thông theo **8-neighbor connectivity**, gồm chung cạnh hoặc góc. |
| Largest Component Ratio | Cụm lớn nhất chiếm bao nhiêu phần của vùng top-20%? | `số ô trong cụm lớn nhất / tổng số ô được chọn`, trong (0, 1]. |

Top-20% được triển khai bằng cách lấy `ceil(0,2 × N)` ô có CAM cao nhất: 10/49 ô trên grid 7×7 và 40/196 ô trên grid 14×14. Khi hòa điểm tại ngưỡng, dùng thứ tự hàng–cột để giữ cùng quy tắc với phân tích IoU. Tỷ lệ được chọn thực tế xấp xỉ 20,41% ở cả hai grid.

### 2.4. Kết quả: vị trí nổi bật

| Metric | Grid 7×7 | Grid 14×14 |
| --- | ---: | ---: |
| Mean Spearman | −0,0141 | −0,0089 |
| Mean Top-20% IoU | 0,1550 | 0,1414 |
| Mean entropy difference, ViT − ResNet | ≈ −0,022 | ≈ −0,113 |

Mean Spearman rất gần 0 cho thấy mức tương đồng thấp về thứ hạng spatial attribution ở mức tổng hợp; các ảnh riêng lẻ vẫn có thể có correlation dương hoặc âm.

Top-20% IoU khoảng 0,14–0,16 cho thấy hai model có overlap tương đối thấp giữa các vùng nổi bật nhất.

Entropy của ViT thấp hơn ResNet trên cả hai grid. Chênh lệch nhỏ ở 7×7 và lớn hơn ở 14×14 cho thấy mức độ khác biệt về độ tập trung phụ thuộc spatial resolution.

### 2.5. Kết quả bổ sung: hình thái các vùng nổi bật

| Grid | ResNet: Number of Components | ViT: Number of Components | ResNet: Largest Component Ratio | ViT: Largest Component Ratio |
| --- | ---: | ---: | ---: | ---: |
| 7×7 | 1,552 | 3,345 | 0,877 | 0,621 |
| 14×14 | 1,652 | 9,518 | 0,879 | 0,460 |

![E1: so sánh số connected components và Largest Component Ratio trên hai grid](../results/figures/experiments/attention_gradcam/report/final/e1_cam_components.png)

*Hình 1. Mean morphology metrics của top-20% CAM. Hai model dùng cùng quy tắc chọn ô và 8-neighbor connectivity.*

ResNet có ít connected components hơn và Largest Component Ratio cao hơn ở cả hai grid. Trên grid 7×7, cụm lớn nhất của ResNet chứa trung bình 87,7% các ô được chọn, còn ViT là 62,1%. Như vậy, phần lớn vùng top-20% của ResNet thường nằm trong một cụm lớn; ở ViT, các ô nổi bật chia thành nhiều cụm hơn. Grid 14×14 cho cùng chiều khác biệt, với khoảng cách lớn hơn về số cụm và tỷ lệ cụm lớn nhất.

Entropy thấp hơn và số cụm nhiều hơn **không mâu thuẫn**: entropy đo cách attribution mass phân bố, còn connected components đo tính liên thông của tập ô được chọn. Một CAM có thể dồn nhiều mass vào một số điểm mạnh nhưng các điểm này nằm rời nhau.

**Vì sao có thể xuất hiện khác biệt này?** CAM của ResNet bắt đầu từ 7×7, còn ViT từ 14×14. Resampling từ bản đồ thô hơn có thể tạo vùng chuyển tiếp mượt hơn; đưa ResNet lên 14×14 không tạo thêm chi tiết ở target layer. Điều này có thể góp phần làm CAM của ResNet liền mạch hơn và chênh lệch morphology lớn hơn ở grid 14×14. Xu hướng vẫn cùng chiều trên grid 7×7, nhưng grid chung không loại bỏ hoàn toàn ảnh hưởng của native resolution.

Về kiến trúc, convolution kết hợp thông tin qua các vùng lân cận, còn self-attention có thể kết hợp thông tin giữa các patch không liền kề. Đây là cơ sở để đặt giả thuyết rằng cách xây dựng representation góp phần tạo hình thái CAM khác nhau. Tuy nhiên, E1 chưa tách riêng yếu tố kiến trúc khỏi resolution, target layer và pretrained weights, nên chưa thể nói self-attention là nguyên nhân trực tiếp khiến CAM phân mảnh.

Khi nhiều ô có cùng giá trị CAM tại ngưỡng top-20%, cách lựa chọn các ô có thể ảnh hưởng đến số lượng và hình dạng các cụm nổi bật. Do đó, kết quả connected components không chỉ phản ánh phân bố Grad-CAM của model mà còn chịu ảnh hưởng của cách xây dựng mask.

### 2.6. Kết luận E1

Trong thiết lập này, ResNet50 và ViT-B/16 tạo Grad-CAM khác biệt ở cả **vị trí** lẫn **hình thái**: overlap thấp và mean rank correlation gần 0; ResNet có vùng nổi bật liền mạch hơn, còn ViT có nhiều cụm nổi bật rời rạc hơn. Đây là bằng chứng cho thấy hai pretrained models tạo spatial attribution khác nhau đối với cùng target class.

Kết luận áp dụng cho hai pretrained models và target layers đã chọn. E1 đo sự khác biệt giữa các CAM, chưa xếp hạng model nào định vị đối tượng tốt hơn.

## 3. Experiment 2 — Attention thay đổi theo độ sâu của ViT-B/16 như thế nào?

### 3.1. Mục đích và phương pháp

- **RQ1:** CLS token dành attention cho những patch nào? Ở block sâu hơn, attention có tập trung vào ít vị trí hơn không?
- **RQ2:** Một patch dành bao nhiêu attention cho các patch gần và xa nó? Tỷ lệ này thay đổi thế nào qua các block?

ViT-B/16 chia input thành **196 patches**, xếp trên grid **14×14**. Nhóm lấy attention weights tại block **3, 6, 9, 12**, rồi tính trung bình qua 12 heads. Phân tích dùng 1.000 ảnh, một ảnh mỗi class.

RQ1 xét attention từ **CLS token tới các patches**. RQ2 lần lượt chọn từng patch làm **query**, tức patch đang xét, rồi đo attention từ nó tới các patch khác. Cả hai phần đều đọc attention trực tiếp tại từng block, không cộng dồn qua các block bằng attention rollout.

### 3.2. RQ1 — Mức độ tập trung của CLS attention

**Metric: Normalized CLS Attention Entropy** đo attention của CLS trải đều hay tập trung. Nhóm lấy attention từ CLS tới 196 patches và chia cho tổng attention tới các patches này để được phân bố có tổng bằng 1. Sau đó tính entropy và chia cho `log(196)` để đưa giá trị về khoảng [0, 1]:

- **Gần 1:** CLS dành attention gần như đều cho các patches.
- **Thấp hơn:** attention tập trung nhiều hơn vào một số patches.

| Transformer block | Mean normalized entropy |
| --- | ---: |
| 3 | 0,9894 |
| 6 | 0,9741 |
| 9 | 0,8964 |
| 12 | 0,7222 |

![E2 RQ1: mean normalized CLS attention entropy theo transformer block](../results/figures/experiments/attention_gradcam/report/final/e2_cls_entropy.png)

*Hình 2. Mean normalized entropy của cohort 1.000 ảnh.*

Ở block 3 và 6, entropy gần 1 nên CLS attention còn khá đều trên các patches. Đến block 9, entropy giảm xuống 0,8964; block 12 còn 0,7222, thấp hơn block 3 khoảng **0,2672**. Như vậy, ở các block sâu hơn, một số patches nhận nhiều attention hơn các patches còn lại.

**Trả lời RQ1:** CLS attention trung bình qua các heads trở nên tập trung hơn từ block 3 tới block 12.

### 3.3. RQ2 — Distant Attention Mass

**Metric chính: Distant Attention Mass (DAM)** trả lời: *trong attention mà một query dành cho các patch khác, bao nhiêu phần trăm đi tới các patch ở xa?*

Nhóm quy ước patch ở **xa** nếu khoảng cách Euclidean giữa hai tâm patch ít nhất **7 patch steps**. Khoảng cách được tính bằng chỉ số hàng–cột trên grid 14×14:

```text
distance(q, k) = sqrt((row_q − row_k)^2 + (col_q − col_k)^2) ≥ 7 patch steps
```

Mỗi patch có kích thước 16×16 pixels, nên 7 patch steps tương ứng 112 pixels trên input. Khi tính DAM, bỏ attention tới CLS và chính query, chỉ xét **195 patches khác**:

```text
DAM(q) = Σ attention(q, k), với distance(q, k) ≥ 7
         -------------------------------------------------
         Σ attention(q, k), với k là image patch và k ≠ q
```

Ví dụ, **DAM = 31%** nghĩa là trong attention dành cho 195 patches khác, 31% đi tới các patch xa và 69% đi tới các patch gần. Phần dành cho patch gần gọi là **near mass**, bằng `1 − DAM`. Các tỷ lệ này không tính attention tới CLS hoặc chính query. Nếu query không dành attention cho bất kỳ patch khác nào, DAM không xác định và không được tính thành 0.

**Vì sao cần uniform baseline?** Có nhiều patch ở xa query hơn ta có thể tưởng. Ngay cả khi query chia attention đều cho 195 patches khác, tổng attention tới các patch xa vẫn có thể vượt 50%.

Với mỗi query, baseline bằng `số patch xa / 195`. Số patch xa khác nhau tùy query ở giữa hay rìa ảnh, nên baseline được tính riêng rồi lấy trung bình trên 196 queries. Kết quả là **53,9299%**, làm tròn **53,93%**:

- DAM thấp hơn baseline: attention thiên về các patch gần so với cách chia đều.
- DAM gần baseline: tỷ lệ attention tới patch xa gần với cách chia đều.
- DAM cao hơn baseline: tỷ lệ attention tới patch xa vượt cách chia đều.

DAM được tính cho **tất cả 196 queries trên mỗi ảnh**. Nhóm lấy trung bình các queries trong từng ảnh, sau đó lấy trung bình trên 1.000 ảnh. Mỗi ảnh có trọng số bằng nhau; query không được chọn dựa trên heatmap.

| Block | Mean DAM | Uniform baseline | DAM − uniform | Mean near mass |
| --- | ---: | ---: | ---: | ---: |
| 3 | 31,00% | 53,93% | −22,93 pp | 69,00% |
| 6 | 31,52% | 53,93% | −22,41 pp | 68,48% |
| 9 | 47,71% | 53,93% | −6,22 pp | 52,29% |
| 12 | 54,11% | 53,93% | +0,18 pp | 45,89% |

![E2 RQ2: DAM qua các block so với uniform baseline](../results/figures/experiments/attention_gradcam/report/final/e2_distant_attention_mass.png)

*Hình 3. DAM ở bốn block so với uniform baseline 53,93%. `pp` là điểm phần trăm. DAM và near mass có tổng 100% sau khi bỏ attention tới CLS và chính query.*

- **Block 3–6:** khoảng 31% attention đi tới patch xa, còn khoảng 69% đi tới patch gần. DAM thấp hơn baseline hơn 22 điểm phần trăm, cho thấy attention thiên về các patch gần.
- **Block 9:** attention tới patch xa tăng lên 47,71%, chỉ còn thấp hơn baseline 6,22 điểm phần trăm.
- **Block 12:** attention tới patch xa đạt 54,11%, gần baseline 53,93%. Vì chênh lệch chỉ là +0,18 điểm phần trăm, kết quả chưa cho thấy model ưu tiên patch xa rõ rệt so với cách chia đều.

Hình dưới minh họa attention trên ảnh **lampshade** (`ILSVRC2012_val_00000427_n03637318.JPEG`). Hai vị trí query được chọn cố định và giữ nguyên qua bốn block để dễ so sánh.

![E2: ảnh lamp với CLS attention và hai query patches qua block 3/6/9/12](../results/figures/experiments/attention_gradcam/report/final/e2_example_01.png)

*Hình 4. Hàng đầu: attention từ CLS tới các patches. Hai hàng dưới: attention từ query ở `(6,6)` và `(3,3)` tới các patch khác; chỉ số hàng–cột bắt đầu từ 0. Viền vàng đánh dấu query. Patch có tâm nằm trên hoặc ngoài vòng cyan được tính là xa. Ô query được che khỏi heatmap và attention tới CLS không được tính. Bốn block trong cùng một hàng dùng chung thang màu. `H` và DAM là giá trị riêng của ảnh/query trong hình, không phải trung bình 1.000 ảnh.*

Ở query `(3,3)`, DAM tăng từ khoảng 29,8% ở block 3 lên 51,6% ở block 9, rồi giảm còn 48,7% ở block 12. Ví dụ này cho thấy attention tới patch xa không nhất thiết tăng ở mọi bước đối với từng query. Xu hướng chung được tính trên 1.000 ảnh. Trong ảnh này, ViT dự đoán **table lamp**, khác ground truth **lampshade**: một heatmap có các vùng nổi bật rõ vẫn có thể đi cùng prediction sai.

**Trả lời RQ2:** các patch queries dành tỷ lệ attention lớn hơn cho các patch xa ở block 9–12 so với block 3–6. Kết quả cho thấy ViT thực sự phân bổ attention tới các vị trí xa nhau trên ảnh, thay vì chỉ có khả năng kết nối chúng theo kiến trúc.

### 3.4. Kết luận E2

Từ block 3 tới block 12, nhóm quan sát được hai thay đổi:

1. **CLS attention tập trung hơn:** entropy giảm từ 0,9894 xuống 0,7222. CLS dành attention ít đồng đều hơn và tập trung nhiều hơn vào một số patches.
2. **Query patches dành nhiều attention hơn cho patch xa:** DAM tăng từ 31,00% lên 54,11%. Ở block 12, tỷ lệ này gần mức chia đều 53,93%, trong khi block 3–6 còn thiên rõ về patch gần.

Hai kết quả có thể cùng xảy ra vì chúng xét các query khác nhau: CLS token tổng hợp thông tin theo một cách, còn các patch tokens phân bổ attention theo cách khác.

**Vì sao attention cao chưa chắc đóng góp lớn vào prediction?** Mỗi token có một **Value vector**, chứa thông tin được đưa vào phép tính attention. Attention weight là hệ số nhân với vector này trước khi cộng với các vectors khác. Vì các Value vectors có nội dung và độ lớn khác nhau, chỉ nhìn weight chưa đủ để biết token nào ảnh hưởng mạnh nhất tới prediction. Kết quả còn đi qua output projection, residual connections và các layer phía sau.

Ở block sâu, một patch token cũng đã nhận thông tin từ các patch khác. Do đó, attention tới token ở một vị trí không chỉ liên quan tới nội dung ảnh gốc tại vị trí đó. **E2 cho biết attention được phân bổ ở đâu; E1 dùng Grad-CAM để xét attribution đối với một class score.** Cần đọc hai kết quả theo đúng câu hỏi này. E2 trình bày trung bình 12 heads, nên từng head vẫn có thể có cách phân bổ khác nhau.

## 4. Tổng kết và liên hệ với các thí nghiệm khác

E1 cho thấy ResNet tạo vùng top-20% CAM liền mạch hơn ViT. E2 cho thấy CLS attention tập trung hơn theo độ sâu, còn DAM tăng từ khoảng 31% lên 54%; ở block 12, mức này gần uniform baseline 53,93%. Các kết quả mô tả những khía cạnh khác nhau của việc sử dụng thông tin không gian.

**Liên hệ với ERF.** ERF đo độ nhạy của một đặc trưng trung gian đối với thay đổi nhỏ ở từng pixel đầu vào. Một đặc trưng có thể nhạy với pixel ở xa trong ERF, trong khi Grad-CAM theo class score vẫn tập trung ở vài vùng. Hai kết quả có thể cùng đúng vì đại lượng được đo khác nhau. Để kết luận các vùng nổi bật có trùng nhau hay không, cần đối chiếu cùng ảnh, layer/vị trí đo và điều kiện crop; hiện chưa có kết quả đối chiếu này.

**Liên hệ với occlusion và cropping.** Theo kết quả nhóm báo cáo, ViT tốt hơn ResNet khi occlusion nhưng gần tương đương khi cropping. Trong occlusion của nhóm, một vùng vuông được thay bằng màu xám sau resize/center crop: các phần còn lại giữ nguyên vị trí và scale trên input. Việc ViT có attention giữa các patch xa nhau gợi ý một cách giải thích: model có thể kết hợp thông tin từ những vùng còn nhìn thấy khi một vùng bị che. E2 cho thấy đường phân bổ attention này có được sử dụng, nhưng chưa kiểm tra xem model thực sự chuyển attention ra sao trên ảnh bị occlusion.

Cropping tác động khác: nó giữ lại một vùng ảnh rồi đưa ảnh cắt qua preprocessing, nên có thể vừa mất context, vừa đổi scale và vị trí đối tượng trên input. Ngay cả khi model kết hợp được thông tin từ nhiều vị trí, nó cũng không thể lấy lại phần thông tin đã bị cắt bỏ. Do đó, lợi thế khi che một vùng ảnh không nhất thiết kéo theo lợi thế khi cắt ảnh. Đây là cách giải thích phù hợp với các quan sát hiện có, chưa phải nguyên nhân đã được kiểm chứng; mức độ tác động còn phụ thuộc vùng cắt và lượng nội dung đối tượng được giữ lại.

**Giới hạn chung:** số liệu E1/E2 chưa kèm confidence intervals hoặc kiểm định statistical significance. CAM và attention giúp mô tả hành vi model; mối liên hệ với robustness ở trên là giả thuyết giải thích, chưa phải quan hệ nguyên nhân đã được kiểm chứng.
