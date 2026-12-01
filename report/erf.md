# Trường tiếp nhận hiệu dụng (ERF) của ResNet-50 và ViT-B/16 — Bản 2.0

## Mục lục

- [Phần A — Câu hỏi nghiên cứu](#phần-a--câu-hỏi-nghiên-cứu)
- [Phần B — Nền tảng lý thuyết](#phần-b--nền-tảng-lý-thuyết)
- [Phần C — Phương pháp và thiết kế thực nghiệm](#phần-c--phương-pháp-và-thiết-kế-thực-nghiệm)
- [Phần D — Kết quả và đóng góp](#phần-d--kết-quả-và-đóng-góp)
- [Phần E — Hạn chế và hướng tiếp theo](#phần-e--hạn-chế-và-hướng-tiếp-theo)
- [Nguồn số liệu và tái lập](#nguồn-số-liệu-và-tái-lập)

## Phần A — Câu hỏi nghiên cứu

### 1. Câu hỏi trung tâm

Trong đánh giá chuẩn của nhóm, ResNet-50 và ViT-B/16 có độ chính xác Top-1 lần lượt là **80,844%** và **81,066%**. Hai mô hình có độ chính xác gần nhau, nhưng liệu các đặc trưng bên trong chúng có nhạy với những vùng ảnh giống nhau? [Kết quả đánh giá chuẩn](../README.md#verified-baseline-results)

Nhóm đặt bốn câu hỏi cụ thể.

1. Độ nhạy của ResNet thay đổi thế nào khi đi sâu hơn?
2. ViT đã có độ nhạy trải rộng ở mốc sớm nhất được đo chưa?
3. Nếu A90 ở mốc cuối gần nhau, độ nhạy có phân bố giống nhau trên ảnh không?
4. Các nhận xét trên thay đổi thế nào khi đổi vùng cắt, công thức hoặc vị trí đo?

## Phần B — Nền tảng lý thuyết

### 2. RF và ERF khác nhau thế nào?

- **RF (trường tiếp nhận lý thuyết)** là tập các pixel đầu vào có đường truyền tới đặc trưng đang xét theo cấu trúc mạng. Ví dụ, với hai lớp tích chập 3 × 3 liên tiếp, stride 1, một ô ở xa biên của lớp thứ hai có thể nhận thông tin từ vùng 5 × 5.
- **ERF (trường tiếp nhận hiệu dụng)** cho biết độ nhạy phân bố thế nào trong vùng có thể ảnh hưởng đó. Trong ví dụ 5 × 5, cả 25 pixel có đường truyền tới đặc trưng, nhưng một nhóm nhỏ gần giữa có thể chiếm phần lớn tổng độ nhạy. Nhóm đo ERF trên từng ảnh bằng gradient. [Luo et al. (2016)](https://proceedings.neurips.cc/paper_files/paper/2016/hash/c8067ad1937f728f51288b3eb986afaa-Abstract.html)

### 3. Đặc trưng được chọn là gì?

Ở mỗi mốc, nhóm lấy **một vector số tại một vị trí không gian**. Ví dụ, đầu ra `layer2` của ResNet-50 có 512 kênh trên lưới 28 × 28. Nhóm chọn ô hàng 14, cột 14 (đếm từ 0) và lấy cả 512 giá trị tại ô đó. Vector này biểu diễn đầu ra trung gian tại vị trí đã chọn. Phép đo vì vậy mô tả độ nhạy của đặc trưng ở một ô, còn các ô khác có thể cho bản đồ khác.

Với ViT-B/16, nhóm lấy vector 768 chiều của token ảnh tại ô `(7, 7)` trên lưới 14 × 14. Token này có chỉ số `1 + 7 × 14 + 7 = 106` trong chuỗi đếm từ 0, vì token CLS nằm ở đầu chuỗi. Với cả hai mô hình, quy tắc chung là chọn hàng `H // 2`, cột `W // 2`. Vị trí gần tâm giúp cố định cách chọn qua các mốc và thường cách xa biên ảnh, dù hai lưới có thể ánh xạ về vị trí hơi khác nhau trên ảnh. [Mã chọn đặc trưng](../experiments/erf/erf_experiment.py)

## Phần C — Phương pháp và thiết kế thực nghiệm

### 4. Vì sao đo bằng gradient?

Gradient trả lời câu hỏi *nếu đổi rất nhẹ một giá trị màu ở pixel này, đại lượng đang đo sẽ thay đổi bao nhiêu?* Chẳng hạn, khi chỉ đổi kênh đỏ ở một pixel thêm một lượng nhỏ `ε`, thay đổi của `z` xấp xỉ `(∂z/∂R) × ε`. Gradient càng lớn về trị tuyệt đối thì `z` càng nhạy với thay đổi nhỏ theo kênh đó.

Với mạng tích chập, một pixel gần tâm vùng tiếp nhận có thể có nhiều đường tới đặc trưng hơn một pixel ở rìa. Điều đó giúp giải thích vì sao độ nhạy có thể tập trung ở giữa. Mức đóng góp thực tế còn phụ thuộc vào trọng số và các phép tính trên từng đường. Luo và cộng sự chỉ ra rằng trong các thiết lập tích chập họ khảo sát, phân bố độ nhạy có thể xấp xỉ dạng Gauss. Trong thí nghiệm này, nhóm đo trực tiếp bản đồ của từng mô hình trên từng ảnh. [Luo et al. (2016)](https://proceedings.neurips.cc/paper_files/paper/2016/hash/c8067ad1937f728f51288b3eb986afaa-Abstract.html)

### 5. Vì sao dùng `z = mean(f²)`?

Nhóm tóm tắt vector `f` thành một số `z` để tính một bản đồ gradient cho mỗi mốc. Bình phương giữ lại độ lớn của các thành phần khi chúng khác dấu. Ví dụ `f = [10, −10]` có trung bình bằng 0, còn trung bình bình phương bằng 100. Chia cho số kênh `C` giúp lấy bình quân trên mỗi kênh. Các kênh có `|f|` lớn đóng góp nhiều hơn vào `z`, và đạo hàm của `z` theo kênh `i` là `2fᵢ / C`. Đây là một cách chọn đại lượng đo. Độ nhạy của nó có thể thay đổi theo cách biểu diễn đặc trưng, nên nhóm thử thêm `mean(abs(f))` tại cùng ô gần tâm.

#### Từ một ảnh đến bản đồ ERF

1. Đưa ảnh đã cắt và chuẩn hóa qua mô hình ở chế độ đánh giá. Tại mỗi mốc, lấy vector ở ô đã chọn và tính `z` riêng cho mốc đó.
2. Tính đạo hàm của `z` theo ảnh đầu vào đã chuẩn hóa. Với từng kênh, chia gradient cho độ lệch chuẩn của kênh đó để quy về RGB `[0, 1]` của ảnh sau khi cắt.
3. Với mỗi pixel `p`, tính `g(p) = |∂z/∂Rₚ| + |∂z/∂Gₚ| + |∂z/∂Bₚ|`. Ta thu được một bản đồ 224 × 224. Pixel sáng trong bản đồ có tỷ trọng độ nhạy cao hơn.

Các bản đồ ở bốn mốc đều lấy gradient theo **cùng ảnh đầu vào**, mỗi bản đồ từ `z` của mốc tương ứng. Phép tính chỉ đọc độ nhạy trên checkpoint đã huấn luyện. [Chi tiết triển khai](../docs/erf.md)

### 6. Đọc bản đồ bằng A90 và dispersion

**A90 cho biết cần bao nhiêu pixel để gom 90% tổng độ nhạy.** Xếp pixel từ gradient lớn nhất đến nhỏ nhất, rồi cộng dồn đến ngưỡng 90%. Chia số pixel đã lấy cho tổng số pixel của ảnh. A90 thấp nghĩa là ít pixel đã chứa phần lớn độ nhạy. Các pixel đó có thể nằm gần nhau hoặc rải rác. A50 tính tương tự với ngưỡng 50% và giúp xem độ nhạy tập trung vào các pixel mạnh đến mức nào.

Ví dụ, nếu bốn pixel lần lượt chiếm 60%, 30%, 7% và 3% tổng độ nhạy, hai pixel mạnh nhất đã đủ 90%. Khi đó A90 là **2/4 = 50%**, dù hai pixel đó nằm cạnh nhau hay ở hai góc khác nhau.

**Dispersion cho biết độ nhạy trải xa trọng tâm bao nhiêu.** Coi tỷ trọng gradient tại mỗi pixel như trọng lượng. Đưa tọa độ về `[0, 1]`, tính trọng tâm theo các trọng lượng đó, rồi lấy căn bậc hai của trung bình có trọng số của bình phương khoảng cách đến trọng tâm. Chỉ số càng lớn, độ nhạy càng trải xa quanh trọng tâm. Cả hai chỉ số đều mô tả phân bố tương đối trên từng bản đồ. [Mã tính chỉ số](../experiments/erf/erf_experiment.py)

### 7. Vì sao dispersion dùng bình phương khoảng cách?

Khi hai pixel có cùng trọng số, pixel cách trọng tâm 0,4 đóng góp gấp 16 lần pixel cách 0,1 vào tổng bình phương khoảng cách. Vì vậy, phép đo nhạy hơn với độ nhạy nằm xa trọng tâm. Lấy căn bậc hai ở cuối đưa kết quả về cùng thang với khoảng cách. Về mặt toán học, bình phương dispersion bằng tổng phương sai có trọng số theo hai trục ảnh. Dùng khoảng cách tuyến tính sẽ cho một chỉ số khác và nhóm chưa thử biến thể đó.

### 8. Thiết kế thực nghiệm

#### 8.1. Mô hình và ảnh

Nhóm dùng ResNet-50 với trọng số `IMAGENET1K_V2` và ViT-B/16 với trọng số `IMAGENET1K_V1`. Hai mô hình được đánh giá trên cùng **2.000 ảnh**, gồm 2 ảnh từ mỗi lớp trong 1.000 lớp ImageNet. Ảnh được chọn từ danh sách 10.000 ảnh của nhóm bằng seed 42, theo thứ tự lớp và ID, độc lập với dự đoán của mô hình. [Danh sách ảnh đã chọn](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/selected_images.csv)

Trước thí nghiệm chính, pilot gồm **100 ảnh**. Ở mốc đầu, độ lệch chuẩn của chênh lệch A90 ghép cặp là **11,13 điểm phần trăm**, lớn hơn ở ba mốc còn lại trong pilot. Độ lệch chuẩn cho biết chênh lệch giữa hai mô hình dao động mạnh đến đâu từ ảnh này sang ảnh khác. Nhóm muốn ước lượng chênh lệch trung bình với sai số khoảng **0,5 điểm phần trăm** ở mức tin cậy 95%. Công thức lập kế hoạch gần đúng là `n ≈ (1,96 × 11,13 / 0,5)²`, cho kết quả khoảng **1.903 ảnh**. Hệ số 1,96 tương ứng với khoảng 95% trong phép tính xấp xỉ. [Kết quả pilot 100 ảnh](../experiments/erf/archive/04_erf_100.ipynb) · [NIST giải thích khoảng tin cậy cho trung bình](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)

Nhóm làm tròn lên **2.000 ảnh**, vừa đáp ứng cỡ mẫu ước tính, vừa lấy đúng **2 ảnh của mỗi lớp ImageNet**. Cách chia này giữ đủ cả 1.000 lớp trong phép so sánh gộp, để kết quả không chỉ phản ánh một nhóm nhỏ lớp. Hai ảnh mỗi lớp được chọn từ danh sách 10.000 ảnh bằng seed 42, không dựa trên việc mô hình đoán đúng hay sai. Mức sai số 0,5 điểm phần trăm dùng cho việc lập kế hoạch chênh lệch A90 mốc đầu. Đây là ước tính gần đúng từ pilot, không phải bảo đảm độ chính xác riêng cho mọi mốc, mọi chỉ số hoặc từng lớp.

#### 8.2. Hai cách chuẩn bị ảnh

Nhóm dùng hai điều kiện để xem khác biệt có giữ khi hai mô hình nhận cùng phần ảnh. Kết quả đối chiếu trực tiếp nằm ở [mục 13.1](#131-đổi-vùng-cắt-trên-2000-ảnh).

| Điều kiện | ResNet-50 | ViT-B/16 |
|---|---|---|
| Tiền xử lý chính thức (`official`) | Đổi cạnh ngắn thành 232 pixel, cắt vùng tâm 224 × 224 | Đổi cạnh ngắn thành 256 pixel, cắt vùng tâm 224 × 224 |
| Vùng ảnh chung (`shared_vit_crop`) | Dùng cách đổi kích thước và cắt ảnh của ViT | Đổi cạnh ngắn thành 256 pixel, cắt vùng tâm 224 × 224 |

#### 8.3. Bốn mốc đo

**Với ResNet-50, nhóm lấy đầu ra của từng cụm xử lý.** Mạng có bốn cụm `layer1` đến `layer4`, lần lượt gồm 3, 4, 6 và 3 khối dư. Sau mỗi cụm, đặc trưng nằm trên một lưới có kích thước riêng. Với đầu vào 224 × 224, lưới lần lượt là 56 × 56, 28 × 28, 14 × 14 và 7 × 7. Đo ở cuối mỗi cụm cho biết độ nhạy của đặc trưng sau khi mô hình đã hoàn tất xử lý ở mức phân giải đó.

**Với ViT-B/16, nhóm lấy một mốc sau mỗi ba khối.** ViT có 12 khối Transformer liên tiếp và giữ lưới 14 × 14 token ảnh qua các khối. Để lấy bốn mẫu dọc theo độ sâu, nhóm đo sau khối 3, 6, 9 và 12, tức là sau một phần tư, một nửa, ba phần tư và toàn bộ chuỗi khối Transformer.

| Giai đoạn so sánh | ResNet-50 | ViT-B/16 |
|---|---|---|
| 1 | Sau `layer1` (3/16 khối dư) | Sau `block3` (3/12 khối Transformer) |
| 2 | Sau `layer2` (7/16 khối dư) | Sau `block6` (6/12 khối Transformer) |
| 3 | Sau `layer3` (13/16 khối dư) | Sau `block9` (9/12 khối Transformer) |
| 4 | Sau `layer4` (16/16 khối dư) | Sau `block12` (12/12 khối Transformer), trước LayerNorm cuối |

Hai mốc được ghép **theo thứ tự từ nông đến sâu** trong mỗi mạng. Chẳng hạn, cặp `layer1` và `block3` là mốc sớm nhất được đo của hai mô hình. Tỷ lệ khối đã qua, chi phí tính toán và vùng ảnh tương ứng có thể khác nhau. Vì vậy, các cặp này dùng để so sánh xu hướng ERF dọc theo hai mạng. [Định nghĩa mốc trong code](../experiments/erf/erf_experiment.py)

Hai mô hình dùng cùng ảnh, quy tắc chọn ô, công thức gradient và chỉ số. Ghép thêm theo mốc cho phép so sánh xu hướng từ nông đến sâu. Các cặp mốc có thể khác về chức năng, số khối đã qua và cách ánh xạ về ảnh. Kết quả áp dụng cho hai checkpoint trong các điều kiện đã đo.

#### 8.4. Kiểm tra độ nhạy

| Thay đổi | Tập ảnh | Câu hỏi |
|---|---|---|
| Cách resize và crop | 2.000 ảnh | Khác biệt có giữ khi hai mô hình nhận cùng phần ảnh? |
| Công thức gộp vector | Cùng 200 ảnh | Nhận xét tại tâm có giữ khi đổi sang `mean(abs(f))`? |
| Ô được chọn trên lưới | Cùng 200 ảnh | Nhận xét tại tâm có giữ khi đo ở ô một phần tư? |

### 9. Thống kê

#### 9.1. Ghép cặp theo ảnh

Với từng điều kiện, từng mốc và từng chỉ số, nhóm ghép hai kết quả theo ID ảnh rồi tính `d = ViT − ResNet`. Mỗi phép so sánh chính có 2.000 hiệu số. Giá trị dương nghĩa là ViT có chỉ số cao hơn trên ảnh đó. Hiệu số A90 tính bằng điểm phần trăm.

#### 9.2. CI bootstrap cho chênh lệch trung bình

Nhóm lấy lại mẫu 2.000 hiệu số có hoàn lại rồi tính trung bình. Trong một lượt, một ảnh có thể xuất hiện nhiều lần và ảnh khác có thể vắng mặt. Sau **20.000 lượt**, nhóm lấy phân vị 2,5% và 97,5% của các trung bình để tạo CI95%. Seed được xác định từ seed 42 và thứ tự phép so sánh. Khoảng này biểu thị độ bất định của ước lượng chênh lệch trung bình. Mỗi khoảng được tính riêng cho một phép so sánh. [Efron (1979)](https://projecteuclid.org/journals/annals-of-statistics/volume-7/issue-1/Bootstrap-Methods-Another-Look-at-the-Jackknife/10.1214/aos/1176344552.full)

#### 9.3. Wilcoxon signed-rank ghép cặp

Nhóm làm tròn hiệu số đến 12 chữ số thập phân để xử lý sai số tính toán, bỏ hiệu số bằng 0 và xếp hạng `|d|` từ nhỏ đến lớn. Wilcoxon so tổng hạng của nhóm `d > 0` với tổng hạng của nhóm `d < 0`. Vì vậy một ảnh có chênh lệch lớn có hạng cao hơn. Nhóm dùng kiểm định hai phía, với giả thuyết không là phân bố hiệu số đối xứng quanh 0. SciPy dùng xấp xỉ chuẩn với cỡ mẫu chính. Giả định đối xứng chưa được đánh giá riêng. [Mã thống kê](../experiments/erf/erf_statistics.py) · [Tài liệu SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html)

Ví dụ, với bốn hiệu số `+1`, `−2`, `+3`, `−4`, mỗi phía có hai ảnh. Phía dương có tổng hạng `1 + 3 = 4`, còn phía âm có tổng hạng `2 + 4 = 6`. Ví dụ này cho thấy số ảnh mỗi phía có thể bằng nhau trong khi tổng hạng khác nhau.

#### 9.4. Vì sao CI có thể chứa 0 trong khi p Holm nhỏ?

Ở mốc cuối với vùng ảnh chung, chênh lệch A90 trung bình là **+0,1353** điểm phần trăm, CI95% là **[−0,19; +0,46]**, còn p Holm là **4,08 × 10⁻⁵**. Trung bình cộng dùng độ lớn của từng hiệu số nên các hiệu số trái dấu có thể bù nhau. Wilcoxon dùng dấu và thứ hạng của độ lớn. Tỷ lệ **54,35%** ảnh có hiệu số dương và **45,65%** có hiệu số âm giúp mô tả phân bố, còn kết quả Wilcoxon phụ thuộc cả thứ hạng. CI chứa 0 cho thấy dữ liệu vẫn phù hợp với chênh lệch trung bình bằng 0. Để đánh giá tương đương, nhóm cần định trước biên chênh lệch có ý nghĩa thực tế và dùng phép kiểm phù hợp. [Bảng kiểm định](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/paired_tests.csv) · [Phân bố hiệu số](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/paired_distribution_summary.csv)

#### 9.5. Hiệu chỉnh Holm

Nhóm có **16 phép kiểm định Wilcoxon** (2 kiểu crop × 2 chỉ số × 4 mốc). Holm lần lượt so p-value đã sắp từ nhỏ đến lớn với ngưỡng `0,05/16`, `0,05/15` đến `0,05/1`, dừng bác bỏ khi gặp p-value vượt ngưỡng của nó. Cách này kiểm soát xác suất có ít nhất một kết quả dương tính giả trong nhóm ở mức 5%. Các ô ghi *dưới ngưỡng số* biểu thị p-value quá nhỏ để phần mềm biểu diễn. [Holm (1979)](https://doi.org/10.2307/4615733)

| Công cụ | Cách đọc trong báo cáo |
|---|---|
| CI bootstrap | Ước lượng độ lớn và độ bất định của chênh lệch trung bình. Mỗi CI là khoảng 95% riêng. |
| Wilcoxon | Đánh giá chênh lệch ghép cặp dựa trên dấu và thứ hạng theo giả thuyết đối xứng quanh 0. |
| p Holm | p-value Wilcoxon sau hiệu chỉnh cho nhóm 16 phép kiểm định. |

Các khoảng kiểm tra độ nhạy trên 200 ảnh mang tính mô tả và nằm ngoài nhóm 16 phép kiểm định chính.

## Phần D — Kết quả và đóng góp

### 10. Hai mô hình xử lý vùng ảnh thế nào?

ResNet kết hợp thông tin cục bộ qua các lớp tích chập, nên vùng có thể ảnh hưởng tới một feature thường mở rộng dần theo độ sâu. Trong ViT, cơ chế self-attention cho phép token trao đổi thông tin với các patch xa ngay từ khối đầu. Đây là cơ sở để đọc xu hướng đã đo, với mốc ViT sớm nhất trong báo cáo là `block3`. [Dosovitskiy et al. (2021)](https://arxiv.org/abs/2010.11929) · [Raghu et al. (2021)](https://arxiv.org/abs/2108.08810)

### 11. Bản đồ minh họa và A90 qua bốn mốc

Hai hình dưới đây cho thấy cùng một ảnh con thỏ được chọn ngẫu nhiên. Mỗi hàng là một mô hình, còn các bản đồ lần lượt là các mốc từ nông đến sâu. Vàng và cam biểu thị pixel chiếm tỷ trọng lớn hơn trong độ nhạy của bản đồ, còn tím và đen biểu thị tỷ trọng nhỏ hơn. Mỗi bản đồ được chuẩn hóa riêng, nên hình so sánh cách độ nhạy trải trên ảnh.

![Bản đồ ERF của hai mô hình khi dùng tiền xử lý chính thức](../results/figures/experiments/erf/main_2000_official_20261103T160959_331099Z/final/image_00.png)

![Bản đồ ERF của hai mô hình khi dùng cùng vùng ảnh](../results/figures/experiments/erf/main_2000_shared_vit_crop_20261103T161602_476613Z/final/image_00.png)

Trong điều kiện cùng vùng ảnh, ResNet có một đốm nhạy nhỏ ở `layer1`, rồi vùng sáng mở rộng qua các mốc sau. A90 của ResNet tăng từ **0,8%** lên **53,7%**. Bản đồ ViT đã có độ nhạy ở các vùng xa điểm sáng giữa ngay tại `block3`, và hình vẫn rộng ở `block12`. A90 của ViT lần lượt là **42,8%, 54,6%, 62,6% và 61,4%**. Ở riêng ảnh này, ResNet chuyển từ bản đồ rất tập trung sang bản đồ rộng hơn, còn ViT rộng ngay từ mốc đầu được đo.

Các hình trên là kết quả của **một ảnh**. Bảng dưới là trung bình trên **2.000 ảnh** với mỗi điều kiện. Các cột ResNet và ViT là A90 theo phần trăm. Chênh lệch và CI dùng đơn vị điểm phần trăm.

| Điều kiện | Giai đoạn | ResNet | ViT | ViT − ResNet | CI95% của chênh lệch | p Holm |
|---|---:|---:|---:|---:|---|---:|
| Chính thức | 1 | 0,6474 | 39,4165 | +38,7691 | [+38,2864; +39,2481] | Dưới ngưỡng số |
| Chính thức | 2 | 2,9438 | 49,0433 | +46,0995 | [+45,7110; +46,4886] | Dưới ngưỡng số |
| Chính thức | 3 | 23,7820 | 54,1637 | +30,3817 | [+30,0668; +30,6968] | Dưới ngưỡng số |
| Chính thức | 4 | 52,9301 | 53,5330 | +0,6029 | [+0,2768; +0,9268] | 1,78e-12 |
| Vùng ảnh chung | 1 | 0,6474 | 39,4165 | +38,7691 | [+38,2917; +39,2454] | Dưới ngưỡng số |
| Vùng ảnh chung | 2 | 2,9540 | 49,0433 | +46,0894 | [+45,7026; +46,4690] | Dưới ngưỡng số |
| Vùng ảnh chung | 3 | 24,1849 | 54,1637 | +29,9788 | [+29,6640; +30,2923] | Dưới ngưỡng số |
| Vùng ảnh chung | 4 | 53,3977 | 53,5330 | +0,1353 | [-0,1900; +0,4614] | 4,08e-05 |

Với cùng vùng ảnh, A90 của ResNet tăng từ **0,65% → 2,95% → 24,18% → 53,40%**. ViT có A90 **39,42% → 49,04% → 54,16% → 53,53%**. Ở mốc đầu, 0,65% tương đương khoảng 325 pixel trong ảnh 224 × 224, còn 39,42% tương đương gần 19.800 pixel. Đến mốc cuối, cả hai cần hơn một nửa số pixel để gom 90% độ nhạy trung bình. [Bảng kiểm định đầy đủ](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/paired_tests.csv)

### 12. A90 gần nhau ở mốc cuối, độ phân tán vẫn khác

Hai bản đồ có thể cần gần cùng tỷ lệ pixel để gom 90% độ nhạy, nhưng những pixel nhạy vẫn có thể nằm cách xa nhau khác nhau. Dispersion đo độ trải của toàn bộ độ nhạy quanh trọng tâm của bản đồ, trên thang tọa độ ảnh chuẩn hóa. Giá trị cao hơn nghĩa là độ nhạy trải xa tâm hơn.

| Điều kiện | Giai đoạn | ResNet | ViT | ViT − ResNet | CI95% của chênh lệch | p Holm |
|---|---:|---:|---:|---:|---|---:|
| Chính thức | 1 | 0,0310 | 0,2776 | +0,2467 | [+0,2453; +0,2480] | Dưới ngưỡng số |
| Chính thức | 2 | 0,0661 | 0,3107 | +0,2447 | [+0,2432; +0,2461] | Dưới ngưỡng số |
| Chính thức | 3 | 0,1864 | 0,3398 | +0,1534 | [+0,1521; +0,1548] | Dưới ngưỡng số |
| Chính thức | 4 | 0,3053 | 0,3514 | +0,0461 | [+0,0446; +0,0476] | 3,15e-285 |
| Vùng ảnh chung | 1 | 0,0310 | 0,2776 | +0,2467 | [+0,2453; +0,2480] | Dưới ngưỡng số |
| Vùng ảnh chung | 2 | 0,0661 | 0,3107 | +0,2446 | [+0,2431; +0,2461] | Dưới ngưỡng số |
| Vùng ảnh chung | 3 | 0,1880 | 0,3398 | +0,1518 | [+0,1504; +0,1532] | Dưới ngưỡng số |
| Vùng ảnh chung | 4 | 0,3068 | 0,3514 | +0,0446 | [+0,0431; +0,0461] | 4,78e-280 |

Dispersion của ViT cao hơn ResNet ở cả bốn mốc trong cả hai điều kiện crop. Với cùng vùng ảnh ở mốc cuối, dispersion là **0,3514** ở ViT và **0,3068** ở ResNet. Kết hợp với A90 gần bằng nhau, kết quả cho thấy hai mô hình cần gần cùng số pixel để gom 90% độ nhạy, nhưng bản đồ ViT trải rộng hơn quanh trọng tâm.

![Chênh lệch trung bình và khoảng tin cậy theo giai đoạn](../results/figures/experiments/erf/validated_2000_20261104_ready/final/paired_mean_ci95.png)

Hình phân bố từng ảnh cho thấy mức A90 trung bình gần nhau không có nghĩa là hai mô hình cho A90 gần như nhau trên từng ảnh. Ở mốc cuối với cùng vùng ảnh, A90 của ViT thấp hơn ResNet trên **45,65% số ảnh**, và cao hơn trên **54,35%**. Ngược lại, dispersion của ViT cao hơn trên **91,4% số ảnh**. Sự khác nhau về cách trải độ nhạy của ViT xuất hiện trên phần lớn ảnh, dù số pixel cần gom đủ 90% gần bằng nhau khi lấy trung bình. [Bảng phân bố hiệu số](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/paired_distribution_summary.csv)

![Phân bố tích lũy của chênh lệch giữa hai mô hình trên từng ảnh](../results/figures/experiments/erf/validated_2000_20261104_ready/final/paired_distributions.png)

Nếu chỉ gom đến 50% tổng độ nhạy, A50 trung bình ở mốc cuối với vùng ảnh chung là **13,46%** ở ResNet và **10,70%** ở ViT. ViT có thể gom nửa đầu độ nhạy bằng ít pixel mạnh hơn, đồng thời độ nhạy trên toàn bản đồ vẫn trải xa trọng tâm hơn. [Chỉ số từng ảnh](../results/metrics/experiments/erf/main_2000_shared_vit_crop_20261103T161602_476613Z/final/metrics.csv)

### 13. Kết quả kiểm tra độ nhạy

#### 13.1. Đổi vùng cắt trên 2.000 ảnh

| Cách chuẩn bị ảnh | A90 ResNet ở mốc cuối | A90 ViT ở mốc cuối | ViT − ResNet |
|---|---:|---:|---:|
| Chính thức | 52,93% | 53,53% | +0,60 điểm phần trăm |
| Vùng ảnh chung | 53,40% | 53,53% | +0,14 điểm phần trăm |

ViT dùng cùng cách chuẩn bị ảnh ở cả hai điều kiện. Khi ResNet chuyển sang vùng cắt của ViT, A90 mốc cuối của ResNet tăng khoảng **0,47 điểm phần trăm**. A90 mốc cuối vì vậy gần nhau hơn. Ở cả hai cách cắt, ViT vẫn có A90 cao hơn rõ rệt tại ba mốc đầu. [Bảng ảnh hưởng của crop](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/crop_sensitivity.csv)

#### 13.2. Đổi công thức hoặc vị trí trên cùng 200 ảnh

Để xem kết quả phụ thuộc ra sao vào cách chọn đặc trưng, nhóm chọn cố định **200 ảnh thuộc 194 lớp** từ tập 2.000 ảnh bằng seed 42. Ba cấu hình dùng cùng 200 ảnh và cùng vùng ảnh. Cấu hình gốc dùng trung bình bình phương tại tâm. Mỗi kiểm tra thay đổi một thành phần của cấu hình gốc.

- **Đổi công thức tại tâm (`absolute_center`).** Lấy trung bình trị tuyệt đối `mean(abs(f))` thay cho trung bình bình phương. Giữ nguyên ô đặc trưng.
- **Đổi vị trí (`energy_quarter`).** Giữ trung bình bình phương và chuyển sang ô gần một phần tư theo mỗi chiều của lưới đặc trưng. Chỉ số mỗi chiều là `round(0.25 × (kích thước lưới − 1))`. Vùng ảnh đầu vào vẫn như nhau.

Các phép thử dưới đây dùng cùng **200 ảnh**, cùng vùng ảnh và cùng các checkpoint đã nêu trong phương pháp. Hai hàng đầu giữ ô gần tâm và chỉ đổi công thức tính feature. Hàng cuối giữ công thức gốc nhưng đo tại ô lệch lên phía trái. Bảng cho thấy A90 riêng của từng mô hình ở mốc cuối. [Bảng giá trị theo cấu hình](../results/metrics/experiments/erf/validated_sensitivity_200_20261105/final/sensitivity_profiles.csv)

| Cấu hình tại giai đoạn 4 | A90 ResNet (%) | A90 ViT (%) | ViT − ResNet (điểm phần trăm) | CI95% của chênh lệch |
|---|---:|---:|---:|---|
| Trung bình bình phương, ô gần tâm | 53,3368 | 53,6349 | +0,2981 | [-0,6903; +1,2482] |
| Trung bình trị tuyệt đối, ô gần tâm | 53,5631 | 53,7560 | +0,1930 | [-0,8122; +1,1581] |
| Trung bình bình phương, ô một phần tư | 42,9843 | 50,9093 | +7,9250 | [+6,7533; +9,0625] |

- **Đổi công thức tại tâm.** Với cả `mean(f²)` và `mean(abs(f))`, A90 của hai mô hình vẫn gần nhau, quanh **54%**. Nhận xét A90 gần nhau ở vị trí tâm vẫn đúng khi đổi công thức trong phép thử này.
- **Đổi vị trí.** Khi đo feature ở ô một phần tư về phía trên bên trái, A90 giảm ở cả hai mô hình. ResNet giảm từ **53,34% xuống 42,98%**, còn ViT giảm từ **53,63% xuống 50,91%**. ResNet thay đổi nhiều hơn, khiến chênh lệch A90 tăng từ **0,30 lên 7,92 điểm phần trăm**. Ở vị trí này, ResNet gom 90% độ nhạy bằng ít pixel hơn rõ rệt.

Hình so sánh ba cấu hình thể hiện cùng xu hướng. Hai phép đo tại tâm cho khoảng cách A90 nhỏ, còn phép đo lệch tâm làm khoảng cách giữa hai mô hình tăng rõ ở mốc cuối.

![Chênh lệch giữa hai mô hình theo cách đo, có phóng to giai đoạn cuối](../results/figures/experiments/erf/validated_sensitivity_200_20261105/final/sensitivity_gap_levels.png)

Bảng chi tiết cho thấy tác động của mỗi thay đổi ở từng mốc. Khi dời vị trí đo, chênh lệch A90 giảm ở hai mốc đầu rồi tăng ở hai mốc sau. Ở mốc cuối, chênh lệch A90 tăng thêm **7,63 điểm phần trăm** so với phép đo gốc. Dispersion cũng thay đổi ở cả bốn mốc, cho thấy vị trí đo ảnh hưởng đến hình dạng độ nhạy mà hai mô hình biểu diễn. [Bảng đủ 16 so sánh](../results/metrics/experiments/erf/validated_sensitivity_200_20261105/final/sensitivity_summary.csv) · [Dữ liệu từng cặp ảnh](../results/metrics/experiments/erf/validated_sensitivity_200_20261105/final/sensitivity_paired_differences.csv)

| Cách đo | Chỉ số | Giai đoạn | Chênh lệch gốc | Chênh lệch mới | Mức thay đổi và CI95% |
|---|---|---:|---:|---:|---|
| Đổi công thức tại tâm | A90 | 1 | +38,9481 | +38,8505 | -0,0976 [-0,2484; +0,0521] |
| Đổi công thức tại tâm | A90 | 2 | +46,1122 | +45,9973 | -0,1149 [-0,2355; +0,0089] |
| Đổi công thức tại tâm | A90 | 3 | +29,7768 | +27,2370 | -2,5398 [-2,7802; -2,2980] |
| Đổi công thức tại tâm | A90 | 4 | +0,2981 | +0,1930 | -0,1052 [-0,4334; +0,2257] |
| Đổi công thức tại tâm | Dispersion | 1 | +0,2487 | +0,2479 | -0,0008 [-0,0013; -0,0002] |
| Đổi công thức tại tâm | Dispersion | 2 | +0,2446 | +0,2440 | -0,0006 [-0,0014; +0,0002] |
| Đổi công thức tại tâm | Dispersion | 3 | +0,1524 | +0,1409 | -0,0115 [-0,0126; -0,0105] |
| Đổi công thức tại tâm | Dispersion | 4 | +0,0465 | +0,0409 | -0,0057 [-0,0074; -0,0040] |
| Đổi vị trí | A90 | 1 | +38,9481 | +36,1459 | -2,8022 [-4,8874; -0,6948] |
| Đổi vị trí | A90 | 2 | +46,1122 | +42,5715 | -3,5407 [-5,2852; -1,7730] |
| Đổi vị trí | A90 | 3 | +29,7768 | +34,7824 | +5,0055 [+3,5169; +6,4672] |
| Đổi vị trí | A90 | 4 | +0,2981 | +7,9250 | +7,6268 [+6,2025; +9,0523] |
| Đổi vị trí | Dispersion | 1 | +0,2487 | +0,2882 | +0,0395 [+0,0338; +0,0452] |
| Đổi vị trí | Dispersion | 2 | +0,2446 | +0,2784 | +0,0338 [+0,0282; +0,0392] |
| Đổi vị trí | Dispersion | 3 | +0,1524 | +0,2066 | +0,0541 [+0,0482; +0,0600] |
| Đổi vị trí | Dispersion | 4 | +0,0465 | +0,0870 | +0,0404 [+0,0345; +0,0462] |

Hình mức thay đổi củng cố sự khác nhau giữa hai phép thử tại tâm và phép thử lệch tâm. Đổi công thức hầu như không làm đổi chênh lệch A90 ở mốc cuối, còn đổi vị trí làm chênh lệch tăng mạnh. Kết quả gần nhau ở A90 mốc cuối vì vậy phụ thuộc vào feature và vị trí được chọn để đo.

![Mức thay đổi chênh lệch so với cách đo gốc trên cùng 200 ảnh](../results/figures/experiments/erf/validated_sensitivity_200_20261105/final/sensitivity_gap_change.png)

#### 13.3. Đọc ba kiểm tra cùng nhau

Chênh lệch ở ba mốc đầu giữ cùng chiều trong các cấu hình đã thử. Ở mốc cuối, hai công thức tại tâm cho A90 quanh 54% trên tập 200 ảnh. Khi đổi sang ô một phần tư, chênh lệch tăng thêm **7,6268 điểm phần trăm**, với CI95% mô tả **[+6,2025; +9,0523]**. Kết quả gần nhau tại tâm vì vậy phụ thuộc vào vị trí đo. ViT vẫn có dispersion cao hơn ở mốc cuối trong cả hai phép thử bổ sung. [Bảng kiểm tra độ nhạy](../results/metrics/experiments/erf/validated_sensitivity_200_20261105/final/sensitivity_summary.csv)

### 14. Trả lời câu hỏi nghiên cứu

1. **ResNet mở rộng vùng nhạy theo độ sâu.** Cả A90 và dispersion đều tăng qua bốn mốc.
2. **ViT có độ nhạy trải rộng từ `block3`.** Đây là mốc sớm nhất nhóm đo. Kết quả phù hợp với khả năng trao đổi thông tin giữa các patch xa của self-attention.
3. **Ở mốc cuối, kết luận phụ thuộc vào chỉ số.** Tại ô gần tâm và với cùng vùng ảnh, A90 trung bình gần nhau. Dispersion của ViT vẫn cao hơn trên **91,4%** số ảnh.
4. **Xu hướng ba mốc đầu giữ cùng chiều trong các cấu hình đã thử.** Ở mốc cuối, đổi vùng cắt làm thay đổi độ lớn của chênh lệch, còn đổi vị trí đo làm A90 của ResNet giảm nhiều hơn ViT.

### 15. Đóng góp của nghiên cứu

Nhóm dùng cùng tập ảnh và ghép theo ID để mô tả sự khác nhau giữa hai checkpoint qua bốn mốc. Điểm chính là **A90 trung bình gần nhau ở mốc cuối trong khi dispersion vẫn khác**, và nhận xét về A90 thay đổi khi dời ô đo. Hai chỉ số cho thấy hai mặt của cùng bản đồ gradient. Kết quả bổ sung một góc nhìn về phân bố độ nhạy quanh đặc trưng trung gian cho các nghiên cứu đã khảo sát cách ViT và CNN tổng hợp thông tin theo độ sâu. [Raghu et al. (2021)](https://arxiv.org/abs/2108.08810)

ERF ở đây là phép đo chẩn đoán trên checkpoint đã huấn luyện. Lan truyền ngược được dùng để tính gradient theo đầu vào, còn trọng số giữ cố định. Kết quả giúp đặt giả thuyết cho các thí nghiệm về che khuất, cắt ảnh và các cách giải thích mô hình khác.

## Phần E — Hạn chế và hướng tiếp theo

### 16. Phạm vi kết luận

- **Đại lượng đo.** Gradient phản ánh độ nhạy cục bộ của `z` tại một ô được chọn. Ví dụ, một pixel nền có thể khiến `z` thay đổi mạnh khi chỉnh nhẹ, ngay cả khi pixel đó nằm ngoài vật thể. Các kết luận về nhãn dự đoán hoặc độ bền khi che hay cắt ảnh cần phép đo tương ứng trên đầu ra mô hình.
- **Phép so sánh.** Hai checkpoint có lịch sử huấn luyện khác nhau và các mốc chỉ ghép theo thứ tự. Vùng cắt chung kiểm soát phần ảnh đầu vào. Khi dời ô đo, khoảng cách tới biên và độ khớp tọa độ giữa hai lưới cũng có thể thay đổi.
- **Mẫu và chỉ số.** Hai ảnh mỗi lớp phù hợp cho phân tích gộp. Bootstrap lấy mẫu lại theo cặp ảnh nên số ảnh mỗi lớp có thể thay đổi giữa các lượt. Hai kiểm tra trên 200 ảnh chỉ bao phủ hai công thức và hai vị trí. Nhóm dùng dispersion theo bình phương khoảng cách và chưa đánh giá riêng giả định đối xứng của Wilcoxon.
- **Đối chiếu bản đồ.** Nhóm đã chuẩn bị ID ảnh, vùng cắt và lớp mục tiêu cho việc đối chiếu với Attention và Grad-CAM. Kết quả so sánh các vùng nổi bật trên cùng ảnh vẫn đang chờ dữ liệu. [Bảng bàn giao](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/cross_method_handoff.csv)

### 17. Hướng nghiên cứu tiếp theo

1. So sánh các checkpoint được huấn luyện theo điều kiện gần nhau hơn để đánh giá phần ảnh hưởng của kiến trúc.
2. Đo ở nhiều vị trí trên lưới và đối chiếu tọa độ trên ảnh để xem xu hướng tại tâm và ô một phần tư có lặp lại ở các vùng khác.
3. Ghép từng ảnh với kết quả occlusion hoặc cropping để kiểm tra A90 hay dispersion có liên hệ với mức thay đổi dự đoán.
4. Đặt ERF, Attention và Grad-CAM trên cùng vùng cắt để mô tả mức trùng vùng nổi bật, với đại lượng đo của từng phương pháp được ghi rõ.
5. Thử chỉ số dùng khoảng cách tuyến tính và xem hình dạng phân bố hiệu số trước khi diễn giải Wilcoxon theo xu hướng vị trí.

### 18. Kết luận

Trong các điều kiện đã khảo sát, ResNet có độ nhạy tập trung ở mốc đầu rồi mở rộng qua các mốc, còn ViT đã phân bố rộng ở `block3`. Với cùng vùng ảnh và ô gần tâm, A90 trung bình mốc cuối là **53,40%** ở ResNet và **53,53%** ở ViT, trong khi độ nhạy của ViT trải xa trọng tâm hơn theo dispersion. Kết quả cần được đọc cùng vị trí đo, cách chuẩn bị ảnh và thước đo đã dùng.

## Nguồn số liệu và tái lập

- **Bảng kiểm định chính.** File CSV có 16 phép so sánh cùng số cặp, trung bình, CI95%, thống kê Wilcoxon và p Holm. [Bảng kiểm định đầy đủ](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/paired_tests.csv)
- **Nguồn số liệu.** Hai bộ bảng `validated_2000_20261104_ready` và `validated_sensitivity_200_20261105` được tái tính từ CSV gốc. Biên bản ghi run ID nguồn, SHA-256 và những kiểm tra đã thực hiện. Audit xác minh artifact đã lưu và tính lại thống kê. Bản ghi thực thi chính có thay đổi Git chưa commit, còn notebook thực thi được lưu làm bản đối chiếu. [Audit 2.000 ảnh](../results/metrics/experiments/erf/validated_2000_20261104_ready/final/audit.json) · [Audit 200 ảnh](../results/metrics/experiments/erf/validated_sensitivity_200_20261105/final/audit.json)
- **Chạy lại.** Dùng `python -m experiments.erf.erf_workflow audit` từ thư mục gốc để kiểm chứng số liệu chính. File `experiments/erf/requirements-reproduce.txt` ghi phiên bản NumPy, pandas và SciPy dùng để tái lập cách đọc CSV và xử lý thứ hạng. [Notebook chính](../notebooks/04_erf.ipynb) · [Hướng dẫn ERF](../docs/erf.md)

## Tài liệu tham khảo (References)

- Efron, B. (1979). [Bootstrap Methods: Another Look at the Jackknife](https://projecteuclid.org/journals/annals-of-statistics/volume-7/issue-1/Bootstrap-Methods-Another-Look-at-the-Jackknife/10.1214/aos/1176344552.full). *The Annals of Statistics*, 7(1), 1–26.
- Holm, S. (1979). [A Simple Sequentially Rejective Multiple Test Procedure](https://doi.org/10.2307/4615733). *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Luo et al. (2016), [Understanding the Effective Receptive Field in Deep Convolutional Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2016/file/c8067ad1937f728f51288b3eb986afaa-Paper.pdf).
- National Institute of Standards and Technology, [Confidence Limits for the Mean](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm).
- Dosovitskiy et al. (2021), [An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929).
- Raghu et al. (2021), [Do Vision Transformers See Like Convolutional Neural Networks?](https://arxiv.org/abs/2108.08810).
- SciPy 1.16.3, [`scipy.stats.wilcoxon`](https://docs.scipy.org/doc/scipy-1.16.3/reference/generated/scipy.stats.wilcoxon.html).
- Wilcoxon, F. (1945). [Individual Comparisons by Ranking Methods](https://doi.org/10.2307/3001968). *Biometrics Bulletin*, 1(6), 80–83.
- Quy ước đánh giá và lưu kết quả của nhóm. [Quy trình thí nghiệm chung](../docs/experiment_protocol.md)
