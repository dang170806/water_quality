# Validation theo thời gian với mẫu cân bằng nhãn và Depth

## Mục tiêu

Kiểm tra xem ưu thế của cohort huấn luyện gần đây còn xuất hiện khi hai cohort
có cùng số mẫu cho từng tổ hợp `Evaluation_Label × Depth` hay không. Đây là
kiểm tra độ vững của chiến lược huấn luyện, không phải thử nghiệm nhân quả.

## Thiết kế

- Dùng các mẫu hoàn chỉnh của 10 biến nước, `Depth`, nhãn, ngày và mã trạm.
- Với mỗi fold, chia thời gian theo thứ tự quá khứ → tương lai. Old và Recent
  không giao nhau; validation nằm sau cả hai cửa sổ huấn luyện.
- Lấy cùng số hàng cho từng ô nhãn–Depth ở cả hai cohort, dựa trên năng lực
  chung tối đa của các ô. Cân bằng số mẫu giữa ba lớp.
- Chạy 10 lần lấy mẫu. Giữ Random Forest 300 cây, `class_weight="balanced"`
  và `random_state=42` cố định để cô lập biến động do tập huấn luyện.
- Ước lượng khoảng 95% cho chênh lệch Macro F1 bằng paired bootstrap theo
  `Station` (1.000 lần lấy mẫu trạm). Khoảng này phản ánh biến động giữa trạm
  trong các giai đoạn validation đã quan sát, có điều kiện theo các lần lấy
  mẫu huấn luyện; nó không phản ánh bất định giữa các giai đoạn năm tương lai.
- Không dùng dữ liệu 2020–2024 trong thí nghiệm này.

| Validation | Old train | Recent train | Mẫu/lớp/cohort | Validation rows | Old Macro F1 | Recent Macro F1 | Recent − Old (95% CI theo trạm) |
|---|---|---|---:|---:|---:|---:|---:|
| 2010–2012 | 1986–1994 | 1995–2009 | 957 | 8.124 | 0,6905 | 0,7359 | +0,0455 (+0,0391; +0,0522) |
| 2015–2017 | 1986–2004 | 2005–2014 | 3.167 | 8.642 | 0,7390 | 0,7523 | +0,0133 (+0,0060; +0,0209) |
| 2018–2019 | 1986–2007 | 2008–2017 | 3.298 | 5.772 | 0,7400 | 0,7602 | +0,0202 (+0,0096; +0,0309) |

## Kết quả và ý nghĩa

Recent đạt Macro F1 cao hơn Old trong cả ba giai đoạn validation. Vì phân phối
nhãn và `Depth` đã được cân bằng ngay trong mẫu huấn luyện, chênh lệch ban đầu
không thể được giải thích chỉ bằng hai yếu tố thành phần mẫu này. Mức chênh
lệch nhỏ hơn ở validation 2015–2017 và 2018–2019 so với 2010–2012.

Độ lệch chuẩn Macro F1 qua 10 lần lấy mẫu huấn luyện lần lượt là 0,0045 / 0,0049
(Old / Recent) cho 2010–2012; 0,0046 / 0,0019 cho 2015–2017; và 0,0033 / 0,0023
cho 2018–2019. Đây là độ ổn định theo lấy mẫu huấn luyện, không phải khoảng tin
cậy trên quần thể.

## Hạn chế

- Các cửa sổ huấn luyện Old và Recent khác nhau về thời kỳ và độ dài. Cân bằng
  mẫu không loại bỏ thay đổi về phân phối các biến nước, quy trình đo, địa điểm
  hay cách hình thành nhãn.
- Ba validation fold dùng các giai đoạn năm khác nhau nhưng cùng mạng lưới trạm;
  khoảng bootstrap theo trạm không mô tả đầy đủ bất định giữa các năm.
- Kết quả không chứng minh rằng độ mới của dữ liệu gây ra cải thiện. Chúng chỉ
  hỗ trợ rằng ưu thế Recent vẫn hiện diện trong các phép so sánh này sau khi
  ghép theo lớp và `Depth`.
- Macro F1 dùng các hàng validation quan trắc; các hàng trong cùng trạm được
  giữ thành cụm trong bootstrap. Kết quả không tự động suy rộng tới các trạm
  hoàn toàn mới.
- Tập 2020–2024 đã được dùng trong thí nghiệm equal-sample trước đó; không xem
  kết quả cũ trên giai đoạn ấy là một đánh giá cuối độc lập.

## Tệp tái lập

```powershell
.\venv\Scripts\python.exe src/models/compare_hk_depth_matched_validation.py
```

- Script: `src/models/compare_hk_depth_matched_validation.py`
- Bảng tổng hợp: `depth_matched_validation_summary.csv`
- Kết quả từng seed và cohort: `depth_matched_validation_details.csv`
- Số mẫu từng ô nhãn–Depth: `depth_matched_sample_allocations.csv`
