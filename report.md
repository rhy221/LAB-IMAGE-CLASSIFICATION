# BÁO CÁO LAB IMAGE CLASSIFICATION
## Neural Network với Regularization - Cats vs Dogs Dataset

---

## 1. Giới thiệu

### 1.1 Mục tiêu
- Xây dựng pipeline huấn luyện hoàn chỉnh: Dataset → Dataloader → Model → Loss → Optimizer → Train loop → Validation → Test
- Thử nghiệm và so sánh các kỹ thuật regularization
- Đánh giá mô hình bằng các metrics tiêu chuẩn

### 1.2 Dataset
- **Nguồn**: Microsoft Kaggle Cats and Dogs Dataset
- **Kích thước**: ~25,000 ảnh (Cats + Dogs)
- **Split**: Train/Val/Test = 80/10/10

---

## 2. Kiến trúc Model

### Neural Network Architecture
```
Input (3 x 128 x 128)
    ↓
Conv2d(3→32, 3x3) + BatchNorm + ReLU + MaxPool
    ↓
Conv2d(32→64, 3x3) + BatchNorm + ReLU + MaxPool
    ↓
Conv2d(64→128, 3x3) + BatchNorm + ReLU + MaxPool
    ↓
Conv2d(128→256, 3x3) + BatchNorm + ReLU + MaxPool
    ↓
Flatten
    ↓
FC(flatten_size → 512) + ReLU + Dropout
    ↓
FC(512 → 128) + ReLU + Dropout
    ↓
FC(128 → 2)
    ↓
Output (2 classes: Cat, Dog)
```

---

## 3. Cấu hình thí nghiệm

| Experiment | Optimizer | Weight Decay | Dropout | Augmentation | Early Stopping |
|------------|-----------|--------------|---------|--------------|----------------|
| Exp-0 Baseline (Adam) | Adam | 0 | 0 | No | No |
| Exp-0 Baseline (SGD) | SGD+Momentum | 0 | 0 | No | No |
| Exp-1a Weight Decay | Adam | 1e-4 | 0 | No | Yes (p=5) |
| Exp-1b Weight Decay | Adam | 1e-3 | 0 | No | Yes (p=5) |
| Exp-2a Dropout | Adam | 0 | 0.3 | No | Yes (p=5) |
| Exp-2b Dropout | Adam | 0 | 0.5 | No | Yes (p=5) |
| Exp-3 Augmentation | Adam | 0 | 0 | Yes | Yes (p=5) |
| Exp-4 Early Stopping | Adam | 0 | 0 | No | Yes (p=5) |
| Exp-5 Combined | Adam | 1e-4 | 0.3 | Yes | Yes (p=5) |

---

## 4. Kết quả thí nghiệm

### 4.1 Part A - Baseline Results

Test metrics

| Experiment | Test Accuracy | Test Precision | Test Recall | Test F1-Score |
|------------|---------------|-----------|--------------|--------------|
| Exp0 Baseline (Adam) | 91.56% | 0.9156 | 0.9156 | 0.9156 |
| Exp0 Baseline (SGD) | 90.20% | 0.9027 | 0.9020 | 0.9020 |

Loss/Acc theo epoch
![Adam](./results/Exp0_Baseline_Adam_history.png)
![SGD](./results/Exp0_Baseline_SGD_history.png)

### 4.2 Part B - Regularization Comparison


| Experiment | Accuracy | Precision | Recall | F1-Score | Best Val Acc | Epochs |
|------------|----------|-----------|--------|----------|--------------|--------|
| Exp0_Baseline_Adam   | 91.56% | 0.9156 | 0.9156 | 0.9156 | 91.12% | 20 |
| Exp1_WeightDecay_1e-3 | 92.72% | 0.9272 | 0.9272 | 0.9272 | 92.20% | 16 |
| Exp1_WeightDecay_1e-4 | 91.20% | 0.9132 | 0.9120 | 0.9119 | 91.48% | 14 |
| Exp2_Dropout_0.3     | 90.88% | 0.9125 | 0.9088 | 0.9086 | 90.76% | 14 |
| Exp2_Dropout_0.5     | 93.24% | 0.9324 | 0.9324 | 0.9324 | 92.84% | 17 |
| Exp3_DataAugmentation | 94.76% | 0.9476 | 0.9476 | 0.9476 | 95.08% | 29 |
| Exp4_EarlyStopping   | 91.56% | 0.9156 | 0.9156 | 0.9156 | 91.12% | 11 |
| Exp5_Combined_Best   | 92.40% | 0.9240 | 0.9240 | 0.9240 | 92.60% | 16 |

---

## 5. Confusion Matrix

### Exp-0 Baseline

![exp0-cm](./results/Exp0_Baseline_Adam_confusion.png)

### Exp-1 Weight Decay 1e-3
![exp1.1-cm](./results/Exp1_WeightDecay_1e-3_confusion.png)

### Exp-1 Weight Decay 1e-4
![exp1.2-cm](./results/Exp1_WeightDecay_1e-4_confusion.png)

### Exp-2 Dropout 0.3 confusion
![exp2.1-cm](./results/Exp2_Dropout_0.3_confusion.png)

### Exp-2 Dropout 0.5 confusion
![exp2.2-cm](./results/Exp2_Dropout_0.5_confusion.png)

### Exp-3 Data Augmentation
![exp3-cm](./results/Exp3_DataAugmentation_confusion.png)

### Exp-4 Early Stopping
![exp4-cm](./results/Exp4_EarlyStopping_confusion.png)

### Exp-5 Combined (Best)
![exp5-cm](./results/Exp5_Combined_Best_confusion.png)

---

## 6. Đồ thị Training

### Exp-0 Baseline

![exp0-g](./results/Exp0_Baseline_Adam_history.png)

### Exp-1 Weight Decay 1e-3
![exp1.1-g](./results/Exp1_WeightDecay_1e-3_history.png)

### Exp-1 Weight Decay 1e-4
![exp1.2-g](./results/Exp1_WeightDecay_1e-4_history.png)

### Exp-2 Dropout 0.3 confusion
![exp2.1-g](./results/Exp2_Dropout_0.3_history.png)

### Exp-2 Dropout 0.5 confusion
![exp2.2-g](./results/Exp2_Dropout_0.5_history.png)

### Exp-3 Data Augmentation
![exp3-g](./results/Exp3_DataAugmentation_history.png)

### Exp-4 Early Stopping
![exp4-g](./results/Exp4_EarlyStopping_history.png)

### Exp-5 Combined (Best)
![exp5-g](./results/Exp5_Combined_Best_history.png)

---


## 7. Phân tích và Nhận xét

### 7.1 Baseline Performance
- **Adam vs SGD**:
  - Adam đạt test accuracy 91.56%, cao hơn SGD (90.20%) khoảng 1.36%. Adam cũng có val loss tốt hơn (0.2159 so với 0.2863 của SGD), cho thấy Adam generalize tốt hơn trên tập dữ liệu này.
  - Cả hai optimizer đều hội tụ với tốc độ tương đương ở những epoch đầu (epoch 1: Adam 69.66% vs SGD 72.18% train acc). Tuy nhiên, Adam ổn định hơn ở các epoch sau với val loss thấp hơn, trong khi SGD có val loss tăng mạnh ở cuối training (0.5807 tại epoch 20).
  - Cả hai baseline đều bị **overfit nặng**: Adam gap 11.36%, SGD gap 10.30%. Train accuracy đạt ~99.4% trong khi val accuracy chỉ ~88-89%, cho thấy model học thuộc dữ liệu training thay vì học các đặc trưng tổng quát.

### 7.2 Regularization Effects

#### Weight Decay (L2 Regularization)
- **Tác dụng**: Giảm overfitting bằng cách penalize các weight có giá trị lớn, buộc model giữ weight nhỏ và đơn giản hơn.
- **Kết quả**:
  - WD=1e-4: Test accuracy 91.20%, gap giảm từ 11.36% xuống 6.70% (giảm 4.66%). Train acc giảm từ 99.40% xuống 97.74%, cho thấy regularization đã hạn chế khả năng học thuộc.
  - WD=1e-3: Test accuracy 92.72% (cao hơn baseline 1.16%), gap giảm xuống 5.57%. Weight decay mạnh hơn giúp kiểm soát overfitting tốt hơn, train acc chỉ đạt 96.57%.
  - **Nhận xét**: WD=1e-3 hiệu quả hơn WD=1e-4 trên cả test accuracy lẫn giảm overfitting. Mức weight decay mạnh hơn phù hợp hơn với model này vì baseline overfit khá nặng.

#### Dropout
- **Tác dụng**: Randomly "tắt" neurons trong training để tăng tính robust, buộc mạng không phụ thuộc quá nhiều vào một số neurons cụ thể.
- **Kết quả**:
  - Dropout p=0.3: Test accuracy 90.88%, gap 4.65% (Good Fit). Tuy test accuracy thấp hơn baseline nhẹ, nhưng gap giảm mạnh từ 11.36% xuống 4.65%, cho thấy model generalize tốt hơn nhiều.
  - Dropout p=0.5: Test accuracy 93.24% (cao hơn baseline 1.68%), gap 5.10% (Slight Overfit). Dropout rate cao hơn vừa giảm overfit vừa tăng test accuracy.
  - **Nhận xét**: Dropout p=0.5 hiệu quả hơn p=0.3 trên test set. Điều này cho thấy model baseline có nhiều neurons dư thừa, và việc tắt 50% neurons buộc mạng học được các feature robuster. Dropout p=0.3 có gap tốt nhất (4.65%) nhưng test accuracy lại thấp hơn, có thể do early stopping dừng sớm ở epoch 14.

#### Data Augmentation
- **Các kỹ thuật áp dụng**: RandomCrop, HorizontalFlip, ColorJitter, Rotation
- **Kết quả**:
  - Đây là kỹ thuật regularization hiệu quả nhất với test accuracy 94.76% (cao nhất trong tất cả experiments), tăng 3.2% so với baseline.
  - Train accuracy giảm đáng kể từ 99.40% (baseline) xuống 95.40%. Điều này là bình thường vì augmentation tạo ra dữ liệu training đa dạng hơn, khó hơn, khiến model không thể học thuộc dễ dàng.
  - Gap chỉ còn 0.68% - gần như không có overfitting. Val accuracy đạt 94.72%, rất gần train accuracy, cho thấy model generalize cực kỳ tốt.
  - Model cần nhiều epoch hơn để hội tụ (29 epochs so với 20 epochs baseline) do phải học từ dữ liệu phong phú hơn.

#### Early Stopping
- **Tác dụng**: Dừng training khi val_loss không cải thiện sau một số epoch liên tiếp (patience).
- **Kết quả**:
  - Training dừng ở epoch 11 (với patience=5, best val loss tại epoch 6), tiết kiệm 9 epochs so với baseline (20 epochs).
  - Test accuracy đạt 91.56% - bằng với baseline chạy đủ 20 epochs. Điều này cho thấy các epoch sau epoch 6 không cải thiện model mà chỉ tăng overfitting.
  - Gap giảm từ 11.36% (baseline, 20 epochs) xuống 5.70% (11 epochs). Train acc tại epoch 11 là 97.30% thay vì 99.40% tại epoch 20, chứng tỏ early stopping đã ngăn model tiếp tục học thuộc.
  - **Nhận xét**: Early stopping là kỹ thuật đơn giản và hiệu quả - giữ nguyên accuracy, giảm overfitting, và tiết kiệm thời gian training.

### 7.3 Overfit vs Underfit Analysis

| Experiment | Train Acc | Val Acc | Gap | Status |
|------------|-----------|---------|-----|--------|
| Baseline (Adam) | 99.40% | 88.04% | 11.36% | Overfit |
| Baseline (SGD) | 99.42% | 89.12% | 10.30% | Overfit |
| + Weight Decay 1e-4 | 97.74% | 91.04% | 6.70% | Slight Overfit |
| + Weight Decay 1e-3 | 96.57% | 91.00% | 5.57% | Slight Overfit |
| + Dropout 0.3 | 97.29% | 92.64% | 4.65% | Good |
| + Dropout 0.5 | 97.58% | 92.48% | 5.10% | Slight Overfit |
| + Augmentation | 95.40% | 94.72% | 0.68% | Good |
| + Early Stopping | 97.30% | 91.60% | 5.70% | Slight Overfit |
| Combined Best | 92.15% | 92.68% | -0.53% | Good |

**Nhận xét:**
- Baseline bị overfit nặng (gap >10%) do model có capacity lớn nhưng không có regularization nào được áp dụng. Train accuracy đạt ~99.4% cho thấy model hoàn toàn học thuộc training data.
- Tất cả các kỹ thuật regularization đều giảm gap hiệu quả. Xếp hạng theo khả năng giảm gap: **Data Augmentation (0.68%) > Combined (-0.53%) > Dropout 0.3 (4.65%) > Dropout 0.5 (5.10%) > Weight Decay 1e-3 (5.57%) > Early Stopping (5.70%) > Weight Decay 1e-4 (6.70%)**.
- Combined Best (WD=1e-4 + Dropout=0.3 + Augmentation) đạt gap -0.53% (val > train), cho thấy model hoàn toàn không overfit. Tuy nhiên, test accuracy (92.40%) thấp hơn Data Augmentation đơn lẻ (94.76%), cho thấy việc kết hợp quá nhiều regularization có thể gây underfitting nhẹ - model bị ràng buộc quá chặt và không khai thác hết capacity.
- Data Augmentation là kỹ thuật hiệu quả nhất vì nó tăng lượng dữ liệu đa dạng thay vì chỉ hạn chế model, giúp model học được features tổng quát hơn.

---

## 8. Kết luận

### 8.1 Best Configuration
- **Experiment**: Exp3_DataAugmentation
- **Test Accuracy**: 94.76%
- **Best Val Accuracy**: 95.08%
- **Các hyperparameters tối ưu**:
  - Optimizer: Adam (lr=1e-3)
  - Learning Rate: 0.001
  - Weight Decay: 0 (không cần thiết khi đã có augmentation)
  - Dropout: 0 (không cần thiết khi đã có augmentation)
  - Augmentation: Yes (RandomCrop, HorizontalFlip, ColorJitter, Rotation)
  - Early Stopping: Yes (patience=5), dừng tại epoch 29/30

### 8.2 Key Takeaways
1. **Regularization hiệu quả nhưng cần chọn đúng kỹ thuật**: Weight Decay và Dropout đều giảm overfitting, nhưng Data Augmentation vượt trội hơn cả vì giải quyết vấn đề từ gốc (thiếu dữ liệu đa dạng) thay vì chỉ hạn chế model capacity. Kết hợp quá nhiều regularization có thể phản tác dụng (Exp5 Combined: 92.40% < Exp3 Augmentation: 94.76%).
2. **Data Augmentation là kỹ thuật mạnh nhất** cho bài toán image classification: tăng test accuracy 3.2% so với baseline, giảm gap từ 11.36% xuống 0.68%. Augmentation tạo ra training data phong phú hơn, giúp model học các invariant features (đối tượng khi bị xoay, cắt, đổi màu vẫn được nhận dạng đúng).
3. **Early Stopping là kỹ thuật đơn giản, hiệu quả, nên luôn sử dụng**: giữ nguyên test accuracy (91.56%), giảm gap gần một nửa (11.36% → 5.70%), và tiết kiệm tài nguyên tính toán. Training beyond best epoch chỉ làm tăng overfitting mà không cải thiện generalization.
4. **Adam tốt hơn SGD** cho bài toán này: Adam đạt accuracy cao hơn (91.56% vs 90.20%) và hội tụ ổn định hơn nhờ adaptive learning rate. SGD với momentum 0.9 có val loss cuối training cao hơn (0.5807 vs 0.5646), cho thấy kém ổn định hơn khi learning rate cố định.


---

## 9. Hướng dẫn chạy code

```bash
# 1. Cài đặt dependencies
pip install torch torchvision matplotlib scikit-learn tqdm pillow

# 2. Chạy baseline experiment
python train.py --experiment exp0_baseline

# 3. Chạy tất cả experiments
python train.py --all

# 4. Chạy experiment cụ thể
python train.py --experiment exp5_combined_best
```


