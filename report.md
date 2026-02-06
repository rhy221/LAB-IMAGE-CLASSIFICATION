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

| Experiment | Test Accuracy | Test Loss | Best Val Acc |
|------------|---------------|-----------|--------------|
| Exp-0 Baseline (Adam) | ___.__ % | ___.__ | ___.__ % |
| Exp-0 Baseline (SGD) | ___.__ % | ___.__ | ___.__ % |

### 4.2 Part B - Regularization Comparison

| Experiment | Accuracy | Precision | Recall | F1-Score |
|------------|----------|-----------|--------|----------|
| Exp-0 Baseline | ___.__ % | ___.__ | ___.__ | ___.__ |
| Exp-1a WD=1e-4 | ___.__ % | ___.__ | ___.__ | ___.__ |
| Exp-1b WD=1e-3 | ___.__ % | ___.__ | ___.__ | ___.__ |
| Exp-2a Dropout=0.3 | ___.__ % | ___.__ | ___.__ | ___.__ |
| Exp-2b Dropout=0.5 | ___.__ % | ___.__ | ___.__ | ___.__ |
| Exp-3 Augmentation | ___.__ % | ___.__ | ___.__ | ___.__ |
| Exp-4 Early Stopping | ___.__ % | ___.__ | ___.__ | ___.__ |
| Exp-5 Combined | ___.__ % | ___.__ | ___.__ | ___.__ |

---

## 5. Confusion Matrix

### Exp-0 Baseline
```
              Predicted
              Cat    Dog
Actual Cat    ___    ___
       Dog    ___    ___
```

### Exp-5 Combined (Best)
```
              Predicted
              Cat    Dog
Actual Cat    ___    ___
       Dog    ___    ___
```

---

## 6. Đồ thị Training

### 6.1 Train Loss vs Validation Loss
![Training Loss](./checkpoints/Exp0_Baseline_Adam_history.png)

### 6.2 Validation Accuracy theo Epoch
*(Xem các file hình ảnh trong thư mục checkpoints)*

---

## 7. Phân tích và Nhận xét

### 7.1 Baseline Performance
- **Adam vs SGD**:
  - [Nhận xét về sự khác biệt giữa 2 optimizer]
  - [Optimizer nào hội tụ nhanh hơn?]

### 7.2 Regularization Effects

#### Weight Decay (L2 Regularization)
- **Tác dụng**: Giảm overfitting bằng cách penalize các weight có giá trị lớn
- **Kết quả**:
  - [So sánh WD=1e-4 vs WD=1e-3]
  - [Ảnh hưởng đến train/val gap]

#### Dropout
- **Tác dụng**: Randomly "tắt" neurons trong training để tăng tính robust
- **Kết quả**:
  - [So sánh p=0.3 vs p=0.5]
  - [Dropout rate nào hiệu quả hơn?]

#### Data Augmentation
- **Các kỹ thuật áp dụng**: RandomCrop, HorizontalFlip, ColorJitter, Rotation
- **Kết quả**:
  - [Cải thiện generalization như thế nào?]
  - [Train accuracy có giảm không? Tại sao?]

#### Early Stopping
- **Tác dụng**: Dừng training khi val_loss không cải thiện
- **Kết quả**:
  - [Training dừng ở epoch bao nhiêu?]
  - [So với training đủ epochs?]

### 7.3 Overfit vs Underfit Analysis

| Experiment | Train Acc | Val Acc | Gap | Status |
|------------|-----------|---------|-----|--------|
| Baseline | ___ | ___ | ___ | [Overfit/Underfit/Good] |
| + Weight Decay | ___ | ___ | ___ | [Overfit/Underfit/Good] |
| + Dropout | ___ | ___ | ___ | [Overfit/Underfit/Good] |
| + Augmentation | ___ | ___ | ___ | [Overfit/Underfit/Good] |
| Combined | ___ | ___ | ___ | [Overfit/Underfit/Good] |

**Nhận xét:**
- Baseline có dấu hiệu overfitting nếu gap > 5%
- Regularization giúp giảm gap giữa train và val accuracy
- [Thêm nhận xét chi tiết]

---

## 8. Kết luận

### 8.1 Best Configuration
- **Experiment**: [Tên experiment tốt nhất]
- **Test Accuracy**: ___.__ %
- **Các hyperparameters tối ưu**:
  - Optimizer: ___
  - Learning Rate: ___
  - Weight Decay: ___
  - Dropout: ___
  - Augmentation: ___

### 8.2 Key Takeaways
1. [Lesson 1 về regularization]
2. [Lesson 2 về data augmentation]
3. [Lesson 3 về early stopping]
4. [Lesson 4 về optimizer choice]

### 8.3 Hướng phát triển
- Transfer learning với pretrained models (ResNet, VGG)
- Thử nghiệm thêm Label Smoothing
- Ensemble methods
- Learning rate scheduling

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

---

## 10. References

1. PyTorch Documentation: https://pytorch.org/docs/
2. Microsoft Cats and Dogs Dataset
3. Dropout: A Simple Way to Prevent Neural Networks from Overfitting (Srivastava et al., 2014)
4. Batch Normalization: Accelerating Deep Network Training (Ioffe & Szegedy, 2015)

---

*Report generated: [Date]*
*Author: [Student Name]*
