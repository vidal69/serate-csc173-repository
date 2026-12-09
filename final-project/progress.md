# CSC173 Deep Computer Vision Project Progress Report
**Student:** Vidal I C. Serate, 2023-0120
**Date:** December 9, 2026
**Repository:** [https://github.com/vidal69/serate-csc173-repository](https://github.com/vidal69/serate-csc173-repository)

**Project:** Food Image Recognition for Daily Protein Tracking (EfficientNet-B0, PyTorch, Google Colab)

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 19,380 images (20 Food-101 classes) downloaded; 273 unreadable images removed; stratified 70/15/15 split (13,379 / 2,864 / 2,864) |
| Initial Training | ✅ Completed | Baseline (frozen backbone): 5 epochs |
| Baseline Evaluation | ✅ Completed | Test top-1 59.9%, top-3 80.5%, macro F1 0.587 |
| Model Fine-tuning | ✅ Completed | Full fine-tune: 15 epochs (test top-1 82.7%, top-3 94.8%, macro F1 0.823) |
| Extended Training | ✅ Completed | 50 more epochs (50/50) from the 15-epoch weights at a lower learning rate; best val 83.5% (epochs 23 and 34); final train 99.0%, val 83.2% |
| Protein Lookup + Daily Total | ✅ Completed | 20-class protein CSV; Gradio demo with daily total and "not sure" threshold |
| Final Report + Demo Video | ⏳ In Progress | README and 5-min video being finalized |

## 1. Dataset Progress
- **Total images:** 19,380 downloaded; 19,107 used after removing 273 unreadable files (1 in the first run, 272 more in the final run; see Challenges)
- **Train/Val/Test split:** 70%/15%/15% (stratified, seed = 42), after cleaning: 13,379 / 2,864 / 2,864
- **Classes implemented:** 20 (chicken_wings, chicken_curry, chicken_quesadilla, steak, filet_mignon, prime_rib, pork_chop, baby_back_ribs, pulled_pork_sandwich, hamburger, omelette, deviled_eggs, eggs_benedict, grilled_salmon, tuna_tartare, sashimi, scallops, shrimp_and_grits, crab_cakes, fish_and_chips)
- **Preprocessing applied:** Resize(224), ImageNet mean/std normalization; training augmentation: random resized crop, horizontal flip, rotation (15°), color jitter
- **Protein lookup table:** `protein_lookup.csv` with serving size and protein per 100 g for all 20 classes (source: USDA FoodData Central; composite dishes use recipe estimates, documented in the notes column)
- **Extra test set:** 30 self-collected Filipino dish photos (adobo, bistek, kinilaw, menudo, tinola, talong; 5 each), used for evaluation only

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

**Filipino dish test (first 12 of 30 photos, with predicted class and confidence):**
![Filipino Test](images/filipino_test.png)

## 2. Training Progress

**Training Curves**
![Loss and Accuracy Curves](images/loss_accuracy.png)

**Final-epoch metrics (fine-tuned model, epoch 15/15, from the original training log):**
| Metric | Train | Val |
|--------|-------|-----|
| Loss | 0.122 | 0.659 |
| Top-1 Accuracy | 96.4% | 82.7% |

**Extended run (continued from the 15-epoch weights, lower learning rate, stopped at epoch 50/50):**
| Metric | Train (epoch 50) | Val (epoch 50) | Best Val |
|--------|------------------|----------------|----------|
| Loss | 0.037 | 0.832 | n/a |
| Top-1 Accuracy | 99.0% | 83.2% | 83.5% (epochs 23 and 34) |

**Test set results:**
| Model | Top-1 | Top-3 | Macro F1 | Inference (ms) |
|-------|-------|-------|----------|----------------|
| Baseline (frozen backbone + linear head, 5 epochs) | 59.9% | 80.5% | 0.587 | n/a |
| **Fine-tuned EfficientNet-B0 (15 epochs)** | **82.7%** | **94.8%** | **0.823** | **13.66** (Colab GPU) |

**Other results:**
| Evaluation | Result |
|------------|--------|
| Protein MAE (test set, from misclassification only) | 1.66 g per meal (mean reference serving: 32.0 g) |
| Filipino dishes (30 photos, none of them a trained class) | 3 of 30 flagged "not sure" at cutoff 0.5; the other 27 got a prediction, 17 of them at 80% confidence or higher |

**Key observations**
- Fine-tuning improved top-1 by 22.8 points over the frozen-backbone baseline.
- Val accuracy plateaus near 82% from about epoch 7 of the 15-epoch run, while train accuracy keeps rising (96.4%), which indicates overfitting.
- The extended run raised best val accuracy only from 82.7% to 83.5%, a difference within sampling noise, while val loss rose from 0.66 to about 0.83 and train accuracy reached 99%. Longer training did not help; the limit is overfitting and class similarity, not too few epochs.
- The 85% top-1 target was not reached (82.7% on the test set, 2.3 points short).
- Most errors come from steak-like classes. Most-confused pairs (true → predicted): filet_mignon → steak (36), steak → filet_mignon (31), pork_chop → steak (23), baby_back_ribs → steak (14). Weakest classes by F1: steak (0.50), filet_mignon (0.64), pork_chop (0.64). Hamburger scores F1 0.72 (precision 0.56, recall 1.00), but it has only 14 test photos, so that score is unreliable.
- Training took about 112 to 120 seconds per epoch for fine-tuning (123 to 142 seconds in the learning rate sweep) and about 103 to 106 seconds for the frozen baseline, on a free Colab T4.

**Hyperparameter settings compared** (same for all runs: AdamW optimizer, weight decay 1e-4, cosine learning-rate schedule, batch size 32, 224 x 224 images, same augmentation)
| Run | Layers trained | Learning rate (backbone / new head) | Epochs | Result |
|-----|----------------|--------------------------------------|--------|--------|
| Baseline | New head only | n/a / 1e-3 | 5 | Val 59.2%, test 59.9% |
| Fine-tune | All layers | 1e-4 / 1e-3 | 15 | Val 82.7%, test 82.7% |
| Extended | All layers | 3e-5 / 3e-4 | 50 (continued from fine-tune weights) | Best val 83.5% |

Unfreezing the backbone gave the big gain; lowering the learning rate and training longer gave almost none.

**Learning rate sweep** (all layers trained from ImageNet weights, 4 epochs per run, same augmentation, compared on the 2,864-photo validation set only)
| Backbone / new head learning rate | Best val accuracy | Final train accuracy | Final val loss |
|-----------------------------------|-------------------|----------------------|----------------|
| 3e-5 / 3e-4 | 74.5% | 73.9% | 0.818 |
| 1e-4 / 1e-3 (used for the 15-epoch fine-tune) | 80.2% | 84.2% | 0.636 |
| 3e-4 / 3e-3 | **82.4%** | 90.0% | 0.600 |

- Higher learning rates learned faster. At 4 epochs, 3e-4 / 3e-3 matches what 1e-4 / 1e-3 reached after 15 epochs (82.7%), so it speeds up training but was not shown to raise the final ceiling.
- The best value is at the edge of the values tried, so an even higher rate might do better. It was not tested.
- These are short runs with one random seed. This is a small sweep, not a full search.

**Augmentation comparison** (learning rate fixed at 1e-4 / 1e-3, 4 epochs per run, validation set)
| Augmentation | Val accuracy | Final train accuracy | Train-to-val gap | Final val loss |
|--------------|--------------|----------------------|------------------|----------------|
| Light (resize + horizontal flip only) | 80.2% | 90.4% | 10.2 points | 0.642 |
| Normal (random crop, flip, rotation, color jitter; used in all main runs) | 80.2% | 84.2% | 4.0 points | 0.636 |
| Strong (random crop, flip, RandAugment: 2 random operations, magnitude 9) | 80.2% | 82.7% | 2.5 points | **0.616** |

- All three reached the same validation accuracy after 4 epochs, so the augmentation level did not change accuracy in short runs.
- Stronger augmentation made the model memorize less: the gap between training and validation accuracy shrank from 10.2 to 2.5 points, and validation loss was lowest. This suggests it could help in longer runs, where overfitting was the main problem (96.4% train vs. 82.7% val). That was not tested.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Unreadable images (one crashed training with `UnidentifiedImageError`, `hamburger/719858.jpg`; 272 more were found in the final run) | ✅ Fixed | Scanned all images, removed the unreadable files from the split, rebuilt dataloaders, and saved the cleaned split. All 43 removed test photos were hamburger, so the hamburger test set shrank from 57 to 14 photos and its scores are unreliable |
| Overfitting (train 96.4% vs. val 82.7%; 99.0% vs. 83.2% in the extended run) | ✅ Documented | Augmentation used; longer training at a lower learning rate tested and did not help (best val 83.5%); remaining gap reported as a limitation |
| Confident wrong predictions on unseen Filipino dishes | ✅ Documented | Confidence threshold added ("not sure", cutoff 0.5), but it flags only 3 of 30 Filipino photos; reported as a limitation, Filipino classes listed as future work |
| Portion size cannot be seen in a photo | ✅ Handled | Standard servings with small/medium/large selector |
| Colab T4 usage limit reached; session restarted | ✅ Handled | Evaluation reruns use saved checkpoints on CPU (inference only, no retraining) |

## 4. Next Steps (Before Final Submission)
- [x] Complete training (50 more epochs): done, 50/50 epochs run, best val 83.5%
- [x] Hyperparameter tuning (learning rate, augmentations): 3 learning rates and 3 augmentation levels compared (short 4-epoch runs)
- [x] Baseline comparison (vs. original pre-trained model)
- [ ] Record 5-min demo video
- [ ] Write complete README.md with results
