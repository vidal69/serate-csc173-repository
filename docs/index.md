# Food Image Recognition for Daily Protein Tracking

**CSC173 Intelligent Systems Final Project**
_Mindanao State University - Iligan Institute of Technology_
**Student:** Vidal I C. Serate, 2023-0120
**Semester:** AY 2026-2027, Sem 1
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org)

## Abstract

Tracking daily protein by hand is slow and takes steady effort, so it is hard to keep up for gym-goers and students. This project builds a photo-to-protein tracker for 20 protein-rich foods. An EfficientNet-B0 image classifier (a convolutional neural network pretrained on ImageNet) is fine-tuned on a 20-class subset of Food-101, about 19,100 photos after unreadable files were removed. The predicted food is matched to a lookup table of protein per serving built from USDA FoodData Central, and a Gradio app adds up a daily total, saying "not sure" when the model's confidence is below 50%. On a held-out test set of 2,864 photos, the fine-tuned model reaches 82.7% top-1 accuracy (the first guess is correct) and 94.8% top-3 accuracy, compared with 59.9% for a frozen-backbone baseline. Mistakes between look-alike foods change the protein estimate by only 1.66 g per meal on average. However, the model is overconfident on dishes it has not seen: only 3 of 30 self-collected Filipino dish photos were flagged "not sure". The contributions are a working end-to-end tracker, a small comparison of learning rates and augmentation levels, and an honest account of its limits: confusion between steak-like cuts, fixed portion sizes, and no Filipino classes yet.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction

### Problem Statement

People who train at the gym need enough protein to build muscle. A large meta-analysis of resistance-training studies [1] found that protein supplements improve gains in muscle mass and strength, and its authors estimate that the extra benefit levels off at about 1.6 g of protein per kg of body weight per day (this break point was not statistically significant). Meeting a target like that means knowing what you eat, but writing down every meal by hand takes steady effort. In an 8-week study of adults with overweight or obesity using a calorie-counting app, logging more consistently went with more weight loss, and the authors point to reducing the burden of logging [2]. A phone photo is much faster.

The computer vision problem is to recognize what food is on the plate from one photo, then turn that into an estimate of protein. This matters locally because Food-101 [3], a standard benchmark whose photos came from a social food-photo site, has 101 classes that are mostly Western dishes with a few from Asia and Latin America, and none of them is Filipino. A survey of food computing also notes that early food datasets covered few cuisines and that the same dish can have different names in different regions [4]. This project tests how far a standard image classifier gets on protein-rich foods, and how it behaves on Filipino dishes it was never trained on.

### Objectives

- Fine-tune a deep image model to recognize 20 protein-rich foods, with a target of at least 85% top-1 accuracy on a held-out test set. _Result: 82.7%, which is 2.3 points short of the target._
- Build a complete pipeline: data cleaning and preprocessing, training, validation, and evaluation.
- Link each predicted food to a protein-per-serving lookup table and keep a daily total in a Gradio demo app, with a "not sure" option for low-confidence photos. _Done._

![Sample photos from the dataset](images/dataset_sample.png)

## Related Work

- **Food-101** [3] is a standard benchmark of 101,000 photos in 101 food types (1,000 per type). It only has a food name per photo, with no weights or nutrition values, so protein must come from a separate table.
- **Food recognition is a hard image problem** [4]: food has no fixed spatial layout, and many dishes differ only slightly (fine-grained classification). This matches the steak versus filet mignon confusion seen in this project.
- **EfficientNet** [5] is a family of image models that balances depth, width, and image size to get good accuracy with few parameters. EfficientNet-B0, the smallest member, is light enough for a free Colab GPU and for a laptop CPU.
- **Transfer learning** [6] reuses a model pretrained on a large dataset such as ImageNet [7], so a small dataset is enough to learn new classes. This project fine-tunes ImageNet weights.
- **Nutrition5k** [8] predicts calories and protein directly from photos of about 5,000 cafeteria dishes, using weighed ingredients and depth images. It needs special data that Food-101 does not have, so this project instead classifies the food and looks up protein.
- **Portion size from photos is hard, even for people.** Studies of photo-based dietary tools found that portion estimates are rough [9, 10, 11], and the Nutrition5k authors found that asking annotators to estimate portion size from web photos was extremely difficult, even for nutrition experts, and gave highly inaccurate labels [8].
- **MASID** [12] is a Filipino application that detects 34 kinds of Filipino ingredients with YOLO-based models to suggest recipes. It shows interest in local food vision, but it targets recipes, not protein tracking.
- **Gap:** this project combines a light classifier, a transparent protein lookup, and a stated limit for foods the model has not seen. It reports honestly how it behaves on Filipino dishes outside its classes.

## Methodology

### Dataset

- Source: Food-101 [3], 20 protein-rich classes (about 19,380 photos downloaded).
- Classes: chicken_wings, chicken_curry, chicken_quesadilla, steak, filet_mignon, prime_rib, pork_chop, baby_back_ribs, pulled_pork_sandwich, hamburger, omelette, deviled_eggs, eggs_benedict, grilled_salmon, tuna_tartare, sashimi, scallops, shrimp_and_grits, crab_cakes, fish_and_chips.
- Cleaning: 273 unreadable image files were found and removed, leaving 19,107 photos. All 43 removed test photos were hamburger, so hamburger has only 14 test photos.
- Split: 70/15/15 train/validation/test, stratified (each class split in the same proportions), seed 42: **13,379 / 2,864 / 2,864** photos.
- Preprocessing: resize to 224 x 224 and normalize with ImageNet mean and standard deviation. Training photos also get random crop, horizontal flip, rotation (up to 15 degrees), and color jitter.
- Extra test set: 30 self-collected Filipino dish photos (adobo, bistek, kinilaw, menudo, tinola, talong; 5 each), used for evaluation only. None of these dishes is a trained class.
- Protein lookup: `protein_lookup.csv` gives a standard serving size and protein per 100 g for each class, based on USDA FoodData Central [13]. Mixed dishes (curry, fish and chips, and others) use recipe-based estimates, explained in the file's notes column.

### Architecture

![Model Diagram](images/architecture.png)

- Backbone: EfficientNet-B0 [5] with ImageNet weights, implemented in PyTorch [14], about 4.0 million parameters (the saved model is 16 MB).
- Head: the last layer is replaced with a 20-class output layer.
- Decision rule: if the top score is below 50%, the app says "not sure" and adds nothing. Otherwise it multiplies the standard serving's protein by the portion size the user picks (small 0.75, medium 1.0, large 1.25).
- Hardware: free Google Colab GPU (NVIDIA T4), about 2 minutes per epoch. The demo runs on a CPU.

| Parameter                           | Value                         |
| ----------------------------------- | ----------------------------- |
| Batch size                          | 32                            |
| Learning rate (backbone / new head) | 1e-4 / 1e-3                   |
| Epochs                              | 15 (baseline: 5, head only)   |
| Optimizer                           | AdamW [15], weight decay 1e-4 |
| Learning rate schedule              | Cosine decay                  |
| Image size                          | 224 x 224                     |
| Random seed                         | 42                            |

### Portion Size Multipliers

The app scales the standard serving by 0.75 (small), 1.0 (medium), or 1.25 (large). These multipliers are a design choice, not a measured value, and no study found for this project sets them for this task. They are kept coarse (plus or minus 25%) on purpose, because portion estimates from photos are rough even for people:

- In a study of Japanese adults, only 51.6% of serving-size estimates from photos were within 25% of the true size [11].
- In a study of photo-based portion reports for a 24-hour food recall tool, only about 14 to 15% of estimates were within 10% of the actual weight eaten [10].
- Small portions tend to be overestimated and large portions underestimated [9].

A finer scale would claim accuracy that a photo cannot give. The protein number is therefore shown as an estimate, and weighing real servings to check the multipliers is listed as future work.

### Training Code Snippet

Excerpt from `CSC173_Serate_FoodProtein.ipynb`:

```python
model = build_model(freeze_backbone=False)   # EfficientNet-B0 with a 20-class head
groups = [
    {'params': model.features.parameters(),   'lr': 1e-4},   # backbone
    {'params': model.classifier.parameters(), 'lr': 1e-3},   # new head
]
model, hist = fit(model, 'finetune', groups, epochs=15)      # saves the best checkpoint every epoch
```

## Experiments & Results

### Metrics

Test set: 2,864 photos. Top-1 means the first guess is correct; top-3 means the right food is among the first three guesses; macro F1 is an average score per food that balances missed and wrongly flagged photos.

| Model                                                  | Top-1     | Top-3     | Macro F1  | Inference Time (ms)   |
| ------------------------------------------------------ | --------- | --------- | --------- | --------------------- |
| Baseline (frozen backbone, new head only, 5 epochs)    | 59.9%     | 80.5%     | 0.587     | n/a                   |
| **Fine-tuned EfficientNet-B0 (all layers, 15 epochs)** | **82.7%** | **94.8%** | **0.823** | **13.66** (Colab GPU) |

Other results:

| Evaluation                                                      | Result                                                                                                    |
| --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Protein error from misclassification (MAE, mean absolute error) | 1.66 g per meal, about 5% of the 32.0 g average serving                                                   |
| Filipino dishes (30 photos, none a trained class)               | 3 flagged "not sure" at cutoff 0.5; the other 27 got a prediction, 17 of them at 80% confidence or higher |

![Training Curve](images/loss_accuracy.png)

On the original validation data, the 15-epoch model reached 82.7% accuracy with 96.4% on the training photos, a gap that shows overfitting (the model memorizes training photos). An extended run (50 epochs in total, continued from the 15-epoch weights at a lower learning rate of 3e-5 backbone / 3e-4 head) raised the best validation accuracy only from 82.7% to 83.5%, while training accuracy reached 99%.

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

The most common mix-ups (true food, then predicted food) are filet_mignon to steak (36 photos), steak to filet_mignon (31), pork_chop to steak (23), and baby_back_ribs to steak (14). The weakest foods by F1 are steak (0.50), filet_mignon (0.64), and pork_chop (0.64). Hamburger scores F1 0.72, but with only 14 test photos that number is unreliable.

### Hyperparameter Comparison

These are short 4-epoch runs compared on the 2,864-photo validation set (not the test set), with one random seed. They are a small comparison, not a full search.

| Learning rate (backbone / head)        | Best val accuracy | Final train accuracy | Final val loss |
| -------------------------------------- | ----------------- | -------------------- | -------------- |
| 3e-5 / 3e-4                            | 74.5%             | 73.9%                | 0.818          |
| 1e-4 / 1e-3 (used for the final model) | 80.2%             | 84.2%                | 0.636          |
| 3e-4 / 3e-3                            | **82.4%**         | 90.0%                | 0.600          |

| Augmentation (learning rate 1e-4 / 1e-3)    | Val accuracy | Final train accuracy | Train-to-val gap | Final val loss |
| ------------------------------------------- | ------------ | -------------------- | ---------------- | -------------- |
| Light (resize and flip only)                | 80.2%        | 90.4%                | 10.2 points      | 0.642          |
| Normal (crop, flip, rotation, color jitter) | 80.2%        | 84.2%                | 4.0 points       | 0.636          |
| Strong (crop, flip, RandAugment [16])       | 80.2%        | 82.7%                | 2.5 points       | **0.616**      |

### Filipino Dish Test

![Filipino dish predictions](images/filipino_test.png)

### Presentation

<iframe width="100%" height="420" src="https://www.youtube.com/embed/snPjpUePcHM" title="CSC173 Final Project Presentation" frameborder="0" allowfullscreen></iframe>

[Watch the presentation on YouTube](https://youtu.be/snPjpUePcHM)

### Demo Video

<iframe width="100%" height="420" src="https://www.youtube.com/embed/4FtT6n7fvGc" title="CSC173 Final Project Demo" frameborder="0" allowfullscreen></iframe>

[Watch the demo video on YouTube](https://youtu.be/4FtT6n7fvGc)
The Gradio [17] app is in `CSC173_Serate_FoodProtein_Demo.ipynb`: upload a meal photo, pick a size (S, M, or L), and press **Add** to see the predicted food, the estimated protein, and the daily total.

## Discussion

- **Strengths:** Fine-tuning the whole model added 22.8 points over the frozen-backbone baseline. The model is small (16 MB) and fast, and it runs on a laptop CPU. Protein error from misclassification is small (1.66 g per meal) because most mistakes are between foods with similar protein, such as steak (51.5 g per serving) and filet mignon (51.8 g).
- **Limitations:**
  - The 85% target was missed by 2.3 points, and the model overfits (96.4% train vs. 82.7% validation).
  - The steak-like cuts are hard to tell apart.
  - A photo cannot show portion size, so protein comes from standard servings. The real error is larger than 1.66 g, and the small/medium/large setting changes the estimate by up to 25%. The 0.75 / 1.0 / 1.25 multipliers are an assumption, not a measured value (see Portion Size Multipliers [9, 10, 11]).
  - Protein values for mixed dishes are recipe-based estimates.
  - The model always picks the closest-looking known food. Only 3 of 30 Filipino photos were flagged "not sure", so the confidence cutoff is a weak safeguard for foods outside the 20 classes.
  - Many hamburger images were unreadable in the final run, leaving 14 hamburger test photos.
- **Insights:** Training longer at a lower learning rate did not help; the limit is overfitting and look-alike classes, not too few epochs. In short runs, a higher learning rate learned faster (82.4% at 4 epochs, close to the 15-epoch result), and stronger augmentation shrank the train-to-validation gap from 10.2 to 2.5 points. Both are promising for future full-length runs but were not tested that way.

## Ethical Considerations

- **Bias:** Food-101 is mostly Western and international dishes, so the model does not know most Filipino foods and forces them into the nearest class (for example, bistek to steak, tinola to chicken curry). Using it on local meals can give wrong protein numbers.
- **Privacy:** The training data is food photos. The self-collected Filipino photos are of dishes only, with no faces. Meal photos from real users could show people or places, so a real deployment should avoid storing photos.
- **Health and misuse:** The estimates are rough and are not medical or dietary advice. Over-trusting a tracker can push some people toward unhealthy fixation on numbers. The app states that its values are estimates based on standard servings.

## Conclusion

The project delivers a working photo-to-protein tracker: an EfficientNet-B0 classifier that reaches 82.7% top-1 and 94.8% top-3 accuracy on 20 protein-rich foods, a protein lookup, and a Gradio app with a daily total. The accuracy target of 85% was missed by 2.3 points, and the results show clear limits: overfitting, confusion between steak-like cuts, fixed portion sizes, and overconfidence on unseen Filipino dishes.

Future directions:

- Add Filipino dishes as real classes using self-collected photos.
- Estimate portion size instead of using fixed multipliers (for example, with a size reference in the photo), and weigh real servings to check the multipliers.
- Reduce overfitting with the stronger augmentation over a full training run, label smoothing, or more photos per class, and re-download the hamburger class for a fairer score.

## Installation

1. Clone repo: `git clone https://github.com/vidal69/serate-csc173-repository.git` then `cd serate-csc173-repository/final-project`
2. Install deps: `pip install -r requirements.txt`
3. Weights: the trained model is in `models/finetune_best.pt` (16 MB).
4. Run `CSC173_Serate_FoodProtein_Demo.ipynb` in Jupyter or Google Colab (a CPU is enough). To retrain, use `CSC173_Serate_FoodProtein.ipynb` in Colab with a T4 GPU.

**requirements.txt:**

```
torch>=2.0
torchvision
numpy
pandas
Pillow
gradio>=4.0
```

## References

[1] R. W. Morton et al., "A systematic review, meta-analysis and meta-regression of the effect of protein supplementation on resistance training-induced gains in muscle mass and strength in healthy adults," _British Journal of Sports Medicine_, vol. 52, no. 6, pp. 376-384, 2018, doi:10.1136/bjsports-2017-097608.

[2] J. E. Payne et al., "Adherence to mobile-app-based dietary self-monitoring: Impact on weight loss in adults," _Obesity Science & Practice_, vol. 8, no. 3, pp. 279-288, 2022, doi:10.1002/osp4.566.

[3] L. Bossard, M. Guillaumin, and L. Van Gool, "Food-101 - Mining Discriminative Components with Random Forests," in _European Conference on Computer Vision (ECCV)_, 2014.

[4] W. Min, S. Jiang, L. Liu, Y. Rui, and R. Jain, "A Survey on Food Computing," _ACM Computing Surveys_, vol. 52, no. 5, Art. 92, 2019, arXiv:1808.07202.

[5] M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," in _International Conference on Machine Learning (ICML)_, 2019.

[6] J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, "How transferable are features in deep neural networks?," in _Advances in Neural Information Processing Systems (NeurIPS)_, 2014.

[7] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in _IEEE Conference on Computer Vision and Pattern Recognition (CVPR)_, 2009.

[8] Q. Thames, A. Karpur, W. Norris, F. Xia, L. Panait, T. Weyand, and J. Sim, "Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food," in _IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, 2021.

[9] P. G. Nichelle et al., "Subjects' Perception in Quantifying Printed and Digital Photos of Food Portions," _Nutrients_, vol. 11, no. 3, p. 501, 2019, doi:10.3390/nu11030501.

[10] A. F. Subar et al., "Assessment of the accuracy of portion size reports using computer-based food photographs aids in the development of an automated self-administered 24-hour recall," _Journal of the American Dietetic Association_, vol. 110, no. 1, pp. 55-64, 2010, doi:10.1016/j.jada.2009.10.007.

[11] N. Shinozaki and K. Murakami, "Accuracy of estimates of serving size using digitally displayed food photographs among Japanese adults," _Journal of Nutritional Science_, vol. 11, p. e105, 2022, doi:10.1017/jns.2022.102.

[12] J. P. R. Agno, V. C. S. Buenaventura, A. V. V. Collado, R. P. D. Francisco, and M. K. Cabatuan, "MASID: Mobile Artificial Intelligence System for Image-Based Dish Generation: A Computer Vision and Prompt Engineering Application for Filipino Recipe Generation," De La Salle University Research Congress Proceedings, 2025 (paper HCT-141).

[13] U.S. Department of Agriculture, Agricultural Research Service, "FoodData Central." https://fdc.nal.usda.gov

[14] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in _Advances in Neural Information Processing Systems (NeurIPS)_, 2019.

[15] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in _International Conference on Learning Representations (ICLR)_, 2019. (AdamW optimizer)

[16] E. D. Cubuk, B. Zoph, J. Shlens, and Q. V. Le, "RandAugment: Practical Automated Data Augmentation with a Reduced Search Space," in _IEEE/CVF CVPR Workshops_, 2020.

[17] A. Abid, A. Abdalla, A. Abid, D. Khan, A. Alfozan, and J. Zou, "Gradio: Hassle-Free Sharing and Testing of Machine Learning Models in the Wild," arXiv:1906.02569, 2019.
