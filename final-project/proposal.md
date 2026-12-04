# CSC173 Deep Computer Vision Project Proposal
**Student:** Vidal I C. Serate, 2023 - 0120
**Date:** December 4, 2026

## 1. Project Title
Food Image Recognition for Daily Protein Tracking

## 2. Problem Statement
People who train at the gym need enough protein to build muscle, but writing down every meal by hand is slow, and many people give up after a few days. This project builds a deep learning model that looks at a photo of a meal and recognizes the food. The recognized food is then matched to a protein-per-serving table to estimate how much protein the person ate, and the estimates are added up into a daily total. The goal is an easy way for gym-goers and students in the Philippines to track protein from one phone photo.

## 3. Objectives
- Develop and train a deep computer vision model that recognizes 20 protein-rich food classes, with a target of at least 85% top-1 accuracy (the first guess is correct) on the test set
- Implement a complete training pipeline including data preprocessing, model training, validation, and evaluation
- Link each predicted food to a protein-per-serving lookup table (CSV file) and compute a daily protein total

## 4. Dataset Plan
- Source: Food-101 (Kaggle), about 101,000 images in 101 food classes (1,000 images per class). A 20-class subset (about 20,000 images) will be used. 
- https://www.kaggle.com/datasets/dansbecker/food-101/data
- Classes: chicken_wings, chicken_curry, chicken_quesadilla, steak, filet_mignon, prime_rib, pork_chop, baby_back_ribs, pulled_pork_sandwich, hamburger, omelette, deviled_eggs, eggs_benedict, grilled_salmon, tuna_tartare, sashimi, scallops, shrimp_and_grits, crab_cakes, fish_and_chips
- Acquisition: Download Food-101 from Kaggle, keep only the 20 chosen classes, and split the images 70% train / 15% validation / 15% test. A protein lookup table (CSV) will be made from USDA FoodData Central (the US government food database) for the chosen classes. Optional: a small set of self-collected Filipino dish photos for extra testing.

## 5. Technical Approach
- Architecture sketch: Photo -> resize and normalize -> pretrained image model -> predicted food name -> protein lookup table -> protein per serving -> daily total
- Model: EfficientNet-B0, fine-tuned from ImageNet weights (transfer learning: starting from a model that already knows general shapes and textures, so less data and time are needed)
- Framework: PyTorch
- Environment: Jupyter Notebook
- Hardware: Google Colab (free GPU, a graphics chip that speeds up training)

## 6. Expected Challenges & Mitigations
- Challenge: Similar-looking foods get mixed up (for example, steak and filet mignon)
  - Solution: Use a confusion matrix (a table showing which foods get mixed up) to find weak classes, then add more augmentation or fine-tune longer
- Challenge: Small dataset per class compared with the full 101 classes
  - Solution: Data augmentation (random flips, rotation, brightness changes) and transfer learning
- Challenge: A photo cannot show portion size, so protein is only an estimate
  - Solution: Use standard serving sizes and let the user pick small, medium, or large
- Challenge: Several foods on one plate
  - Solution: Start with one main food per image; treat multi-food detection as future work
- Challenge: Food-101 has mostly Western dishes, not Filipino ones
  - Solution: Test on a small set of self-collected Filipino dish photos and report the results as a limitation