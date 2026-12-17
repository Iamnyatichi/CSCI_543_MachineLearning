# **Evaluating ML-Predicted Commuting Flows For Excess Commuting Estimation: Detroit Metropolitan Statistical Area Case Study.**
## 1. Project Overview
This project evaluates five models (Gravity, Random Forest, XGBoost, MLP, and GraphSAGE) for predicting census tract-level commuting flows and estimating excess commuting. The analysis compares conventional flow prediction accuracy with downstream excess commuting estimation accuracy.
## 2. Requirements
This project was developed using Python in Google Colab with the following libraries:
- NumPy and Pandas.
- GeoPandas and OSMnx.
- Scikit-learn and XGBoost.
- LibPySAL.
- PyTorch and PyTorch Geometric
- Matplotlib and Seaborn.
- Gurobi - A valid Gurobi license is required to solve the transportation optimization problems. As a student or faculty member in academia, you can get a free Gurobi Academic License
by registering through [Gurobi Academic License](https://www.gurobi.com/academics).
## 3. Datasets
The following datasets were used:
- Census Transportation Planning Products (CTPP) census tract-level commuting flows. [CTPP](https://ctppdata.transportation.org/#/index).
  I used the CTPP Data API from CTPP after creating an account for free on the provided link [CTPP Data API](https://ctppdata.transportation.org/api).
- OpenStreetMap-based network distance matrix: Attached in the folder (19820_network_distance_2021.npz).
- TIGER/Line census tract shapefiles. [US Census](https://www2.census.gov/geo/tiger/TIGER2025/TRACT/tl_2025_26_tract.zip).
## 4. Running the Code
- Open the submitted Jupyter notebook (CSCI543ML_Detroit_MSA.ipynb) in Google Colab. There is a direct link to connect to Colab labeled (Open in Colab)
 <img width="185" height="75" alt="image" src="https://github.com/user-attachments/assets/057085d1-a4e1-42d1-9fc7-f1490702001b" />

- Upload the transportation datasets (19820_network_distance_2021.npz).
- Configure the CTPP API Keys and Gurobi license API Keys (They are empty in this file due to privacy issues).
- Run all notebook cells sequentially using Runtime (Run all).
  
The notebook performs data preprocessing, feature engineering, spatial graph construction, transportation optimization, model training, five-fold origin-grouped cross-validation, iterative proportional fitting, and performance evaluation.
A random seed of 42 was used for stochastic models to improve reproducibility. Minor numerical differences may occur depending on software versions and computational hardware.
## 5. Computational Considerations
The transportation optimization and GraphSAGE training stages may require substantial computational time. GPU acceleration is recommended for neural network training where supported. All notebook cells should be executed in their original order to preserve variable dependencies.
