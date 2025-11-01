# AI-Machine-Learning-Assignment
Model Building and Evaluation
This project depicts the process of building, training, and performance evaluation of a machine learning model designed to predict the funded_amount of a loan on the Kiva platform.

1. Data Preparation and Splitting
The analysis includes key loan attributes, with the requested loan_amount being a crucial feature for predicting the actual amount raised.

Target Variable: funded_amount (The actual amount of the loan disbursed).

Feature Variables (X): activity, sector, country, term_in_months, and loan_amount.

Data Split: The dataset (df_model) was split into an 80% training set (536,964 samples) and a 20% testing set (134,241 samples).

2. Preprocessing and Model Pipeline
A sklearn.pipeline.Pipeline was constructed to streamline the workflow, combining all preprocessing steps and the final regressor.

Preprocessor (ColumnTransformer):

Numeric Features (term_in_months, loan_amount): Scaled using StandardScaler.

Categorical Features (activity, sector, country): Encoded using OneHotEncoder (with handle_unknown='ignore').

Regressor: A RandomForestRegressor with 100 trees was chosen as the prediction model.

# Create the model pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])

# Train the model
model_pipeline.fit(X_train, y_train)
Model Evaluation and Results
The trained pipeline's performance was measured on the unseen test data using common regression metrics: Root Mean Squared Error (RMSE) and R-Squared
  (coefficient of determination).

📊 Performance Metrics
Metric	Model Value	Interpretation
Root Mean Squared Error (RMSE)	414.85	On average, the model's predictions for funded_amount are off by approximately $414.85.
R-squared (R2) 0.88	The model explains 88% of the variance in the target variable, funded_amount.

![model_results](images/model_results.png)

📉 Baseline Comparison
To ensure the model has learning value, its performance was compared against a simple DummyRegressor (which always predicts the mean of the training target).

![model_vs_baseline](images/model_vs_baseline.png)


The significantly lower RMSE and high positive R-Squared compared to the baseline demonstrate that the Random Forest Regressor model is highly effective at predicting the funded amount based on the provided loan features.

 Conclusion
 
This project successfully developed an ensemble machine learning model, a Random Forest Regressor, to predict the funded_amount for loans posted on the Kiva platform. 

By leveraging key loan attributes such as the requested amount, geographic location, and purpose, the model achieved strong predictive performance. The significant reduction in RMSE compared to the baseline demonstrate that the model effectively captures the underlying factors influencing loan funding success.

Key Insights and ImpactDominant Predictor: Feature importance analysis revealed that the loan_amount (the amount requested by the borrower) is the overwhelming primary driver of the final funded amount, accounting for over $86\%$ of the model's predictive power.

Marginal Factors: Features like country, sector, and activity provide the crucial marginal predictive lift, indicating that country-specific trends and the purpose of the loan are important secondary factors for lenders.

Model Performance-Business Value: This model provides a robust tool that could be used by Kiva or microfinance institutions to set more accurate funding expectations, predict potential funding gaps, and optimize loan portfolio management.


