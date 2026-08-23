# House Price Prediction using Linear Regression

This project was completed as part of **Week 3** of my Machine Learning learning journey. The objective was to build an end-to-end regression model that predicts house prices while understanding every stage of the machine learning pipeline—from exploring raw data to evaluating model performance.

## Project Structure

```text
week3/
└── house-price-prediction/
    ├── data/
    │   └── modified_data.csv
    ├── notebooks/
    │   └── house_price_prediction.ipynb
    ├── README.md
    └── .gitignore
```

* **data/** contains the cleaned housing dataset used for training.
* **notebooks/** contains the complete Jupyter Notebook with EDA, preprocessing, model training, and evaluation.
* **README.md** explains the complete workflow and findings.
* **.gitignore** prevents unnecessary Jupyter checkpoint files from being committed.

## Problem Statement

House prices depend on multiple factors such as living area, lot size, number of bedrooms, bathrooms, floors, location, and other property features.

Instead of estimating prices manually, the goal is to train a **Linear Regression** model that learns these relationships and predicts house prices for unseen houses.

## Dataset

The project uses **`modified_data.csv`**, which contains both numerical and categorical information about houses.

Some important features include:

| Feature     | Purpose                 |
| ----------- | ----------------------- |
| price       | Target variable         |
| sqft_living | Living area             |
| sqft_lot    | Lot size                |
| bedrooms    | Number of bedrooms      |
| bathrooms   | Number of bathrooms     |
| floors      | Number of floors        |
| waterfront  | Waterfront availability |
| view        | Quality of view         |
| condition   | Property condition      |
| grade       | Construction quality    |
| city        | House location          |
| statezip    | Zip code                |
| date        | Sale date               |

The target variable is **`price`**, while the remaining columns are used as input features.

## What I Implemented

The notebook follows a complete machine learning workflow rather than directly training a model.

### Step 1 — Importing Libraries

The project starts by importing the required libraries:

* **Pandas** for data handling
* **NumPy** for numerical operations
* **Matplotlib** for visualization
* **Seaborn** for statistical plots
* **Scikit-learn** for preprocessing, model training, and evaluation

These libraries form the foundation of the entire workflow.

### Step 2 — Loading the Dataset

The dataset is loaded into a Pandas DataFrame using `read_csv()`.

After loading, I explored:

* dataset shape
* available columns
* basic statistics
* data types

This helped me understand what kind of data I was working with before building the model.

### Step 3 — Understanding the Data

Before preprocessing, I examined the dataset using:

* `describe()`
* `info()`
* `columns.tolist()`

This revealed:

* numerical columns
* categorical columns
* feature distributions
* overall dataset structure

Understanding the dataset early helps avoid mistakes during preprocessing.

### Step 4 — Detecting Outliers

Instead of blindly training the model, I first checked for outliers in the **price** column.

I used the **Interquartile Range (IQR)** method.

The process was:

1. Calculate Q1.
2. Calculate Q3.
3. Compute IQR.
4. Determine lower and upper bounds.
5. Identify houses whose prices fall outside the acceptable range.

This helped detect unusually expensive or unusually cheap properties.

### Step 5 — Exploratory Data Analysis (EDA)

The notebook contains multiple visualizations to understand the dataset.

#### Price Distribution

A histogram with KDE was created.

Purpose:

* understand whether prices are normally distributed
* observe skewness
* identify expensive houses

#### Price Boxplot

A boxplot highlights:

* median price
* spread
* outliers

This confirms the presence of extreme price values.

#### Correlation Heatmap

A heatmap was created using only numerical features.

Purpose:

* identify highly correlated variables
* understand which features influence price more strongly

#### Mean Comparison

A horizontal bar chart compares feature averages.

This makes it easier to understand the scale of different numerical variables.

### Step 6 — Feature Engineering

The `date` column was converted into a proper datetime format.

From this column I extracted:

* year
* month

Instead of treating the date as plain text, the model now receives meaningful numerical information.

### Step 7 — Handling Categorical Variables

Machine learning models require numerical input.

I converted categorical columns into numerical form using **One-Hot Encoding**.

Initially I encoded:

* street
* city
* statezip

Later, I removed the `street` column because it contains very high-cardinality values that are not useful for a simple Linear Regression model.

Using `drop_first=True` avoids unnecessary duplicate dummy variables.

### Step 8 — Data Quality Checks

Before training, I verified that the dataset was clean.

I checked:

* missing values
* duplicate rows
* unique values in location columns

These validation steps help ensure reliable model training.

### Step 9 — City-Level Analysis

Instead of jumping directly to modeling, I explored how prices vary across cities.

I grouped houses by city and calculated:

* house count
* average price

Then I visualized average city prices.

This revealed that location plays an important role in pricing.

### Step 10 — Preparing Features

Before training, I separated:

* **X** → input features
* **y** → target (`price`)

This creates the dataset required by Scikit-learn.

### Step 11 — Train-Test Split

The cleaned dataset was divided into:

* training data
* testing data

Using separate test data ensures the model is evaluated on unseen examples instead of memorizing the training dataset.

### Step 12 — Training the Model

I trained a **Linear Regression** model.

During `fit()` the algorithm learns coefficients for every feature.

The model attempts to minimize prediction error by finding the best-fitting relationship between the features and house price.

### Step 13 — Making Predictions

After training, I generated predictions for the test dataset.

The notebook prints sample predicted prices so they can be compared with real values.

### Step 14 — Model Evaluation

The notebook evaluates performance using multiple regression metrics.

Metrics include:

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* R² Score

Using multiple metrics provides a better understanding of model quality.

### Step 15 — Error Analysis

Instead of stopping after numerical scores, I analyzed model errors.

#### Residual Plot

Residuals help reveal whether prediction errors follow a consistent pattern.

#### Residual Distribution

A histogram of residuals helps determine whether errors are centered around zero.

#### Actual vs Predicted Plot

This visualization compares real prices against predicted prices.

A better model produces points closer to the diagonal line.

#### Prediction Table

The notebook also displays a table comparing actual and predicted values for easier inspection.

## Key Findings

From the analysis, several important observations emerged.

* House prices contain noticeable outliers.
* Living area and other numerical features show meaningful relationships with price.
* Location significantly affects pricing.
* Feature engineering improves model usability.
* The model captures the overall pricing trend reasonably well.

## Model Performance

The notebook evaluates the model using standard regression metrics instead of relying on a single score.

Overall observations:

* Predictions generally follow the real price trend.
* Most houses are predicted reasonably well.
* Larger errors appear mainly for extremely expensive houses, which is expected with a simple linear model.

The residual analysis suggests that while Linear Regression performs well for many cases, some complex pricing patterns remain difficult to capture.

## Challenges Faced

During this project I worked through several practical challenges.

* Handling categorical variables before training.
* Managing high-cardinality features like street names.
* Detecting price outliers.
* Converting date information into useful numerical features.
* Evaluating whether prediction errors followed a meaningful pattern.

These steps made the workflow closer to a real-world machine learning project.

## What I Learned

Through this project I gained hands-on experience with:

* Pandas DataFrames
* Data inspection
* Outlier detection using IQR
* Exploratory Data Analysis
* Correlation analysis
* Feature engineering
* One-Hot Encoding
* Train-Test Split
* Linear Regression
* Model evaluation
* Residual analysis

## Future Improvements

This project can be further improved by experimenting with:

* Ridge Regression
* Lasso Regression
* Random Forest Regressor
* XGBoost
* Better feature engineering
* Cross-validation
* Hyperparameter tuning

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

## Conclusion

This project demonstrates a complete end-to-end machine learning workflow for predicting house prices using Linear Regression.

Rather than simply training a model, I explored the dataset, cleaned the data, engineered useful features, analyzed relationships through visualizations, trained a regression model, and evaluated its predictions using multiple performance metrics. The project helped build a strong practical understanding of supervised learning and established a foundation for more advanced regression techniques.
