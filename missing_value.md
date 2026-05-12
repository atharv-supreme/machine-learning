# Handling Missing Data in Machine Learning

# Table of Contents

1. Introduction
2. Why Missing Data Happens
3. Types of Missing Data
4. Problems Caused by Missing Data
5. Detecting Missing Values
6. Removing Missing Data
7. Mean Imputation
8. Median Imputation
9. Mode Imputation
10. Forward Fill
11. Backward Fill
12. Interpolation
13. Important Interview Questions

---

# 1. Introduction

Missing data means some values are absent in the dataset.

Missing values are usually represented as:

- NaN
- NULL
- None
- Blank values

Example:

| Age | Salary |
|------|------|
| 25 | 50000 |
| 30 | NaN |
| NaN | 70000 |

Machine learning algorithms usually cannot work properly with missing values.

So before training the model, we must handle missing data carefully.

---

# 2. Why Missing Data Happens

Missing data can happen because of many reasons.

## Common Reasons

### 1. User did not enter data

Example:
User skipped phone number field.

### 2. Sensor failure

Example:
Temperature sensor stopped working.

### 3. Data corruption

Example:
File got corrupted while transferring.

### 4. Database merge issue

Example:
Two datasets merged incorrectly.

### 5. Data unavailable

Example:
Customer salary information not collected.

---

# 3. Types of Missing Data

Understanding missing data type is very important.

---

# A. MCAR (Missing Completely At Random)

Missing values occur randomly.

There is NO relationship between missing data and other features.

Example:

A survey form accidentally got deleted.

## Characteristics

- random missing values
- least dangerous
- easier to handle

---

# B. MAR (Missing At Random)

Missing values depend on another feature.

Example:

Older people may skip salary field more often.

Salary is missing because of age.

## Characteristics

- depends on another variable
- common in real-world datasets

---

# C. MNAR (Missing Not At Random)

Missing depends on the missing value itself.

Example:

Rich people may hide salary.

Here salary is missing because salary is high.

## Characteristics

- hardest to handle
- may introduce bias

---

# 4. Problems Caused by Missing Data

Missing data can create many issues.

## A. Reduced Accuracy

Model learns incorrect patterns.

## B. Biased Results

Dataset may become unbalanced.

## C. Training Failure

Some ML algorithms cannot handle NaN values.

Example:

- Linear Regression
- Logistic Regression
- SVM

## D. Data Loss

Removing rows can reduce dataset size.

---

# 5. Detecting Missing Values

Before handling missing values, we first detect them.

---

# A. Check Missing Values

## Python Code

```python
import pandas as pd

data = {
    'Age': [20, 25, None, 30],
    'Salary': [50000, None, 60000, 70000]
}

df = pd.DataFrame(data)

print(df.isnull())
```

## Output

```python
     Age  Salary
0  False   False
1  False    True
2   True   False
3  False   False
```

True means missing value exists.

---

# B. Count Missing Values

```python
print(df.isnull().sum())
```

## Output

```python
Age       1
Salary    1
```

---

# C. Percentage of Missing Values

```python
print(df.isnull().mean() * 100)
```

---

# 6. Removing Missing Data

One simple approach is deleting missing values.

---

# A. Remove Rows

Used when only few rows contain missing values.

## Example

| Age | Salary |
|------|------|
| 20 | 50000 |
| NaN | 60000 |

Remove second row.

---

## Python Code

```python
df.dropna()
```

---

## Full Example

```python
import pandas as pd

data = {
    'Age': [20, None, 30],
    'Salary': [50000, 60000, 70000]
}

df = pd.DataFrame(data)

new_df = df.dropna()

print(new_df)
```

---

## Advantages

- simple
- fast
- easy implementation

---

## Disadvantages

- data loss
- bad for small datasets
- important information may disappear

---

# B. Remove Columns

If entire column has too many missing values.

Example:
90% values missing.

---

## Python Code

```python
df.drop(columns=['Salary'])
```

---

## Example

```python
import pandas as pd

data = {
    'Age': [20, 25, 30],
    'Salary': [None, None, None]
}

df = pd.DataFrame(data)

df = df.drop(columns=['Salary'])

print(df)
```

---

## Advantages

- removes useless columns
- simplifies dataset

---

## Disadvantages

- important feature may be lost

---

# 7. Mean Imputation

Replace missing numeric values using average.

---

# Formula

Mean:

\[
\text{Mean} = \frac{\text{Sum of values}}{\text{Total values}}
\]

Example:

20, 25, 35

Mean:

\[
\frac{20 + 25 + 35}{3} = 26.67
\]

Replace missing value with 26.67.

---

# Why Use Mean?

Assumes missing value is close to average.

---

# Python Code

```python
df['Age'].fillna(df['Age'].mean(), inplace=True)
```

---

# Complete Example

```python
import pandas as pd

data = {
    'Age': [20, 25, None, 35]
}

df = pd.DataFrame(data)

mean_value = df['Age'].mean()

df['Age'].fillna(mean_value, inplace=True)

print(df)
```

---

# Output

```python
    Age
0  20.0
1  25.0
2  26.67
3  35.0
```

---

# Advantages

- simple
- fast
- keeps dataset size same

---

# Disadvantages

- affected by outliers
- reduces variance
- may reduce model performance

---

# 8. Median Imputation

Replace missing values using median.

Median means middle value after sorting.

---

# Example

Data:

20, 25, 30, 1000

Mean becomes very high because of outlier.

Median remains stable.

Sorted:

20, 25, 30, 1000

Median:

\[
\frac{25 + 30}{2} = 27.5
\]

---

# Why Median is Better for Outliers

Outliers heavily affect mean.

Median is more stable.

---

# Python Code

```python
df['Age'].fillna(df['Age'].median(), inplace=True)
```

---

# Complete Example

```python
import pandas as pd

data = {
    'Age': [20, 25, None, 1000]
}

df = pd.DataFrame(data)

median_value = df['Age'].median()

df['Age'].fillna(median_value, inplace=True)

print(df)
```

---

# Advantages

- robust to outliers
- good for skewed data

---

# Disadvantages

- may not represent actual distribution perfectly

---

# 9. Mode Imputation

Used for categorical data.

Mode = most frequent value.

---

# Example

| Color |
|------|
| Red |
| Blue |
| Red |
| NaN |

Mode = Red

Replace NaN with Red.

---

# Python Code

```python
df['Color'].fillna(df['Color'].mode()[0], inplace=True)
```

---

# Complete Example

```python
import pandas as pd

data = {
    'Color': ['Red', 'Blue', 'Red', None]
}

df = pd.DataFrame(data)

mode_value = df['Color'].mode()[0]

df['Color'].fillna(mode_value, inplace=True)

print(df)
```

---

# Advantages

- good for categorical features
- easy to implement

---

# Disadvantages

- may introduce bias if one category dominates

---

# 10. Forward Fill

Replace missing value using previous value.

Mostly used in time-series data.

---

# Example

| Day | Temp |
|------|------|
| 1 | 30 |
| 2 | NaN |
| 3 | 35 |

Replace Day 2 with 30.

---

# Python Code

```python
df.fillna(method='ffill')
```

---

# Complete Example

```python
import pandas as pd

data = {
    'Temp': [30, None, 35]
}

df = pd.DataFrame(data)

df = df.fillna(method='ffill')

print(df)
```

---

# Advantages

- useful in time-series
- preserves trend

---

# Disadvantages

- may propagate wrong value

---

# 11. Backward Fill

Replace missing value using next value.

---

# Example

| Day | Temp |
|------|------|
| 1 | 30 |
| 2 | NaN |
| 3 | 35 |

Replace Day 2 with 35.

---

# Python Code

```python
df.fillna(method='bfill')
```

---

# Complete Example

```python
import pandas as pd

data = {
    'Temp': [30, None, 35]
}

df = pd.DataFrame(data)

df = df.fillna(method='bfill')

print(df)
```

---

# Advantages

- useful when future value more reliable

---

# Disadvantages

- may introduce future information leakage

---

# 12. Interpolation

Interpolation estimates missing values between nearby points.

Mostly used in:

- time series
- sensor data
- scientific data

---

# Example

| x | y |
|------|------|
| 1 | 10 |
| 2 | NaN |
| 3 | 30 |

Missing value becomes 20.

---

# Python Code

```python
df.interpolate()
```

---

# Complete Example

```python
import pandas as pd

data = {
    'Value': [10, None, 30]
}

df = pd.DataFrame(data)

df = df.interpolate()

print(df)
```

---

# Advantages

- maintains smooth trend
- better for continuous data

---

# Disadvantages

- not suitable for categorical data

---

# 13. Important Interview Questions

---

# Q1. Why handling missing data is important?

Answer:

Machine learning models usually cannot handle missing values directly.
Missing data can reduce accuracy and introduce bias.

---

# Q2. Difference between mean and median imputation?

| Mean | Median |
|------|------|
| affected by outliers | robust to outliers |
| good for normal data | good for skewed data |

---

# Q3. Which imputation method is best for categorical data?

Mode imputation.

---

# Q4. Which methods are commonly used for time-series data?

- Forward fill
- Backward fill
- Interpolation

---

# Q5. What happens if missing values are ignored?

- training failure
- wrong predictions
- lower accuracy

---

# End of Part 1
# Part 2 — Advanced Missing Data Handling in Machine Learning

# Table of Contents

1. KNN Imputation
2. Regression Imputation
3. Using Constant Values
4. Iterative Imputation
5. Multivariate Imputation
6. Missing Indicator Variables
7. Choosing the Right Method
8. Missing Data in Real Projects
9. Missing Data Pipelines
10. Scikit-learn Imputers
11. Algorithms That Handle Missing Values
12. Best Practices
13. End-to-End Project Example
14. Interview Questions and Answers

---

# 1. KNN Imputation

KNN means:

K-Nearest Neighbors.

This method finds similar rows and uses them to estimate missing values.

---

# Idea Behind KNN Imputation

Suppose we have:

| Height | Weight |
|------|------|
| 170 | 65 |
| 172 | NaN |
| 171 | 66 |

For missing weight of 172 height:

Algorithm finds nearest rows:

- 170 → 65
- 171 → 66

Average:

\[
\frac{65 + 66}{2} = 65.5
\]

Missing value becomes 65.5.

---

# How KNN Works

Step-by-step:

1. Find rows similar to missing row
2. Choose K nearest rows
3. Compute average
4. Fill missing value

---

# Python Code

```python
from sklearn.impute import KNNImputer
```

---

# Complete Example

```python
import pandas as pd
from sklearn.impute import KNNImputer

data = {
    'Height': [170, 172, 171],
    'Weight': [65, None, 66]
}

df = pd.DataFrame(data)

imputer = KNNImputer(n_neighbors=2)

new_data = imputer.fit_transform(df)

print(new_data)
```

---

# Output

```python
[[170.   65. ]
 [172.   65.5]
 [171.   66. ]]
```

---

# Advantages

- more intelligent than mean
- preserves relationships between features

---

# Disadvantages

- computationally expensive
- slow for large datasets
- sensitive to scaling

---

# Interview Point

KNN imputation works better when similar data points exist.

---

# 2. Regression Imputation

Regression imputation predicts missing values using another ML model.

---

# Idea

Suppose salary is missing.

We predict salary using:

- age
- education
- experience

A regression model learns relationships and predicts missing value.

---

# Example

| Age | Experience | Salary |
|------|------|------|
| 25 | 2 | 30000 |
| 30 | 5 | 50000 |
| 35 | 7 | NaN |

Model predicts missing salary.

---

# Steps

1. Separate rows without missing values
2. Train regression model
3. Predict missing values
4. Fill dataset

---

# Python Example

```python
import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Age': [25, 30, 35],
    'Experience': [2, 5, 7],
    'Salary': [30000, 50000, None]
}

df = pd.DataFrame(data)

train_df = df[df['Salary'].notnull()]
test_df = df[df['Salary'].isnull()]

X_train = train_df[['Age', 'Experience']]
y_train = train_df['Salary']

model = LinearRegression()

model.fit(X_train, y_train)

predicted_salary = model.predict(test_df[['Age', 'Experience']])

df.loc[df['Salary'].isnull(), 'Salary'] = predicted_salary

print(df)
```

---

# Advantages

- more accurate
- preserves feature relationships

---

# Disadvantages

- complex
- may overfit
- slower

---

# 3. Using Constant Values

Sometimes missing values are replaced using constants.

Examples:

```python
0
-1
"Unknown"
```

---

# Example

| City |
|------|
| Pune |
| NaN |
| Mumbai |

Replace NaN with "Unknown".

---

# Python Code

```python
df['City'].fillna('Unknown', inplace=True)
```

---

# Advantages

- simple
- useful for categorical features

---

# Disadvantages

- may introduce artificial category

---

# 4. Iterative Imputation

Iterative imputation predicts missing values multiple times.

Also called:

MICE

(Multiple Imputation by Chained Equations)

---

# Idea

Instead of filling once:

- predict missing values
- update predictions repeatedly

Improves accuracy.

---

# Example

Suppose:

- Age missing
- Salary missing

Algorithm predicts:

- Age using salary
- Salary using age

Repeated iteratively.

---

# Python Example

```python
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
```

---

# Complete Example

```python
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

data = {
    'Age': [20, 25, None, 30],
    'Salary': [50000, None, 60000, 70000]
}

df = pd.DataFrame(data)

imputer = IterativeImputer()

new_data = imputer.fit_transform(df)

print(new_data)
```

---

# Advantages

- highly accurate
- preserves relationships

---

# Disadvantages

- slow
- computationally expensive

---

# 5. Multivariate Imputation

Uses multiple features together for prediction.

Unlike mean imputation:

- considers relationships
- uses entire dataset

Methods include:

- KNN
- Iterative imputation
- Regression imputation

---

# Why Better?

Real-world features are related.

Example:

- salary depends on age
- experience depends on education

Using relationships improves predictions.

---

# 6. Missing Indicator Variables

Sometimes missing itself contains useful information.

We create new feature:

```python
Is_Missing
```

---

# Example

| Salary | Salary_Missing |
|------|------|
| 50000 | 0 |
| NaN | 1 |

---

# Why Useful?

Sometimes missing value itself is meaningful.

Example:

People not disclosing salary may belong to specific category.

---

# Python Code

```python
df['Salary_Missing'] = df['Salary'].isnull().astype(int)
```

---

# Advantages

- preserves missing information
- improves some models

---

# 7. Choosing the Right Method

Choosing method depends on:

- dataset size
- percentage missing
- feature type
- data distribution

---

# Selection Table

| Situation | Best Method |
|------|------|
| Few missing rows | Remove rows |
| Too many missing values | Remove column |
| Normal numeric data | Mean |
| Skewed numeric data | Median |
| Categorical data | Mode |
| Time-series data | Forward fill |
| Continuous trend data | Interpolation |
| Complex patterns | KNN |
| High accuracy needed | Iterative imputation |

---

# 8. Missing Data in Real Projects

Real-world datasets often contain many missing values.

---

# Common Workflow

## Step 1

Check missing percentage.

```python
df.isnull().mean() * 100
```

---

## Step 2

Visualize missing values.

Libraries:

- missingno
- seaborn

---

## Step 3

Choose imputation strategy.

---

## Step 4

Apply preprocessing pipeline.

---

## Step 5

Train model.

---

# 9. Missing Data Pipelines

In production ML systems, preprocessing pipelines are used.

Pipeline ensures:

- same preprocessing during training
- same preprocessing during testing

---

# Example

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('model', LogisticRegression())
])
```

---

# Why Pipelines Important

Without pipelines:

- train-test mismatch occurs
- preprocessing errors happen

---

# 10. Scikit-learn Imputers

Scikit-learn provides multiple imputers.

---

# A. SimpleImputer

For:

- mean
- median
- mode
- constant

---

# Example

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='mean')
```

---

# B. KNNImputer

For nearest-neighbor imputation.

```python
from sklearn.impute import KNNImputer
```

---

# C. IterativeImputer

For advanced iterative prediction.

```python
from sklearn.impute import IterativeImputer
```

---

# 11. Algorithms That Handle Missing Values

Some ML algorithms can internally handle missing data.

---

# Examples

## A. XGBoost

Can automatically learn handling of missing values.

---

## B. LightGBM

Efficient handling of missing values.

---

## C. CatBoost

Works very well with categorical and missing data.

---

# Important Interview Point

Tree-based algorithms handle missing values better than linear models.

---

# 12. Best Practices

---

# A. Understand Why Data is Missing

Do not blindly fill missing values.

---

# B. Use Median for Skewed Data

Median handles outliers better.

---

# C. Use Pipelines

Avoid preprocessing mismatch.

---

# D. Avoid Data Leakage

Never use test data while imputing training data.

Wrong:

```python
imputer.fit(full_dataset)
```

Correct:

```python
imputer.fit(train_data)
```

---

# E. Create Missing Indicators

Sometimes missing itself is important.

---

# F. Validate Different Methods

Try:

- mean
- median
- KNN

Compare model accuracy.

---

# 13. End-to-End Project Example

---

# Problem

Dataset contains missing values.

Goal:

Train ML model safely.

---

# Complete Code

```python
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Dataset
data = {
    'Age': [20, 25, None, 35, 40],
    'Salary': [30000, 40000, 50000, None, 70000],
    'Purchased': [0, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

X = df[['Age', 'Salary']]
y = df['Purchased']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Pipeline
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression())
])

# Train
pipeline.fit(X_train, y_train)

# Accuracy
score = pipeline.score(X_test, y_test)

print("Accuracy:", score)
```

---

# 14. Interview Questions and Answers

---

# Q1. Why do ML models fail with missing values?

Most algorithms expect complete numerical input.

NaN values break mathematical computations.

---

# Q2. Why is median preferred over mean sometimes?

Median is resistant to outliers.

---

# Q3. What is data leakage in imputation?

Using test data information during preprocessing.

This gives unrealistic performance.

---

# Q4. Difference between univariate and multivariate imputation?

| Univariate | Multivariate |
|------|------|
| uses one feature | uses multiple features |
| simpler | more accurate |

---

# Q5. Which imputation method is most accurate?

Usually:

- KNN
- Iterative imputation
- Regression imputation

But depends on dataset.

---

# Q6. Which models handle missing values naturally?

- XGBoost
- LightGBM
- CatBoost

---

# Q7. Why are pipelines important?

They ensure consistent preprocessing.

---

# Q8. What is the disadvantage of removing rows?

Loss of valuable information.

---

# Q9. What is over-imputation?

Filling missing values incorrectly and changing original distribution.

---

# Q10. Can missing values themselves be useful?

Yes.

Sometimes missingness carries information.

---

# Final Summary

| Method | Best Use Case |
|------|------|
| Remove Rows | Few missing values |
| Remove Columns | Too many missing values |
| Mean | Normal numeric data |
| Median | Skewed numeric data |
| Mode | Categorical data |
| Forward Fill | Time series |
| Interpolation | Continuous trends |
| KNN | Similarity-based filling |
| Regression | Prediction-based filling |
| Iterative | High-quality imputation |

---

# End of Part 2
