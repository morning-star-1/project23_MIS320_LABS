# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #IS 320 Lab 8: Numeric Prediction--Regression Methods
#
# ---

# %% [markdown]
# In order for a health insurance company to make money, it needs to collect more
# in yearly premiums than it spends on medical care to its beneficiaries. As a result, insurers invest a great deal of time and money in developing models that accurately forecast medical expenses for the insured population.<br>
# <br>
# Medical expenses are difficult to estimate because the most costly conditions are rare and seemingly random. Still, some conditions are more prevalent for certain segments of the population. For instance, lung cancer is more likely among smokers than non-smokers, and heart disease may be more likely among the obese.<br>
# <br>
# The goal of this analysis is to use patient data to estimate the average medical
# care expenses for such population segments. These estimates can be used to create actuarial tables that set the price of yearly premiums higher or lower,
# depending on the expected treatment costs.<br>
# <br>
# The insurance data set has 1338 observations of 7 variables.
# <br>
# We will use this file to predict the medical expenses.
# <br>
# <br>
# VARIABLE DESCRIPTIONS:<br>
# age:	      age in years<br>
# sex:	      gender<br>
# bmi:	      body mass index<br>
# children:	how many children do they have?<br>
# smoker:	  do they smoke?<br>
# region:	  geographic region<br>
# expenses:	yearly medical expenses<br>
# <br>
# Target variable: **expenses**

# %% [markdown]
# ### 1.Upload and clean data

# %%
# Mounting Google Drive


# %%
# Import libraries
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from matplotlib import pyplot as plt
from sklearn import tree

# 'pandas' for data manipulation and analysis (such as using Series and DataFrames)
# 'seaborn' for creating visualizations (such as Heatmaps, Pairplots, Distribution plots, Categorical Plots, etc.)
# 'sklearn' (Scikit-learn) machine learning library with tools for data mining, analysis, modeling, classifcation, etc.
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# 'matplotlib' creating visualizations (2D plots), 'pyplot' creates plots and visualizations

# '.model_selection' is used for splitting data (into training and testing sets, cross-validating, tuning, etc.)
# '.model_selection helps test the performance of the models
# '.tree' Decision Tree Algorithm
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually
# '.metrics' used to evaluate performance of models

# train_test_split -> Splits data into two subsets (training and testing data)
# DecisionTreeRegressor -> Fits a decision tree model for regression tasks to predict numerical values (continous output - vary infinitely within range) rather than categories or classes
# mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values (using the largest errors for calculation); sensitive to outliers; squared units
# mean_absolute_error -> caculates the average of the absolute differences between the predicted values and the actual target values  (errors are not squared, so all errors are treated lineraly/equally); same units as target variable
# tree -> decision tree algorithms for both classification and regression tasks

# import -> import enitre modules/packages
# from ... import -> import specific functions, classes, variables, etc. (good to use in case of a naming conflict)

# https://scikit-learn.org/

# %%
# Read data
insurance = pd.read_csv("data/insurance.csv")
insurance

# csv -> Comma-separated values

# target variable: expenses

# %%
# Show the head rows of a data frame
insurance.head()

# () Method/Function
# .head() function shows a default of the first five rows in a DataFrame or Series

# %%
# Examine variable type
insurance.dtypes

# .dtypes checks for data type (floats, strings, integers, etc.)

# It would be useful to differentiate between categorical and numerical data
# (ex: sex is a category but it currently listed as an object in Python)

# %%
# Change categorical variables to "category"
insurance['sex'] = insurance['sex'].astype('category')
insurance['smoker'] = insurance['smoker'].astype('category')
insurance['region'] = insurance['region'].astype('category')

# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# astype() method converts the data type into a specific type (float,int,str, etc.)

# %%
# Examine variable type
insurance.dtypes

# .dtypes checks for data type (floats, strings, integers, etc.)

# It would be useful to differentiate between categorical and numerical data
# (ex: sex is a category which is what we wanted in Python)

# %% [markdown]
# ### 2.Partition the data set for regression model

# %%
# Create dummy variables
insurance_d = pd.get_dummies(insurance, columns=['sex','smoker','region'], drop_first=True, dtype = int)
insurance_d

# All predictors are numbers

# 'pd' as pandas
# .get_dummies() function turns categorical data in binary columns (1s & 0s) variables
# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# .dtypes checks for data type (floats, strings, integers, etc.)
# drop_first function drops the first category to reduce redundancy (we do not want to count a value twice)
# dtype functions converts a column to the int data type (0 and 1)
# columns= specifies the column you want to apply a function to

# *** dummy variables (indicator variables or one-hot encoded variables) are only for categorical data *** (because we need to convert the categories to numerical data)
# *** DO NOT INCLUDE TARGET VARIABLE FOR THE DUMMY VARIABLES, IT IS ONLY FOR PREDICTORS ***
# Everything should be numbers at this point for Regression Model
# Target variable: "expenses"

# %%
# Partition the data
target = insurance_d['expenses']
predictors = insurance_d.drop(['expenses'],axis=1) # Remaining Variables in the data set but Target Variable

predictors_train, predictors_test, target_train, target_test = train_test_split(predictors, target, test_size=0.3, random_state=0)
print(predictors_train.shape, predictors_test.shape, target_train.shape, target_test.shape)

# .drop function removes rows or columns (0-row or 1-column)
# .columns returns column names (to set/access/reference)
# brackets are used to access the columns in our dataframe.
# () Method/Function
# axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
# axis = 1 along the columns, across the horizontal axis, applied to each row

# train_test_split -> Splits data into two subsets (training and testing data)
# test_size= the proportion (%) used for testing (float: 0 to 1), ex: 20% testing, 80% training
# random_state= a seed function (will reproduce the same results if you specify a number)

# .shape -> the number of rows and cols

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# We want to use 'predictors' because they are our Indepedent Variables to predict the target variable

# Then define Training vs Testing Data Set
# 30% Testing, 70% Training data
# 4 DataFrames

# (936, 8) (936,) Training
# (402, 8) (402,) Testing

# 936 and 402 Data Records
# 936 Medical Expenses for Training
# 402 Medical Expenses for Testing

# predictors = insurance_d.drop(['expenses'], axis=1)

# Purpose of code is to drop the first column (the target variable in this case), so the remaining columns will become the predictors
# Then define Training vs Testing Data Set

# %%
# Examine the distribution of target variable for training data set
snsplot = sns.histplot(data = target_train)
snsplot.set_title("Histogram of expenses variable in the training dataset")

# (936,) 936 elements (rows, data points, or values) (comma specifies 1-dimensional object (such as a column or target variable))
# (936, 1) would indicate a 2D array or DataFrame with 936 rows and 1 column
# It divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# count = absolute frequency, percent = relative frequency, "frequency of obervations"
# summary: a histogram shows the shape, spread, outliers, and frequency of data
# bin = interval/range of data points that are counted and displayed

# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# In this histogram most patients have expenses less than $20,000, right-skewed

# %%
# Examine the distribution of target variable for testing data set
snsplot = sns.histplot(data = target_test)
snsplot.set_title("Histogram of expenses variable in the testing dataset")

# (402,) 402 elements (rows, data points, or values) (comma specifies 1-dimensional object (such as a column or target variable))
# (402, 1) would indicate a 2D array or DataFrame with 936 rows and 1 column
# It divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# count = absolute frequency, percent = relative frequency, "frequency of obervations"
# summary: a histogram shows the shape, spread, outliers, and frequency of data
# bin = interval/range of data points that are counted and displayed

# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# In this histogram most patients have expenses less than $20,000, right-skewed
# expect to see similar data distributions for the training and testing data

# %% [markdown]
# ## 3.Simple linear regression (one-predictor model)

# %%
# Build a simple linear regression model with only bmi as the predictor
X = sm.add_constant(predictors_train[['bmi']]) # Independent Variable (Predictor, Feature, Explanatory Variable, Input Variable, Regressor, Factor, etc. ); it is also a Random Variable (because it varies from sample to sample)
model1 = sm.OLS(target_train, X).fit() # y= a + bx

# (936, 8) (402, 8) (936,) (402,) We currently have eight columns, but we only want one
# In predictors_train[['bmi']] we have 936 rows, 1 column
# model expects a DataFrame, so use double-brackets!
# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has_constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# OLS (Ordinary Least Squares) Estimation Function to estimate the a & b and to minimize the toal error in the training dataset
# y= a + bx
# Y = "target_train"
# X = "ax+bx"

# .OLS creates a linear regression model using the least squares method between the independent variables (predictors) and dependent variable (target)
# general format for .OLS (target, predictors)
# .fit() estimates the regression coefficients (parameters) based on the data (calculates the line of best fit that minimizes the SSE)

# %%
# Show model summary
print(model1.summary())

# .summary() function displays a detailed report of the regression results, including statistics (such as R^2, p-values, estimated coefficients, etc.)
# () Method/Function

# coef- (magnitude and direction) pos = both increase, neg = one increase and the other decreases, the effect of one-unit change in X on Y, holding all other variables constant
# p > |t| - tests null hypothesis that a coefficient is = 0 (which is non-linear), low p-value reject, high p-value do not reject
# R-Squared- proportion of the variance in the dependent variable (target) that is EXPLAINED by the independent variable (from zero to one)

# Essentially we are asking:
# 1. How strong is the relationship? (coefficient)
# - Intercept is of little value alone because it is impossible to have values of zero for all features

# 2. Is the relationship statistically significant (p-value)
# - Any statistically insignficant predictor values are not needed
# - Dropping predictor values that are statistically insignificant would mean the model will still perform similarly

# 3. How well does the model as a whole fit the data (using R-squared 0% to 100%)
# - It is hard for a model to capture the data with just a straight line, so a high R-squared value would be unusual, indicating overfitting

# 2657.2519 A-Value (y-int)
# 343.8763 B- Value (slope)

# %% [markdown]
# **Q1. How do expenses change when we increase the bmi by 1? <br>**
#
# yi^ = 2657.2519 + 343.8763 * xi
#
# <u> expenses (Y) rose 343.8763 dollars for every 1 unit increase in bmi (X) </u>

# %%
# Make predictions on testing data
prediction_on_test = model1.predict(sm.add_constant(predictors_test[['bmi']])) # Essentially we are saving the prediction results

# (936, 8) (402, 8) (936,) (402,) We currently have eight columns, but we only want one
# In predictors_test[['bmi']] we have 402 rows, 1 column
# model expects a DataFrame, so use double-brackets!
# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: MAE and RMSE
from sklearn.metrics import root_mean_squared_error # Code is outdated, so importing the 'FutureWarning' suggestion
MAE = mean_absolute_error(target_test, prediction_on_test) # Mean Absolute Error (MAE)
# RMSE = mean_squared_error(target_test, prediction_on_test, squared=False) # Root Mean Squared Error (RMSE) when squared = False
RMSE = root_mean_squared_error(target_test, prediction_on_test) # Root Mean Squared Error (RMSE)
print("MAE:", MAE)
print("RMSE:", RMSE)

# In this example, the errors are very large!


# mean_absolute_error -> caculates the average of the absolute differences between the predicted values and the actual target values
 # (errors are not squared, so all errors are treated lineraly/equally); same units as target variable

# mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; squared units

# root_mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; same units as target variable

# general format (actual, predicted)

# squared = True is the "Mean Squared Error (MSE)," which is the average of the squared differences between the actual and predicted values
# squared = False returns the "Root Mean Squared Error (RMSE)," with the square root of MSE.
 # This makes changes the units (from squared units) to the same as the target variable

# FutureWarning: 'squared' is deprecated in version 1.4 and will be removed in 1.6.
 # To calculate the root mean squared error, use the function'root_mean_squared_error'.

# Large MAE and RMSE values indicate that the model's predictions are far from the actual value
# MAE: 9462.431449463491 | On average, the model's predictions are off by $9,462
# RMSE: 12299.253726819521 | 12,299 indicates there are large errors in the model (always greater than or equal to MAE)

# Example: If a medical mask costs $5 and we had an error of 0.05 cents, then that would not be a big deal.
# However, if it off by $10,000 that would be bad (so the values depend on the context)

# Smaller is better!



# %% [markdown]
# ## 4.Multiple linear regression

# %%
# Build a multiple linear regression model with all predictors
X = sm.add_constant(predictors_train) # Uses all the predictors
model2 = sm.OLS(target_train, X).fit() # y= a + bx

# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has_constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# OLS (Ordinary Least Squares) Estimation Function to estimate the a & b and to minimize the toal error in the training dataset
# y= a + bx
# Y = "target_train"
# X = "ax+bx"

# .OLS creates a linear regression model using the least squares method between the independent variables (predictors) and dependent variable (target)
# general format for .OLS (target, predictors)
# .fit() estimates the regression coefficients (parameters) based on the data (calculates the line of best fit that minimizes the SSE)

# %%
# Show model summary
print(model2.summary())

# .summary() function displays a detailed report of the regression results, including statistics (such as R^2, p-values, estimated coefficients, etc.)
# () Method/Function

# coef- (magnitude and direction) pos = both increase, neg = one increase and the other decreases, the effect of one-unit change in X on Y, holding all other variables constant
# p > |t| - tests null hypothesis that a coefficient is = 0 (which is non-linear), low p-value reject, high p-value do not reject
# R-Squared- proportion of the variance in the dependent variable (target) that is EXPLAINED by the independent variable (from zero to one)

# Essentially we are asking:
# 1. How strong is the relationship? (coefficient)
# - Intercept is of little value alone because it is impossible to have values of zero for all features

# 2. Is the relationship statistically significant (p-value)
# - Any statistically insignficant predictor values are not needed such as from "sex_male" and the three "regions"
# - Dropping any statistically insignificant predictor values would mean the model will still perform similarly

# 3. How well does the model as a whole fit the data (using R-squared 0% to 100%)
# - It is hard for a model to capture the data with just a straight line, so a high R-squared value would be unusual, indicating overfitting

# -1.184e+04 A-Value (y-int)
# B- Value (slope): 256.4029. 335.4145, 472.9399, -47.6929, 2.344e+04, -561.3531,-995.5371,-798.8244

# Which variable has the biggest impact on your target variable?
# The answer would be "smoker_yes" aka "2.334e+04" which is "23,340"
# Being a smoker has a large positive impact on the predicted medical expenses, significantly increasing them


# %% [markdown]
# **Q2. How the expenses change when we increase the bmi by 1? <br>**
#
# Expenses = -11836.117831 + 256.402924 *age + 335.414456 *bmi +
#  472.939931 *children- 47.692891 *sexmale +
#  23435.046128 *smokeryes-561.353117 * regionnorthwest -
# 995.537125 * regionsouthest ? 798.824371* regionsouthwest
#
# <u> expenses (Y) rose 335.4145 dollars for every 1 unit increase in bmi (X)* </u>

# %% [markdown]
# **Q3. Do you think bmi is important in predicting expenses? why? <br>**
#
# <u> BMI is important in predicting expenses. After calculating the p-value of "0.000," the results are conclusive that BMI is statistically significant. </u>
#
# P-values less than the significance level (<0.05) are considered statistically significant.

# %%
# Make predictions on testing data
prediction_on_test = model2.predict(sm.add_constant(predictors_test)) # Essentially we are saving the prediction results, Uses all the predictors

# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: MAE and RMSE
from sklearn.metrics import root_mean_squared_error # Code is outdated, so importing the 'FutureWarning' suggestion
MAE = mean_absolute_error(target_test, prediction_on_test) # Mean Absolute Error (MAE)
# RMSE = mean_squared_error(target_test, prediction_on_test, squared=False) # Root Mean Squared Error (RMSE) when squared = False
RMSE = root_mean_squared_error(target_test, prediction_on_test) # Root Mean Squared Error (RMSE)
print("MAE:", MAE)
print("RMSE:", RMSE)

# In this example, the errors are smaller (compared to model1)


# mean_absolute_error -> caculates the average of the absolute differences between the predicted values and the actual target values
 # (errors are not squared, so all errors are treated lineraly/equally); same units as target variable

# mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; squared units

# root_mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; same units as target variable

# general format (actual, predicted)

# squared = True is the "Mean Squared Error (MSE)," which is the average of the squared differences between the actual and predicted values
# squared = False returns the "Root Mean Squared Error (RMSE)," with the square root of MSE.
 # This makes changes the units (from squared units) to the same as the target variable

# FutureWarning: 'squared' is deprecated in version 1.4 and will be removed in 1.6.
 # To calculate the root mean squared error, use the function'root_mean_squared_error'.

# Large MAE and RMSE values indicate that the model's predictions are far from the actual value
# MAE: 4011.380885091087 | On average, the model's predictions are off by $4011
# RMSE: 5773.711137570039 | 5773 indicates there are large errors in the model (always greater than or equal to MAE)

# Example: If a medical mask costs $5 and we had an error of 0.05 cents, then that would not be a big deal.
# However, if it off by $10,000 that would be bad (so the values depend on the context)

# Smaller is better (more accurate)!

# %% [markdown]
# ## 5.Improving Model Performance:  Adding non-linear relationships

# %% [markdown]
# Add a higher-order "age" term

# %%
# Create a copy of insurance data frame
insurance_new = insurance_d.copy()
insurance_new

# insurance_d is the DataFrame we used for the dummy coding when we Partitioned the data
# .copy() returns a new DataFrame that is an independent copy of the original one (so modifying one will not affect the other)

# %%
# Add a higher-order "age" term to the new data frame
insurance_new['age2'] = insurance_new['age'] ** 2
insurance_new

# df['new_column_name'] = data_for_column
# ** Exponentiation Operator
# In this case, age is raised to the power of 'two'
# higher order term is any variable raised greater than the power of one
# higher order term allows the model to better fit non-linear data

# %%
# Partition the data
target = insurance_new['expenses']
predictors = insurance_new.drop(['expenses'],axis=1) # Remaining Variables in the data set but Target Variable

predictors_train, predictors_test, target_train, target_test = train_test_split(predictors, target, test_size=0.3, random_state=0)
print(predictors_train.shape, predictors_test.shape, target_train.shape, target_test.shape)

# .drop function removes rows or columns (0-row or 1-column)
# .columns returns column names (to set/access/reference)
# brackets are used to access the columns in our dataframe.
# () Method/Function
# axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
# axis = 1 along the columns, across the horizontal axis, applied to each row

# train_test_split -> Splits data into two subsets (training and testing data)
# test_size= the proportion (%) used for testing (float: 0 to 1), ex: 20% testing, 80% training
# random_state= a seed function (will reproduce the same results if you specify a number)

# .shape -> the number of rows and cols

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# We want to use 'predictors' because they are our Indepedent Variables to predict the target variable

# Then define Training vs Testing Data Set
# 30% Testing, 70% Training data
# 4 DataFrames

# (936, 9) (936,) Training
# (402, 9) (402,) Testing

# Remember we just added a new column the "age^2"

# 936 and 402 Data Records
# 936 Medical Expenses for Training
# 402 Medical Expenses for Testing

# predictors = insurance_d.drop(['expenses'], axis=1)

# Purpose of code is to drop the first column (the target variable in this case), so the remaining columns will become the predictors
# Then define Training vs Testing Data Set

# %%
# Build a linear regression model with non-linear relationships
X = sm.add_constant(predictors_train) # Uses all the predictors
model3 = sm.OLS(target_train, X).fit() # y= a + bx

# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has_constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# OLS (Ordinary Least Squares) Estimation Function to estimate the a & b and to minimize the toal error in the training dataset
# y= a + bx
# Y = "target_train"
# X = "ax+bx"

# .OLS creates a linear regression model using the least squares method between the independent variables (predictors) and dependent variable (target)
# general format for .OLS (target, predictors)
# .fit() estimates the regression coefficients (parameters) based on the data (calculates the line of best fit that minimizes the SSE)

# %%
# Show model summary
print(model3.summary())

# .summary() function displays a detailed report of the regression results, including statistics (such as R^2, p-values, estimated coefficients, etc.)
# () Method/Function

# coef- (magnitude and direction) pos = both increase, neg = one increase and the other decreases, the effect of one-unit change in X on Y, holding all other variables constant
# p > |t| - tests null hypothesis that a coefficient is = 0 (which is non-linear), low p-value reject, high p-value do not reject
# R-Squared- proportion of the variance in the dependent variable (target) that is EXPLAINED by the independent variable (from zero to one)

# Essentially we are asking:
# 1. How strong is the relationship? (coefficient)
# - Intercept is of little value alone because it is impossible to have values of zero for all features

# 2. Is the relationship statistically significant (p-value)
# - Any statistically insignficant predictor values are not needed such as from "age, sex_male" and the three "regions"
# - Dropping any statistically insignificant predictor values would mean the model will still perform similarly

# 3. How well does the model as a whole fit the data (using R-squared 0% to 100%)
# - It is hard for a model to capture the data with just a straight line, so a high R-squared value would be unusual, indicating overfitting

# -7946.6139 A-Value (y-int)
# B- Value (slope): 27.1445, 333.7887, 591.1836, -70.4223, 2.346e+04, -526.6923,-967.9244, -781.3012, 2.8886

# Which variable has the biggest impact on your target variable?
# The answer would be "smoker_yes" aka "2.346e+04" which is "23,460"
# Being a smoker has a large positive impact on the predicted medical expenses, significantly increasing them

# %%
# Make predictions on testing data
prediction_on_test = model3.predict(sm.add_constant(predictors_test)) # Essentially we are saving the prediction results, Uses all the predictors

# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: MAE and RMSE
from sklearn.metrics import root_mean_squared_error # Code is outdated, so importing the 'FutureWarning' suggestion
MAE = mean_absolute_error(target_test, prediction_on_test) # Mean Absolute Error (MAE)
# RMSE = mean_squared_error(target_test, prediction_on_test, squared=False) # Root Mean Squared Error (RMSE) when squared = False
RMSE = root_mean_squared_error(target_test, prediction_on_test) # Root Mean Squared Error (RMSE)
print("MAE:", MAE)
print("RMSE:", RMSE)

# In this example, the errors are even smaller (compared to model1 & model2)


# mean_absolute_error -> caculates the average of the absolute differences between the predicted values and the actual target values
 # (errors are not squared, so all errors are treated lineraly/equally); same units as target variable

# mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; squared units

# root_mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; same units as target variable

# general format (actual, predicted)

# squared = True is the "Mean Squared Error (MSE)," which is the average of the squared differences between the actual and predicted values
# squared = False returns the "Root Mean Squared Error (RMSE)," with the square root of MSE.
 # This makes changes the units (from squared units) to the same as the target variable

# FutureWarning: 'squared' is deprecated in version 1.4 and will be removed in 1.6.
 # To calculate the root mean squared error, use the function'root_mean_squared_error'.

# Large MAE and RMSE values indicate that the model's predictions are far from the actual value

# MAE: 3953.7602463141957 | On average, the model's predictions are off by $3953
# RMSE: 5707.4485820702475 | 5707 indicates there are large errors in the model (always greater than or equal to MAE)

# Example: If a medical mask costs $5 and we had an error of 0.05 cents, then that would not be a big deal.
# However, if it off by $10,000 that would be bad (so the values depend on the context)

# Smaller is better (more accurate)!

# %% [markdown]
# Add an interaction effect:

# %%
# add an indicator for BMI >= 30
insurance_new.loc[insurance['bmi'] >= 30, 'bmi30'] = 1 # Left Rows, Right Side of comma Column is specified
insurance_new.loc[insurance['bmi'] < 30, 'bmi30'] = 0 # Left Rows, Right Side of comma Column is specified
insurance_new

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# .loc function is used for indexing rows/columns
# .loc[row, columns] or .loc[row1,row2,row3], [['column 1','column 2']] or .loc[1:3, 'col1':'col3']

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# .insurance['bmi'] >= 30 is a boolean series that returns True/False based on the condition
# 'bmi30' is a column in the DataFrame that is either added or updated
# =1 will be True, = 0 will be False

# The Code adds a new column 'bmi30' to the insurance_new DataFrame which is greater than or equal to (and less than) 30

# %%
# add an interaction effects bmi30*smoker
insurance_new['bmi30_smoker'] = insurance_new['bmi30'] * insurance_new['smoker_yes']
insurance_new

# When two features have a combined effect, this is known as an interaction.
 # For instance, smoking and obesity may have harmful effects separately.
  # Their combined effect may be worse than the sum of each one alone.

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# insurance_new['bmi30_smoker'] a new column in the DataFrame is created called 'bmi30_smoker'
# The columns stores the multiplied result of insurance_new['bmi30'] * insurance_new['smoker_yes'] for each sum

# Note: The only new column is "bmi30_smoker" we just created 'bmi30' in the last Code Cell and we already had 'smoker_yes'
# Patient must have both values (bmi30 & smoker_yes) to result in 1 for 'bmi30_smoker' otherwise it will be zero

# interaction effects capture the non-additive relationships (rather than summing each effect indivdually) that help improve accuracy and interpretation

# %%
# Partition the data
target = insurance_new['expenses']
predictors = insurance_new.drop(['expenses'],axis=1) # Remaining Variables in the data set but Target Variable

predictors_train, predictors_test, target_train, target_test = train_test_split(predictors, target, test_size=0.3, random_state=0)
print(predictors_train.shape, predictors_test.shape, target_train.shape, target_test.shape)

# .drop function removes rows or columns (0-row or 1-column)
# .columns returns column names (to set/access/reference)
# brackets are used to access the columns in our dataframe.
# () Method/Function
# axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
# axis = 1 along the columns, across the horizontal axis, applied to each row

# train_test_split -> Splits data into two subsets (training and testing data)
# test_size= the proportion (%) used for testing (float: 0 to 1), ex: 20% testing, 80% training
# random_state= a seed function (will reproduce the same results if you specify a number)

# .shape -> the number of rows and cols

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# We want to use 'predictors' because they are our Indepedent Variables to predict the target variable

# Then define Training vs Testing Data Set
# 30% Testing, 70% Training data
# 4 DataFrames

# (936, 11) (936,) Training
# (402, 11) (402,) Testing

# Remember we just added a new column the "age^2, bmi30, and bmi30_smoker"

# 936 and 402 Data Records
# 936 Medical Expenses for Training
# 402 Medical Expenses for Testing

# predictors = insurance_d.drop(['expenses'], axis=1)

# Purpose of code is to drop the first column (the target variable in this case), so the remaining columns will become the predictors
# Then define Training vs Testing Data Set

# %%
# Build a linear regression model with non-linear relationships
X = sm.add_constant(predictors_train) # Uses all the predictors
model4 = sm.OLS(target_train, X).fit() # y= a + bx

# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has_constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# OLS (Ordinary Least Squares) Estimation Function to estimate the a & b and to minimize the toal error in the training dataset
# y= a + bx
# Y = "target_train"
# X = "ax+bx"

# .OLS creates a linear regression model using the least squares method between the independent variables (predictors) and dependent variable (target)
# general format for .OLS (target, predictors)
# .fit() estimates the regression coefficients (parameters) based on the data (calculates the line of best fit that minimizes the SSE)

# %%
# Show model summary
print(model4.summary())

# .summary() function displays a detailed report of the regression results, including statistics (such as R^2, p-values, estimated coefficients, etc.)
# () Method/Function

# coef- (magnitude and direction) pos = both increase, neg = one increase and the other decreases, the effect of one-unit change in X on Y, holding all other variables constant
# p > |t| - tests null hypothesis that a coefficient is = 0 (which is non-linear), low p-value reject, high p-value do not reject
# R-Squared- proportion of the variance in the dependent variable (target) that is EXPLAINED by the independent variable (from zero to one)

# Essentially we are asking:
# 1. How strong is the relationship? (coefficient)
# - Intercept is of little value alone because it is impossible to have values of zero for all features

# 2. Is the relationship statistically significant (p-value)
# - Any statistically insignficant predictor values are not needed such as from "age, sex_male" and "region_northwest"
# - Dropping any statistically insignificant predictor values would mean the model will still perform similarly

# 3. How well does the model as a whole fit the data (using R-squared 0% to 100%)
# - It is hard for a model to capture the data with just a straight line, so a high R-squared value would be unusual, indicating overfitting

# -1334.5259 A-Value (y-int)
# B- Value (slope): 45.6445, 124.9273, 602.9511, -323.8592, 1.344e+04, -565.7126,-1022.1866, -1158.3268, 2.8084, -1000.9341, 2.002e+04

# Which variable has the biggest impact on your target variable?
# The answer would be "bmi30_smoker" aka "2.002e+04" which is "20,020"
# Being "bmi30_smoker" ('smoker_yes' and 'bmi30') has a large positive impact on the predicted medical expenses
 # significantly increasing the expenses

# %%
# Make predictions on testing data
prediction_on_test = model4.predict(sm.add_constant(predictors_test)) # Essentially we are saving the prediction results, Uses all the predictors

# 'sm' as "import statsmodels.api as sm"
# 'statsmodels' for statistical modeling with tools for estimating and testing models, time series analysis, hypothesis testing, etc.
# '.api' (Application Programming Interface) ensures consistent interfaces (in structure and design) in our models and in statsmodels.api commonly used features are granted, all in one place, without having to import them individually

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# .add_constant() is used to add a intercept term (constant) to a set of predictor variables (features), it is the baseline when all predictors are set to zero (can be meaningful/nonmeaningful)
# if a constant is not specificed, it will go through the origin by default
# general format: predictors_train (data, prepend=True, has_constant='skip')
# data, the data (such as a DataFrame)
# prepend (add to the beginning) or append (add to the end)
# has constant, (skip- does not add a constant if there is one), (raise- raises an error), (add, adds another constant regardless if its exists or not)

# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: MAE and RMSE
from sklearn.metrics import root_mean_squared_error # Code is outdated, so importing the 'FutureWarning' suggestion
MAE = mean_absolute_error(target_test, prediction_on_test) # Mean Absolute Error (MAE)
# RMSE = mean_squared_error(target_test, prediction_on_test, squared=False) # Root Mean Squared Error (RMSE) when squared = False
RMSE = root_mean_squared_error(target_test, prediction_on_test) # Root Mean Squared Error (RMSE)
print("MAE:", MAE)
print("RMSE:", RMSE)

# In this example, the errors are even smaller (compared to model1, model2, and model3)


# mean_absolute_error -> caculates the average of the absolute differences between the predicted values and the actual target values
 # (errors are not squared, so all errors are treated lineraly/equally); same units as target variable

# mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; squared units

# root_mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; same units as target variable

# general format (actual, predicted)

# squared = True is the "Mean Squared Error (MSE)," which is the average of the squared differences between the actual and predicted values
# squared = False returns the "Root Mean Squared Error (RMSE)," with the square root of MSE.
 # This makes changes the units (from squared units) to the same as the target variable

# FutureWarning: 'squared' is deprecated in version 1.4 and will be removed in 1.6.
 # To calculate the root mean squared error, use the function'root_mean_squared_error'.

# Large MAE and RMSE values indicate that the model's predictions are far from the actual value

# MAE: 2309.129429605881 | On average, the model's predictions are off by $2309
# RMSE: 4097.094074358069 | 4097 indicates there are large errors in the model (always greater than or equal to MAE)

# Example: If a medical mask costs $5 and we had an error of 0.05 cents, then that would not be a big deal.
# However, if it off by $10,000 that would be bad (so the values depend on the context)

# Smaller is better (more accurate)!

# %% [markdown]
# **Q4. Compared to the previous model (model2), does this model (model4) has better performance? why?<br>**
#
# Model 4 performs better than model 2. The MAE and RMSE values are lower, resulting in fewer prediction errors.
# <br> The Higher-order term lowered the effect (contribution in the relationship), which was further reduced with the interaction effect. <br>

# %% [markdown]
# ## 6.Regression Tree

# %%
# Partition the data
target = insurance_d['expenses']
predictors = insurance_d.drop(['expenses'],axis=1) # Remaining Variables in the data set but Target Variable

predictors_train, predictors_test, target_train, target_test = train_test_split(predictors, target, test_size=0.3, random_state=0)
print(predictors_train.shape, predictors_test.shape, target_train.shape, target_test.shape)

# .drop function removes rows or columns (0-row or 1-column)
# .columns returns column names (to set/access/reference)
# brackets are used to access the columns in our dataframe.
# () Method/Function
# axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
# axis = 1 along the columns, across the horizontal axis, applied to each row

# train_test_split -> Splits data into two subsets (training and testing data)
# test_size= the proportion (%) used for testing (float: 0 to 1), ex: 20% testing, 80% training
# random_state= a seed function (will reproduce the same results if you specify a number)

# .shape -> the number of rows and cols

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# We want to use 'predictors' because they are our Indepedent Variables to predict the target variable

# Then define Training vs Testing Data Set
# 30% Testing, 70% Training data
# 4 DataFrames

# (936, 8) (936,) Training
# (402, 8) (402,) Testing

# 936 and 402 Data Records
# 936 Medical Expenses for Training
# 402 Medical Expenses for Testing

# predictors = insurance_d.drop(['expenses'], axis=1)

# Purpose of code is to drop the first column (the target variable in this case), so the remaining columns will become the predictors
# Then define Training vs Testing Data Set

# %%
# Build a regression tree model with max_depth=3
model5 = DecisionTreeRegressor(max_depth = 3, random_state = 0)
model5.fit(predictors_train, target_train)

# DecisionTreeRegressor -> Fits a decision tree model for regression tasks to predict numerical values
 # (continous output - vary infinitely within range) rather than categories or classes
# Regression Tree Not based on entropy, but minimizing the error... Reducing the mean squared error on the training data set
# random_state= a seed function (will reproduce the same results if you specify a number)
# max_depth -> how many levels a decision tree can have
# .fit() teaches the model by finding patterns in training data to minimize errors (input features vs target output)

# Leaf Node: The end of the tree. Nodes do not split is called Leaf or Terminal node.
# A leaf node holds a class label (outcome): prediction result - Yes or No
# Decision Node: Includes both root node and internal node. The root node or an internal node contains a predictor
# Root Node: The first node of the tree. It represents entire population or sample and this further gets divided into two or more homogeneous sets.

# () Method/Function

# %%
# Plot the tree
fig = plt.figure(figsize=(30,20))
tree.plot_tree(model5,
               feature_names=list(predictors_train.columns),
               filled=True)

# matplotlib: pyplot as 'plt'
# .figure() creates a new figure or adjusts an existing one
# figsize= adjusts width and height of the figure in inches
# .plot_tree() Creates a graphical representation of the tree
# feature_names=list passes name of feature (columns) in the dataset (otherwise it would do: 0, 1, 2 ... etc)
# filled=True fills the tree boxes with colors respective to the node it belongs to
# .columns displays column names

# Leaf Node: The end of the tree. Nodes do not split is called Leaf or Terminal node.
# A leaf node holds a class label (outcome): prediction result - Yes or No
# Decision Node: Includes both root node and internal node. The root node or an internal node contains a predictor
# Root Node: The first node of the tree. It represents entire population or sample and this further gets divided into two or more homogeneous sets.

# () Method/Function
# outer parentheses call function, inner is the tuple

# It is important to follow the order in the distribution, 'No' is first as you can see below

# expenses
# 9724.53     0.002488
# 6664.69     0.002488
# 38709.18    0.002488
# 4189.11     0.002488
# 13019.16    0.002488
#              ...
# 1725.55     0.002488
# 8219.20     0.002488
# 917.32     0.002488
# 48173.36    0.002488
# 13451.12    0.002488
# Name: proportion, Length: 402, dtype: float6

# 1. Start at Root Note (smoker_yes <= 0.5) | 936 Samples | Average Medical expense of 13,232.917
# 2. If True (not a smoker) because the value is 0, go left | If False (smoker), because the value is 1 go right
# 3. If smoker_yes is True (smoker) bmi <= 29.95
# 4. If True (bmi <= 29.95), go left | If False (bmi > 29.95), go right
# 5. Check age <= 41.0 ...etc

# True Branch: The condition is satisfied (ex: <= 0.5 when the value is zero)
# False Branch: The condition is not satisfied

# %%
# Make predictions on testing data
prediction_on_test = model5.predict(predictors_test)

# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: MAE and RMSE
from sklearn.metrics import root_mean_squared_error # Code is outdated, so importing the 'FutureWarning' suggestion
MAE = mean_absolute_error(target_test, prediction_on_test) # Mean Absolute Error (MAE)
# RMSE = mean_squared_error(target_test, prediction_on_test, squared=False) # Root Mean Squared Error (RMSE) when squared = False
RMSE = root_mean_squared_error(target_test, prediction_on_test) # Root Mean Squared Error (RMSE)
print("MAE:", MAE)
print("RMSE:", RMSE)

# In this example, the errors are smaller (compared to model1, model2, and model3), however, model4 had lower errors.


# mean_absolute_error -> caculates the average of the absolute differences between the predicted values and the actual target values
 # (errors are not squared, so all errors are treated lineraly/equally); same units as target variable

# mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; squared units

# root_mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; same units as target variable

# general format (actual, predicted)

# squared = True is the "Mean Squared Error (MSE)," which is the average of the squared differences between the actual and predicted values
# squared = False returns the "Root Mean Squared Error (RMSE)," with the square root of MSE.
 # This makes changes the units (from squared units) to the same as the target variable

# FutureWarning: 'squared' is deprecated in version 1.4 and will be removed in 1.6.
 # To calculate the root mean squared error, use the function'root_mean_squared_error'.

# Large MAE and RMSE values indicate that the model's predictions are far from the actual value

# MAE: 2717.5186416559495 | On average, the model's predictions are off by $2717
# RMSE: 4462.881172027449 | 4462 indicates there are large errors in the model (always greater than or equal to MAE)

# Example: If a medical mask costs $5 and we had an error of 0.05 cents, then that would not be a big deal.
# However, if it off by $10,000 that would be bad (so the values depend on the context)

# Smaller is better (more accurate)!

# %%
# Build a regression tree model with max_depth=4
model6 = DecisionTreeRegressor(max_depth = 4, random_state = 0)
model6.fit(predictors_train, target_train)

# DecisionTreeRegressor -> Fits a decision tree model for regression tasks to predict numerical values
 # (continous output - vary infinitely within range) rather than categories or classes
# Regression Tree Not based on entropy, but minimizing the error... Reducing the mean squared error on the training data set
# random_state= a seed function (will reproduce the same results if you specify a number)
# max_depth -> how many levels a decision tree can have
# .fit() teaches the model by finding patterns in training data to minimize errors (input features vs target output)

# Leaf Node: The end of the tree. Nodes do not split is called Leaf or Terminal node.
# A leaf node holds a class label (outcome): prediction result - Yes or No
# Decision Node: Includes both root node and internal node. The root node or an internal node contains a predictor
# Root Node: The first node of the tree. It represents entire population or sample and this further gets divided into two or more homogeneous sets.

# () Method/Function

# %%
# Plot the tree
fig = plt.figure(figsize=(30,20))
tree.plot_tree(model6,
               feature_names=list(predictors_train.columns),
               filled=True)

# matplotlib: pyplot as 'plt'
# .figure() creates a new figure or adjusts an existing one
# figsize= adjusts width and height of the figure in inches
# .plot_tree() Creates a graphical representation of the tree
# feature_names=list passes name of feature (columns) in the dataset (otherwise it would do: 0, 1, 2 ... etc)
# filled=True fills the tree boxes with colors respective to the node it belongs to
# .columns displays column names

# Leaf Node: The end of the tree. Nodes do not split is called Leaf or Terminal node.
# A leaf node holds a class label (outcome): prediction result - Yes or No
# Decision Node: Includes both root node and internal node. The root node or an internal node contains a predictor
# Root Node: The first node of the tree. It represents entire population or sample and this further gets divided into two or more homogeneous sets.

# () Method/Function
# outer parentheses call function, inner is the tuple

# It is important to follow the order in the distribution, 'No' is first as you can see below

# expenses
# 9724.53     0.002488
# 6664.69     0.002488
# 38709.18    0.002488
# 4189.11     0.002488
# 13019.16    0.002488
#              ...
# 1725.55     0.002488
# 8219.20     0.002488
# 917.32     0.002488
# 48173.36    0.002488
# 13451.12    0.002488
# Name: proportion, Length: 402, dtype: float6

# 1. Start at Root Note (smoker_yes <= 0.5) | 936 Samples | Average Medical expense of 13,232.917
# 2. If True (not a smoker) because the value is 0, go left | If False (smoker), because the value is 1 go right
# 3. If smoker_yes is True (smoker) bmi <= 29.95
# 4. If True (bmi <= 29.95), go left | If False (bmi > 29.95), go right
# 5. Check age <= 41.0 ...etc

# True Branch: The condition is satisfied (ex: <= 0.5 when the value is zero)
# False Branch: The condition is not satisfied

# %%
# Make predictions on testing data
prediction_on_test = model6.predict(predictors_test)

# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: MAE and RMSE
from sklearn.metrics import root_mean_squared_error # Code is outdated, so importing the 'FutureWarning' suggestion
MAE = mean_absolute_error(target_test, prediction_on_test) # Mean Absolute Error (MAE)
# RMSE = mean_squared_error(target_test, prediction_on_test, squared=False) # Root Mean Squared Error (RMSE) when squared = False
RMSE = root_mean_squared_error(target_test, prediction_on_test) # Root Mean Squared Error (RMSE)
print("MAE:", MAE)
print("RMSE:", RMSE)

# In this example, the errors are smaller (compared to model1, model2, model3, and model5), however, model4 had lower errors.


# mean_absolute_error -> caculates the average of the absolute differences between the predicted values and the actual target values
 # (errors are not squared, so all errors are treated lineraly/equally); same units as target variable

# mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; squared units

# root_mean_squared_error -> calculates the average of the squared differences between the predicted values and the actual target values
 # (using the largest errors for calculation); sensitive to outliers; same units as target variable

# general format (actual, predicted)

# squared = True is the "Mean Squared Error (MSE)," which is the average of the squared differences between the actual and predicted values
# squared = False returns the "Root Mean Squared Error (RMSE)," with the square root of MSE.
 # This makes changes the units (from squared units) to the same as the target variable

# FutureWarning: 'squared' is deprecated in version 1.4 and will be removed in 1.6.
 # To calculate the root mean squared error, use the function'root_mean_squared_error'.

# Large MAE and RMSE values indicate that the model's predictions are far from the actual value

# MAE: 2529.707588110996 | On average, the model's predictions are off by $2529
# RMSE: 4306.158115894647 | 4306 indicates there are large errors in the model (always greater than or equal to MAE)

# Example: If a medical mask costs $5 and we had an error of 0.05 cents, then that would not be a big deal.
# However, if it off by $10,000 that would be bad (so the values depend on the context)

# Smaller is better (more accurate)!

