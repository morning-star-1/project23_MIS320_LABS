# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS 320 Lab 11: Improving Model Performance
#
# ---
# You have been given a data file by the San Francisco Bay Area Rapid Transit (BART), which identifies a set of demographics for residents in a local area. We will use this file to predict whether a resident is Rider or not.<br>
# <br>
# VARIABLE DESCRIPTIONS:<br>
# <br>
# Age:  
#
#             1.   14 thru 17
#             2.   18 thru 24
#             3.   25 thru 34
#             4.   35 thru 44
#             5.   45 thru 54
#             6.   55 thru 64
#             7.   65 and Over
#
# DistToWork: Distance to work in miles<br>
# DualInc: Is dual income household or not<br>
# Education:  
#             
#             1. Grade 8 or less<br>
#             2. Grades 9 to 11<br>
#             3. Graduated high school<br>
#             4. 1 to 3 years of college<br>
#             5. College graduate<br>
#             6. Grad Study<br>
# Gender:	M or F<br>
# Income:
#         
#             1. Less than $10,000<br>
#             2. $10,000 to $14,999<br>
#             3. $15,000 to $19,999<br>
#             4. $20,000 to $24,999<br>
#             5. $25,000 to $29,999<br>
#             6. $30,000 to $39,999<br>
#             7. $40,000 to $49,999<br>
#             8. $50,000 to $74,999<br>
#             9. $75,000 or more<br>
# Language:	Language spoken at home<br>
# NbrInHouseHold:	Number in household<br>
# NbrInHouseholdUnder18:	Number in household under 18 years old<br>
# OwnRent:	Own, rent, or live with parents<br>
# YrsInArea:	Years lived in bay area<br>
# Rider:	No, Non-rider; Yes, Rider<br>
# <br>
# Target variable: **Rider**

# %% [markdown]
# ###1. Upload and clean data

# %%
# Mounting Google Drive


# %%
# Import libraries
import pandas as pd
from sklearn import preprocessing
from sklearn import tree
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import AdaBoostClassifier
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report

# Libraries for data manipulation, visualization, and machine learning
# 'pandas' -> For data manipulation and analysis (e.g., Series and DataFrames)
# 'matplotlib' -> For creating 2D visualizations; 'pyplot' provides simple plotting tools
# 'sklearn' (Scikit-learn) -> A machine learning library with tools for data preprocessing, modeling, and evaluation

# Submodules and Classes:
# 'train_test_split' -> Splits data into training and testing subsets
# 'preprocessing' -> Prepares data for machine learning, including scaling, normalization, and encoding
# 'DecisionTreeClassifier' -> Implements a decision tree for classification tasks, splitting data into branches
# 'KNeighborsClassifier' -> A supervised model that predicts the class of a data point based on its nearest neighbors
# 'VotingClassifier' -> Combines multiple models and predicts the class based on the majority vote or average prediction
# 'BaggingClassifier' -> An ensemble method using multiple models to improve accuracy and reduce overfitting
# 'AdaBoostClassifier' -> Adaptive boosting algorithm that builds an ensemble of weak classifiers to create a strong classifier
# 'confusion_matrix' -> Evaluates model predictions against true labels (e.g., True Positive, True Negative, False Positive, False Negative)
# 'ConfusionMatrixDisplay' -> Visualizes the confusion matrix graphically
# 'classification_report' -> Generates a detailed report of precision, recall, F1 score, and accuracy for each class

# Resources:
# Official Scikit-learn Documentation: https://scikit-learn.org/

# %%
# Read data
BartRider = pd.read_csv("data/BartRider.csv")
BartRider

# csv -> Comma-separated values

# %%
# Show the head rows of a data frame
BartRider.head()

# () Method/Function
# .head() function shows a default of the first five rows in a DataFrame or Series

# %%
# Examine variable type
BartRider.dtypes

# .dtypes checks for data type (floats, strings, integers, etc.)

# It would be useful to differentiate between categorical and numerical data
# (ex: Language is a category but it currently listed as an object in Python)

# %%
# Change categorical variables to "category"
BartRider['DualInc'] = BartRider['DualInc'].astype('category')
BartRider['Gender'] = BartRider['Gender'].astype('category')
BartRider['Language'] = BartRider['Language'].astype('category')
BartRider['OwnRent'] = BartRider['OwnRent'].astype('category')
BartRider['Rider'] = BartRider['Rider'].astype('category')

# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# astype() method converts the data type into a specific type (float,int,str, etc.)

# %%
# Examine variable type
BartRider.dtypes

# .dtypes checks for data type (floats, strings, integers, etc.)

# It would be useful to differentiate between categorical and numerical data
# (ex: Language is a category which is what we wanted in Python)

# %% [markdown]
# ###2. Prepare data set for classification

# %%
# Create dummy variables
BartRider = pd.get_dummies(BartRider, columns=['DualInc','Gender','Language','OwnRent'], drop_first=True, dtype=int)
BartRider

# 'pd' as pandas
# .get_dummies() function turns categorical data in binary columns (1s & 0s) variables
# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# .dtypes checks for data type (floats, strings, integers, etc.)
# drop_first function drops the first category to reduce redundancy (we do not want to count a value twice)
# dtype functions converts a column to the int data type (0 and 1)
# columns= specifies the column you want to apply a function to

# *** dummy variables are only for categorical data ***
# *** DO NOT INCLUDE TARGET VARIABLE FOR THE DUMMY VARIABLES, IT IS ONLY FOR PREDICTORS ***
# Target variable: "Rider"

# %%
# Partition the data
target = BartRider['Rider']
predictors = BartRider.drop(['Rider'],axis=1)
predictors_train, predictors_test, target_train, target_test = train_test_split(predictors, target, test_size=0.3, random_state=0)
print(predictors_train.shape, predictors_test.shape, target_train.shape, target_test.shape)

# train_test_split -> Splits data into two subsets (training and testing data)
# test_size= the proportion (%) used for testing (float: 0 to 1), ex: 20% testing, 80% training
# random_state= a seed function (will reproduce the same results if you specify a number)

# .shape -> the number of rows and cols

# brackets are used to access the columns in our dataframe.

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# We want to use 'predictors_normalized' because it contains the range of 0 to 1 with an equal spread

# () Method/Function

# Then define Training vs Testing Data Set
# 30% Testing, 70% Training data
# 4 DataFrames

# (3845, 13) (3845,) Training
# (1648, 13) (1648,) Testing

# %%
# Examine the porportion of target variable for training data set
print(target_train.value_counts(normalize=True))

# () Method/Function
# Tuple is used for grouping multiple columns
# outer parentheses call function, inner is the tuple

# .value_counts() function shows the occurences of unqiue values, Ex: 'Yes' appears 'x amount of times'
# normalize=True instead of showing the frequency, the proportion (part/whole) is shown (out of the total)

# %%
# Examine the porportion of target variable for testing data set
print(target_test.value_counts(normalize=True))

# () Method/Function
# Tuple is used for grouping multiple columns
# outer parentheses call function, inner is the tuple

# .value_counts() function shows the occurences of unqiue values, Ex: 'Yes' appears 'x amount of times'
# normalize=True instead of showing the frequency, the proportion (part/whole) is shown (out of the total)

# %% [markdown]
# ## 3. Decision Tree model prediction

# %%
# Build a decision tree model on training data with max_depth = 3
model = DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 3) # Baseline
model.fit(predictors_train, target_train)

# DecisionTreeClassifier -> Creates a decision tree for classification tasks (splits data into branches)
# criterion= Determines how the data will be split, for entropy -> information gain, reduce uncertainity (entropy) by choosing largest value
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
tree.plot_tree(model,
               feature_names=list(predictors_train.columns),
               class_names=['No','Yes'],
               filled=True)

# matplotlib: pyplot as 'plt'
# .figure() creates a new figure or adjusts an existing one
# figsize= adjusts width and height of the figure in inches
# .plot_tree() Creates a graphical representation of the tree
# feature_names=list passes name of feature (columns) in the dataset (otherwise it would do: 0, 1, 2 ... etc)
# class_names= passes name of class (target label) in the dataset (otherwise it would do: 0, 1, 2 ... etc)
# filled=True fills the tree boxes with colors respective to the node it belongs to
# .columns displays column names

# Leaf Node: The end of the tree. Nodes do not split is called Leaf or Terminal node.
# A leaf node holds a class label (outcome): prediction result - Yes or No
# Decision Node: Includes both root node and internal node. The root node or an internal node contains a predictor
# Root Node: The first node of the tree. It represents entire population or sample and this further gets divided into two or more homogeneous sets.

# () Method/Function
# outer parentheses call function, inner is the tuple

# It is important to follow the order in the distribution, 'No' is first as you can see below

# Rider
# No     0.552184
# Yes    0.447816
# Name: proportion, dtype: float64

# OwnRent_Parent is a predictor (predictors_train.columns)
# class_names=['No', 'Yes'] based on the order
# Blue 'yes'
# Orange 'no'
# '0' and '1'

# %%
# Make predictions on testing data
prediction_on_test = model.predict(predictors_test)

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix
cm = confusion_matrix(target_test, prediction_on_test)
ConfusionMatrixDisplay(cm, display_labels=['IsRider=No','IsRider=Yes']).plot()
plt.title('Testing Data') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts
# labels= specifies the class labels
# "display_labels=" specifies the labels for the Confusion Matrix Visual (instead of "0" and "1") The order has to be the same # class_names=['No', 'Yes'] based on the order
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# brackets are used to access the columns in our dataframe.
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 837 and Bottom-Right -> 570 Were Predicted Correctly
# Top Right -> 73 =  and Bottom-Left -> 168 Were Predicted Incorrectly

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print(classification_report(target_test, prediction_on_test))

# true value, predicted value
# classification_report -> Text report showing key classification metrics (how well did the classification model perform)
# outer parentheses call function, inner is the input
# () Method/Function

# precision -> measures accuracy of postive predictions (high = usually correct, low = false positives) Keyword: Predictors
# recall -> measures actual postives instances that are correct (high = most correct, low = most wrong) Keyword: Actual Values
# f1-score -> precision and recall balance
# support -> occurences of each class in dataset
# accuracy -> correct predictions (both positive and negative)
# maco avg -> unweighted precision, recall, f1-score
# weighted avg -> weighted precision, recall, f1-score (to account for imbalance)

# %% [markdown]
# ## 4. Voting ensemble prediction

# %%
# Create three learners
estimators = [] # empty list
learner_1 = DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 3)
estimators.append(("Decision_Tree1", learner_1))
learner_2 = DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 4) # different depth
estimators.append(("Decision_Tree2", learner_2))
learner_3 = KNeighborsClassifier(n_neighbors = 10)
estimators.append(("KNN", learner_3))

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# estimators -> A list of tuples containing model names and models
# append() -> Adds elements to a list
 # ("Decision_Tree1", learner_1) -> Name of the model and the actual classifier
 # ("Decision_Tree2", learner_2) -> Second Decision Tree Classifier with a different depth
 # ("KNN", learner_3) -> A K-Nearest Neighbors classifier added to the list

# learner_1 -> First Decision Tree Classifier
 # criterion="entropy" -> Use information gain to decide splits
 # random_state=1 -> Ensures reproducibility (results stay the same)
 # max_depth=3 -> Limits the tree to a depth of 3 (controls overfitting)

# learner_2 -> Second Decision Tree Classifier
 # max_depth=4 -> Tree can grow one level deeper compared to learner_1

# learner_3 -> K-Nearest Neighbors (KNN) classifier
 # n_neighbors=10 -> Considers the 10 nearest neighbors for predictions

# estimators is useful for ensemble methods like VotingClassifier or BaggingClassifier

# %%
# Create a voting model
model_voting = VotingClassifier(estimators)
model_voting.fit(predictors_train, target_train)

# model_voting -> Combines multiple models (Decision Tree, KNN, etc.) into a single ensemble model
# VotingClassifier -> An ensemble method that aggregates predictions from multiple models
# estimators -> List of models and their names
# fit() -> Trains the VotingClassifier on the training data

# predictors_train -> Features (independent variables) used for training
# target_train -> Target variable (dependent variable) used for training

# VotingClassifier aggregates predictions:
# Hard Voting (default) -> Majority rule: assigns the class that gets the most votes
# Soft Voting -> Weights predictions by probabilities (only works if models support predict_proba)

# %%
# Make predictions on testing data
prediction_on_test = model_voting.predict(predictors_test)

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix
cm = confusion_matrix(target_test, prediction_on_test)
ConfusionMatrixDisplay(cm, display_labels=['IsRider=No','IsRider=Yes']).plot()
plt.title('Testing Data') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts

# testing data results
# labels= specifies the class labels
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 837 and Bottom-Right -> 587 Were Predicted Correctly
# Top Right -> 73 =  and Bottom-Left -> 151 Were Predicted Incorrectly

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print(classification_report(target_test, prediction_on_test))

# true value, predicted value
# classification_report -> Text report showing key classification metrics (how well did the classification model perform)
# outer parentheses call function, inner is the input
# () Method/Function

# precision -> measures accuracy of postive predictions (high = usually correct, low = false positives) Keyword: Predictors
# recall -> measures actual postives instances that are correct (high = most correct, low = most wrong) Keyword: Actual Values
# f1-score -> precision and recall balance
# support -> occurences of each class in dataset
# accuracy -> correct predictions (both positive and negative)
# maco avg -> unweighted precision, recall, f1-score
# weighted avg -> weighted precision, recall, f1-score (to account for imbalance)

# %% [markdown]
# ## 5. Bagging ensemble prediction

# %%
# Bagging based on decision tree model
model_bagging = BaggingClassifier(estimator=DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 3), n_estimators=20, random_state=1) # 20 decision trees
model_bagging.fit(predictors_train, target_train)

# BaggingClassifier function does the sampling splitting for you, so just specify how many trees you want at 80% of the training dataset

# model_bagging -> Bagging ensemble model using Decision Trees as base learners
# BaggingClassifier -> Creates multiple versions of a model (here, Decision Trees) and combines their results
# estimator=DecisionTreeClassifier -> The base model used in the ensemble
# criterion="entropy" -> Splitting criterion for Decision Trees (uses information gain)
# random_state=1 -> Ensures reproducibility (same results every time)
# max_depth=3 -> Limits the depth of each Decision Tree to control overfitting
# n_estimators=20 -> Specifies the number of Decision Trees in the ensemble
# random_state=1 -> Ensures reproducibility of the Bagging process

# fit() -> Trains the BaggingClassifier on the training data
# predictors_train -> Features (independent variables) used for training
# target_train -> Target variable (dependent variable) used for training

# BaggingClassifier works by:
# 1. Training each Decision Tree on a random subset (bootstrap sample) of the training data
# 2. Aggregating predictions from all Decision Trees (e.g., majority vote for classification)
# 3. Reducing overfitting and improving model performance

# %%
# Make predictions on testing data
prediction_on_test = model_bagging.predict(predictors_test)

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix
cm = confusion_matrix(target_test, prediction_on_test)
ConfusionMatrixDisplay(cm, display_labels=['IsRider=No','IsRider=Yes']).plot()
plt.title('Testing Data') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts
# labels= specifies the class labels
# "display_labels=" specifies the labels for the Confusion Matrix Visual (instead of "0" and "1") The order has to be the same # class_names=['No', 'Yes'] based on the order
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# brackets are used to access the columns in our dataframe.
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 785 and Bottom-Right -> 639 Were Predicted Correctly
# Top Right -> 125 =  and Bottom-Left -> 99 Were Predicted Incorrectly

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print(classification_report(target_test, prediction_on_test))

# true value, predicted value
# classification_report -> Text report showing key classification metrics (how well did the classification model perform)
# outer parentheses call function, inner is the input
# () Method/Function

# precision -> measures accuracy of postive predictions (high = usually correct, low = false positives) Keyword: Predictors
# recall -> measures actual postives instances that are correct (high = most correct, low = most wrong) Keyword: Actual Values
# f1-score -> precision and recall balance
# support -> occurences of each class in dataset
# accuracy -> correct predictions (both positive and negative)
# maco avg -> unweighted precision, recall, f1-score
# weighted avg -> weighted precision, recall, f1-score (to account for imbalance)

# %% [markdown]
# ## 6. Boosting ensemble prediction

# %%
# Boosting based on decision tree model
model_Boost = AdaBoostClassifier(estimator=DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 3), n_estimators=10, random_state=1)
model_Boost.fit(predictors_train, target_train)

# model_Boost -> An AdaBoost ensemble model using Decision Trees as base learners
# AdaBoostClassifier -> Boosting algorithm that combines multiple weak learners (e.g., Decision Trees) to create a strong learner
# estimator=DecisionTreeClassifier -> The base model used in the boosting process
# criterion="entropy" -> Use information gain as the splitting criterion for Decision Trees
# random_state=1 -> Ensures reproducibility of the Decision Tree and the AdaBoost process
# max_depth=3 -> Limits the depth of each Decision Tree to prevent overfitting
# n_estimators=10 -> Number of weak learners (Decision Trees) to use in the ensemble
# random_state=1 -> Ensures reproducibility of the AdaBoost process

# fit() -> Trains the AdaBoostClassifier on the training data
# predictors_train -> Features (independent variables) used for training
# target_train -> Target variable (dependent variable) used for training

# How AdaBoost works:
# 1. Trains a sequence of weak learners (here, Decision Trees).
# 2. After each iteration, adjusts the weights of samples:
#    - Misclassified samples get higher weights.
#    - Correctly classified samples get lower weights.
# 3. Combines predictions from all weak learners into a single strong prediction.
# 4. Helps reduce bias and improve accuracy, especially for difficult-to-classify data.

# %%
# Make predictions on testing data
prediction_on_test = model_Boost.predict(predictors_test)

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix
cm = confusion_matrix(target_test, prediction_on_test)
ConfusionMatrixDisplay(cm, display_labels=['IsRider=No','IsRider=Yes']).plot()
plt.title('Testing Data') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts
# labels= specifies the class labels
# "display_labels=" specifies the labels for the Confusion Matrix Visual (instead of "0" and "1") The order has to be the same # class_names=['No', 'Yes'] based on the order
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# brackets are used to access the columns in our dataframe.
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 840 and Bottom-Right -> 612 Were Predicted Correctly
# Top Right -> 70 =  and Bottom-Left -> 126 Were Predicted Incorrectly

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print(classification_report(target_test, prediction_on_test))

# true value, predicted value
# classification_report -> Text report showing key classification metrics (how well did the classification model perform)
# outer parentheses call function, inner is the input
# () Method/Function

# precision -> measures accuracy of postive predictions (high = usually correct, low = false positives) Keyword: Predictors
# recall -> measures actual postives instances that are correct (high = most correct, low = most wrong) Keyword: Actual Values
# f1-score -> precision and recall balance
# support -> occurences of each class in dataset
# accuracy -> correct predictions (both positive and negative)
# maco avg -> unweighted precision, recall, f1-score
# weighted avg -> weighted precision, recall, f1-score (to account for imbalance)

