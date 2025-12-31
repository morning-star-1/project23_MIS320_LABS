# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS 320 Lab 6: Generalization and Overfitting
#
# ---

# %% [markdown]
# This data set contains information of cars purchased at the Auction.
# <br>
# We will use this file to predict the quality of buying decisions and visualize decision processes.
# <br>
# <br>
# VARIABLE DESCRIPTIONS:<br>
# Auction: Auction provider at which the  vehicle was purchased<br>
# Color: Vehicle Color<br>
# IsBadBuy: Identifies if the kicked vehicle was an avoidable purchase<br>
# MMRCurrentAuctionAveragePrice: Acquisition price for this vehicle in average condition as of current day<br>
# Size: The size category of the vehicle (Compact, SUV, etc.)<br>
# TopThreeAmericanName:Identifies if the manufacturer is one of the top three American manufacturers<br>
# VehBCost: Acquisition cost paid for the vehicle at time of purchase<br>
# VehicleAge: The Years elapsed since the manufacturer's year<br>
# VehOdo: The vehicles odometer reading<br>
# WarrantyCost: Warranty price (term=36month  and millage=36K)<br>
# WheelType: The vehicle wheel type description (Alloy, Covers)<br>
# <br>
# Target variable: **IsBadBuy**

# %% [markdown]
# ###1. Upload and clean data

# %%
# Mounting Google Drive

# %%
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report

# 'pandas' for data manipulation and analysis (such as using Series and DataFrames)
# 'maplotlib' creating visualizations (2D plots)
# 'sklearn' (Scikit-learn) machine learning library with tools for data mining, analysis, modeling, classifcation, etc.
# '.tree' Decision Tree Algorithm
# '.metrics' used to evaluate performance of models

# train_test_split -> Splits data into two subsets (training and testing data)
# DecisionTreeClassifier -> Creates a decision tree for classification tasks (splits data into branches)
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# ConfusionMatrixDisplay -> Graphical format for confusion matrix
# classification_report -> Text report showing key classification metrics (how well did the classification model perform)
# https://scikit-learn.org/

# %%
# Read data
carAuction = pd.read_csv("data/carAuction.csv")
carAuction

# %%
# Show the head rows of a data frame
carAuction.head()

# () Method/Function
# .head() function shows a default of the first five rows in a DataFrame or Series

# %%
# Examine variable type
carAuction.dtypes

# .dtypes checks for data type (floats, strings, integers, etc.)

# It would be useful to differentiate between categorical and numerical data
# (ex: Color is a category but it currently listed as an object in Python)

# %%
# Change categorical variables to "category"
carAuction['Auction'] = carAuction['Auction'].astype('category')
carAuction['Color'] = carAuction['Color'].astype('category')
carAuction['IsBadBuy'] = carAuction['IsBadBuy'].astype('category')
carAuction['Size'] = carAuction['Size'].astype('category')
carAuction['TopThreeAmericanName'] = carAuction['TopThreeAmericanName'].astype('category')
carAuction['WheelType'] = carAuction['WheelType'].astype('category')

# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# astype() method converts the data type into a specific type (float,int,str, etc.)

# %%
# Examine variable type
carAuction.dtypes

# .dtypes checks for data type (floats, strings, integers, etc.)

# It would be useful to differentiate between categorical and numerical data

# Color is a category and now it listed as an category in Python!

# %% [markdown]
# ###2. Partition the data set for Decision Tree model

# %%
# Create dummy variables
carAuction_d = pd.get_dummies(carAuction, columns=['Auction','Color','Size','TopThreeAmericanName','WheelType'], drop_first=True, dtype = int)
carAuction_d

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
# Target variable: "IsBadBuy"

# %%
# Partition the data
target = carAuction_d['IsBadBuy']
predictors = carAuction_d.drop(['IsBadBuy'],axis=1)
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

# .drop function removes rows or columns (such as 0-row or 1-column)

# () Method/Function


# predictors = carAuction_d.drop(['IsBadBuy'], axis=1)

# Purpose of code is to drop the first column (the target variable in this case), so the remaining columns will become the predictors
# Then define Training vs Testing Data Set
# 30% Testing, 70% Training data
# 4 DataFrames

# %%
# Examine the porportion of target variable for training data set
print(target_train.value_counts(normalize=True))

# () Method/Function
# Tuple is used for grouping multiple columns
# outer parentheses call function, inner is the tuple

# .value_counts() function shows the occurences of unique values, Ex: 'Alloy' appears 'x amount of times'
# normalize=True instead of showing the frequency, the proportion (part/whole) is shown (out of the total)

# %%
# Examine the porportion of target variable for testing data set
print(target_test.value_counts(normalize=True))

# () Method/Function
# Tuple is used for grouping multiple columns
# outer parentheses call function, inner is the tuple

# .value_counts() function shows the occurences of unqiue values, Ex: 'Alloy' appears 'x amount of times'
# normalize=True instead of showing the frequency, the proportion (part/whole) is shown (out of the total)

# Similar, but not same values in comparison to double check

# %% [markdown]
# ## 3. Decision Tree model prediction

# %% [markdown]
# ### Max_depth = 1

# %%
# Build a decision tree model on training data with max_depth = 1
model1 = DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 1)
model1.fit(predictors_train, target_train)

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
tree.plot_tree(model1,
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

# IsBadBuy
# No     0.869571
# Yes    0.130429
# Name: proportion, dtype: float64

# WheelType_unkwnWheel is a predictor (predictors_train.columns)
# class_names=['No', 'Yes'] based on the order
# Blue 'yes'
# Orange 'no'
# '0' and '1'

# %%
# Make predictions on training data
prediction_on_train = model1.predict(predictors_train)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on training data: confusion_matrix
cm = confusion_matrix(target_train, prediction_on_train)
ConfusionMatrixDisplay(cm, display_labels=['IsBadbuy=No','IsBadbuy=Yes']).plot()
plt.title('Training Data') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts
# labels= specifies the class labels
# "display_labels=" specifies the labels for the Confusion Matrix Visual (instead of "0" and "1") The order has to be the same # class_names=['No', 'Yes'] based on the order
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# brackets are used to access the columns in our dataframe.
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 6011 and Bottom-Right -> 238 Were Predicted Correctly
# Top Right -> 76 =  and Bottom-Left -> 675 Were Predicted Incorrectly

# %%
# Examine the evaluation results on training data: accuracy, precision, recall, and f1-score
print('Training Data Results:\n') # Printing Text for clarification
print(classification_report(target_train, prediction_on_train))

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

# %%
# Make predictions on testing data
prediction_on_test = model1.predict(predictors_test)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix
cm = confusion_matrix(target_test, prediction_on_test)
ConfusionMatrixDisplay(cm, display_labels=['IsBadbuy=No','IsBadbuy=Yes']).plot()
plt.title('Testing Data') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts

# testing data results
# labels= specifies the class labels
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 2586 and Bottom-Right -> 100 Were Predicted Correctly
# Top Right -> 32 =  and Bottom-Left -> 282 Were Predicted Incorrectly

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print('Testing Data Results:\n') # Printing Text for clarification
print(classification_report(target_test, prediction_on_test))


# true value, predicted value (on testing data)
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
# **Q1. On the testing set, how many bad buy cars are predicted as Not bad buy?<br>**
#
# On the testing set, there are <u>282</u> bad buy cars are predicted as Not bad buy
#
# Solution: Look at 'IsBadbuy' = No, for the Predicted Label compared to the Actual value 'IsBadBuy' = Yes. The model has incorrectly classified 282 cars as good cars, when it is not.

# %% [markdown]
# **Q2. On the testing set, how many cars are predicted as bad buy? <br>**
#
# On the testing set, there are <u>132</u> cars are predicted as bad buy.
#
# Solution: Only look at 'IsBadbuy' = Yes, for the Predicted Label Column and add 100 + 32 because that represents the predicted values the model believes is 'Yes'

# %% [markdown]
# **Q3. On the testing set, how many bad buy cars are identified correctly by the decision tree model in testing data?<br>**
#
# On the testing set, there are <u>100</u> bad buy cars are identified correctly by the decision tree model in testing data
#
# Solution: Only look at 'IsBadbuy' = Yes, for the True Label Row where both models intercept (True Negative).
# ![image.png](data:image/png;base64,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)

# %% [markdown]
# **Q4. On the testing set, if the decision tree predicts a car as bad buy, what is the probability that such prediction is correct?<br>**
#
# If the decision tree predicts a car as bad buy, the probability that such prediction is correct is <u>0.76</u>
#
# Solution: The answer is from the 'Precision class' 100/132 = 0.76 represents the Precision value.
#
# Precision -> Predicted Values (Vertical) <br>
# Recall -> Actual Values (Horizontal)<br>
# F1-score -> Both Values <br>

# %% [markdown]
# **Q5. Does the decision tree model have better performance on majority (IsBadBuy = 'No') or minority class (IsBadBuy = 'Yes')? why?  <br>**
#
# The decision tree model <u>has better performance</u> on majority (IsBadBuy = 'No'). This is because there are high proportions for precision and recall in the 'No' class (which is displayed by the f1-score).
#
# Solution: Look at high values in the Support and F1-score from the 'classification_report'

# %% [markdown]
# ### Max_depth = 2

# %%
# Build a decision tree model on training data with max_depth = 2
model2 = DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 2)
model2.fit(predictors_train, target_train)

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
tree.plot_tree(model2,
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

# IsBadBuy
# No     0.869571
# Yes    0.130429
# Name: proportion, dtype: float64

# WheelType_unkwnWheel is a predictor (predictors_train.columns)
# class_names=['No', 'Yes'] based on the order
# Blue 'yes'
# Orange 'no'
# '0' and '1'

# %%
# Make predictions on training data
prediction_on_train = model2.predict(predictors_train)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on training data: confusion_matrix
cm = confusion_matrix(target_train, prediction_on_train)
ConfusionMatrixDisplay(cm, display_labels=['IsBadbuy=No','IsBadbuy=Yes']).plot()
plt.title('Training Data for Model 2') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts
# labels= specifies the class labels
# "display_labels=" specifies the labels for the Confusion Matrix Visual (instead of "0" and "1") The order has to be the same # class_names=['No', 'Yes'] based on the order
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# brackets are used to access the columns in our dataframe.
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 6054 and Bottom-Right -> 214 Were Predicted Correctly
# Top Right -> 33 =  and Bottom-Left -> 699 Were Predicted Incorrectly

# %%
# Examine the evaluation results on training data: accuracy, precision, recall, and f1-score
print('Training Data Results for Model 2:\n') # Printing Text for clarification
print(classification_report(target_train, prediction_on_train))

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

# %%
# Make predictions on testing data
prediction_on_test = model2.predict(predictors_test)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print('Testing Data Results for Model 2:\n') # Printing Text for clarification
print(classification_report(target_test, prediction_on_test))


# true value, predicted value (on testing data)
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

# %%
# Examine the evaluation results on testing data: confusion_matrix
cm = confusion_matrix(target_test, prediction_on_test)
ConfusionMatrixDisplay(cm, display_labels=['IsBadbuy=No','IsBadbuy=Yes']).plot()
plt.title('Testing Data for Model 2') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts

# testing data results
# labels= specifies the class labels
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 2609 and Bottom-Right -> 85 Were Predicted Correctly
# Top Right -> 9 =  and Bottom-Left -> 297 Were Predicted Incorrectly

# %% [markdown]
# ### Max_depth = 10

# %%
# Build a decision tree model on training data with max_depth = 10
model3 = DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 10)
model3.fit(predictors_train, target_train)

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
tree.plot_tree(model3,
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

# IsBadBuy
# No     0.869571
# Yes    0.130429
# Name: proportion, dtype: float64

# WheelType_unkwnWheel is a predictor (predictors_train.columns)
# class_names=['No', 'Yes'] based on the order
# Blue 'yes'
# Orange 'no'
# '0' and '1'

# %%
# Make predictions on training data
prediction_on_train = model3.predict(predictors_train)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on training data: confusion_matrix
cm = confusion_matrix(target_train, prediction_on_train)
ConfusionMatrixDisplay(cm, display_labels=['IsBadbuy=No','IsBadbuy=Yes']).plot()
plt.title('Training Data for Model 3') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts
# labels= specifies the class labels
# "display_labels=" specifies the labels for the Confusion Matrix Visual (instead of "0" and "1") The order has to be the same # class_names=['No', 'Yes'] based on the order
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# brackets are used to access the columns in our dataframe.
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 6054 and Bottom-Right -> 214 Were Predicted Correctly
# Top Right -> 33 =  and Bottom-Left -> 699 Were Predicted Incorrectly

# %%
# Examine the evaluation results on training data: accuracy, precision, recall, and f1-score
print('Training Data Results for Model 3:\n') # Printing Text for clarification
print(classification_report(target_train, prediction_on_train))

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

# %%
# Make predictions on testing data
prediction_on_test = model3.predict(predictors_test)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix
print('Testing Data Results for Model 3:\n') # Printing Text for clarification
print(classification_report(target_test, prediction_on_test))


# true value, predicted value (on testing data)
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

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print('Testing Data Results for Model 3:\n') # Printing Text for clarification
print(classification_report(target_test, prediction_on_test))


# true value, predicted value (on testing data)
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
# ### Max_depth = 15

# %%
# Build a decision tree model on training data with max_depth = 15
model4 = DecisionTreeClassifier(criterion = "entropy", random_state = 1, max_depth = 15)
model4.fit(predictors_train, target_train)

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
tree.plot_tree(model4,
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

# IsBadBuy
# No     0.869571
# Yes    0.130429
# Name: proportion, dtype: float64

# WheelType_unkwnWheel is a predictor (predictors_train.columns)
# class_names=['No', 'Yes'] based on the order
# Blue 'yes'
# Orange 'no'
# '0' and '1'

# %%
# Make predictions on training data
prediction_on_train = model4.predict(predictors_train)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on training data: confusion_matrix
cm = confusion_matrix(target_train, prediction_on_train)
ConfusionMatrixDisplay(cm, display_labels=['IsBadbuy=No','IsBadbuy=Yes']).plot()
plt.title('Training Data for Model 4') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts
# labels= specifies the class labels
# "display_labels=" specifies the labels for the Confusion Matrix Visual (instead of "0" and "1") The order has to be the same # class_names=['No', 'Yes'] based on the order
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# brackets are used to access the columns in our dataframe.
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 6060 and Bottom-Right -> 546 Were Predicted Correctly
# Top Right -> 27 =  and Bottom-Left -> 367 Were Predicted Incorrectly

# %%
# Examine the evaluation results on training data: accuracy, precision, recall, and f1-score
print('Training Data Results:\n') # Printing Text for clarification
print(classification_report(target_train, prediction_on_train))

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
# We have an accuracy of 0.94 compared to 0.89 from our model with a depth of 1! However, be warned of underfitting/overfitting your data!

# %%
# Make predictions on testing data
prediction_on_test = model4.predict(predictors_test)
# prediction_on_train

# len() function -> returns number of rows in a DataFame or returns the elements in a Series
# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix
cm = confusion_matrix(target_test, prediction_on_test)
ConfusionMatrixDisplay(cm, display_labels=['IsBadbuy=No','IsBadbuy=Yes']).plot()
plt.title('Testing Data for Model 4') # Added a title since we already imported the matplotlib, to make examining the Confusion Matrix easier

# .title() function sets a title for plots/charts

# testing data results
# labels= specifies the class labels
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 2398 and Bottom-Right -> 104 Were Predicted Correctly
# Top Right -> 120 =  and Bottom-Left -> 278 Were Predicted Incorrectly

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print('Testing Data Results for Model 4:\n') # Printing Text for clarification
print(classification_report(target_test, prediction_on_test))


# true value, predicted value (on testing data)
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
# **Q6. Compare decision tree models with depth = 1 and depth = 15, which model can better identify Bad Buy cars? why? <br>**
#
# Comparing the testing data, the model that can better identify Bad Cars is <u>Model 4</u>. Model 4 has higher recall values of: '0.27' for 'Yes.' This is 104 Bad Cars (comparing: 0.26 from Model 1 which is 100 Bad Cars).
#
# <br>
# Comparing Model 1 and Model 4 reveals that Model 1 has higher accuracy overall in the testing data. The training data in Model 4 is overfitting the testing data. However, Model 4's ability to detect Bad Buy Cars in the testing data was higher because of the increased depth.

# %% [markdown]
# <br>
#  precision -> measures accuracy of postive predictions (high = usually correct, low = false positives) Keyword: Predictors -> Confidence of the Model
#  <br>
#  recall -> measures actual postives instances that are correct (high = most correct, low = most wrong) Keyword: Actual Values -> Model's ability to identify correctly
#
#  <br>
#  f1-score -> overall performance of model

# %% [markdown]
# **Q7. Compare the performances on the training and testing data with depth = 1, 2, 10, and 15. How the decision tree model performs as we increase the tree depth?<br>**
#
# *   <u>Training Data:</u> Model 1 had the worst "accuracy," while Model 4 had the greatest "accuracy."
# *   <u>Testing Data:</u> Model 1 had the greatest accuracy, while Model 4 had the poorest accuracy
#
# As the depth of the model increased, the more "accurate" the training data became. However, this is known as overfitting. The increase in depth made the testing data less accurate.

