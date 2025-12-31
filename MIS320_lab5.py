# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS 320 Lab 5: Decision Tree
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
carAuction_d = pd.get_dummies(carAuction, columns=['Auction','Color',
'Size','TopThreeAmericanName','WheelType'], drop_first= True, dtype = int) # Creating a new DataFrame for our model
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
predictors = carAuction_d.iloc[:,1:40] # or use .drop
predictors_train, predictors_test, target_train, target_test = train_test_split(predictors, target, test_size=0.3, random_state= 0)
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

# .value_counts() function shows the occurences of unqiue values, Ex: 'Alloy' appears 'x amount of times'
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

# %%
# Build a decision tree model on training data with max_depth = 2
model = DecisionTreeClassifier(criterion='entropy', random_state=1, max_depth=2)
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
tree.plot_tree(model, feature_names=list(predictors_train.columns), class_names=['No', 'Yes'], filled=True)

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

# %%
# Text version of decision tree
print(tree.export_text(model, feature_names=list(predictors_train.columns)))

# .export_text() function generates a Text version of decision tree
# feature_names=list passes name of feature (columns) in the dataset (otherwise it would do: 0, 1, 2 ... etc)
# .columns displays column names
# () Method/Function
# outer parentheses call function, inner is the tuple

# %% [markdown]
# **Q1. How many decision nodes and how many leaf nodes are in the tree?**<br>
#
# There are three decision nodes, and there are four leaf nodes.

# %% [markdown]
# **Q2. Compare to a decision tree with 7 decision nodes and 8 leaf nodes, is it more or less complex? Give reasons for your answer.** <br>
#
# A decision tree with seven decision nodes and 8 leaf nodes would be more complex.
#
# The tree would split three times in this scenario.
#
# This means the tree is larger than a tree that only split twice (three decision nodes, and four leaf nodes). Further, this new decision tree has greater depth which adds to the complexity.

# %% [markdown]
# **Q3. What is the predictor that first splits the tree? How the decision tree selects the first predictor to split?** <br>
#
# The predictor that first splits the tree is known as the 'Root Node.' In this tree, it is "WheelType_unkwnWheel."
#
# The decision tree selects the first predictor to split based on the that value had the highest information gain, or it was based on the predictor that could lower the entropy (uncertainity) the most.

# %% [markdown]
# **Q4. Find one path in the tree to a leaf node that is classified to IsBadBuy = 'Yes'. What is this path/rule's misclassification error rate?** <br>
#
# The path that goes to IsBadBuy = 'Yes',
#  ? IF WheelType = unkwnWheel,
# Auction = {ADESA, OTHER}, THEN
# IsBadBuy=YES
# <br>
#
# The path/rule's misclassification error rate is 33/247 = 0.1336 or 13.36%

# %%
# notes:

# "If the WheelType is (1) and the auction is Adesa or Other (Not from Manheim, Value = 0), Yes it is a Bad Buy."

# Left = True, Right = False
# 0 = Absent vs 1 = Present
# Root Node: 1, 'Unknown' value is present (n)
# Decision Node: 0 Absent = True, Left -> Is Bad Buy

# class_names=['No', 'Yes'] specified order on our Decision Tree [33 'No' and 214 'Yes']

# %%
# Make predictions on testing data
prediction_on_test = model.predict(predictors_test)

# () Method/Function
# .predict() used to predict the target variable

# %%
# Examine the evaluation results on testing data: confusion_matrix

cm = confusion_matrix(target_test, prediction_on_test, labels=model.classes_)
ConfusionMatrixDisplay(cm).plot()

# labels= specifies the class labels
# .classes_ is the classes from the training data 'No' and 'Yes'
# ConfusionMatrixDisplay creates a heatmap for Confusion Matrix
# confusion_matrix -> Comparing predicted vs actual values (False Postive, False Negatives, True Positives, True Negatives, etc.)
# .plot() creates plots to help visualize data
# () Method/Function

# Top Left -> 2609 and Bottom-Right -> 85 Were Predicted Correctly
# Top Right -> 9 =  and Bottom-Left -> 297 Were Predicted Incorrectly

# %%
# Examine the evaluation results on testing data: accuracy, precision, recall, and f1-score
print(classification_report(target_test, prediction_on_test))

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

