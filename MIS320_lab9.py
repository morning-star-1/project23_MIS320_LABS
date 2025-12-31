# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS 320 Lab 9: Clustering Analysis
#
# ---

# %% [markdown]
# ## Part 1: BartRider clustering analysis
# You have been given a data file by the San Francisco Bay Area Rapid Transit (BART), which identifies a set of demographics for residents in a local area. We will use this file to determine residents segmentations so that we can use it to develop marketing plans accordingly.<br>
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

# %% [markdown]
# ###1.Upload and clean data

# %%
# Mounting Google Drive


# %%
# Import libraries
import pandas as pd
from sklearn.cluster import KMeans
from collections import Counter
from sklearn import preprocessing
from matplotlib import pyplot as plt

# 'pandas' for data manipulation and analysis (such as using Series and DataFrames)
# 'sklearn' (Scikit-learn) machine learning library with tools for data mining, analysis, modeling, classifcation, etc.
# 'collections' provides alternative specialized data structures from the typical list, tuples, dictionaries, etc.
# 'matplotlib' creating visualizations (2D plots), 'pyplot' creates plots and visualizations

# '.cluster" -> Clustering tasks; unsupervised machine learning grouping data based based on similarities/distance measure.
# KMeans -> Divides data into a specified number of clusters  (k clusters), finding the nearest centroids, and minimizing the variance
# Counter -> Counting occurences of elements in hashable (values that remain constant and cannot change) objects
# preprocessing -> Scale, normalize, encode, and transform data for machine learning


# import -> import enitre modules/packages
# from ... import -> import specific functions, classes, variables, etc. (good to use in case of a naming conflict)

# https://scikit-learn.org/

# %%
# Read data
BartRider = pd.read_csv("data/BartRider.csv")
BartRider

# csv -> Comma-separated values

# No target_variable!!!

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
# ###2.Prepare data set for clustering

# %%
# Create dummy variables
BartRider_d = pd.get_dummies(BartRider, columns=['DualInc','Gender','Language', 'OwnRent', 'Rider'], drop_first=True, dtype = int)
BartRider_d

# All categorical variables will be turned into numbers

# 'pd' as pandas
# .get_dummies() function turns categorical data in binary columns (1s & 0s) variables
# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# .dtypes checks for data type (floats, strings, integers, etc.)
# drop_first function drops the first category to reduce redundancy (we do not want to count a value twice)
# dtype functions converts a column to the int data type (0 and 1)
# columns= specifies the column you want to apply a function to

# *** dummy variables (indicator variables or one-hot encoded variables) are only for categorical data *** (because we need to convert the categories to numerical data)
# multiple dummy variables may be used to replace the original variables
# Target variable: NONE, BECAUSE WE DO NOT USE THEM FOR UNSUPERVISED LEARNING MODELS

# %%
# Apply minmax normalization
min_max_scaler = preprocessing.MinMaxScaler()
BartRider_normalized = pd.DataFrame(min_max_scaler.fit_transform(BartRider_d))
BartRider_normalized.columns = BartRider_d.columns # Defining column names
BartRider_normalized # Dummy Coding/MinMax Normalization

# preprocesing -> Scale, normalize, encode, and transform data  for machine learning (IMPORTED LIBRARY)
# .MinMaxScaler() Scales to a specific range (such as 0 to 1) this is good for "Normalization" to equally scale the data and outlier influence is also avoided
# pd.DataFrame 2-Dimension DataFrame (which will contain the transformed data)
# .fit_transform = fit (min and max for each predictor) and transform (min and max scaled) which returns a scaled version of the predictors within the specified range
# .columns returns column names (to set/access/reference)
# brackets are used to access the columns in our dataframe.

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# .drop function removes rows or columns (0-row or 1-column)

# () Method/Function


# Purpose of code is to apply MinMax normalization (to equally scale the data and outlier influence is also avoided) for the numerical values that are not within the 0 to 1 range

# %% [markdown]
# ### 3.Clustering model

# %%
# Build a clustering model with n_clusters = 2. Set random_state=0.
model1 = KMeans(n_clusters=2, random_state=0) # Random state
model1.fit(BartRider_normalized)

# KMeans -> Divides data into a specified number of clusters  (k clusters), finding the nearest centroids, and minimizing the variance
 # General format: KMeans(n_clusters = #, init='k-means++', max_iter=300, random_state=0)
  # n_clusters -> number of clusters (data patterns)
  # init -> intialzing the centroid (k-means++, random, etc.)
  # n_init -> number of times algorithm will run with diffent centroid seeds (default 10)
  # max_iter -> Max number of iterations (default: 300)
  # random_state -> seed number (for reproducibility)

# .fit() -> trains the model by identifying patterns in the data to form the clusters (initializes, assigns, optimizes, and stores clusters)

# %%
# Generate the cluster labels
model1.labels_

# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # 1 indicates that the first resident belongs to the cluster 1, 0 indicates that the second resident belongs to cluster 2
 # We have two clusters, so the values can only be zero or one

# %%
# Show cluster size
Counter(model1.labels_)

# Counter -> Counting occurences of elements in hashable (values that remain constant and cannot change) objects
# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # 1 indicates that the first resident belongs to the cluster 1, 0 indicates that the second resident belongs to cluster 2
 # We have two clusters, so the values can only be zero or one

# 2,323 Residents belong to Cluster 1
# 3,170 Residents belong to Cluster 2
# 2,323 + 3,170 = 5,493 Total Residents

# %%
# Show cluster centroids
pd.DataFrame({'cluster 1':BartRider_d[model1.labels_==0].mean(axis=0), 'cluster 2':BartRider_d[model1.labels_==1].mean(axis=0)})

# pd.DataFrame 2-Dimension DataFrame (which will contain the cluster data)
# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

#.mean(axis=0) calculates the average of each row
 #.mean() calculates the means on an axis
 # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
 # axis = 1 along the columns, across the horizontal axis, applied to each row

# centroid is calculated as the average position of the points currently assigned to that cluster (which is why we use ".mean").

# BartRider_d was used for better interpretability (straightforward, no-rescaling, original units, etc.)
 # The K-Means clustering algorithm, using our normalized data, was primarily used to separate the customers into specific clusters

# It is important to understand that the labeling is arbitray, it is only used for identification purposes

# %% [markdown]
# **Q1. What is the percentage of BART riders for cluster 1 and 2? <br>**
#
# Cluster 1: 2.776 -> 2.77%
# <br>
# Cluster 2: 97.5463 -> 97.54%
# <br>
#
# > Rider_Yes
#

# %%
# Build a clustering model with n_clusters = 3
model2 = KMeans(n_clusters=3, random_state=0) # Random state
model2.fit(BartRider_normalized)

# KMeans -> Divides data into a specified number of clusters  (k clusters), finding the nearest centroids, and minimizing the variance
 # General format: KMeans(n_clusters = #, init='k-means++', max_iter=300, random_state=0)
  # n_clusters -> number of clusters (data patterns)
  # init -> intialzing the centroid (k-means++, random, etc.)
  # n_init -> number of times algorithm will run with diffent centroid seeds (default 10)
  # max_iter -> Max number of iterations (default: 300)
  # random_state -> seed number (for reproducibility)

# .fit() -> trains the model by identifying patterns in the data to form the clusters (initializes, assigns, optimizes, and stores clusters)

# %%
# Generate the cluster labels
model2.labels_

# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # We have three clusters, so the values can only be zero, one, and two

 # 0 -> 1st Cluster
 # 1 -> 2nd Cluster
 # 2 -> 3rd Cluster

 # In this case:
  # Our first, second, and third resident are all in the first cluster

# %%
# Show cluster size
Counter(model2.labels_)

# Counter -> Counting occurences of elements in hashable (values that remain constant and cannot change) objects
# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # We have three clusters, so the values can only be zero, one, and two

# 2,017 Residents belong to Cluster 0
# 1,436 Residents belong to Cluster 1
# 2,040 Residents belong to Cluster 2

# 2,017 + 1,436 + 2,040 = 5,493 Total Residents

# %%
# Show cluster centroids
pd.DataFrame({'cluster 1':BartRider_d[model2.labels_==0].mean(axis=0), 'cluster 2':BartRider_d[model2.labels_==1].mean(axis=0), 'cluster 3':BartRider_d[model2.labels_==2].mean(axis=0)})

# pd.DataFrame 2-Dimension DataFrame (which will contain the cluster data)
# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

#.mean(axis=0) calculates the average of each row
 #.mean() calculates the means on an axis
 # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
 # axis = 1 along the columns, across the horizontal axis, applied to each row

# centroid is calculated as the average position of the points currently assigned to that cluster (which is why we use ".mean").

# BartRider_d was used for better interpretability (straightforward, no-rescaling, original units, etc.)
 # The K-Means clustering algorithm, using our normalized data, was primarily used to separate the customers into specific clusters

# Counter({0: 2017, 1: 1436, 2: 2040})

# It is important to understand that the labeling is arbitray, it is only used for identification purposes

# %% [markdown]
# **Q2. Assign a meaningful name to each cluster based on the representative profile of residents in each cluster. Explain the reasons for the name you choose.<br>**
#
# <u>Cluster 1: Young Professionals</u>
# <br>
# \- Age Range is between 25 to 34, but most are closer to their early 30's
# <br>
# \- Education is between 1 to 3 years of college
# <br>
# \- Income is between \$20,000 to \$24,999, but most are closer to \$24,999
# <br>
#
# The middle values (compared to the two clusters) of age, education, income, and the fact that most individuals in the cluster pay for rent is characteristic of younger/early professionals
# <br>
#
# <u>Cluster 2: Students</u>
# <br>
# \- Age Range is between 14 to 17, but most are closer to 17
# <br>
# \- Education is between Grades 9 to 11, with most in 11th grade.
# <br>
# \- Income is between \$10,000 to \$14,999, but most are closer to \$14,999
# <br>
#
# The lowest age, education, income, and the fact that most individuals live with their parents is characteristic of students.
# <br>
#
# <u>Cluster 3: Managers</u>
# <br>
# \- Age Range is between 35 to 44.
# <br>
# \- Education is between 1 to 3 years of college
# <br>
# \- Income is between \$30,000 to \$39,999, but most are closer to \$39,999
# <br>
#
# The highest age, education, income, and the fact that most individuals own a home is characteristic of managers or established working professionals.
#
#
#
# <br>
#
#
# >       Age:
# >       1.   14 thru 17
# >       2.   18 thru 24
# >       3.   25 thru 34
# >       4.   35 thru 44
# >       5.   45 thru 54
# >       6.   55 thru 64
# >       7.   65 and Over
#
# >         Education:
# >        1. Grade 8 or less
# >        2. Grades 9 to 11
# >        3. Graduated high school
# >        4. 1 to 3 years of college
# >        5. College graduate
# >        6. Grad Study
#
# >        Income:
#        1. Less than $10,000
#        2. $10,000 to $14,999
#        3. $15,000 to $19,999
#        4. $20,000 to $24,999
#        5. $25,000 to $29,999
#        6. $30,000 to $39,999
#        7. $40,000 to $49,999
#        8. $50,000 to $74,999
#        9. $75,000 or more
#
# >     OwnRent: Own, rent, or live with parents
#
# <br>

# %% [markdown]
# **Q3. Based on the cluster size and centroids, which n_clusters (n_clusters=2 or n_clusters=3) will you use, and why? <br>**
#
# I prefer to use the n_cluster=3 model because it gives me three distinct profiles that I can use to target more demographics for marketing purposes. With n_cluster=2, I would only have two marketing plans, missing out on another demographic profile. If I had a limited budget in which two marketing plans were only possible, then it could make sense to choose n_clusters=2.

# %% [markdown]
# **Q4. If we segment residents into 3 clusters, what marketing plans you can use to target each cluster? <br>**
#
# With n-cluster=3, I could focus on social media to entice young professionals (cluster 1) to use the BART, offer student discounts (cluster 2), and, lastly, emphasize benefits such as convenience, safety, saving time, and reduction in emissions to the older demographic (cluster 3).
#
# (In 2024, these demographics seem reminiscent of younger Millennials (cluster 1), Generation Z (cluster 2), and older Millennials (cluster 3).

# %% [markdown]
# ### 4.Elbow test to determine optimal number of clusters

# %%
Sum_of_squared_error = [] # Empty list is created that will store the SSE for different values of k
for k in range(1, 10): # iterates from k-value 1 through 9, start at 1 (inclusive), ends at 10(exclusive)
    kmeans = KMeans(n_clusters=k)
    kmeans.fit(BartRider_normalized) # fixed change of 0 to 1 to contribute equally
    Sum_of_squared_error.append(kmeans.inertia_)

fig = plt.figure(figsize=(15, 5))
plt.scatter(range(1, 10), Sum_of_squared_error)
plt.plot(range(1, 10), Sum_of_squared_error)
plt.ylabel('Sum of squared error')
plt.title('Elbow Test')

# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# KMeans -> Divides data into a specified number of clusters  (k clusters), finding the nearest centroids, and minimizing the variance
 # General format: KMeans(n_clusters = #, init='k-means++', max_iter=300, random_state=0)
  # n_clusters -> number of clusters (data patterns)
  # init -> intialzing the centroid (k-means++, random, etc.)
  # n_init -> number of times algorithm will run with diffent centroid seeds (default 10)
  # max_iter -> Max number of iterations (default: 300)
  # random_state -> seed number (for reproducibility)

# .fit(data) -> trains the model by identifying patterns in the data to form the clusters (initializes, assigns, optimizes, and stores clusters)
# .append(item) -> adds an item to the end of a list
# kmeans.inertia_ -> returns the sum of squared distances of samples to their closet cluster center;
 # measures how well the data points are clustered; lower the interia, the better the clustering
# .plt.figure() -> creates a new figure for plotting, pyplot.figure(figsize=(width, height))
# .plt.scatter() -> creates a scatter plot, pyplot.scatter(x, y) for coordinates to be plotted
# .plt.plot() -> creates a line plot, pyplot.scatter(x, y) for data points to be connected by the line
# .plt.ylabel() -> sets the label for the y-axis, pyplot.ylabel('Label text')
# .plt.title() -> sets the title of the plot pyplot.title('Title text')

# Note: For (range(1, 10), Sum_of_squared_error), A sequence of number starting from 1 to 9 are used for the x-coordinates.
 # Each x-coordinate corresponds to a value of of k (the number of clusters) used in the K-Means clustering
 # SSE list contains the y-coordinates, for each value of k


# () Method/Function

# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)
# for k in range(1, 10), loop runs repeatedly, and in each iteration, the variable k takes the next value in the sequence.

# from matplotlib import pyplot as plt

# Yellowbrick library can do the Elbow Method as well
# https://www.scikit-yb.org/en/latest/api/cluster/elbow.html
# https://www.scikit-yb.org/en/latest/index.html

# %% [markdown]
# **Q5. What is the optimal cluster number? <br>**
#
# The optimal cluster model is three (the elbow). Once we pass that turning point, we see the reduction of the SSE, and in turn, the benefits for generating additional clusters get smaller.
#
# Note: K=4 could also be acceptable

# %% [markdown]
# ## Part 2: Customer clustering analysis <br>
# This is a Customer Credit Card Information Dataset from kaggle: https://www.kaggle.com/datasets/aryashah2k/credit-card-customer-data <br>
# We will perform clustering analysis on this dataset. <br>
# <br>
# VARIABLE DESCRIPTIONS:<br>
# <br>
# Sl_No: Customer Serial Identification Number<br>
# Customer Key: Customer Key<br>
# AvgCreditLimit: Average Credit Card Limit For The Customer<br>
# TotalCreditCards: Total Credit Cards Owned by the Customer<br>
# Totalvisitsbank: Total Number of Bank Visits by the Customer<br>
# Totalvisitsonline: Total Visits Online by the Bank Customer<br>
# Totalcallsmade: Total Calls Made by the Customer to the Bank<br>

# %% [markdown]
# ###1.Upload and clean data

# %%
# Read data
Customer = pd.read_csv("data/Credit_Card_Customer_Data.csv")
Customer

# csv -> Comma-separated values

# No target_variable!!!

# %%
# Show the head rows of a data frame
Customer.head()

# () Method/Function
# .head() function shows a default of the first five rows in a DataFrame or Series

# %%
# Drop the Sl_No and Customer Key columns
Customer = Customer.drop(['Sl_No','Customer Key'], axis=1)


# .drop function removes rows or columns (0-row or 1-column)
# () Method/Function

# We are specifying that the 'Sl_No and Customer Key' Column should be dropped
# The reason that 'Sl_No and Customer Key' is dropped is because it is not useful for clustering (it simply informs someone of a title/label).
 # It is very unlikely that 'Sl_No and Customer Key' aka identification numbers will have a meaningful impact when using Clustering Analysis

# %%
# Examine variable type
Customer.dtypes
# .dtypes checks for data type (floats, strings, integers, etc.)

# Creating a duplicate DataFrame
Customer_d = Customer.copy()

# It would be useful to differentiate between categorical and numerical data
 # However, all are data types are correctly integers
 # This also means we do not need to create "dummy variables" because there are no categorical variables

# .copy() creates a deep copy of a DataFrame

# %% [markdown]
# ###2.Prepare data set for clustering

# %%
# Apply minmax normalization
min_max_scaler = preprocessing.MinMaxScaler()
CardInfo_normalized = pd.DataFrame(min_max_scaler.fit_transform(Customer_d))
CardInfo_normalized.columns = Customer_d.columns # Defining column names
CardInfo_normalized # Dummy Coding/MinMax Normalization (we do not have any dummy coding in this case)

# preprocesing -> Scale, normalize, encode, and transform data  for machine learning (IMPORTED LIBRARY)
# .MinMaxScaler() Scales to a specific range (such as 0 to 1) this is good for "Normalization" to equally scale the data and outlier influence is also avoided
# pd.DataFrame 2-Dimension DataFrame (which will contain the transformed data)
# .fit_transform = fit (min and max for each predictor) and transform (min and max scaled) which returns a scaled version of the predictors within the specified range
# .columns returns column names (to set/access/reference)
# brackets are used to access the columns in our dataframe.

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# .drop function removes rows or columns (0-row or 1-column)

# () Method/Function


# Purpose of code is to apply MinMax normalization (to equally scale the data and outlier influence is also avoided) for the numerical values that are not within the 0 to 1 range

# %% [markdown]
# ### 3.Clustering model

# %%
# Build a clustering model with n_clusters = 2. Set random_state=0.
model3 = KMeans(n_clusters=2, random_state=0) # Random state
model3.fit(CardInfo_normalized)

# KMeans -> Divides data into a specified number of clusters  (k clusters), finding the nearest centroids, and minimizing the variance
 # General format: KMeans(n_clusters = #, init='k-means++', max_iter=300, random_state=0)
  # n_clusters -> number of clusters (data patterns)
  # init -> intialzing the centroid (k-means++, random, etc.)
  # n_init -> number of times algorithm will run with diffent centroid seeds (default 10)
  # max_iter -> Max number of iterations (default: 300)
  # random_state -> seed number (for reproducibility)

# .fit() -> trains the model by identifying patterns in the data to form the clusters (initializes, assigns, optimizes, and stores clusters)

# %%
# Generate the cluster labels
model3.labels_

# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # We have two clusters, so the values can only be zero and one

 # 0 -> 1st Cluster
 # 1 -> 2nd Cluster

 # In this case:
  # Our first customer is in Cluster 1, and the second customer is in Cluster 2

# %%
# Show cluster size
Counter(model3.labels_)

# Counter -> Counting occurences of elements in hashable (values that remain constant and cannot change) objects
# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # We have two clusters, so the values can only be zero and one

# 433 Customers belong to Cluster 0
# 227 Customers belong to Cluster 1

# 433 + 227 = 660 Total Customers

# %%
# Show cluster centroids
pd.DataFrame({'cluster 1':Customer_d[model3.labels_==0].mean(axis=0), 'cluster 2':Customer_d[model3.labels_==1].mean(axis=0)})

# pd.DataFrame 2-Dimension DataFrame (which will contain the cluster data)
# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

#.mean(axis=0) calculates the average of each row
 #.mean() calculates the means on an axis
 # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
 # axis = 1 along the columns, across the horizontal axis, applied to each row

# centroid is calculated as the average position of the points currently assigned to that cluster (which is why we use ".mean").

# Customer_d was used for better interpretability (straightforward, no-rescaling, original units, etc.)
 # The K-Means clustering algorithm, using our normalized data, was primarily used to separate the customers into specific clusters

# It is important to understand that the labeling is arbitray, it is only used for identification purposes

# %%
# Build a clustering model with n_clusters = 3. Set random_state=0.
model4 = KMeans(n_clusters=3, random_state=0) # Random state
model4.fit(CardInfo_normalized)

# KMeans -> Divides data into a specified number of clusters  (k clusters), finding the nearest centroids, and minimizing the variance
 # General format: KMeans(n_clusters = #, init='k-means++', max_iter=300, random_state=0)
  # n_clusters -> number of clusters (data patterns)
  # init -> intialzing the centroid (k-means++, random, etc.)
  # n_init -> number of times algorithm will run with diffent centroid seeds (default 10)
  # max_iter -> Max number of iterations (default: 300)
  # random_state -> seed number (for reproducibility)

# .fit() -> trains the model by identifying patterns in the data to form the clusters (initializes, assigns, optimizes, and stores clusters)

# %%
# Generate the cluster labels
model4.labels_

# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # We have two clusters, so the values can only be zero, one, and two

 # 0 -> 1st Cluster
 # 1 -> 2nd Cluster
 # 2 -> 3rd Cluster

 # In this case:
  # Our first customer is in Cluster 0, and the second customer is in Cluster 1, and the third customer is in Cluster 0

# %%
# Show cluster size
Counter(model4.labels_)

# Counter -> Counting occurences of elements in hashable (values that remain constant and cannot change) objects
# .labels_ -> stores the cluster labels for each data point used during fitting, creates an array from the number of data points (residents)
 # We have three clusters, so the values can only be zero, one, and two

# 385 Customers belong to Cluster 0
# 225 Customers belong to Cluster 1
# 50 Customers belong to Cluster 2

# 385 + 225 + 50 = 660 Total Customers
 # the total will always be the same no matter the n_clusters= ?

# %%
# Show cluster centroids
pd.DataFrame({'cluster 1':Customer_d[model4.labels_==0].mean(axis=0), 'cluster 2':Customer_d[model4.labels_==1].mean(axis=0), 'cluster 3':Customer_d[model4.labels_==2].mean(axis=0)})

# pd.DataFrame 2-Dimension DataFrame (which will contain the cluster data)
# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

#.mean(axis=0) calculates the average of each row
 #.mean() calculates the means on an axis
 # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
 # axis = 1 along the columns, across the horizontal axis, applied to each row

# centroid is calculated as the average position of the points currently assigned to that cluster (which is why we use ".mean").

# Customer_d was used for better interpretability (straightforward, no-rescaling, original units, etc.)
 # The K-Means clustering algorithm, using our normalized data, was primarily used to separate the customers into specific clusters

# Counter({0: 385, 1: 225, 2: 50})

# It is important to understand that the labeling is arbitray, it is only used for identification purposes

# %% [markdown]
# **Q6. Assign a meaningful name to each cluster based on the representative profile of customers in each cluster. Explain the reasons for the name you choose.<br>**
#
# <u>Cluster 1: High-limit Traditional Customers</u>
# <br>
# \- AvgCreditLimit is \$33,792
# <br>
# \- Totalvisitsbank is about 3
# <br>
# \- Totalvisitsonline is 0, with a majority closer to 1 visit
# <br>
# \- Totalcallsmade is about 2
# <br>
#
# The higher average Credit Limit (compared to the other two clusters) and the fact that most individuals in cluster 1 visit the bank in person rather than online are characteristics of people who bank traditionally.
# <br>
#
# <u>Cluster 2: Low-limit Calling Customers</u>
# <br>
# \- AvgCreditLimit is \$12,253
# <br>
# \- Totalvisitsbank is 0, with a majority closer to 1 visit
# <br>
# \- Totalvisitsonline is about 3
# <br>
# \- Totalcallsmade is 6, with a majority closer to 7 calls
# <br>
#
# The lowest average Credit Limit (compared to the other two clusters), high call volume, and low visits to the bank are characteristics of people who prefer to interact through a phone.
# <br>
#
# <u>Cluster 3: Low-limit Tech-Savy Customers</u>
# <br>
# \- AvgCreditLimit is \$14,104
# <br>
# \- Totalvisitsbank is 0
# <br>
# \- Totalvisitsonline is 10, with a majority closer to 11 visits
# <br>
# \- Totalcallsmade is about 1
# <br>
#
# The middle average Credit Limit (compared to the other two clusters), the low call and visit volume, and the high online banking usage are characteristics of people who use technology to fulfill their banking needs.
# <br>
#
# <font color="red"> Note: This dataset does not include additional demographics such as age or income. It is essential to acknowledge that if assumptions such as "people building their credit" are made, they are inferences based on common behavior patterns.
#
# At the very least, cluster 1 represents traditional banking, cluster 2 represents phone-orientated banking, and cluster 3 represents tech-focused banking.</font>
#
# <br>
#
#
#
#
# >       Customer Credit Card Information:
# >       AvgCreditLimit: Average Credit Card Limit For The Customer
# >       TotalCreditCards: Total Credit Cards Owned by the Customer
# >       Totalvisitsbank: Total Number of Bank Visits by the Customer
# >       Totalvisitsonline: Total Visits Online by the Bank Customer
# >       Totalcallsmade: Total Calls Made by the Customer to the Bank
#

