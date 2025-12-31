# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS320 Lab 3: Exploratory Data Analysis (1)
# ---
#

# %% [markdown]
# ##Part 1: Data Preparation with Pandas

# %% [markdown]
# ### Working with missing data

# %%
# Import libraries
import pandas as pd
import numpy as np
import seaborn as sns

# %%
# Create a DataFrame from a 2-d array
df = pd.DataFrame([[1, 2], [3, 4]], index=['r1','r2'], columns=['c1','c2'])
df

# %%
# Add some missing values
df.loc[:,'c3'] = np.nan
df.loc['r3',:] = np.nan
df

# .loc[row, columns] or .loc[row1,row2,row3], ['column 1','column 2']] or .loc[1:3, 'col1':'col3']

# %%
# Examine missing values
df.isnull()

# True = Mising Values

# %%
# Examine missing values on each column (by applying sum())
df.isnull().sum()

# True Value -> 1, False -> 0
# Missing values (NaN) -> True
# Sums up each column

# %%
# Total count of NaN values
df.isnull().sum().sum()
# c1 + c2 + c3 = 5

# %%
# Drop rows that include NaN (default setting)
df2 = df.dropna(axis=0, how='any')
df2

# axis = 0 -> Rows and axis = 1 -> Columns
# any -> all values where NaN will cause an entire row or column to be dropped
# all -> all values that are NaN will be dropped if on the same row or columns (like checkers or tic-tac-toe)

# %%
# Drop rows where all values are NaN
df2 = df.dropna(axis=0, how='all')
df2

# axis = 0 -> Rows and axis = 1 -> Columns
# any -> all values where NaN will cause an entire row or column to be dropped
# all -> all values that are NaN will be dropped if on the same row or columns (like checkers or tic-tac-toe)

# %%
# Drop columns where all values are NaN
df2 = df.dropna(axis=1, how='all')
df2

# axis = 0 -> Rows and axis = 1 -> Columns
# any -> all values where NaN will cause an entire row or column to be dropped
# all -> all values that are NaN will be dropped if on the same row or columns (like checkers or tic-tac-toe)

# %%
# Drop columns with less than two non-NaN values
df2 = df.dropna(axis=1, thresh=2)
df2

# thresh = Non-NaN Values required to be present (in a row or column) before that [row or column] is dropped
# c3 is dropped because it failed to have at least two non-NaN values

# %%
# Return a new DataFrame with NaN values filled with 0
filled = df.fillna(0)
filled

# fillna -> replace NaN with specific values (Note: can cause changes such as in the mean)

# %%
# Having replaced NaN with 0 can make operations such as mean have different results
print(df.mean())

# default axis = 0, calculates the mean of column by each row

# %%
# Having replaced NaN with 0 can make operations such as mean have different results
filled.mean()

# default axis = 0, calculates the mean of column by each row

# %%
# Fill with variable mean
filled = df.fillna(df.mean())
filled


# default axis = 0, calculates the mean of column by each row

# %%
# Fill with variable median
filled = df.fillna(df.median())
filled


# default axis = 0, calculates the mean of column by each row

# %% [markdown]
# ###Handling duplicate data

# %%
# Reports which rows are duplicates based upon if the data in all columns was seen before
df.duplicated()

# checks if there is any duplication of any value in a row by each column

# %%
# Add a duplicate data record into the dataframe
df.loc['r4',:] = df.loc['r3',:]
df

# .loc[row, columns] or .loc[row1,row2,row3], ['column 1','column 2']] or .loc[1:3, 'col1':'col3']

# %%
# Reports which rows are duplicates based upon if the data in all columns was seen before
df.duplicated()

# checks if there is any duplication of any value in a row by each column

# %%
# Examine the total number of duplicate records (by applying sum())
df.duplicated().sum()

# True Value -> 1, False -> 0
# Missing values (NaN) -> True
# Sums up each column

# %%
# Examine the duplicates for c3 column
df['c3'].duplicated()

# choose a column only, brackets indicate single column
# Note the first row is not counted as "False" because it is used to compare the others

# %%
# Examine the total number of duplicate records for c3 column (by applying sum())
df['c3'].duplicated().sum()

# 3 duplicate values in a column so a sum of three

# %%
# Drop duplicate rows (retaining first row of the duplicates)
df2 = df.drop_duplicates()
df2

# program creates a copy of the original data frame, but the duplicated rows are dropped (so only row 4)

# %% [markdown]
# ##Part 2: Pokemon Data Example
# <br>
# This dataset contains information on 800 Pokemon from six generations of Pokemon.<br>
# <br>
# VARIABLE DESCRIPTIONS:<br>
# number: The entry number of the Pokemon<br>
# name: The English name of the Pokemon<br>
# type1: The Primary Type of the Pokemon<br>
# type2: The Secondary Type of the Pokemon<br>
# hp: The Base HP of the Pokemon<br>
# attack: The Base Attack of the Pokemon<br>
# defense: The Base Defense of the Pokemon<br>
# sp.atk: The Base Special Attack of the Pokemon<br>
# sp.def: The Base Special Defense of the Pokemon<br>
# speed: The Base Speed of the Pokemon<br>
# generation: The numbered generation which the Pokemon was first introduced<br>
# legendary: Denotes if the Pokemon is legendary.<br>
# <br>

# %% [markdown]
# #### 1.Load data

# %%
# Mounting Google Drive

# %%
# Load the data from the file into a DataFrame object
pokemon = pd.read_csv('data/pokemon.csv')
pokemon

# %%
# Examine the number of rows and cols
pokemon.shape

# %%
# Show the head rows
pokemon.head()

# first 5

# %%
# Show the tail rows
pokemon.tail()

# last 5

# %%
# Show the number of rows
len(pokemon)

# %%
# Examine the index
pokemon.index

# %%
# Examine the columns
pokemon.columns

# %%
# Load the combats data from the file into a DataFrame object
combats = pd.read_csv('data/combats.csv')
combats

# %%
# Examine the number of rows and cols for the combats data
combats.shape

# %%
# Show the head rows of the combats data
combats.head()

# first five rows

# %%
# Show the tail rows of the combats data
combats.tail()

# last 5 rows

# %%
# Show the number of rows for the combats data
len(combats)

# %%
# Examine the index of the combats data
combats.index

# stops at 50,000, so only 49,999 is included :)

# %%
# Examine the columns of the combats data
combats.columns

# %% [markdown]
# ###2.Data Cleaning

# %% [markdown]
# ####2.1 Renaming columns

# %%
# Rename '#' to 'Pokemon Number' and 'Name' to 'Pokemon Name'
# Always be careful with in-place operations, as they might be difficult or impossible to undo.

pokemon.rename(columns={'#':'Pokemon Number','Name':'Pokemon Name'}, inplace=True)
pokemon

# pokemon -> dataframe
# columns= 'old name':'new name'
# inplace = False, is default, True will change original dataset
# () Method/Function
# {} Dictionary in Key-value pairs

# %% [markdown]
# ####2.2 Addressing missing values

# %%
# Examine missing values

pokemon.isnull().sum()

# isnull() function Checks for NaN values (Missing Values), True = Missing, while False = Not Missing
# sum() function # Counts NaN values when it is used with ".isnull()" 0 = No NaN, 0 > implies missing values

# %%
# Set missing values as none

pokemon = pokemon.fillna('None')
pokemon

# fillna() replaces NaN with a specific value (string, dictionary, number, etc.)
# Type 2 and other column names are referred to as categorical data

# %%
# Examine missing values again

pokemon.isnull().sum()

# isnull() function Checks for NaN values (Missing Values), True = Missing, while False = Not Missing
# sum() function # Counts NaN values when it is used with ".isnull()" 0 = No NaN, 0 > implies missing values
# There are no missing values once we replaced them using the .fillna() function :)

# %%
# Examine missing values for the combats data

combats.isnull().sum()

# isnull() function Checks for NaN values (Missing Values), True = Missing, while False = Not Missing
# sum() function # Counts NaN values when it is used with ".isnull()" 0 = No NaN, 0 > implies missing values

# %% [markdown]
# ####2.3 Handling deduplicate data

# %%
# Examine duplicate data (by applying sum())

pokemon.duplicated().sum()


# duplicated() function checks if any column(s) values are duplicated in its rows
# sum() function Counts NaN values when it is used with ".isnull()" 0 = No NaN, 0 > implies missing values

# %%
# Examine duplicate data (by applying sum()) for the combats data
combats.duplicated().sum()


# duplicated() function checks if any column(s) values are duplicated in its rows
# sum() function Counts NaN values when it is used with ".isnull()" 0 = No NaN, 0 > implies missing values

# %%
# Drop duplicate rows from the combats data

combats = combats.drop_duplicates()
combats

#drop_duplicates() function returns a new dataframe with the duplicates removed, default will target all columns

# %%
# Examine duplicate data (by applying sum()) for the combats data

combats.duplicated().sum()

# duplicated() function checks if any column(s) values are duplicated in its rows
# sum() function Counts NaN values when it is used with ".isnull()" 0 = No NaN, 0 > implies missing values

# Number is zero, so no duplicate data :)

# %% [markdown]
# ####2.4 Reindexing data

# %%
# Reindex the combats data

combats = combats.reset_index(drop=True)
combats

# .reset_index () function resets the index to reorder the dataframe
# drop=True will change the original dataframe and remove the old index (otherwise the other index would have been kept)

# %% [markdown]
# ###3.Data Transformation <br>

# %% [markdown]
# ####3.1 Transforming the Winner column

# %%
# Find combats that first pokemon wins
combats['First_pokemon'] == combats['Winner']

# values from winner are compared to the 'First_pokemon' to see if they match
# brackets are used to access the columns in our combats dataframe
# The idea is if we can simplify the Winner category to True-0/False-1 then it could make it easier to predict the outcome

# %%
# Select combats that first pokemon wins and set Winner = 1
# set Winner = 2 for the remaining combats

combats.loc[combats['First_pokemon']==combats['Winner'],'Winner']=1
combats.loc[combats['Second_pokemon']==combats['Winner'],'Winner']=2
combats

# values from 'Winner' are compared to the 'First_pokemon' to see if they match, if it does match Winner will be set to "1"
# values from 'Winner' are compared to the 'Second_pokemon' to see if they match, if it does match Winner will be set to "2"

# .loc function is used for indexing rows/columns, In this case we are looking for the matching (True) values
# brackets are used to access the columns in our combats dataframe. 1st brackets -> rows to select 2nd brackets -> rows to modify

# %% [markdown]
# ####3.2 Type conversion

# %%
# Examine variable type
pokemon.dtypes

# checks for data type (floats, strings, integers, etc.)
# It would be useful to differentiate between categorical and numerical data (ex: Generation 1 is a category but it currently listed as an Int in Python)

# %%
# Change categorical variables to "category"

pokemon['Pokemon Number'] = pokemon['Pokemon Number'].astype('category')
pokemon['Pokemon Name'] = pokemon['Pokemon Name'].astype('category')
pokemon['Type 1'] = pokemon['Type 1'].astype('category')
pokemon['Type 2'] = pokemon['Type 2'].astype('category')
pokemon['Generation'] = pokemon['Generation'].astype('category')
pokemon['Legendary'] = pokemon['Legendary'].astype('category')

# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# astype() method converts the data type into a specific type (float,int,str, etc.)

# %%
# Examine variable type
pokemon.dtypes

# checks for data type (floats, strings, integers, etc.)

# %%
# Examine variable type of the combats data
combats.dtypes

# checks for data type (floats, strings, integers, etc.)

# %%
# Change categorical variables to "category" for the combats data
combats['First_pokemon'] = combats['First_pokemon'].astype('category')
combats['Second_pokemon'] = combats['Second_pokemon'].astype('category')
combats['Winner'] = combats['Winner'].astype('category')

# The assignment operator (=) assigns the value on the right-side to the variable on the left-side
# brackets are used to access the columns in our dataframe.
# astype() method converts the data type into a specific type (float,int,str, etc.)

# %%
# Examine variable type of the combats data
combats.dtypes

# Data type has been converted to a 'category'
# checks for data type (floats, strings, integers, etc.)

# %% [markdown]
# We may also perform data normalization or dummy coding on the data depend on the analysis tasks. For the Exploratory Data Analysis on pokemon and combats data, we don't need to apply data normalization or dummy coding at this stage.

# %% [markdown]
# ###4.Data Enrichment

# %% [markdown]
# ####4.1 Merging the combats and pokemon data

# %%
# Merge the combats and pokemon data based on the first_pokemon column
merged_data = combats.merge(pokemon, left_on = 'First_pokemon', right_on='Pokemon Number', how = 'inner')
merged_data

# Data is merged based on the values from the 'First_pokemon' and 'Pokemon Number' column
# .merge() function combines two dataframes into a single one
# data_frame1.merge(dataframe2, left_on='column', right_on'different_column', how='join_type')
# left_on and right_on specify which column to use
# how= specifices the join type (inner, outer, etc.)
# inner join type only keeps all values that match, everything else is discarded

# %%
# Merge the combats and pokemon data based on the second_pokemon column

merged_data = merged_data.merge(pokemon, left_on = 'Second_pokemon', right_on='Pokemon Number', how = 'inner')
merged_data

# Data is merged based on the values from the 'Second_pokemon' and 'Pokemon Number' column
# .merge() function combines two dataframes into a single one
# x and Y are automically added if columns have same name
# data_frame1.merge(dataframe2, left_on='column', right_on'different_column', how='join_type')
# left_on and right_on specify which column to use
# how= specifices the join type (inner, outer, etc.)
# inner join type only keeps all values that match, everything else is discarded

# %% [markdown]
# ###5.Exploring Numeric Variables

# %% [markdown]
# ####5.1 Statistics for numeric variables

# %%
# Show the statistics of a numeric variable: Attack
pokemon['Attack'].describe()

# std -> standard deviations
# mean is heavily influenced by outliers

# five-number summary
# Min -> Minimum value
# 25% -> First Quartile (Q1)
# 50% -> Second Quartile (Q2)
# 75% -> Third Quartile (Q3)
# Max -> Maximum value

# %%
# Show the statistics of two numeric variables: HP and Attack
pokemon[['HP', 'Attack']].describe()

# .describe() function shows a statistical summary
# std -> standard deviations
# mean is heavily influenced by outliers

# five-number summary
# Min -> Minimum value
# 25% -> First Quartile (Q1)
# 50% -> Second Quartile (Q2)
# 75% -> Third Quartile (Q3)
# Max -> Maximum value

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# %%
# obtain the mean and median of the Attack variable
print(pokemon['Attack'].mean(), pokemon['Attack'].median())

# () Method/Function
# [] brackets accesses a single column (series)
# print() displays data as an output

# %%
# Obtain the variance, standard deviation, and range of a numeric varaible: Attack
print("variance:", pokemon['Attack'].var(), "standard deviation:", pokemon['Attack'].std(), "range:", pokemon['Attack'].min(), pokemon['Attack'].max())

# () Method/Function
# [] brackets accesses a single column (series)
# print() displays data as an output

# %%
# IQR of Attack variable

IQR = pokemon['Attack'].quantile(0.75) - pokemon['Attack'].quantile(0.25)
print(IQR)

# program calculates the difference between the third and first quartile
# Interquartile Range: the difference between the 75th and 25th percentiles of the data.
# quantile() function is used to calculate the quantiles/percentiles between zero and one
# () Method/Function
# [] brackets accesses a single column (series)
# print() displays data as an output

# Lower Limit = Q1? 1.5*(IQR) or Minimum
# Upper Limit = Q3 + 1.5*(IQR) or Maximum

# %% [markdown]
# ####5.2 Visualization tools for numeric variables

# %%
# Boxplot of a numeric variable: Attack
import seaborn as sns # NameError: name 'sns' is not defined
snsplot = sns.boxplot(x='Attack', data = pokemon)
snsplot.set_title("Boxplot of Attack in the pokemon data set")

# A common visualization for the five-number summary (minimum,first quartile,median, third quartile, and maximum) is boxplot
# 'sns' as Seaborn library
# () Method/Function
# .boxplot() creates a box plot; x = (column), data = (data frame/source)
# .set_title sets the title of the box plot

# %%
# Boxplot of Attack of the 1st generation pokemon
# pokemon[pokemon['Generation']==1] # A condition where 'Generation' column equals "one"

snsplot = sns.boxplot(x='Attack', data = pokemon[pokemon['Generation']==1]) # Results will look into the data where Generation is equal to 1
snsplot.set_title("Boxplot of Attack of the 1st generation pokemon")

# A common visualization for the five-number summary (minimum,first quartile,median, third quartile, and maximum) is boxplot
# 'sns' as Seaborn library
# () Method/Function
# .boxplot() creates a box plot; x = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Boxplot of Attack for the Legendary/non-Legendary pokemon

snsplot = sns.boxplot(x='Attack', y='Legendary', data = pokemon) # data will look into the pokemon CSV file for all pokemon
snsplot.set_title("Boxplot of Attack for the Legendary/non-Legendary pokemon")

# A common visualization for the five-number summary (minimum, first quartile,median, third quartile, and maximum) is boxplot
# 'sns' as Seaborn library
# () Method/Function
# .boxplot() creates a box plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the box plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Histogram of a numeric variable: Attack
snsplot = sns.histplot(x='Attack', data = pokemon)
snsplot.set_title("Histogram of Attack in the pokemon data set")

# It divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# summary: a histagram shows the shape, spread, outliers, and frequency of data
# bin = interval/range of data points that are counted and displayed

# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Histogram of a numeric variable: Attack, set stat='percent'

snsplot = sns.histplot(x='Attack', data = pokemon, stat = 'percent')
snsplot.set_title("Histogram of Attack in the pokemon data set")

# It divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# summary: a histagram shows the shape, spread, outliers, and frequency of data
# count = absolute frequency, percent = relative frequency
# bin = interval/range of data points that are counted and displayed

# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source), stat = (the way data is represented... Ex: count)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Histogram of a numeric variable: Attack, set bins = 10

snsplot = sns.histplot(x='Attack', data = pokemon, bins = 10)
snsplot.set_title("Histogram of Attack in the pokemon data set")

# It divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# summary: a histagram shows the shape, spread, outliers, and frequency of data
# bin = interval/range of data points that are counted and displayed
# for bins = 10 the attack values will be divided by 10 (so you will have 10 equally-spaced bars)

# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Histogram of a numeric variable: Attack, set hue = 'Legendary'
snsplot = sns.histplot(x='Attack', data = pokemon, hue = 'Legendary')
snsplot.set_title("Histogram of Attack in the pokemon data set")

# Bins divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# summary: a histagram shows the shape, spread, outliers, and frequency of data
# bin = interval/range of data points that are counted and displayed
# hue = Splits group and assigns a different color
# count = frequency of obervations

# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Density plot of the Attack variable
snsplot = sns.histplot(x='Attack', data = pokemon, kde = True)
snsplot.set_title("Histogram of Attack in the pokemon data set")

# It divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# summary: a histagram shows the shape, spread, outliers, and frequency of data
# bin = interval/range of data points that are counted and displayed

# kde = True (Kernel Density Estimate) which is a curve overlaying the data, it helps visualize the shape of the data
# Right Skew- Most Data is closer to the left
# No Skew - Looks like a normal curve
# Left Skew- Most Data is closer the right


# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %% [markdown]
# #### Exercises

# %%
# Show the statistics of a numeric variable: Defense

pokemon['Defense'].describe()

# std -> standard deviations
# mean is heavily influenced by outliers

# five-number summary
# Min -> Minimum value
# 25% -> First Quartile (Q1)
# 50% -> Second Quartile (Q2)
# 75% -> Third Quartile (Q3)
# Max -> Maximum value

# %%
# obtain the mean and median of the Defense variable

print(pokemon['Defense'].mean(), pokemon['Defense'].median())

# () Method/Function
# [] brackets accesses a single column (series)
# print() displays data as an output

# %%
# Obtain the variance, standard deviation, and range of a numeric varaible: Defense

print("variance:", pokemon['Defense'].var(), "standard deviation:", pokemon['Defense'].std(), "range:", pokemon['Defense'].min(), pokemon['Defense'].max())

# () Method/Function
# [] brackets accesses a single column (series)
# print() displays data as an output

# %%
# IQR of Defense variable

IQR = pokemon['Defense'].quantile(0.75) - pokemon['Defense'].quantile(0.25)
print(IQR)

# program calculates the difference between the third and first quartile
# Interquartile Range: the difference between the 75th and 25th percentiles of the data (it measures the spread of the middle 50% of values).
# quantile() function is used to calculate the quantiles/percentiles between zero and one
# () Method/Function
# [] brackets accesses a single column (series)
# print() displays data as an output

# Lower Limit = Q1? 1.5*(IQR) or Minimum
# Upper Limit = Q3 + 1.5*(IQR) or Maximum

# %% [markdown]
# Q1. When would it make more sense to use the median instead of the mean for the measure of center? <br>
#
# It would make more sense to use the median instead of the mean (for the measure of the center) when there are **extreme outliers**. The median would not be affected by the outliers (as long as you do not remove the the data).
#
# **Lecture Slide Notes:**
# <br>
# Central Tendency- The mean is highly sensitive to outliers, or values that are typically high or
# low in relation to the majority of data. Because the mean is sensitive to outliers, it is more likely to be shifted higher or lower by a small number of extreme values.

# %%
# Boxplot of Defense of all pokemon

import seaborn as sns # NameError: name 'sns' is not defined
snsplot = sns.boxplot(x='Defense', data = pokemon)
snsplot.set_title("Boxplot of Defense of all pokemon")

# A common visualization for the five-number summary (minimum,first quartile,median, third quartile, and maximum) is boxplot
# 'sns' as Seaborn library
# () Method/Function
# .boxplot() creates a box plot; x = (column), data = (data frame/source)
# .set_title sets the title of the box plot

# %%
# Boxplot of Defense of the Dragon type pokemon
# pokemon[pokemon['Type 1']=='Dragon'] # A condition where 'Defense' column equals "Dragon"

snsplot = sns.boxplot(x='Defense', data = pokemon[(pokemon['Type 1']=='Dragon') | (pokemon['Type 2']=='Dragon')]) # Results will look into the data where Type 1 OR Type 2 is equal to 'Dragon'
snsplot.set_title("Boxplot of Defense of the Dragon type pokemon")

# Parenthesis indicating conditions, Vertical Bar/Pipe Symbol joins the two conditions with "OR"
# A common visualization for the five-number summary (minimum, first quartile, median, third quartile, and maximum) is boxplot
# 'sns' as Seaborn library
# () Method/Function
# .boxplot() creates a box plot; x = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# Conditions help select rows (i.e., data records) from the data, and boxplot is created for a column (i.e., data variable).

# Lab 2 Example:

# Obtain combats that include pokemon 7 (i.e., First_pokemon = 7 or Second_pokemon = 7)

# combats[(combats['First_pokemon'] ==7) | (combats['Second_pokemon'] ==7)]

# %%
# Boxplot of Defense by each pokemon Generation (set y='Generation')
snsplot = sns.boxplot(x='Defense', y='Generation', data = pokemon) # data will look into the pokemon CSV file for all pokemon
snsplot.set_title("Boxplot of Defense by each pokemon Generation")

# A common visualization for the five-number summary (minimum, first quartile,median, third quartile, and maximum) is boxplot
# 'sns' as Seaborn library
# () Method/Function
# .boxplot() creates a box plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the box plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Histogram of a numeric variable: Defense, set stat='percent'

snsplot = sns.histplot(x='Defense', data = pokemon, stat = 'percent')
snsplot.set_title("Histogram of Defense in the pokemon data set")

# Bins divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# summary: a histagram shows the shape, spread, outliers, and frequency of data
# count = absolute frequency, percent = relative frequency
# bin = interval/range of data points that are counted and displayed

# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source), stat = (the way data is represented... Ex: count)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %%
# Density plot of the Defense variable
snsplot = sns.histplot(x='Defense', data = pokemon, kde = True)
snsplot.set_title("Histogram of Defense in the pokemon data set")

# It divides the variable's values into a predefined number of portions or bins that act as containers for values
# The histogram is composed of a series of bars with heights indicating the count, or frequency of values falling within each of the equal width bins partitioning the values.
# The vertical lines that separate the bars, as labeled on the
# horizontal axis, indicate the start and end points of the range of values for the bin
# summary: a histagram shows the shape, spread, outliers, and frequency of data
# bin = interval/range of data points that are counted and displayed

# kde = True (Kernel Density Estimate) which is a curve overlaying the data, it helps visualize the shape of the data
# Right Skew- Most Data is closer to the left
# No Skew - Looks like a normal curve
# Left Skew- Most Data is closer the right


# 'sns' as Seaborn library
# () Method/Function
# .histplot() creates a histogram plot; x = (column)... y = (column)...etc, data = (data frame/source)
# .set_title sets the title of the histogram plot
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)

# %% [markdown]
# Q2. Is the Defense variable distribution skewed? Explain why or why not.<br>
#
# The distribution appears to be a "Right Skew." <br>
# The values on the left appear to be greater compared to the right side (This is the general characteristic of a "Right Skew.")<br>
#
# ![image.png](data:image/png;base64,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)

