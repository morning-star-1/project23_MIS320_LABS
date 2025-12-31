# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS320 Lab 4: Exploratory Data Analysis (2)
# ---
#

# %% [markdown]
# ##Pokemon Data Example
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
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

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

# %%
# Show the tail rows
pokemon.tail()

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

# %%
# Show the tail rows of the combats data
combats.tail()

# %%
# Show the number of rows for the combats data
len(combats)

# %%
# Examine the index of the combats data
combats.index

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
pokemon.rename(columns={'#':'Pokemon Number', 'Name':'Pokemon Name'}, inplace = True)
pokemon

# %% [markdown]
# ####2.2 Addressing missing values

# %%
# Examine missing values
pokemon.isnull().sum()

# %%
# Set missing values as none
pokemon = pokemon.fillna('None')

# %%
# Examine missing values again
pokemon.isnull().sum()

# %%
# Examine missing values for the combats data
combats.isnull().sum()

# %% [markdown]
# ####2.3 Handling deduplicate data

# %%
# Examine duplicate data (by applying sum())
pokemon.duplicated().sum()

# %%
# Examine duplicate data (by applying sum()) for the combats data
combats.duplicated().sum()

# %%
# Drop duplicate rows from the combats data
combats = combats.drop_duplicates()
combats

# %%
# Examine duplicate data (by applying sum()) for the combats data
combats.duplicated().sum()

# %% [markdown]
# ####2.4 Reindexing data

# %%
# Reindex the combats data
combats = combats.reset_index(drop=True)
combats

# %% [markdown]
# ###3.Data Transformation <br>

# %% [markdown]
# ####3.1 Transforming the Winner column

# %%
# Find combats that first pokemon wins
combats['First_pokemon']==combats['Winner']

# %%
# Select combats that first pokemon wins and set Winner = 1
# set Winner = 2 for the remaining combats
combats.loc[combats['First_pokemon']==combats['Winner'],'Winner'] = 1
combats.loc[combats['Second_pokemon']==combats['Winner'],'Winner'] = 2
combats

# %% [markdown]
# ####3.2 Type conversion

# %%
# Examine variable type
pokemon.dtypes

# %%
# Change categorical variables to "category"
pokemon['Pokemon Number'] = pokemon['Pokemon Number'].astype('category')
pokemon['Pokemon Name'] = pokemon['Pokemon Name'].astype('category')
pokemon['Generation'] = pokemon['Generation'].astype('category')
pokemon['Type 1'] = pokemon['Type 1'].astype('category')
pokemon['Type 2'] = pokemon['Type 2'].astype('category')
pokemon['Legendary'] = pokemon['Legendary'].astype('category')

# %%
# Examine variable type
pokemon.dtypes

# %%
# Examine variable type of the combats data
combats.dtypes

# %%
# Change categorical variables to "category" for the combats data
combats['First_pokemon'] = combats['First_pokemon'].astype('category')
combats['Second_pokemon'] = combats['Second_pokemon'].astype('category')
combats['Winner'] = combats['Winner'].astype('category')

# %%
# Examine variable type of the combats data
combats.dtypes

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

# %%
# Merge the combats and pokemon data based on the second_pokemon column
merged_data = merged_data.merge(pokemon, left_on = 'Second_pokemon', right_on='Pokemon Number', how = 'inner')
merged_data

# %% [markdown]
# ###5.Exploring Numeric Variables

# %% [markdown]
# ####5.1 Statistics for numeric variables

# %%
# Show the statistics of a numeric variable: Attack
pokemon['Attack'].describe()

# %%
# Show the statistics of two numeric variables: HP and Attack
pokemon[['HP','Attack']].describe()

# %%
# obtain the mean and median of the Attack variable
print(pokemon['Attack'].mean(), pokemon['Attack'].median())

# %%
# Obtain the variance, standard deviation, and range of a numeric varaible: Attack
print("variance: ", pokemon['Attack'].var(), "standard deviation: ", pokemon['Attack'].std(), "range: ", pokemon['Attack'].min(), pokemon['Attack'].max())

# %%
# IQR of Attack variable
IQR = pokemon['Attack'].quantile(0.75) - pokemon['Attack'].quantile(0.25)
print("IQR:", IQR)

# %% [markdown]
# ####5.2 Visualizing numeric variables

# %%
# Boxplot of a numeric variable: Attack
snsplot = sns.boxplot(x='Attack', data = pokemon)
snsplot.set_title("Boxplot of Attack in the pokemon data set")
snsplot.set_xlim([0, 200])

# %%
# Boxplot of Attack of the 1st generation pokemon
snsplot = sns.boxplot(x='Attack', data = pokemon[pokemon['Generation']==1])
snsplot.set_title("Boxplot of Attack of the 1st generation pokemon")
snsplot.set_xlim([0, 200])

# %%
# Boxplot of Attack for the Legendary/non-Legendary pokemon
snsplot = sns.boxplot(x='Attack', y='Legendary', data=pokemon)
snsplot.set_title("Boxplot of Attack for the Legendary/non-Legendary pokemon")

# %%
# Histogram of a numeric variable: Attack
snsplot = sns.histplot(x='Attack', data = pokemon)
snsplot.set_title("Histogram of Attack in the pokemon data set")

# %%
# Histogram of a numeric variable: Attack, set stat='percent'
snsplot = sns.histplot(x='Attack', data = pokemon, stat='percent')
snsplot.set_title("Histogram of Attack in the pokemon data set")

# %%
# Histogram of a numeric variable: Attack, set bins = 10
snsplot = sns.histplot(x='Attack', data = pokemon, stat='percent', bins = 10)
snsplot.set_title("Histogram of Attack in the pokemon data set")

# %%
# Histogram of a numeric variable: Attack, set hue = 'Legendary'
snsplot = sns.histplot(x='Attack', data = pokemon, hue = 'Legendary')
snsplot.set_title("Histogram of Attack in the pokemon data set")

# %%
# Density plot of the Defense variable
snsplot = sns.histplot(x='Attack', data = pokemon, kde=True)
snsplot.set_title("Histogram of Attack in the pokemon data set")

# %% [markdown]
# ### 6 Exploring Categorical Variables

# %% [markdown]
# ####6.1 Statistics for categorical variables

# %%
# Show the statistics of a categorical variable: Type 1
pokemon['Type 1'].describe()

# .describe() function shows a summary of data, shows different results for numerical or categorical data (can be set with .dtype)
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# pokemon.dtypes

# checks for data type (floats, strings, integers, etc.)
# It would be useful to differentiate between categorical and numerical data (ex: Generation 1 is a category but it currently listed as an Int in Python)

# top = mode

# %%
# Show the counts of unique pokemon types
pokemon['Type 1'].value_counts()

# .value_counts() function shows the occurences of unique values, Ex: 'Water' appears 'x amount of times'
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# %%
# Show the proportion of unique pokemon types
pokemon['Type 1'].value_counts(normalize=True)

# .value_counts() function shows the occurences of unqiue values, Ex: 'Water' appears 'x amount of times'
# normalize=True instead of showing the frequency, the proportion (part/whole) is shown (out of the total)
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)

# %% [markdown]
# ####6.2 Visualizing categorical variables

# %%
# Show the countplot of Type 1 variable
snsplot = sns.countplot(x='Type 1', data=pokemon)
snsplot.set_xticklabels(snsplot.get_xticklabels(), rotation=40, ha="right")
snsplot.set_title("countplot of Type 1 in the pokemon data set")

# 'sns' as Seaborn library
# () Method/Function
# .set_title sets the title of the box plot
# .countplot() creates a bar plot; x = (column), data = (data frame/source)
# .set_xticklabels sets the x-axis ticks (label, rotation = ...etc)
# rotation = sets the axis label ticks to rotate by a certain degree
# ha = (horizontal alignment) left, right, center to align text
# count = frequency of obervations

# .countplot() will help examine relationships among categorical variables
# 'x' is a Categorical variable

# %%
# Show the countplot of Type 1 variable, set hue='Legendary'
snsplot = sns.countplot(x='Type 1', data=pokemon, hue='Legendary')
snsplot.set_xticklabels(snsplot.get_xticklabels(), rotation=40, ha="right")
snsplot.set_title("countplot of Type 1 in the pokemon data set")

# 'sns' as Seaborn library
# () Method/Function
# .set_title sets the title of the box plot
# .countplot() creates a bar plot; x = (column), data = (data frame/source)
# .set_xticklabels sets the x-axis ticks (label, rotation = ...etc)
# rotation = sets the axis label ticks to rotate by a certain degree
# ha = (horizontal alignment) left, right, center to align text
# hue = Splits group and assigns a different color
# count = frequency of obervations

# .countplot() will help examine relationships among categorical variables
# 'x' is a Categorical variable

# %%
# Show the countplot of Legendary variable
snsplot = sns.countplot(x='Legendary', data=pokemon)
snsplot.set_title("countplot of Legendary in the pokemon data set")

# 'sns' as Seaborn library
# () Method/Function
# .set_title sets the title of the box plot
# .countplot() creates a bar plot; x = (column), data = (data frame/source)
# count = frequency of obervations

# .countplot() will help examine relationships among categorical variables
# 'x' is a Categorical variable

# %% [markdown]
# ####6.3 Grouping

# %%
# Create groups based on Type 1 variable
grouped = pokemon.groupby('Type 1')
grouped

# () Method/Function
# .groupby() function groups data in one or more columns (split, apply, combine)

# %%
# Get a summary of the size of all the groups
grouped.size()

# () Method/Function
# .size() function returns the size of each group in a grouped object (returns total element of rows) aka how many times a 'group' appears

# %%
# Get the data in one specific group: 'Water' type pokemon
grouped.get_group('Water')

# () Method/Function
# .get_group() function retrieves a specific group from the grouped object (returns total element of rows) aka how many times a specific 'group' appears

# %%
# Apply the mean function on each group
grouped.mean(numeric_only=True)

# () Method/Function
# .mean() calculates the mean of a Series or DataFrame
# numeric_only =True represents numbers (floats, integers, etc.) for calculation

# %%
# Apply the describe function on each group
grouped.describe()

# This particular example demonstrates .describe() used to describe each variable in the group
# If you wanted to focus on one variable you would do: grouped.describe()['name of variable']
# understand that that, for example, the Bug group has a mean of 56 out of the 69 Bug Types

# () Method/Function
# .describe() function shows a (categorical/statistical) summary of data, shows different results for numerical or categorical data (can be set with .dtype)

# %%
# Group by both Type 1 and Legendary variable values
grouped2 = pokemon.groupby(['Type 1', 'Legendary'])
grouped2

# () Method/Function
# .groupby() function groups data in one or more columns (split, apply, combine)
# Remember that groupby function is only for categorical data
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Get a summary of the size of all the groups
grouped2.size()

# () Method/Function
# .size() function returns the size of each group in a grouped object (returns total element of rows) aka how many times a 'group' appears

# %%
# Get the data in one specific group
grouped2.get_group(('Water', True))

# Tuple is used for grouping multiple columns
# outer parentheses call function, inner is the tuple
# True represents the Boolean values for the specific group (it is important to remeber that group2 was specificially grouped with lengendary)

# () Method/Function
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# .get_group() function retrieves a specific group from the grouped object (returns total element of rows) aka how many times a specific 'group' appears

# %%
# Apply the describe function on each group
grouped2.describe()

# This particular example demonstrates .describe() used to describe each variable in the group
# If you wanted to focus on one variable you would do: grouped.describe()['name of variable']
# Understand that, for example, the Bug group has a mean of 56 out of the 69 Bug Types
# Understand that, the Bug type had no legendarys, but Dark type had both

# () Method/Function
# .describe() function shows a (categorical/statistical) summary of data, shows different results for numerical or categorical data (can be set with .dtype)

# %% [markdown]
# ####6.4 Discretization and binning

# %%
# Split the data into 3 bins
bins = pd.cut(pokemon['Attack'], bins=3)
bins

# binning or discretization: discretization is a means of slicing
# up continuous data into a set of "bins", where each bin represents a range
# of the continuous value, and the data points are then placed into the
# appropriate bin?hence the term "binning".

# In this example:
# (4.815, 66.667] < (66.667, 128.333] < (128.333, 190.0]

# () Method/Function
# .cut() function divides values of a column into bins
# bins= is the number, list, or array to define the boundary/range of each bin
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Split the data into 3 bins, set labels=['low','medium','high']
bins = pd.cut(pokemon['Attack'], bins=3, labels=['low','medium','high'])
bins

# binning or discretization: discretization is a means of slicing
# up continuous data into a set of "bins", where each bin represents a range
# of the continuous value, and the data points are then placed into the
# appropriate bin?hence the term "binning".

# In this example:
# low < medium < high

# () Method/Function
# .cut() function divides values of a column into bins
# bins= is the number, list, or array to define the boundary/range of each bin
# labels= used to name the bins, rather than the default of intervals
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Split the data into 3 bins with specific ranges (5.0, 75.0], (75.0, 167.5], (167.5, 190.0]
bins = pd.cut(pokemon['Attack'], bins=[5,75,167.5,190], labels=['low','medium','high'])
bins

# binning or discretization: discretization is a means of slicing
# up continuous data into a set of "bins", where each bin represents a range
# of the continuous value, and the data points are then placed into the
# appropriate bin?hence the term "binning".

# In this example:
# low < medium < high
# bin1 -> 5 to 75, bin2 -> 75 to 167.5, bin3 -> 167.5 to 190.0

# () Method/Function
# .cut() function divides values of a column into bins
# bins= is the number, list, or array to define the boundary/range of each bin
# labels= used to name the bins, rather than the default of intervals
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# While binning our data can make certain parts of the analysis
# easier, keep in mind that it will reduce the information in that
# variable since the granularity is reduced.

# %% [markdown]
# ### 7.Exploring Relationships of Multiple Variables

# %%
# Scatter plot two numeric variables: Attack and Defense
snsplot = sns.scatterplot(x='Attack', y= 'Defense', data=pokemon)
snsplot.set_title("Scatterplot of Attack and Defense")

# .scatterplot() creates a scatter plot; x = (column), data = (data frame/source)
# .set_title sets the title of the scatter plot
# both Variable must be numerical

# %%
# Scatter plot two numeric variables: Attack and Defense, set hue='Legendary'
snsplot = sns.scatterplot(x='Attack', y= 'Defense', data=pokemon,hue='Legendary')
snsplot.set_title("Scatterplot of Attack and Defense")

# .scratterplot() creates a scatter plot; x = (column), data = (data frame/source)
# .set_title sets the title of the scatter plot
# hue = Splits group and assigns a different color
# Both Variables must be numerical

# %%
# Generate correlation coefficients of two numeric variables in a 2x2 matrix: Attack and Defense
# corr() lies between -1 and 1. zero means no correlation. 1 or -1 indicates full correlation
# positive value means positive correlation and negative values mean negative relationships
pokemon[['Attack','Defense']].corr()

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Generate the correlation matrix of all numeric variables
pokemon.corr(numeric_only=True)

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship

# numeric_only =True represents numbers (floats, integers, etc.) for calculation
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Generate 2D scatter plots (pairplot)
sns.pairplot(data = pokemon)

# x and y axis are numeric variables

# 'sns' as Seaborn library
# () Method/Function
# .pairplot() function creates multiple scatterplots for each pair of data specified, (diagonal values are typically represented by a histogram or kernel density estimate)

# %%
# Create a heatmap for the correlation matrix
snsplot = sns.heatmap(pokemon.corr(numeric_only=True), annot=True)
snsplot.set_title("heatmap of correlation matrix")

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship


# 'sns' as Seaborn library
# .heatmap()  creates a heat map; the higher the value the lighter the color  data = (data frame/source)
# annot = True specifies that the actual numeric value should be used (otherwise it would show blocks of colors)
# numeric_only =True represents numbers (floats, integers, etc.) for calculation
# .set_title sets the title of the scatter plot

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Create a heatmap showing the mean values for each group
snsplot = sns.heatmap(grouped.mean(numeric_only=True), annot=True)
snsplot.set_title("heatmap of the mean values")

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship


# 'sns' as Seaborn library
# .heatmap()  creates a heat map; the higher the value the lighter the color  data = (data frame/source)
# .mean() calculates the mean of a Series or DataFrame
# annot = True specifies that the actual numeric value should be used (otherwise it would show blocks of colors)
# numeric_only =True represents numbers (floats, integers, etc.) for calculation
# .set_title sets the title of the scatter plot

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Joint plot two numeric variables: Attack and Defense
snsplot = sns.jointplot(x='Attack', y= 'Defense', data=pokemon)

# () Method/Function
# 'sns' as Seaborn library
# .jointplot() creates a joint plot; x = (column), y = (coulmn), data = (data frame/source)

# This example produces a scatter plot (default) and contains histograms on the outside

# %%
# Joint plot two numeric variables: Attack and Defense, set kind='hex' (use hexbins for plot)
snsplot = sns.jointplot(x='Attack', y= 'Defense', data=pokemon, kind='hex')

# () Method/Function
# 'sns' as Seaborn library
# .jointplot() creates a joint plot; x = (column), y = (coulmn), data = (data frame/source)
# kind= specifies the kind of plot (scatter, reg, hex, kde, hist, etc.)

# This example produces a plot that uses hexbins and contains histograms on the outside
# For a hexbin plot, darker = more data points
# lighter = less data points

# %%
# Joint plot two numeric variables: Attack and Defense, set kind='reg' (plot a regression)
snsplot = sns.jointplot(x='Attack', y= 'Defense', data=pokemon, kind='reg')

# () Method/Function
# 'sns' as Seaborn library
# .jointplot() creates a joint plot; x = (column), y = (coulmn), data = (data frame/source)
# kind= specifies the kind of plot (scatter, reg, hex, kde, hist, etc.)

# This example produces a regression plot and contains histograms with kde (Kernel Density Estimate) on the outside
# For a regression plot, it gives you the line to help you better visual the trends in the data (/ looks like a positive correlation)

# %%
# Examine relationships between numeric and categorical variables: Boxplot of Attack based on pokemon type.
snsplot = sns.boxplot(x='Attack', y= 'Type 1', data = pokemon)
snsplot.set_title("Boxplot of Attack based on pokemon type")

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'Attack' is the Numeric variable, 'Type 1' is the Categorical variable

# %%
# Examine relationships between numeric and categorical variables: boxplot of Attack based on pokemon type for Legendary and non-Legendary pokemon.

snsplot = sns.boxplot(x='Attack', y= 'Type 1', data = pokemon, hue='Legendary')
snsplot.set_title("boxplot of Attack based on pokemon type for Legendary and non-Legendary pokemon.")

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# hue = Splits group and assigns a different color
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'Attack' is the Numeric variable, 'Type 1' is the Categorical variable

# %%
# Examine relationships between numeric and categorical variables: violinplot of Attack based on pokemon Generation for Legendary and non-Legendary pokemon.
snsplot = sns.violinplot(x='Attack', y= 'Generation', data = pokemon, hue='Legendary')
snsplot.set_title("violinplot of Attack based on pokemon Generation for Legendary and non-Legendary pokemon.")

# 'sns' as Seaborn library
# .violinplot() creates a violin plot; x = (column), y = (column), data = (data frame/source)
# hue = Splits group and assigns a different color
# .set_title sets the title of the scatter plot
# .violinplot() is quantitative data only
# 'Attack' is the Numeric variable, 'Generation' is also Numeric variable which meets the conditions for this plot

# %% [markdown]
# ### Exercises: compare the Pokemon that win versus lose in combats

# %%
# Get the merged data
# merged_data = merged_data.merge(pokemon, left_on = 'Second_pokemon', right_on='Pokemon Number', how = 'inner')
merged_data

# Comparing the winner

# Data is merged based on the values from the 'Second_pokemon' and 'Pokemon Number' column
# .merge() function combines two dataframes into a single one
# x and Y are automically added if columns have same name
# data_frame1.merge(dataframe2, left_on='column', right_on'different_column', how='join_type')
# left_on and right_on specify which column to use
# how= specifices the join type (inner, outer, etc.)
# inner join type only keeps all values that match, everything else is discarded

# %%
# Extract data for the winning and losing pokemon
first_win_df = merged_data[merged_data['Winner']==1] # Where Winner is the 1st Pokemon
second_win_df = merged_data[merged_data['Winner']==2] # Where Winner is the 2nd Pokemon
# Splits data into two parts, displays all values for Winner 1 and Winner 2
win_part1 = first_win_df.loc[:,'Pokemon Number_x':'Legendary_x']
# Information from Winner 1 (x)
win_part2 = second_win_df.loc[:,'Pokemon Number_y':'Legendary_y']
# Information from Winner 2 (y)
lose_part1 = first_win_df.loc[:,'Pokemon Number_y':'Legendary_y']
# Information from Defeated 1 (x)
lose_part2 = second_win_df.loc[:,'Pokemon Number_x':'Legendary_x']
# Information from Defeated 2 (y), Which is Pokemon 1 "_x" in the case that Pokemon 2 Won
rename_x = {'Pokemon Number_x':'Pokemon Number','Pokemon Name_x':'Pokemon Name','Type 1_x':'Type 1','Type 2_x':'Type 2','HP_x':'HP','Attack_x':'Attack','Defense_x':'Defense','Sp. Atk_x':'Sp. Atk','Sp. Def_x':'Sp. Def','Speed_x':'Speed','Generation_x':'Generation','Legendary_x':'Legendary'}
rename_y = {'Pokemon Number_y':'Pokemon Number','Pokemon Name_y':'Pokemon Name','Type 1_y':'Type 1','Type 2_y':'Type 2','HP_y':'HP','Attack_y':'Attack','Defense_y':'Defense','Sp. Atk_y':'Sp. Atk','Sp. Def_y':'Sp. Def','Speed_y':'Speed','Generation_y':'Generation','Legendary_y':'Legendary'}
# General Renaming of the values to prepare to combine the data
win_part1.rename(columns=rename_x,inplace=True)
lose_part2.rename(columns=rename_x,inplace=True)
win_part2.rename(columns=rename_y,inplace=True)
lose_part1.rename(columns=rename_y,inplace=True)
# Renaming the data for our DataFrames
win = pd.concat([win_part1, win_part2],axis=0)
lose = pd.concat([lose_part1, lose_part2],axis=0)
# Preparing to Combine our data to distinguish the information from the Winner/Loser

# win_part1 & win_part2 collectively represent the Winning Pokemon (Because if Pokemon 1 (X) Wins then Pokemon 2 (Y) had to lose)
# win_part1 is extracting the wins based on those two outcomes... If Pokemon 2 (Y) Wins then Pokemon 1 (X) had to lose)
# lose_part1 & lose_part2 collectively represent the Defeated Pokemon for similar reasons as the above

# .loc[row, columns] or .loc[row1,row2,row3], ['column 1','column 2']] or .loc[1:3, 'col1':'col3']
# colon (:) represents all rows SO [:,'x':'y'] would mean all rows, and column 'x' and 'y' only
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)
# () Method/Function
# brackets accesses a single column (Series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# Lists -> ordered, multiple rows and columns, indexing, new series/dataframe, conditions
# Tuples -> Immutable (cannot be altered) requires a pair or group, slicing
# Dictionaries -> Apply operations to columns, transform/replace values, create series/dataframe
# inplace = False, is default, True will change original dataset
# axis = 0 -> Rows, and axis = 1 -> Columns
# 'pd' as pandas
# .rename() function changes the name of the rows (index) or columns in a DataFrame (can help keep original data)
# .concat() function concatenates (combines), 2 or more DataFrames or Series (in this case for the rows vertically). Columns would be horizontal

# %%
# Combine the win and lose dataframe
pokemon_combats = pd.concat([win,lose],axis=0)
pokemon_combats

# 'pd' as pandas
# .concat() function concatenates (combines), 2 or more DataFrames or Series (in this case for the rows vertically). Columns would be horizontal
# axis = 0 -> Rows, and axis = 1 -> Columns
# () Method/Function
# brackets accesses a single column (Series)
# double brackets acesses multiple columns (DataFrame)

# This Displays all Winners First Half, and the Defeated Second Half Pokemon afterwards

# %%
# Reindex
pokemon_combats = pokemon_combats.reset_index(drop=True)
pokemon_combats

# We want to have an index starting at 'zero' as good pratice, currently it is skipping around

# .reset_index () function resets the index to reorder the dataframe
# drop=True will change the original dataframe and remove the old index (otherwise the other index would have been kept)

# %%
# Add a 'Winner' column that indicates whether each pokemon win or lose in a battle
pokemon_combats.loc[0:48048,'Winner'] = 'win' # 1st Half will Win
pokemon_combats.loc[48048:,'Winner'] = 'lose' # 2nd Half to the end will be the Defeated Pokemon
pokemon_combats

# .loc[row, columns] or .loc[row1,row2,row3], ['column 1','column 2']] or .loc[1:3, 'col1':'col3']
# colon (:) represents all rows SO [row:row,'x'] would mean the range between two rows, and 'x' only
# [:,'x':'y'] would mean all rows, and column 'x' and 'y' only
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)
# brackets accesses a single column (Series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# Lists -> ordered, multiple rows and columns, indexing, new series/dataframe, conditions
# Tuples -> Immutable (cannot be altered) requires a pair or group, slicing
# Dictionaries -> Apply operations to columns, transform/replace values, create series/dataframe

# %%
# Boxplot comparing the 'HP' variable of pokemon win vs lose in combats.
snsplot = sns.boxplot(x='HP', y='Winner', data=pokemon_combats)
snsplot.set_title("Boxplot comparing the 'HP' variable of pokemon win vs lose in combats")

# In this exercise, we notice that the HP has a slightly higher value for the Winners comparing the Defeated Pokemon

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'x' is the Numeric variable, 'Winner' is the Categorical variable

# %%
# Boxplot comparing the 'Attack' variable of pokemon win vs lose in combats.
snsplot = sns.boxplot(x='Attack', y='Winner', data=pokemon_combats)
snsplot.set_title("Boxplot comparing the 'Attack' variable of pokemon win vs lose in combats.")

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'x' is the Numeric variable, 'Winner' is the Categorical variable

# %%
# Boxplot comparing the 'Defense' variable of pokemon win vs lose in combats
snsplot = sns.boxplot(x='Defense', y='Winner', data=pokemon_combats)
snsplot.set_title("Boxplot comparing the 'Defense' variable of pokemon win vs lose in combats")

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'x' is the Numeric variable, 'Winner' is the Categorical variable

# %%
# Boxplot comparing the 'Speed' variable of pokemon win vs lose in combats
snsplot = sns.boxplot(x='Speed', y='Winner', data=pokemon_combats)
snsplot.set_title("Boxplot comparing the 'Speed' variable of pokemon win vs lose in combats")

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'x' is the Numeric variable, 'Winner' is the Categorical variable

# %%
# Boxplot comparing the 'Sp. Atk' variable of pokemon win vs lose in combats
snsplot = sns.boxplot(x='Sp. Atk', y='Winner', data=pokemon_combats)
snsplot.set_title("Boxplot comparing the 'Sp. Atk' variable of pokemon win vs lose in combats")

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'x' is the Numeric variable, 'Winner' is the Categorical variable

# %%
# Boxplot comparing the 'Sp. Def' variable of pokemon win vs lose in combats
snsplot = sns.boxplot(x='Sp. Def', y='Winner', data=pokemon_combats)
snsplot.set_title("Boxplot comparing the 'Sp. Def' variable of pokemon win vs lose in combats")

# 'sns' as Seaborn library
# .boxplot() creates a box plot; x = (column), y = (column), data = (data frame/source)
# .set_title sets the title of the box plot
# .boxplot will help examine relationships between numeric and categorical variables in this example
# 'x' is the Numeric variable, 'Winner' is the Categorical variable

# %% [markdown]
# **Q1. Compare the boxplots. Which variable shows the greatest difference between the 'win' and 'lose' groups? <br>**
#
# The Variable that showed the greatest difference between the 'win' and 'lose' groups was the 'Speed' Variable.
#
# The Median of the 'Speed' Variable varied greatly.

# %%
# Countplot comparing the Type 1 variable of pokemon win vs lose in combats
snsplot = sns.countplot(x='Type 1', data=pokemon_combats, hue='Winner')
snsplot.set_xticklabels(snsplot.get_xticklabels(), rotation=90, ha="right")
snsplot.set_title("Countplot comparing the Type 1 variable of pokemon win vs lose in combats")

# 'sns' as Seaborn library
# () Method/Function
# .set_title sets the title of the box plot
# .countplot() creates a bar plot; x = (column), y = (column) data = (data frame/source)
# .set_xticklabels sets the x-axis ticks (label, rotation = ...etc)
# rotation = sets the axis label ticks to rotate by a certain degree
# ha = (horizontal alignment) left, right, center to align text
# hue = Splits group and assigns a different color
# count = frequency of obervations

# .countplot() will help examine relationships among categorical variables
# 'x' is a Categorical variable

# %%
# Group by both Type 1 and Winner values
grouped_value = pokemon_combats.groupby(['Type 1', 'Winner'])
grouped_value

# () Method/Function
# .groupby() function groups data in one or more columns (split, apply, combine)
# Remember that groupby function is only for categorical data
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Get a summary of the size of all the groups
grouped_value.size()

# () Method/Function
# .size() function returns the size of each group in a grouped object (returns total element of rows) aka how many times a 'group' appears

# %% [markdown]
# **Q2. Which pokemon type has the highest win rate? <br>**
# The Pokemon with the highest win rate is the 'Flying' Type Pokemon.
# <br>
# Flying type. Win rate = 353/(353+114)

# %%
# Apply the mean function on each group
grouped_value.mean(numeric_only=True)

# () Method/Function
# .mean() calculates the mean of a Series or DataFrame
# numeric_only =True represents numbers (floats, integers, etc.) for calculation

# %%
# Create a heatmap showing the mean values for each group
import matplotlib.pyplot as plt
plt.figure(figsize=(10,10))
snsplot = sns.heatmap(grouped_value.mean(numeric_only=True), annot=True)
snsplot.set_title("heatmap of the mean values")

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship

# 'sns' as Seaborn library
# 'plt' as Matplot library
# .figure() creates a new figure or adjusts an existing one
# figsize= adjusts width and height of the figure in inches
# .heatmap()  creates a heat map; the higher the value the lighter the color  data = (data frame/source)
# .mean() calculates the mean of a Series or DataFrame
# annot = True specifies that the actual numeric value should be used (otherwise it would show blocks of colors)
# numeric_only =True represents numbers (floats, integers, etc.) for calculation
# .set_title sets the title of the scatter plot

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Group by both Winner and Legendary values
grouped_value2 = pokemon_combats.groupby(['Legendary', 'Winner'])
grouped_value2

# () Method/Function
# .groupby() function groups data in one or more columns (split, apply, combine)
# Remember that groupby function is only for categorical data
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Get a summary of the size of all the groups
grouped_value2.size()

# () Method/Function
# .size() function returns the size of each group in a grouped object (returns total element of rows) aka how many times a 'group' appears

# %%
# Apply the mean function on each group
grouped_value2.mean(numeric_only=True)

# () Method/Function
# .mean() calculates the mean of a Series or DataFrame
# numeric_only =True represents numbers (floats, integers, etc.) for calculation

# %%
# Create a heatmap showing the mean values for each group
snsplot = sns.heatmap(grouped_value2.mean(numeric_only=True), annot=True)
snsplot.set_title("heatmap of the mean values")

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship


# 'sns' as Seaborn library
# .heatmap()  creates a heat map; the higher the value the lighter the color  data = (data frame/source)
# .mean() calculates the mean of a Series or DataFrame
# annot = True specifies that the actual numeric value should be used (otherwise it would show blocks of colors)
# numeric_only =True represents numbers (floats, integers, etc.) for calculation
# .set_title sets the title of the scatter plot

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Joint plot two numeric variables: Attack and Defense, set kind='reg' (plot a regression)
snsplot = sns.jointplot(x='Attack', y= 'Defense', data=pokemon_combats, kind='reg')

# () Method/Function
# 'sns' as Seaborn library
# .jointplot() creates a joint plot; x = (column), y = (coulmn), data = (data frame/source)
# kind= specifies the kind of plot (scatter, reg, hex, kde, hist, etc.)

# This example produces a regression plot and contains histograms with kde (Kernel Density Estimate) on the outside
# For a regression plot, it gives you the line to help you better visual the trends in the data (/ looks like a positive correlation)

# %%
# Generate the correlation matrix of all numeric variables
pokemon_combats.corr(numeric_only=True)

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship

# numeric_only =True represents numbers (floats, integers, etc.) for calculation
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Create a heatmap for the correlation matrix
snsplot = sns.heatmap(pokemon_combats.corr(numeric_only=True), annot=True)
snsplot.set_title("heatmap of correlation matrix")

# () Method/Function
# .corr() calculates correlation 1 Perfect Positive Correlation, -1 Perfect Negative Correlation, 0 No correlation
# Positive correlation -> One variable increase, the other one increases (porportional)
# Negative Correlation -> One variable increase, the other one decreases (porportional)
# No correlation -> No linear relationship


# 'sns' as Seaborn library
# .heatmap()  creates a heat map; the higher the value the lighter the color  data = (data frame/source)
# annot = True specifies that the actual numeric value should be used (otherwise it would show blocks of colors)
# numeric_only =True represents numbers (floats, integers, etc.) for calculation
# .set_title sets the title of the scatter plot

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# %%
# Examine relationships between numeric and categorical variables: violinplot of Speed based on pokemon Generation for win and lose pokemon.
snsplot = sns.violinplot(x='Speed', y= 'Generation', data = pokemon_combats, hue='Winner')
snsplot.set_title("violinplot of Speed based on pokemon Generation for win and lose pokemon.")

# 'sns' as Seaborn library
# .violinplot() creates a violin plot; x = (column), y = (column), data = (data frame/source)
# hue = Splits group and assigns a different color
# .set_title sets the title of the scatter plot
# .violinplot() is quantitative data only
# 'Attack' is the Numeric variable, 'Generation' is also Numeric variable which meets the conditions for this plot

