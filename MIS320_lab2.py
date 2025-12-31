# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS320 Lab 2: Working with Pandas Dataframe
#
# ---
#
# Pandas is a high-performance library that provides a comprehensive set of data structures for manipulating tabular data, providing high-performance indexing, automatic alignment, reshaping, grouping, joining, and statistical analyses capabilities. <br><br>

# %% [markdown]
# ##Part 1: The pandas Series Object
#
# The Series is the primary building block of pandas. A Series represents a one-dimensional labeled indexed array based on the NumPy ndarray. <br>

# %% [markdown]
# ### Create a series object

# %%
# Import library
import pandas as pd

# %%
# Create a series of multiple items from a list
s = pd.Series([1, 2, 3, 4, 5])
s

# %%
# Get the values in the Series
s.values

# %%
# Get the index of the Series
s.index

# %%
# Retrieve value in the Series with index
s[0]

# %%
# Retrieve multiple values in the Series with index
s[[0,1]]

# %%
# Explicitly create an index
# index is alpha, not integer
s2 = pd.Series([1, 2, 3], index=['a', 'b', 'c'])
s2

# %%
# Get the values in the Series
s2.values

# %%
# Get the index of the Series
s2.index

# %%
# Retrieve value in the Series with index
s2['c']

# %%
# Retrieve multiple values in the Series with index
s2[['a','c']]

# %% [markdown]
# ### Alignment via index labels
# A Series will automatically align data from another Series based on label values before performing an operation

# %%
# Create a Series Object s4 and set values=[1, 2, 3, 4] and index=['a', 'b', 'c', 'd']
s4 = pd.Series([1, 2, 3, 4], index = ['a', 'b', 'c', 'd'])
s4

# %%
# Create a Series Object s5 and set values=[4, 3, 2, 1] and index=['d', 'c', 'b', 'a']
s5 = pd.Series([4, 3, 2, 1], index = ['d', 'c', 'b', 'a'])
s5

# %%
# Calculate s4+s5
s4 + s5

# %%
# Create a Series Object s6 and set values=[1, 2, 3, 5] and index=['a', 'b', 'c', 'd']
s6 = pd.Series([1, 2, 3, 5], index = ['a', 'b', 'c', 'd'])
s6

# %%
# Create a Series Object s7 and set values=[6, 7, 9, 10] and index=['b', 'c', 'd', 'e']
s7 = pd.Series([6, 7, 9, 10], index = ['b', 'c', 'd', 'e'])
s7

# %%
# Calculate s6+s7
s6 + s7

# %% [markdown]
# ### Not-A-Number (NaN)
# Pandas mathematical operators and functions handle NaN in a special manner that does not break the computations.

# %%
# Ignores NaN values
(s6 + s7).mean()

# Calculates the averages for everything but NaN Values

# %%
# Handle NaN values with skipna=False
(s6 + s7).mean(skipna=False)

# %% [markdown]
# ### Exercise

# %%
# Create a Series Object s8 and set values=[1, 2, 3, 4] and index=[3, 2, 1, 5]
s8 = pd.Series([1, 2, 3, 4], index = [3, 2, 1, 5])
s8

# %%
# Retrieve the third value from s8
s8[1]

# %%
# Multiply s8 with s6
s8 * s6

# %% [markdown]
# If the code is implemented correctly, the output will contain several 'NaN' values. Please explain how these NaN values are produced. <br>
#
# **Since s6 has an 'a,b,c,d' label and s8 does not, the result is NaN.**
#
# **Even though both Series Objects contained values for each index, there were no matching labels to multiply the values. This created missing values in our data (a "Series will automatically align data from another Series based on label values before performing an operation)." Pandas automatically fill in "NaN" for missing values.**

# %% [markdown]
# ##Part 2: The pandas DataFrame Object
#
# A DataFrame object can be thought of as a dictionary-like container of one or more Series objects, or as a spreadsheet, probably the best description for those new to pandas is to compare a DataFrame object to a relational database table.

# %% [markdown]
# ### Creating DataFrame from scratch

# %%
# Create a DataFrame object df from a 2-d array
df = pd.DataFrame([[10,11],[20,21]])
df

# %%
# Create a DataFrame with named columns and rows
# Double Bracket: Each Inner List Represents a row
# Single Brackets for adding or creating rows
# Double Brackets to utilize columns for a DataFrame

df = pd.DataFrame([[0,1],[2,3]], columns=['a','b'], index=['r1','r2'])
df

# %%
# What's the shape of this DataFrame
df.shape

# %%
# Get the values in the DataFrame
df.values

# %%
# Retrieve the column names of the DataFrame
df.columns

# %%
# Retrieve the index of the DataFrame
df.index

# %%
# Rename the columns
# Numbers do not need "" or ''
# Strings need "" or ''
df.columns = ['c1', 'c2']
df

# %%
# Create a DataFrame with two Series objects
s1 = pd.Series([1,2,3,4,5])
s2 = pd.Series([6,7,8,9,10])
df1 = pd.DataFrame({'c1': s1, 'c2': s2})
df1

# %%
# Set an new index for df1
# This means that the new index will be created from the values of "c1"
df1 = df1.set_index(['c1'],drop=False) # False prevents "c1" from being removed
df1

# %%
# Reset index for df1
df1 = df1.reset_index(drop=True) # Drops "c1" index, which returns default 0-4 index
df1

# %% [markdown]
# ###Pokemon Data Example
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
# Show the head rows of a data frame
# Top 5 Rows
pokemon.head()

# %%
# Show the tail rows of a data frame
# Last 5 Rows
pokemon.tail()

# %%
# Show the number of rows
len(pokemon)

# %%
# Examine the index
# Note: Stop does not include "800" so it shows the value up to 799
pokemon.index

# %%
# Examine the columns
# AlphaNumeric stored as an object
pokemon.columns

# %% [markdown]
# #### 2.Select columns

# %%
# Obtain the Attack value for every pokemon
pokemon['Attack']

# %%
# Obtain the Attack value for every pokemon
pokemon[['Attack']]

# Double Bracket: Each Inner List Represents a row 2D (DataFrame)
# Single Brackets for adding or creating rows 1D (Series)
# Double Brackets to utilize columns for a DataFrame 2D

# %%
# Obtain the Attack and Defense values for every pokemon
pokemon[['Attack','Defense']]

# %% [markdown]
# #### 3.Select rows and values of a DataFrame

# %%
# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)
pokemon[:5]

# %%
# Retrieve the last five rows
# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# In this case: We start at -5 to the end of our data (CSV)
pokemon[-5:]

# %%
# Rows can be retrieved via an index label value using .loc[]; Retrieve the third row using .loc[]
pokemon.loc[2,:]
# Row 2, All Columns
# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Rows can be retrieved via an index label value using .loc[]; Retrieve the first and third rows using .loc[]

pokemon.loc[[0,2],:]
# First and Third Row Specified with a Double Bracket to indicate multiple rows, All Columns
# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Rows can be retrieved via an index label value using .loc[]; Retrieve the Attack values on the first and third rows using .loc[]

pokemon.loc[[0,2],'Attack']
# First and Third Row Specified with a Double Bracket to indicate multiple rows, Attack Column only
# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Rows can be retrieved via an index label value using .loc[]; Retrieve the Attack and Defense values on the first and third rows using .loc[]

pokemon.loc[[0,2],['Attack','Defense']]
# First and Third Row Specified with a Double Bracket to indicate multiple rows, Specified with a Bracket to indicate multiple Columns for Attk & Def
# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Rows can also be retrieved by location using .iloc[]; Retrieve the Attack and Defense values on the first and third rows using .loc[]

pokemon.iloc[[0,2],[5,6]]
# First and Third Row Specified with a Double Bracket to indicate multiple rows, Specified with a Bracket to indicate multiple Columns for Attk & Def
# ".iloc" LEFT = ROW(S) POSITION (IN THIS CASE THE POSITION IS OUR INDEX)
# RIGHT = COLUMN(S) POSITION BASED on INDEX (Which is Atk and Defn Column)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Extract the first row from DataFrame using .iloc[]

pokemon.iloc[0,:]
# First Row Specified with a Bracket to indicate row, Specified with a Bracket to indicate Column
# ".iloc" LEFT = ROW(S) POSITION (IN THIS CASE THE POSITION IS OUR INDEX)
# RIGHT = COLUMN(S) POSITION BASED on INDEX

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Extract the first and second row from DataFrame using .iloc[]

pokemon.iloc[[0,1],:]
# First and Second Row Specified with a Double Bracket to indicate multiple rows, Specified with a Bracket to indicate all columns
# ".iloc" LEFT = ROW(S) POSITION (IN THIS CASE THE POSITION IS OUR INDEX)
# RIGHT = COLUMN(S) POSITION BASED on INDEX (Which all Column)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Extract the last row from DataFrame using .iloc[]

pokemon.iloc[-1,:]
# Last Row Specified with a  Bracket to indicate row, Specified with a Bracket to indicate all columns
# ".iloc" LEFT = ROW(S) POSITION (IN THIS CASE THE POSITION IS OUR INDEX)
# RIGHT = COLUMN(S) POSITION BASED on INDEX (All Column)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Extract the third column from DataFrame
pokemon.iloc[:,2] # or pokemon['Type 1'] or pokemon.loc[:,'Type 1']

# All Rows, Specified with a Bracket to indicate only 2nd column
# ".iloc" LEFT = ROW(S) POSITION BASED on INDEX
# RIGHT = COLUMN(S) POSITION BASED on INDEX

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Extract the first three columns from DataFrame using .iloc[]
pokemon.iloc[:,0:3]

# All Rows, Specified with a Bracket to indicate 0,1,2 column
# ".iloc" LEFT = ROW(S) POSITION BASED on INDEX
# RIGHT = COLUMN(S) POSITION BASED on INDEX

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers) "I" for Integers

# %% [markdown]
# #### 4.Select rows by boolean selection

# %%
# Pokemon with attack value greater than 170
pokemon['Attack'] > 170

# Series Object with True/False Values

# %%
# Obtain rows with one condition (find pokemon with attack value greater than 170)
pokemon[pokemon['Attack'] > 170]

# %%
# Obtain rows with multiple conditions (find pokemon with attack greater than 170 and Defense greater than 150)
pokemon[(pokemon['Attack'] > 170) & (pokemon['Defense'] > 150)]

# Parenthesis incidicating conditions, Ampersand joins the two conditions

# %%
# Obtain rows with multiple conditions (find pokemon with attack greater than 170 or Defense greater than 150)
pokemon[(pokemon['Attack'] > 170) | (pokemon['Defense'] > 150)]

# Parenthesis indicating conditions, Vertical Bar/Pipe Symbol joins the two conditions with "OR"

# %%
# Determine the rows where Legendary = True
selection = pokemon['Legendary'] == True # Series Object Condition
# Select Legendary pokemon
pokemon[selection] # Selection is condition

# %%
# Select non-Legendary pokemon
pokemon[~selection] # Selection is condition, Tidle Symbol causes the opposite (In this case False)

# %% [markdown]
# #### 5.Modify the structure and content of DataFrame

# %%
# Rename the "#" column as "Pokemon Number"
pokemon.rename(columns={'#':'Pokemon Number'}, inplace = True)
pokemon

# Inplace: True -> Changes Original Data Set
# Inplace: False -> Creates new Data Set
# Columns Dictionary [key, value] [original name, new name]

# %%
# verify the column names
pokemon.columns

# %%
# Add a new column to the DataFrame
pokemon['Attack+Defense'] = pokemon['Attack'] + pokemon['Defense']
pokemon

# Data Frame['new_column'] = operation/value

# %%
# Replace the 'Attack+Defense' column values
pokemon['Attack+Defense'] = pokemon['Attack']- pokemon['Defense']
pokemon

# Data Frame['new_column'] = operation/value

# %%
# Copy a DataFrame
pokemon2 = pokemon.copy()
pokemon2

# Separate Data Frame Objects

# %%
# delete the 'Attack+Defense' column
# deletion is in-place

del pokemon2['Attack+Defense']
pokemon2

# del Data Frame ['Column Name']

# %%
# Using drop to remove a column
pokemon2 = pokemon.drop(['Attack+Defense'], axis =1)
pokemon2

# df.drop(Label, axis, inplace)
# Label -> Column Name, Row Index
# Axis -> 0 = Rows AND 1 = Columns
# Inplace -> inplace=False is a new data frame and "= True" is modifying the original data frame

# %%
# The original DataFrame object is not modified
pokemon

# %%
# Adding a new pokemon via setting with enlargement
pokemon.loc[800,:] = pd.Series([801,'new pokemon','Fire','Ghost',99,99,99,99,99,99,6,True,198], index = ['Pokemon Number','Name','Type 1','Type 2','HP','Attack','Defense','Sp. Atk','Sp. Def','Speed','Generation','Legendary','Attack+Defense'])
pokemon

# df.loc[index_value, :] = pd.Series(data, index=columns)
# Row 800 (Which is created), All Columns
# ".iloc" LEFT = ROW(S) POSITION BASED on INDEX
# RIGHT = COLUMN(S) POSITION BASED on INDEX

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers) "I" for Integers

# %%
# Adding columns via setting with enlargement
pokemon.loc[:,'new column'] = pokemon.loc[:,'Attack+Defense']

# This program adds a new column to an existing one
# df.loc[index_value, new_column] = df.loc[index_value, existing_column]
# All Rows, new_column
# ".iloc" LEFT = ROW(S) POSITION BASED on INDEX
# RIGHT = COLUMN(S) POSITION BASED on INDEX

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers) "I" for Integers

# %%
# Using drop to remove a row
pokemon = pokemon.drop([800], axis = 0)
pokemon

# We chose to drop the index located at 800 which removed the pokemon named "new pokemon"
# df.drop(Label, axis, inplace)
# Label -> Column Name, Row Index
# Axis -> 0 = Rows AND 1 = Columns
# Inplace -> inplace=False is a new data frame and "= True" is modifying the original data frame

# %%
# Using drop to remove columns
pokemon = pokemon.drop(['Attack+Defense', 'new column'], axis = 1)
pokemon

# We chose to drop the Column labled 'Attack+Defense' and 'new column' which we removed it from our data
# df.drop(Label, axis, inplace)
# Label -> Column Name, Row Index
# Axis -> 0 = Rows AND 1 = Columns
# Inplace -> inplace=False is a new data frame and "= True" is modifying the original data frame

# %%
# Concatenate Generation 1 and Generation 6 pokemon
Gen1 = pokemon[pokemon['Generation']==1]
Gen6 = pokemon[pokemon['Generation']==6]
Gen1_6 = pd.concat([Gen1, Gen6], axis = 0)
Gen1_6

# %%
# Concatenate DataFrame along the columns
df1 = pokemon[['Name', 'Type 1', 'Type 2']]
df2 = pokemon[['Generation', 'Legendary']]
df3 = pd.concat([df1, df2], axis = 1)
df3

# %% [markdown]
# #### 6.Merge and join data

# %%
# Create a customer DataFrame
customer = pd.DataFrame([[1,'Mary Lee','UT','84102'],[2,'Jane Smith','UT','84108'],[3,'Brian Borg','CA','90814'], [4,'Carl Smith','CA','90814']], columns = ['customer ID', 'customer name', 'state', 'zip'])
customer

# %%
# Create an order DataFrame
order = pd.DataFrame([['1001',1,'2008-10-30'], ['1002',2,'2008-8-30'], ['1003',3,'2008-11-02'], ['1004',5,'2008-11-03']], columns = ['order ID', 'customer ID', 'order date'])
order

# %%
# Merge two DataFrame with inner join
merged_data = customer.merge(order, left_on='customer ID', right_on='customer ID', how='inner')
merged_data

# %%
# Merge two DataFrame with outer join
merged_data = customer.merge(order, left_on='customer ID', right_on='customer ID', how='outer')
merged_data

# %%
# Merge two DataFrame with left join
merged_data = customer.merge(order, left_on='customer ID', right_on='customer ID', how='left')
merged_data

# %%
# Merge two DataFrame with right join
merged_data = customer.merge(order, left_on='customer ID', right_on='customer ID', how='right')
merged_data

# %% [markdown]
# ####Exercise
#
#
# ---
# ### Some of the code in this section might be a bit challenging, so I provided the solution for you. Please run the code and take some time to understand how the outputs are generated.

# %%
# Load the combats data from the file into a DataFrame object
combats = pd.read_csv('data/combats.csv')
combats

# %%
# Examine the number of rows and cols of the combats data
combats.shape

# %%
# Retrieve the data for the first 100 combats using .loc[]
combats.loc[0:99]


# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Retrieve the Winner values for the first 100 combats using .loc[]

combats.loc[0:99,'Winner']

# First 100, Winner only
# Single Column = Series, Multiple Columns = DataFrame for return
# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Retrieve the data for the last 100 combats using .iloc[]
combats.iloc[-100:,:]
# Start at the last row till 100 is reach, all columns
# ".iloc" LEFT = ROW(S) POSITION (IN THIS CASE THE POSITION IS OUR INDEX)
# RIGHT = COLUMN(S) POSITION BASED on INDEX (All Column)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Retrieve the Winner values for the last 100 combats using .iloc[]
combats.iloc[-100:,2]

# Start at the last row till 100 is reach, only 2nd column (which is Winner at index 2)
# ".iloc" LEFT = ROW(S) POSITION (IN THIS CASE THE POSITION IS OUR INDEX)
# RIGHT = COLUMN(S) POSITION BASED on INDEX (All Column)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range
# ".loc[]" label-based slicing
# ".iloc[]" position-based slicing (Only Numbers)

# %%
# Obtain combats with First_pokemon = 7
combats[combats['First_pokemon']==7]

# Obtains rows for only condition

# %%
# Obtain combats that include pokemon 7 (i.e., First_pokemon = 7 or Second_pokemon = 7)

combats[(combats['First_pokemon'] ==7) | (combats['Second_pokemon'] ==7)]

# %%
# How many combats include pokemon 7? Try to calculate the win rate for pokemon 7
# 133 combats
combat7 = combats[(combats['First_pokemon']==7)|(combats['Second_pokemon']==7)]
len(combat7[combat7['Winner']==7])/len(combat7)

# %%
# Add the following combat to the combats DataFrame
# First_pokemon Second_pokemon Winner
#      7              6          7
combats.loc[50000,:] = pd.Series([7,6,7], index = ['First_pokemon', 'Second_pokemon', 'Winner'])
combats

# We already specified our index with 50,000 so index = represents the name of the columns, it can be either or

# %%
# Drop the last row
combats = combats.drop([50000], axis = 0)
combats

# We chose to drop the 50,000th index which removed the new data HOWEVER WE COULD HAVE USED ILOC AS WELL
# df.drop(Label, axis, inplace)
# Label -> Column Name, Row Index
# Axis -> 0 = Rows AND 1 = Columns
# Inplace -> inplace=False is a new data frame and "= True" is modifying the original data frame

# %%
# Merge the combats and pokemon data based on the first_pokemon column
combined_data = combats.merge(pokemon, left_on = 'First_pokemon', right_on='Pokemon Number', how = 'inner')
combined_data

# %%
# Merge the combats and pokemon data based on the second_pokemon column
combined_data = combined_data.merge(pokemon, left_on = 'Second_pokemon', right_on='Pokemon Number', how = 'inner')
combined_data

