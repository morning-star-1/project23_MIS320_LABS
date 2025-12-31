# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS 320 Lab 10: Association Rule Mining
#
# ---

# %% [markdown]
# ## Part 1: Market basket analysis of grocery data <br>
# Market basket analysis is used behind the scenes for the recommendation systems
# used in many brick-and-mortar and online retailers. The learned association rules indicate the combinations of items that are often purchased together. Knowledge of these patterns provides insight into new ways a grocery chain might optimize the inventory, advertise promotions,or organize the physical layout of the store. For instance, if shoppers frequently purchase coffee or orange juice with a breakfast pastry, it may be possible to increase profit by relocating pastries closer to coffee and juice.<br>
# <br>
# In this lab, we will perform a market basket analysis of transactional data
# from a grocery store.Our market basket analysis will utilize the purchase data
# collected from one month of operation at a real-world grocery store. The data contains 9,835 transactions.<br>
# <br>

# %% [markdown]
# ###1.Upload and clean data

# %%
# Mounting Google Drive


# %%
# Import libraries
# ! pip install apyori
import pandas as pd
import numpy as np
from csv import reader
import seaborn as sns
from apyori import apriori

# "!" executes shell (command line) commands from within the notebook; allows system-level commands to be executed (!ls -> ls aka directory like in a terminal)
 # 'pip install' package installer for python. pip install <package_name> installs packages from repositories such as PyPi.
  # Understand that common packages may have been installed (pandas, numpy, seaborn, etc.), if that has happened all you need to do is import <package_name>
  # If a package is not installed, you must install it pip install <package_name> before you can import it
  # <,> are used for placeholder, documentation purposes
# 'pandas' for data manipulation and analysis (such as using Series and DataFrames)
# 'numpy' for numerical computing; provides support to handle large, multi-dimensional arrays and matrices, and contains mathematical functions
 # array -> a data structure that stores a collection of items (elements) of the same type in a single, contiguous block of memory
  # AKA "An array can hold many values under a single name, and you can access the values by referring to an index number."
# 'csv' a module for working with CSV (Comma-Separated Values) files (which are typically stored in a tabular format)
 # 'reader' is a function that reads and parses (transforms the format) data
# 'seaborn' for creating visualizations (such as Heatmaps, Pairplots, Distribution plots, Categorical Plots, etc.)
# 'apyori' is a package, for using the Apriori algorithm for association rule mining (finding patterns such as items purchased together in market basket analysis)
 # 'apriori' -> function within the package reffering to the Apriori algorithm (as explained above)

# import -> import entire modules/packages
# from ... import -> import specific functions, classes, variables, etc. (good to use in case of a naming conflict)

# https://www.w3schools.com/python/python_arrays.asp

# %%
# Read data line by line
groceries = [] # Creates an empty list
with open('data/groceries.csv', 'r') as read_obj:
    csv_reader = reader(read_obj)
    for row in csv_reader:
        groceries.append(row)

# 'with open' opens a file and ensures it is properly closed after the code is executed | general format: with open('file_path.csv', 'r') as file_obj
 # .open() opens the file using the specified path in 'r' read mode (there is also write, append, binary, text, combinations of each, etc.)
 # 'with' basically does file.close()
# naming the file object as 'read_obj' gives you a variable to interact with the file
# reader() is a function that reads and parses (transforms the format) data | general format .reader(file_obj)
# for -> referring to the 'for loop' that iterates over each row of the CSV file
# .append() adds an element  to the end of a list
 # we are adding each transaction inside of an list in this example, the bottom code cell displays the data from list (Inspect the first 5 transactions)

# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary


# Remember we have to read the data differently because the data is formatted differently (in this case, we are focused on transactions that have no columns)

# %%
# Inspect the first 5 transactions
groceries[:5]

# colon ":" represents all rows SO [:,'x':'y'] would mean all rows, and column 'x' and 'y' only
 # however, we only have rows in our dataset | General format for a list: list[start:end]

# groceries is technically a "list of lists" and each list represents a transaction (5 lists, so 5 transactions)

# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# Lists -> ordered, multiple rows and columns, indexing, new series/dataframe, conditions
# Tuples -> Immutable (cannot be altered) requires a pair or group, slicing
# Dictionaries -> Apply operations to columns, transform/replace values, create series/dataframe

# %% [markdown]
# ### 2.Data exploration

# %%
# Show the number of transactions
len(groceries)

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# %%
# Show the number of unique items
flat_list = np.concatenate(groceries).flat
unique_item, item_count = np.unique(flat_list, return_counts=True)
print("number of unique items:", len(unique_item))

# numpy as np
# () Method/Function
# .concatenate() is used to join two or more arrays in a specific axis
 # General Format: .concatenate((array1, array2, axis = 0 or 1)), default axis is 0 (rows)
 # array -> a data structure that stores a collection of items (elements) of the same type in a single, contiguous block of memory
  # AKA "An array can hold many values under a single name, and you can access the values by referring to an index number."
  # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
  # axis = 1 along the columns, across the horizontal axis, applied to each row
# .flat iterates through each array one dimensionally, no matter the size of an array
# General Format: For element in array.flat
 # ex: if you had [[1, 2], [3, 4]]
 # output:
 # 1
 # 2
 # 3
 # 4
#  unique_item, item_count (stores unique elements, stores the number of times unique element appears in our data)
 # This is called tuple unpacking, the two outputs are assigned to the two variables aligned by the index
  # example: a, b, c = (1,2,3)
  # a = 1, b = 2, and c = 3, so if you did print(b) the output would be "2"
# .unique() finds unique elements in an array (and can return the counts of those elements)
 # General Format: .unique(array, return_counts=False, return_index=False, return_inverse=False) (default)
  # 'return_counts=' True would return the counts of each unique element in the array (There are x amount of citrus fruit)
  # 'return_index=' True would return the indices of the first occurences (returns the postions where the unique value first appears), even if citrus fruit is found at row 9,000 the output only displays 0 once (which is at the beginning)
  # 'return_inverse=' True would return an array of the same shape (like 0 for citrus fruit, 1 for semi-finished bread, etc.) 0 will forever mean citrus fruit in the array

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# Lists -> ordered, multiple rows and columns, indexing, new series/dataframe, conditions
# Tuples -> Immutable (cannot be altered) requires a pair or group, slicing
# Dictionaries -> Apply operations to columns, transform/replace values, create series/dataframe

# We have 169 unique items (different products)

# %%
# Plot the distribution of transaction length
transaction_len = [] # empty list
for transaction in groceries:
  transaction_len.append(len(transaction))
sns.countplot(x = 'transaction_len', data = pd.DataFrame({'transaction_len':transaction_len}))

# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# for -> referring to the 'for loop' that iterates over each row of the CSV file
# .append() adds an element  to the end of a list
 # we are adding each transaction length (# of products/items for a particular transaction) inside of an list
 # in this example, A total of 2,159 transactions contained only a single item, while one transaction had 32 items

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

 # to be more clear: "transaction_len.append(len(transaction))"
 # would look like [4,3,1,4,4] in our "transaction_len" list (for the 1st five CSVs)
 # 4 items were in transaction #1, 3 items were in transaction #2, 1 item was in transaction 3#... etc

# () Method/Function
# 'sns' as Seaborn library
# 'pd' as Pandas library
 # .countplot() creates a bar plot; x = (column for the x-axis), data = (data frame/source)
 # ({'transaction_len':transaction_len})) is a dictionary, key-value pairs
  # using .countplot a bar is created for each unique transaction length (1 product, 2 products... etc), height representing how many transactions have that length
  # y-bar = the count

# %%
# Examine the absolute frequency of items in descending order
item_frequency = pd.DataFrame({'items':flat_list}) # remember that flat_list represents the 169 unique items/products
item_frequency.value_counts()
# .DataFrame() creates a two-dimensional, tabular structure
 # General Format: .DataFrame(data) in which data could be a dictionary, list, array, etc.

# .value_counts() function shows the occurences of unique values, Ex: 'whole milk' appears 'x amount of times'
 # the frequency of the occurences are in descending order by default
 # .value_counts returns a series by default (index = items, count = values)

# %% [markdown]
# **Q1. What are the top 3 most frequent items?<br>**
#
# The top 3 most frequently purchased items are whole milk, other vegetables, and rolls/buns.

# %%
# Examine the relative frquency of items in descending order
item_frequency.value_counts()/len(groceries)

# .value_counts() function shows the occurences of unique values, Ex: 'whole milk' appears 'x amount of times'
 # the frequency of the occurences are in descending order by default
 # .value_counts returns a series by default (index = items, count = values)

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# item_frequency.value_counts() Remember this represents the DataFrame we created

# relative frequency = Frequency of the item/Total number of items (typically expessed as a proportion or pecentage)

# %% [markdown]
# **Q2. What are the support values for top 3 most frequent items?<br>**
#
# The top 3 most frequently purchased item's support values are 0.255516 (whole milk), 0.193493 (other vegetables), and 0.183935 (rolls/buns).
#
# > Remember:
# >
# > The support of an itemset or rule measures how frequently it occurs in the data
# >
# > What does high support value tell you? There is a high frequency of items being purchased together. Many customers are buying these items together (LHS AND RHS, mix and match)
# >
# > No direction/Order for looking at Support and Lift; however, proper order is needed for Confidence
# >

# %% [markdown]
# ### 3.Use the apriori algorithm to generate association rules

# %%
# Use the apriori command to generate rules with minimal support = 0.01, minimal confidence = 0.3, and max length = 2.
groceries_rules = apriori(groceries, min_support = 0.01, min_confidence = 0.3, max_length=2)
groceries_rules = list(groceries_rules)

# 'apriori()' is used in association rule mining to identify frequent itemsets in a dataset (typically for market basket analysis).
 # the General format: results = apriori(transactions, min_support = #, min_confidence = #, min_lift = #, min_length=#)
  # transactions: a list of lists where each inner list represents a transaction
  # min_support: the minimum support threshold (anything below is not included)
  # min_confidence: the minimum confidence threshold (anything below is not included)
  # min_lift: the minimum lift threshold (anything below is not included)
  # min_length & max_length: min/max threshold for the number of items in a rule
   # with max_length we are specifying that only itemsets with 2 items will be considered (even if there are three items that are shared, it will be excluded)

# list() converts anything iterable into a list
 # General Format: list(iterable) any interable object such as a tutple, string, dictionary, etc.
 # Example:
 # string_example = "hello"
 # hello_example = list(string_example)
 # print(hello_example)
 # Output:
 # ['h','e','l','l','o']

 # We convert the data into a list because we want to create a DataFrame to help better display the output (if you were to print the results now it would be very disorganized)

# %%
# Display all rules
all_rules = pd.DataFrame(columns=('LHS','RHS','support','confidence','lift'))
for i in range(len(groceries_rules)):
  for rule_ in groceries_rules[i].ordered_statistics: # each item in ordered_statistics is assigned the "rule_" specifiying the LHS, RHS, etc.
    new_row = pd.DataFrame([{'LHS':','.join(list(rule_.items_base)),'RHS':','.join(list(rule_.items_add)), 'support': groceries_rules[i].support, 'confidence': rule_.confidence, 'lift': rule_.lift}])
    all_rules = pd.concat([all_rules, new_row], ignore_index=True, axis=0) # Two DataFrames are joined (to show all everything together instead of individually)
pd.options.display.max_rows = 999 # a practical way of displaying a large number of rules
all_rules

# .DataFrame() creates a two-dimensional, tabular structure
 # General Format: .DataFrame(data) in which data could be a dictionary, list, array, etc.
 # columns= -> specifies the column names

 # for -> referring to the 'for loop' that iterates over each row
  # for i in range(...) -> The range() function generates a sequence of numbers, "i" is for looping each number in that range
  # ex: range(3) -> 0,1,2
# colons (:)  signify the start of an indented block (for,if, else,elif), class definitions (class).
# [i] i-th rule that allows access elements in an indexed collection (list, tuple, dictionary, etc.); common loop variable name; i typically starts at 0 index, loops: length of list minus 1, etc.
# .ordered_statistics an attribute of each rule in "groceries_rules" for LHS and RHS
# .join -> a string method that combines elements of any iterable (list, tuple, dictionary, etc.) into a single string
 # example: ['h','e','l','l','o']
  # becomes 'hello' (determined by the seperator ('','-', ',' etc.))

# .items_base is an attribute of the "rule_" for LHS
# .items_add is an attribute of the "rule_" for RHS
# .support measures how often LHS and RHS appears together in the data, measured as a proportion of the total transactions
 # measures how frequently it occurs in the data
# .confidence measures how often RHS appears in tranactions that contain the LHS. Calcuated as the support of LHS + RHS/LHS
 # defined as the support of the itemset containing both X and Y divided by the support of the itemset containing only X:
# .lift a metric that shows how much more likely the RHS is to occur given the LHS. Calculated as confidence/support of RHS
 # how much more likely one item or itemset is purchased relative to its typical rate of purchase, given that you know another item or itemset has been purchased.

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# .concat() function combines multiple data structures (such as DataFrames) into one (typically used to add rows/columns)
# ignore_index=True -> creates a new index (than the original one)
 # general format: pd.concat(objs, axis=0, join='outer', ignore_index=False, keys=None, levels=None, names=None, verify_integrity=False, sort=False, copy=True)
  # list or dictionary of pandas objects (like Series/DataFrame) that you wanted concatenated
  # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
  # axis = 1 along the columns, across the horizontal axis, applied to each row
  # .join (used fir indexes in the other axes that do not match... outer, inner, etc.)
  # ignore_index=False -> Keeps original index
  # keys= -> creates a hierarchical index (MultiIndex), (used to more easily query, summarize, and organize data)
  # levels -> used to create a custom index
  # names= -> assigns names for a hierarchical index (MultiIndex)
  # verify_integrity -> checks for duplicates and raises an error if found during concatenation
  # sort -> sorts the columns if they do not align
  # copy -> creates copy of the data

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)
# () Method/Function


# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# pd.options.display.max_rows -> sets the maximum rows to display when printing a DataFrame (999 rows in this example)
 # .options refers to settings used to adjust pandas display data
 # .display refers to how data is displayed

# groceries_rules[i] refers to the rules as a whole
# rule_ refers to specific relationships within the rule

# as you increase the minimum values, the threshold becomes higher, fewer rules will be displayed

# %% [markdown]
# **Q3. How many rules are generated?<br>**
#
# There are 69 rules generated in the all_rules DataFrame (index starts at zero).

# %%
# Display all rules sorted by confidence levels
all_rules.sort_values(by ='confidence', ascending = False)

# .sort_value() function sorts a DataFrame or Series by one or more columns/index labels
 # general format: DataFrame.sort_values(by=, axis=0, acsending=True, inplace=False, kind='quicksort', na_position='last', ignore_index=False, key=None)
  # by -> Specifies the column(s) or index level(s) to sort by (can be single or multiple)
  # axis -> axis = 0 sorts rows, axis=1 sorts columns
  # acsending -> specifies sort order | True is acsending order (small to large), False is descending order (large to small) for the particular "by" value
  # inplace -> False creates a new DataFrame while leaving the original DataFrame unchanged, True would delete the original DataFrame to save memory
  # kind -> specifies the sorting algorithm (default of quicksort is typically not changed)
  # na_position -> specifies the postion of NaN in sorted result
  # ignore_index -> starts a new index from 0, ignoring the original index
  # key -> used in custom sorting (such as .lower)

# %%
# Display the top 5 rules sorted by confidence levels
all_rules.sort_values(by ='confidence', ascending = False)[0:5] # index 0,1,2,3,4

# .sort_value() function sorts a DataFrame or Series by one or more columns/index labels
 # general format: DataFrame.sort_values(by=, axis=0, acsending=True, inplace=False, kind='quicksort', na_position='last', ignore_index=False, key=None)
  # by -> Specifies the column(s) or index level(s) to sort by (can be single or multiple)
  # axis -> axis = 0 sorts rows, axis=1 sorts columns
  # acsending -> specifies sort order | True is acsending order (small to large), False is descending order (large to small) for the particular "by" value
  # inplace -> False creates a new DataFrame while leaving the original DataFrame unchanged, True would delete the original DataFrame to save memory
  # kind -> specifies the sorting algorithm (default of quicksort is typically not changed)
  # na_position -> specifies the postion of NaN in sorted result
  # ignore_index -> starts a new index from 0, ignoring the original index
  # key -> used in custom sorting (such as .lower)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range

# .head(5) could also be used to display the top 5 rows

# %% [markdown]
# **Q4. What is the probability of buying whole milk when butter is purchased?<br>**
#
# The probability of buying whole milk when butter is purchased is <u>0.497248</u>
#
# > The confidence tells us the proportion of transactions where the presence of item or itemset X results in the presence of item or itemset Y
# >
# > "If the butter is purchased, what is the probability that the customer will also purchase the whole milk?" -> Confidence

# %% [markdown]
# **Q5. What is the probability of buying butter and whole milk together?<br>**
#
# The probability of buying butter and whole milk together is <u>0.027555</u>
#
# > The support of an itemset or rule measures how frequently it occurs in the data
# >
# > What does high support value tell you? There is a high frequency of items being purchased together. Many customers are buying these items together (LHS AND RHS, mix and match)

# %% [markdown]
# **Q6. Interpret the first rule based on the values of the support, confidence, and lift.<br>**
#
# Support: 0.027555 (271/9835)
# *   The probability of buying butter and whole milk together is 0.027555
# *   2.755% transactions include both butter and whole milk. This rule covers 2.755% transactions.
# >* If I had 1000 customers, I could expect 27 of them to do buy the butter and whole milk together
# >
# >* Support for Butter: 0.055414 | Support for Whole Milk: 0.255516
# >
# >* 271 Transactions had both together out of the 9,835 Transcations (0.027555 \* 9,835 = 271)
# >
# <br>
#
# Confidence: 0.497248 (271/545)
# *   When customers bought butter, they will also buy whole milk about 49.7248% of the time.
# *   Among transactions including butter, 49.7248% of them also include whole milk.
# >* "If the butter is purchased, what is the probability that the customer will also purchase the whole milk?" -> Confidence
# >
# >* 271 Customers bought both out of the 545 Customers (271/0.497248 = 545)
# <br>
#
# Lift: 1.946053 (0.027555 /(0.055414*0.255516))
# *   Butter and whole milk have positive effect (because lift value greater than 1) on each other.
# *   Purchasing butter increases the probability of buying whole milk by 1.946 times.
# *   Purchasing whole milk increases the probability of buying butter by 1.946 times.
# >* Lift example: If a customer walks into the store, there is a 25% chance milk will be bought, but if that customer purchases butter (condition), the probability that customer will purchase whole milk will increase by 1.946
# So now there is a 49.7% chance of milk being purchased at the store
# <br>
# >* No direction/Order for looking at Support and Lift; however, proper order is needed for Confidence
# >
# >* LHS (CONDITION), RHS (RESULT)
# >
# >* Support: 0.027555/ Confidence: 0.497248  = 0.055414
#

# %%
# Use the apriori command to generate rules with minimal support = 0.02 and minimal confidence = 0.4 and max length = 3.
groceries_rules2 = apriori(groceries, min_support = 0.02, min_confidence = 0.4, max_length=3)
groceries_rules2 = list(groceries_rules2)

# 'apriori()' is used in association rule mining to identify frequent itemsets in a dataset (typically for market basket analysis).
 # the General format: results = apriori(transactions, min_support = #, min_confidence = #, min_lift = #, min_length=#)
  # transactions: a list of lists where each inner list represents a transaction
  # min_support: the minimum support threshold (anything below is not included)
  # min_confidence: the minimum confidence threshold (anything below is not included)
  # min_lift: the minimum lift threshold (anything below is not included)
  # min_length & max_length: min/max threshold for the number of items in a rule
   # with max_length we are specifying that only itemsets with 2 items will be considered (even if there are three items that are shared, it will be excluded)

# list() converts anything iterable into a list
 # General Format: list(iterable) any interable object such as a tutple, string, dictionary, etc.
 # Example:
 # string_example = "hello"
 # hello_example = list(string_example)
 # print(hello_example)
 # Output:
 # ['h','e','l','l','o']

 # We convert the data into a list because we want to create a DataFrame to help better display the output (if you were to print the results now it would be very disorganized)

# %%
# Display all rules
all_rules = pd.DataFrame(columns=('LHS','RHS','support','confidence','lift'))
for i in range(len(groceries_rules2)):
  for rule_ in groceries_rules2[i].ordered_statistics: # each item in ordered_statistics is assigned the "rule_" specifiying the LHS, RHS, etc.
    new_row = pd.DataFrame([{'LHS':','.join(list(rule_.items_base)),'RHS':','.join(list(rule_.items_add)), 'support': groceries_rules2[i].support, 'confidence': rule_.confidence, 'lift': rule_.lift}])
    all_rules = pd.concat([all_rules, new_row], ignore_index=True, axis=0) # Two DataFrames are joined (to show all everything together instead of individually)
pd.options.display.max_rows = 999 # a practical way of displaying a large number of rules
all_rules

# .DataFrame() creates a two-dimensional, tabular structure
 # General Format: .DataFrame(data) in which data could be a dictionary, list, array, etc.
 # columns= -> specifies the column names

 # for -> referring to the 'for loop' that iterates over each row
  # for i in range(...) -> The range() function generates a sequence of numbers, "i" is for looping each number in that range
  # ex: range(3) -> 0,1,2
# colons (:)  signify the start of an indented block (for,if, else,elif), class definitions (class).
# [i] i-th rule that allows access elements in an indexed collection (list, tuple, dictionary, etc.); common loop variable name; i typically starts at 0 index, loops: length of list minus 1, etc.
# .ordered_statistics an attribute of each rule in "groceries_rules" for LHS and RHS
# .join -> a string method that combines elements of any iterable (list, tuple, dictionary, etc.) into a single string
 # example: ['h','e','l','l','o']
  # becomes 'hello' (determined by the seperator ('','-', ',' etc.))

# .items_base is an attribute of the "rule_" for LHS
# .items_add is an attribute of the "rule_" for RHS
# .support measures how often LHS and RHS appears together in the data, measured as a proportion of the total transactions
 # measures how frequently it occurs in the data
# .confidence measures how often RHS appears in tranactions that contain the LHS. Calcuated as the support of LHS + RHS/LHS
 # defined as the support of the itemset containing both X and Y divided by the support of the itemset containing only X:
# .lift a metric that shows how much more likely the RHS is to occur given the LHS. Calculated as confidence/support of RHS
 # how much more likely one item or itemset is purchased relative to its typical rate of purchase, given that you know another item or itemset has been purchased.

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# .concat() function combines multiple data structures (such as DataFrames) into one (typically used to add rows/columns)
# ignore_index=True -> creates a new index (than the original one)
 # general format: pd.concat(objs, axis=0, join='outer', ignore_index=False, keys=None, levels=None, names=None, verify_integrity=False, sort=False, copy=True)
  # list or dictionary of pandas objects (like Series/DataFrame) that you wanted concatenated
  # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
  # axis = 1 along the columns, across the horizontal axis, applied to each row
  # .join (used for indexes in the other axes that do not match... outer, inner, etc.)
  # ignore_index=False -> Keeps original index
  # keys= -> creates a hierarchical index (MultiIndex), (used to more easily query, summarize, and organize data)
  # levels -> used to create a custom index
  # names= -> assigns names for a hierarchical index (MultiIndex)
  # verify_integrity -> checks for duplicates and raises an error if found during concatenation
  # sort -> sorts the columns if they do not align
  # copy -> creates copy of the data

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)
# () Method/Function


# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# pd.options.display.max_rows -> sets the maximum rows to display when printing a DataFrame (999 rows in this example)
 # .options refers to settings used to adjust pandas display data
 # .display refers to how data is displayed

# groceries_rules[i] refers to the rules as a whole
# rule_ refers to specific relationships within the rule

# as you increase the minimum values, the threshold becomes higher, fewer rules will be displayed

# %%
# Display top 10 rules sorted by lift
all_rules.sort_values(by ='lift', ascending = False)[0:10] # index 0,1,2,3,4,5,6,7,8,9

# .sort_value() function sorts a DataFrame or Series by one or more columns/index labels
 # general format: DataFrame.sort_values(by=, axis=0, acsending=True, inplace=False, kind='quicksort', na_position='last', ignore_index=False, key=None)
  # by -> Specifies the column(s) or index level(s) to sort by (can be single or multiple)
  # axis -> axis = 0 sorts rows, axis=1 sorts columns
  # acsending -> specifies sort order | True is acsending order (small to large), False is descending order (large to small) for the particular "by" value
  # inplace -> False creates a new DataFrame while leaving the original DataFrame unchanged, True would delete the original DataFrame to save memory
  # kind -> specifies the sorting algorithm (default of quicksort is typically not changed)
  # na_position -> specifies the postion of NaN in sorted result
  # ignore_index -> starts a new index from 0, ignoring the original index
  # key -> used in custom sorting (such as .lower)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range

# .head(10) could also be used to display the top 10 rows

# %%
# Find and display rules containing "other vegetables" on the left-hand side
all_rules[all_rules['LHS'].str.contains("other vegetables")]

# Condition: all_rules['LHS'].str.contains("other vegetables")
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# () Method/Function
# .str.contains() checks if each element in a Series contains a specific substring or pattern, returns a Boolean Series
 # case sensitivity, NaN values, Regular expressions, etc. can be handled
  # .str allows you to perform string operations (.lower,.upper,.replace,.contains, etc.)
  # .contains() is a method that checks if element in a string Series contains a specific substring or pattern, returns a Boolean Series

# general format:
 # filtered_df = df[df['column_name'].str.contains("substring")]

# %% [markdown]
# **Q7. Interpret the first rule based on the values of the support, confidence, and lift.<br>**
#
# Support: 0.023183 (228/9835)
# *   The probability of buying other vegetables, root vegetables, and whole milk together is 0.023183
# *   2.318% transactions include other vegetables, root vegetable, and whole milk. This rule covers 2.318% transactions.
# >* If I had 1000 customers, I could expect 23 of them to do buy other vegetables, root vegetable, and whole milk together.
# >
# >* Support for other vegetables: 0.193493 | Support for root vegetables: 0.108998 | Support for Whole Milk: 0.255516
# >
# >* 228 Transactions had all together out of the 9,835 Transcations (0.023183 \* 9,835 = 228)
# >
# <br>
#
# Confidence: 0.489270 (228/466)
# *   When customers bought other vegetables and root vegetables, they will also buy whole milk about 48.927% of the time.
# *   Among transactions including vegetables and root vegetables, 48.927% of them also include whole milk.
# >* "If the vegetables and root vegetables is purchased, what is the probability that the customer will also purchase the whole milk?" -> Confidence
# >
# >* 228 Customers bought both out of the 466 Customers (228/0.489270 = 466)
# <br>
#
# Lift: 1.914833 (0.023183 /(0.0473828*0.255516))
# *   vegetables, root vegetables, and whole milk have positive effect (because lift value greater than 1) on each other.
# *   Purchasing vegetables and root vegetables increases the probability of buying whole milk by 1.914 times.
# *   Purchasing whole milk increases the probability of buying vegetables and root vegetables by 1.914 times.
# >* Lift example: If a customer walks into the store, there is a 25% chance milk will be bought, but if that customer purchases vegetables and root vegetables (condition), the probability that customer will purchase whole milk will increase by 1.914
# So now there is a 48.927% chance of milk being purchased at the store
# <br>
# >* No direction/Order for looking at Support and Lift; however, proper order is needed for Confidence
# >
# >* LHS (CONDITION), RHS (RESULT)
# >
# >* Support: 0.023183/ Confidence: 0.489270  = 0.0473828

# %%
# Find and display rules containing "other vegetables" on the right-hand side
all_rules[all_rules['RHS'].str.contains("other vegetables")]

# Condition: all_rules['RHS'].str.contains("other vegetables")
# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# () Method/Function
# .str.contains() checks if each element in a Series contains a specific substring or pattern, returns a Boolean Series
 # case sensitivity, NaN values, Regular expressions, etc. can be handled
  # .str allows you to perform string operations (.lower,.upper,.replace,.contains, etc.)
  # .contains() is a method that checks if element in a string Series contains a specific substring or pattern, returns a Boolean Series

# general format:
 # filtered_df = df[df['column_name'].str.contains("substring")]

# %%
# Use the apriori command to generate about 30 to 50 association rules. Set your own minimum support and confidence threshold levels.
# Remember if the thresholds are too low, you will get too many rules, or if you set them too high, you may not get any or enough rules.
groceries_rules3 = apriori(groceries, min_support = 0.02, min_confidence = 0.3)
groceries_rules3 = list(groceries_rules3)

# 'apriori()' is used in association rule mining to identify frequent itemsets in a dataset (typically for market basket analysis).
 # the General format: results = apriori(transactions, min_support = #, min_confidence = #, min_lift = #, min_length=#)
  # transactions: a list of lists where each inner list represents a transaction
  # min_support: the minimum support threshold (anything below is not included)
  # min_confidence: the minimum confidence threshold (anything below is not included)
  # min_lift: the minimum lift threshold (anything below is not included)
  # min_length & max_length: min/max threshold for the number of items in a rule
   # with max_length we are specifying that only itemsets with 2 items will be considered (even if there are three items that are shared, it will be excluded)

# list() converts anything iterable into a list
 # General Format: list(iterable) any interable object such as a tutple, string, dictionary, etc.
 # Example:
 # string_example = "hello"
 # hello_example = list(string_example)
 # print(hello_example)
 # Output:
 # ['h','e','l','l','o']

 # We convert the data into a list because we want to create a DataFrame to help better display the output (if you were to print the results now it would be very disorganized)

# %%
# Display all rules
all_rules = pd.DataFrame(columns=('LHS','RHS','support','confidence','lift'))
for i in range(len(groceries_rules3)):
  for rule_ in groceries_rules3[i].ordered_statistics:
    new_row = pd.DataFrame([{'LHS':','.join(list(rule_.items_base)),'RHS':','.join(list(rule_.items_add)), 'support': groceries_rules3[i].support, 'confidence': rule_.confidence, 'lift': rule_.lift}])
    all_rules = pd.concat([all_rules, new_row], ignore_index=True, axis=0)
pd.options.display.max_rows = 999
all_rules

# .DataFrame() creates a two-dimensional, tabular structure
 # General Format: .DataFrame(data) in which data could be a dictionary, list, array, etc.
 # columns= -> specifies the column names

 # for -> referring to the 'for loop' that iterates over each row
  # for i in range(...) -> The range() function generates a sequence of numbers, "i" is for looping each number in that range
  # ex: range(3) -> 0,1,2
# colons (:)  signify the start of an indented block (for,if, else,elif), class definitions (class).
# [i] i-th rule that allows access elements in an indexed collection (list, tuple, dictionary, etc.); common loop variable name; i typically starts at 0 index, loops: length of list minus 1, etc.
# .ordered_statistics an attribute of each rule in "groceries_rules" for LHS and RHS
# .join -> a string method that combines elements of any iterable (list, tuple, dictionary, etc.) into a single string
 # example: ['h','e','l','l','o']
  # becomes 'hello' (determined by the seperator ('','-', ',' etc.))

# .items_base is an attribute of the "rule_" for LHS
# .items_add is an attribute of the "rule_" for RHS
# .support measures how often LHS and RHS appears together in the data, measured as a proportion of the total transactions
 # measures how frequently it occurs in the data
# .confidence measures how often RHS appears in tranactions that contain the LHS. Calcuated as the support of LHS + RHS/LHS
 # defined as the support of the itemset containing both X and Y divided by the support of the itemset containing only X:
# .lift a metric that shows how much more likely the RHS is to occur given the LHS. Calculated as confidence/support of RHS
 # how much more likely one item or itemset is purchased relative to its typical rate of purchase, given that you know another item or itemset has been purchased.

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# .concat() function combines multiple data structures (such as DataFrames) into one (typically used to add rows/columns)
# ignore_index=True -> creates a new index (than the original one)
 # general format: pd.concat(objs, axis=0, join='outer', ignore_index=False, keys=None, levels=None, names=None, verify_integrity=False, sort=False, copy=True)
  # list or dictionary of pandas objects (like Series/DataFrame) that you wanted concatenated
  # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
  # axis = 1 along the columns, across the horizontal axis, applied to each row
  # .join (used fir indexes in the other axes that do not match... outer, inner, etc.)
  # ignore_index=False -> Keeps original index
  # keys= -> creates a hierarchical index (MultiIndex), (used to more easily query, summarize, and organize data)
  # levels -> used to create a custom index
  # names= -> assigns names for a hierarchical index (MultiIndex)
  # verify_integrity -> checks for duplicates and raises an error if found during concatenation
  # sort -> sorts the columns if they do not align
  # copy -> creates copy of the data

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)
# () Method/Function


# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# pd.options.display.max_rows -> sets the maximum rows to display when printing a DataFrame (999 rows in this example)
 # .options refers to settings used to adjust pandas display data
 # .display refers to how data is displayed

# groceries_rules[i] refers to the rules as a whole
# rule_ refers to specific relationships within the rule

# as you increase the minimum values, the threshold becomes higher, fewer rules will be displayed

# %%
# Display all rules sorted by lift
all_rules.sort_values(by ='lift', ascending = False)

# .sort_value() function sorts a DataFrame or Series by one or more columns/index labels
 # general format: DataFrame.sort_values(by=, axis=0, acsending=True, inplace=False, kind='quicksort', na_position='last', ignore_index=False, key=None)
  # by -> Specifies the column(s) or index level(s) to sort by (can be single or multiple)
  # axis -> axis = 0 sorts rows, axis=1 sorts columns
  # acsending -> specifies sort order | True is acsending order (small to large), False is descending order (large to small) for the particular "by" value
  # inplace -> False creates a new DataFrame while leaving the original DataFrame unchanged, True would delete the original DataFrame to save memory
  # kind -> specifies the sorting algorithm (default of quicksort is typically not changed)
  # na_position -> specifies the postion of NaN in sorted result
  # ignore_index -> starts a new index from 0, ignoring the original index
  # key -> used in custom sorting (such as .lower)

# Slicing using the [] operator
# start_row:endrow, start_column:end_column
# ":" indicates the range

# %% [markdown]
# **Q8. Select an interesting rule and explain how it can benefit the grocery store.<br>**
#
# 16	pork	other vegetables	support: 0.021657 confidence:	0.375661 Lift:	1.941476
#
# Transaction 16 seemed interesting because most transactions include milk. However, this particular transaction included "other vegetables." 2.1657% of transactions include pork and other vegetables, so this rule covers 2.1657% of transactions. Pork itself represents 5.7651% of the Total transactions.
#
# This transaction makes me want to analyze what pork product is best paired with 'other vegetables.' Ribs, Bacon, Bologna, etc., are all pork products that could reveal exciting uses for the pair.  Certain pork products seen as ?unhealthy? could gain more appeal with specific vegetable drawings on the package or in-store promotions.

# %% [markdown]
# ## Part 2: Market basket analysis of Bakery sales data <br>
# The dataset belongs to "The Bread Basket" a bakery located in Edinburgh. The dataset provide the transaction details of customers who ordered different items from this bakery online. This dataset is from https://www.kaggle.com/datasets/akashdeepkuila/bakery <br>
# <br>
#
# VARIABLE DESCRIPTION: <br>
# TransactionNo : unique identifier for every single transaction<br>
# Items : items purchased<br>
# DateTime : date and time stamp of the transactions<br>
# Daypart : part of the day when a transaction is made (morning, afternoon, evening, night)<br>
# DayType : classifies whether a transaction has been made in weekend or weekdays<br>

# %% [markdown]
# ### 1.upload and clean data

# %%
# Read data
Bakery = pd.read_csv("data/Bakery.csv")
Bakery

# csv -> Comma-separated values

# %%
# Generate groups based on TransactionNo
grouped = Bakery.groupby('TransactionNo') # By = Single or Multiple Column name

# () Method/Function
# .groupby() function groups data in one or more columns (split, apply, combine)
# by,axis,level,as_index,sort,group_keys,observed,dropna, etc. are common parameters

# groupby object is created after the code is executed

# %%
# Create itemsets for transactions
Bakery_new = list(grouped['Items'].apply(list))
Bakery_new

# list() converts anything iterable into a list
 # General Format: list(iterable) any interable object such as a tutple, string, dictionary, etc.
 # Example:
 # string_example = "hello"
 # hello_example = list(string_example)
 # print(hello_example)
 # Output:
 # ['h','e','l','l','o']

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# () Method/Function

# .apply -> applies a function to each element of a series, or to each row/column of a DataFrame

# grouped['Items'] isolates the Items column from each TransactionNo group
# .apply(list) converts all Items within each transaction into a list
# The code is wrapped in 'list' which creates a list of lists with .apply(list), each inner list represents the items for one transaction

# TransactionNo  Product, DateTime etc.
# 1	Bread	10/30/16 9:58	Morning	Weekend
#	2	Scandinavian	10/30/16 10:05	Morning	Weekend
#	2	Scandinavian	10/30/16 10:05	Morning	Weekend
#	3	Hot chocolate	10/30/16 10:07	Morning	Weekend

# then:
# .apply(list)

# [['Bread'],
# ['Scandinavian', 'Scandinavian'],
# ['Hot chocolate', 'Jam', 'Cookies']...etc

# We are grouping by each TransactionNo and aggregating the items within each transaction

# %% [markdown]
# ### 2.Data exploration

# %%
# Show the number of transactions
len(Bakery_new)

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# %%
# Show the number of unique items
flat_list = np.concatenate(Bakery_new).flat
unique_item, item_count = np.unique(flat_list, return_counts=True)
print("number of unique items:", len(unique_item))

# numpy as np
# () Method/Function
# .concatenate() is used to join two or more arrays in a specific axis
 # General Format: .concatenate((array1, array2, axis = 0 or 1)), default axis is 0 (rows)
 # array -> a data structure that stores a collection of items (elements) of the same type in a single, contiguous block of memory
  # AKA "An array can hold many values under a single name, and you can access the values by referring to an index number."
  # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
  # axis = 1 along the columns, across the horizontal axis, applied to each row
# .flat iterates through each array one dimensionally, no matter the size of an array
# General Format: For element in array.flat
 # ex: if you had [[1, 2], [3, 4]]
 # output:
 # 1
 # 2
 # 3
 # 4
#  unique_item, item_count (stores unique elements, stores the number of times unique element appears in our data)
 # This is called tuple unpacking, the two outputs are assigned to the two variables aligned by the index
  # example: a, b, c = (1,2,3)
  # a = 1, b = 2, and c = 3, so if you did print(b) the output would be "2"
# .unique() finds unique elements in an array (and can return the counts of those elements)
 # General Format: .unique(array, return_counts=False, return_index=False, return_inverse=False) (default)
  # 'return_counts=' True would return the counts of each unique element in the array (There are x amount of citrus fruit)
  # 'return_index=' True would return the indices of the first occurences (returns the postions where the unique value first appears), even if citrus fruit is found at row 9,000 the output only displays 0 once (which is at the beginning)
  # 'return_inverse=' True would return an array of the same shape (like 0 for citrus fruit, 1 for semi-finished bread, etc.) 0 will forever mean citrus fruit in the array

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# Lists -> ordered, multiple rows and columns, indexing, new series/dataframe, conditions
# Tuples -> Immutable (cannot be altered) requires a pair or group, slicing
# Dictionaries -> Apply operations to columns, transform/replace values, create series/dataframe

# We have 94 unique items (different products)

# %%
# Plot the distribution of transaction length
transaction_len = [] # empty list
for transaction in Bakery_new:
  transaction_len.append(len(transaction))
sns.countplot(x = 'transaction_len', data = pd.DataFrame({'transaction_len':transaction_len}))

# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary
# for -> referring to the 'for loop' that iterates over each row of the CSV file
# .append() adds an element  to the end of a list
 # we are adding each transaction length (# of products/items for a particular transaction) inside of an list
 # in this example, A total of 2,159 transactions contained only a single item, while one transaction had 32 items

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

 # to be more clear: "transaction_len.append(len(transaction))"
 # would look like [4,3,1,4,4] in our "transaction_len" list (for the 1st five CSVs)
 # 4 items were in transaction #1, 3 items were in transaction #2, 1 item was in transaction 3#... etc

# () Method/Function
# 'sns' as Seaborn library
# 'pd' as Pandas library
 # .countplot() creates a bar plot; x = (column for the x-axis), data = (data frame/source)
 # ({'transaction_len':transaction_len})) is a dictionary, key-value pairs
  # using .countplot a bar is created for each unique transaction length (1 product, 2 products... etc), height representing how many transactions have that length
  # y-bar = the count

# %%
# Examine the absolute frquency of items in descending order
item_frequency = pd.DataFrame({'items':flat_list}) # remember that flat_list represents the 94 unique items/products
item_frequency.value_counts()
# .DataFrame() creates a two-dimensional, tabular structure
 # General Format: .DataFrame(data) in which data could be a dictionary, list, array, etc.

# .value_counts() function shows the occurences of unique values, Ex: 'Coffee' appears 'x amount of times'
 # the frequency of the occurences are in descending order by default
 # .value_counts returns a series by default (index = items, count = values)

# %% [markdown]
# **Q9. What are the top 3 most frequent items?<br>**
#
# The top 3 most frequently purchased items are Coffee, Bread, and Tea.
#
#
#

# %%
# Examine the relative frquency of items in descending order
item_frequency.value_counts()/len(Bakery_new)

# .value_counts() function shows the occurences of unique values, Ex: 'whole milk' appears 'x amount of times'
 # the frequency of the occurences are in descending order by default
 # .value_counts returns a series by default (index = items, count = values)

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# item_frequency.value_counts() Remember this represents the DataFrame we created

# relative frequency = Frequency of the item/Total number of items (typically expessed as a proportion or pecentage)

# %% [markdown]
# ### 3.Use the apriori algorithm to generate association rules

# %%
# Use the apriori command to generate rules with minimal min_support = 0.005, min_confidence = 0.5, and max_length = 3.
Bakery_rules = apriori(Bakery_new, min_support = 0.005, min_confidence = 0.5, max_length=3)
Bakery_rules = list(Bakery_rules)

# 'apriori()' is used in association rule mining to identify frequent itemsets in a dataset (typically for market basket analysis).
 # the General format: results = apriori(transactions, min_support = #, min_confidence = #, min_lift = #, min_length=#)
  # transactions: a list of lists where each inner list represents a transaction
  # min_support: the minimum support threshold (anything below is not included)
  # min_confidence: the minimum confidence threshold (anything below is not included)
  # min_lift: the minimum lift threshold (anything below is not included)
  # min_length & max_length: min/max threshold for the number of items in a rule
   # with max_length we are specifying that only itemsets with 2 items will be considered (even if there are three items that are shared, it will be excluded)

# list() converts anything iterable into a list
 # General Format: list(iterable) any interable object such as a tutple, string, dictionary, etc.
 # Example:
 # string_example = "hello"
 # hello_example = list(string_example)
 # print(hello_example)
 # Output:
 # ['h','e','l','l','o']

 # We convert the data into a list because we want to create a DataFrame to help better display the output (if you were to print the results now it would be very disorganized)

# %%
# Display all rules
all_rules = pd.DataFrame(columns=('LHS','RHS','support','confidence','lift'))
for i in range(len(Bakery_rules)):
  for rule_ in Bakery_rules[i].ordered_statistics: # each item in ordered_statistics is assigned the "rule_" specifiying the LHS, RHS, etc.
    new_row = pd.DataFrame([{'LHS':','.join(list(rule_.items_base)),'RHS':','.join(list(rule_.items_add)), 'support': Bakery_rules[i].support, 'confidence': rule_.confidence, 'lift': rule_.lift}])
    all_rules = pd.concat([all_rules, new_row], ignore_index=True, axis=0) # Two DataFrames are joined (to show all everything together instead of individually)
pd.options.display.max_rows = 999 # a practical way of displaying a large number of rules
all_rules

# .DataFrame() creates a two-dimensional, tabular structure
 # General Format: .DataFrame(data) in which data could be a dictionary, list, array, etc.
 # columns= -> specifies the column names

 # for -> referring to the 'for loop' that iterates over each row
  # for i in range(...) -> The range() function generates a sequence of numbers, "i" is for looping each number in that range
  # ex: range(3) -> 0,1,2
# colons (:)  signify the start of an indented block (for,if, else,elif), class definitions (class).
# [i] i-th rule that allows access elements in an indexed collection (list, tuple, dictionary, etc.); common loop variable name; i typically starts at 0 index, loops: length of list minus 1, etc.
# .ordered_statistics an attribute of each rule in "groceries_rules" for LHS and RHS
# .join -> a string method that combines elements of any iterable (list, tuple, dictionary, etc.) into a single string
 # example: ['h','e','l','l','o']
  # becomes 'hello' (determined by the seperator ('','-', ',' etc.))

# .items_base is an attribute of the "rule_" for LHS
# .items_add is an attribute of the "rule_" for RHS
# .support measures how often LHS and RHS appears together in the data, measured as a proportion of the total transactions
 # measures how frequently it occurs in the data
# .confidence measures how often RHS appears in tranactions that contain the LHS. Calcuated as the support of LHS + RHS/LHS
 # defined as the support of the itemset containing both X and Y divided by the support of the itemset containing only X:
# .lift a metric that shows how much more likely the RHS is to occur given the LHS. Calculated as confidence/support of RHS
 # how much more likely one item or itemset is purchased relative to its typical rate of purchase, given that you know another item or itemset has been purchased.

# len() function is used to determine the number of items in an object
 # returns: elements in a list, characters in a string, key-value pairs in a dictionary, etc.

# .concat() function combines multiple data structures (such as DataFrames) into one (typically used to add rows/columns)
# ignore_index=True -> creates a new index (than the original one)
 # general format: pd.concat(objs, axis=0, join='outer', ignore_index=False, keys=None, levels=None, names=None, verify_integrity=False, sort=False, copy=True)
  # list or dictionary of pandas objects (like Series/DataFrame) that you wanted concatenated
  # axis= specifies rows or columns, axis = 0, along the rows, vertical axis, applied to each column
  # axis = 1 along the columns, across the horizontal axis, applied to each row
  # .join (used fir indexes in the other axes that do not match... outer, inner, etc.)
  # ignore_index=False -> Keeps original index
  # keys= -> creates a hierarchical index (MultiIndex), (used to more easily query, summarize, and organize data)
  # levels -> used to create a custom index
  # names= -> assigns names for a hierarchical index (MultiIndex)
  # verify_integrity -> checks for duplicates and raises an error if found during concatenation
  # sort -> sorts the columns if they do not align
  # copy -> creates copy of the data

# brackets accesses a single column (series)
# double brackets acesses multiple columns (DataFrame)
# Remember: "=" assigns values while "==" compares values (Match = True, Otherwise False)
# () Method/Function


# [item1, item2, item3, etc.] List, (item 1, item2, item3, etc.) Tuple, {"key1": value1, "key2": value2, etc.} Dictionary

# pd.options.display.max_rows -> sets the maximum rows to display when printing a DataFrame (999 rows in this example)
 # .options refers to settings used to adjust pandas display data
 # .display refers to how data is displayed

# Bakery_rules[i] refers to the rules as a whole
# rule_ refers to specific relationships within the rule

# as you increase the minimum values, the threshold becomes higher, fewer rules will be displayed

# %% [markdown]
# **Q10. How many rules are generated?<br>**
#
# There are 17 rules generated in the all_rules DataFrame (index starts at zero).

# %%
# Display all rules sorted by confidence levels
all_rules.sort_values(by ='confidence', ascending = False)

# .sort_value() function sorts a DataFrame or Series by one or more columns/index labels
 # general format: DataFrame.sort_values(by=, axis=0, acsending=True, inplace=False, kind='quicksort', na_position='last', ignore_index=False, key=None)
  # by -> Specifies the column(s) or index level(s) to sort by (can be single or multiple)
  # axis -> axis = 0 sorts rows, axis=1 sorts columns
  # acsending -> specifies sort order | True is acsending order (small to large), False is descending order (large to small) for the particular "by" value
  # inplace -> False creates a new DataFrame while leaving the original DataFrame unchanged, True would delete the original DataFrame to save memory
  # kind -> specifies the sorting algorithm (default of quicksort is typically not changed)
  # na_position -> specifies the postion of NaN in sorted result
  # ignore_index -> starts a new index from 0, ignoring the original index
  # key -> used in custom sorting (such as .lower)

# %% [markdown]
# **Q11. Why does "Coffee" appear in every association rule?<br>**
#
# Coffee represents 57.8024% (0.578024) of our total transactions. This item is highly likely to appear, especially since we have few rules. We likely produced this outcome because of the high minimum confidence threshold, which reduced our rules. The confidence metric tells us the proportion of transactions where the presence of item or itemset X results in the presence of item or itemset Y.
#

# %% [markdown]
# **Q12. Do you think these rules are useful for the bakery shop?**
#
# The rules may not benefit analysis when the threshold is too high or low. I think the current rules displayed by the all_rules DataFrame are ?trivial rules? because Coffee is commonly bought in a bakery. However, other discoveries may be made if the support and confidence thresholds are adjusted.
#
# Support and Confidence Parameters:
# >* Set these levels too high: find no rules or rules that are too generic to be very useful
# >* Set the threshold too low: an unwieldy number of rules; the operation
# might take a very long time or run out of memory during the learning
# phase.
#
# Dividing association rules into categories:
# >* Actionable Rule -> you can use this to do something meaningful in your business
# >* Trivial Rule -> any rules that are so obvious that they are not worth mentioning. They are clear but not useful.
# >* Inexplicable Rule -> if the connection between the items is so unclear that figuring out how to use the information is nearly impossible.

