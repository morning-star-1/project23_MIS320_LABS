# Converted from Colab notebook. Place CSVs in ./data.
# Outputs stripped; Colab drive mounts removed.

# %% [markdown]
# #MIS 320 Lab 1: Introduction to Colab
# ---
#

# %% [markdown]
# # Part 1: Google Colab
# Google Colab is an executable document that allows you to write and execute Python in your browser. Colab connects your notebook to a cloud based runtime provided by Google.<br>
# <br>
#
#
# *   Notebook documents stored in Google Drive
# *   A notebook document is a list of cells
#

# %% [markdown]
# ## 1. Cells
# Colab has two types of cells: text and code. Click a cell to select it.

# %% [markdown]
# ### 1.1 Text cells
# Text cells are formatted using a simple markup language called Markdown. Double-click to edit a text cell.<br>
# <br>
# Headings are rendered as titles.<br>
#
#
# *   "# Section 1"
# *   "# Section 2"
# *   "## Sub-section under Section 2"
# *   "### Sub-section under the sub-section under Section 2"
# <br>
# <br>
#
# The **table of contents**, available on the left side of Colab, can be used to navigate through the document.
#

# %% [markdown]
# ### 1.2 Code cells
# Below is a code cell. You can click in the cell to select it and execute the Python codes in the following ways:
#
# * Click the **Play icon** in the left gutter of the cell;
# * Type **Cmd/Ctrl+Enter** to run the cell in place;

# %%
print("MIS320 lab1")

# %% [markdown]
# ### 1.3 Adding, moving, and deleting cells
# You can add new cells by using the **+ CODE** and **+ TEXT** buttons that show when you hover between cells. These buttons are also in the toolbar above the notebook where they can be used to add a cell below the currently selected cell.
#
# You can move a cell by selecting it and clicking **Cell Up** or **Cell Down** in the toolbar.
#
# You can delete a cell by selecting it and clicking on the **Delete cell** button on the top-right corner of the cell.

# %% [markdown]
# ## 2. Save your notebook document
#
#
# *   File -> Save
# *   Type **Cmd/Ctrl+S**
#

# %% [markdown]
# ## 3. Download your notebook document
#
# *   File -> Download -> Download .ipynb
# *   Download the file from Google Drive
#

# %% [markdown]
# # Part 2: Basic operators and data structures in Python
#
#

# %%
# Mounting Google Drive

# %%
# Import libraries
import pandas as pd
import seaborn as sns

# %%
# Read data (with assignment operator)
pokemon = pd.read_csv('data/pokemon.csv')
# pokemon is a dataframe
pokemon

# %%
# Examine the number of rows and cols
pokemon.shape

# %%
# Show the head rows of a data frame
pokemon.head() # Default 5 rows

# %%
# Obtain the Attack value for every pokemon
pokemon['Attack'] # Specifing the name of the column, Copy and Paste the title to make it easier

# %%
# Obtain the Attack and Defense values for every pokemon
pokemon[['Attack', 'Defense']] # Double Brackets

# %%
# Extract the first row from data frame
pokemon.iloc[0,:] # Index on zero (first row)
# Column ":" means all the rows

# %%
# Extract the last row from data frame
pokemon.iloc[-1,:] # "-1" for the last row, Column ":" means all the values
# [rows, columns]

# %%
# Extract the third column from data frame
pokemon['Type 1']
# 3rd column is "Type 1" in the CSV File
# OR you can do pokemon.iloc[:,2] because the right side is only for columns
# [rows, columns]
# ":" Means all values

# %%
# Extract the last column from data frame
pokemon.iloc[:,-1]
# "-1" for the last column
# ":" means all the values
# [rows, columns]

# %%
# Extract the first three columns from the data frame
pokemon.iloc[:,0:3]
# 0:3 Start the index at ZERO and END on 3 (0,1,2)
# ":" means all the values
# [rows, columns]

# %%
# Extract the value in the first row and fifth column of the data frame
pokemon.iloc[0,4]
# [rows, columns]

# %%
# Histogram of Attack
snsplot = sns.histplot(x='Attack', data=pokemon)

# We are using functions from the seaborn library
# (Name of the variable, data)

# %%
# Plot a categorical variable: Legendary
snsplot = sns.countplot(x='Legendary', data=pokemon)

# We are using functions from the seaborn library
# (Name of the variable, data)
# Data from CSV file

