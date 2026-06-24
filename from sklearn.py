from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# Load a built-in dataset (similar to your housing data)
data = load_diabetes()
X = data.data  # The features (10 different columns)
y = data.target # The target variable

# Split into training and validation
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


# import kagglehub
# # kagglehub.dataset_download('<owner>/<dataset-slug>')
print('done')



# Combine the raw data and column names into a nice Pandas table
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add the target (the answers) as the last column
df['Target'] = data.target

# Display the first 5 rows in a clean table format
df.head()

#Using random forest on all feature data
rf_baseline = RandomForestRegressor(random_state = 1)
rf_baseline = rf_baseline.fit(train_X, train_y)
rf_baseline_pred = rf_baseline.predict(val_X)
rf_baseline_mae = mean_absolute_error(val_y,rf_baseline_pred )
print(f"The mean absolute error using all columns and rows is {rf_baseline_mae}" )

# population = [] # The main outer list (the whole population)

# THE OUTER LOOP
# for x in range(10): 
    
#    single_chromosome = [] # The inner list
    
#     THE INNER LOOP
#    for y in range(10): 
#         Pick a random 0 or 1, and add it to the inner list
#        random_bit = random.choice([0, 1])
#        single_chromosome.append(random_bit)
        
#     Once the inner loop finishes 10 times, add the finished chromosome to the population
#    population.append(single_chromosome)
import random
#Generating the Population (The Genotypes)
population = [[random.choice([0, 1]) for _ in range(10)] for _ in range(10)]
#The Fitness Function Edge Case
def calculate_fitness(chromosome):
    if sum(chromosome) == 0:
        return 99999
    # Create an empty list to store our winning column numbers
#cols_to_keep = []

# Loop from 0 to the length of the chromosome (which is 10)
#for i in range(len(chromosome)):
    
    # Check the value at the current index
 #   if chromosome[i] == 1:
        
        # If the value is a 1, save the index number!
  #      cols_to_keep.append(i)

#Translating Genes to Columns
    cols_to_keep = [i for i, bit in enumerate(chromosome) if bit == 1]
    
    #Filtering the Dataset (NumPy Slicing)

    filtered_train_X = train_X[:, cols_to_keep]
    filtered_val_X = val_X[:, cols_to_keep]

    #Training and Scoring
    rf = RandomForestRegressor(random_state=1)
    rf.fit(filtered_train_X, train_y)
    preds = rf.predict(filtered_val_X)
    
    return mean_absolute_error(val_y, preds)



generations = 5

for gen in range(generations):
    # 1. Score every chromosome in the population
    scored_population = []
    for chrom in population:
        error = calculate_fitness(chrom)
        scored_population.append((error, chrom))
    
    # 2. Sort them so the one with the LOWEST error is at the top
    scored_population.sort()
    best_error, best_chrom = scored_population[0]
    
    print(f"Generation {gen+1} | Best Error: {best_error:.2f} | Best Genes: {best_chrom}")
    
    
    # --- CROSSOVER & MUTATION ---
    new_population = []
    
    # A. Elitism (Keep the best)
    # We take the top 2 absolute best chromosomes and pass them to the next generation untouched
    new_population.append(scored_population[0][1])
    new_population.append(scored_population[1][1])
    
    # B. Crossover & Mutation (Breed the rest)
    # We need to create 8 more children to get our population back up to 10
    for _ in range(8):
        # Pick two random "parents" from the top 5 performers
        parent1 = random.choice(scored_population[:5])[1]
        parent2 = random.choice(scored_population[:5])[1]
        
        # Crossover: Take the first 5 genes from parent 1, and the last 5 from parent 2
        child = parent1[:5] + parent2[5:]
        
        # Mutation: Loop through the child's genes. 
        # Give every gene a 10% chance to randomly flip (0 becomes 1, 1 becomes 0)
        for i in range(len(child)):
            if random.random() < 0.10:  
                child[i] = 1 - child[i] 
                
        new_population.append(child)
        
    # C. Replace the old generation with the new generation!
    population = new_population