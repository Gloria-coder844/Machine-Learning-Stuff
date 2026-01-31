#!/usr/bin/env python
# coding: utf-8

# In[3]:


#the grid search method
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# 1. Load and split data
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# 2. Define the parameter grid (depths to test)
param_grid = {'max_depth': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}

# 3. Initialize the Grid Search with Cross-Validation
grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# 4. Output the results
print(f"Best Max Depth: {grid_search.best_params_['max_depth']}")
print(f"Best Cross-Validation Accuracy: {grid_search.best_score_:.2f}")

# 5. Evaluate on the final test set
best_model = grid_search.best_estimator_
print(f"Final Test Accuracy: {best_model.score(X_test, y_test):.2f}")


# In[ ]:




