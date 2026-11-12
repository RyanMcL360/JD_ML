'''
Ryan McLister
Junior Design Final Project
Applying Machine Learning to NBA game predicting
Creation Date: 11/12/2026
'''

# TODO: Data Sourcing
# TODO: Extract Features from selected sets
# TODO: split sets into training/test sets
# TODO: Train multiple different models:
    #Linear/Logisitic Regression / NN / Random Forest/ k-NN
# TODO: Metrics Evaluation: 
    # Accuracy of different models vs Test sets
    # Comparative Accuracies of all models
    # Compute an average accuracy for all models - can contribute to classifier
    # Cost of each model
    # Analyze vs real books, and predict and measure on games

import numpy as np

import nba_api
from nba_api.stats.static import players, teams #time.sleep(1) in loops to avoid timeouts
from nba_api.stats.endpoints import TeamInfoCommon
import pandas as pd

#function to fetch all team from nba_api
def get_all_teams():
    try:
        all_teams = teams.get_teams()
        return all_teams
    except Exception as e:
        print("Error fetching teams: {e}")
        return []


#load teams
team_list = get_all_teams()
for t in team_list: 
    print(f"{t['full_name']} (ID: {t['id']})")

#can access team endpoints with ID : team_list['id']
#initial commit