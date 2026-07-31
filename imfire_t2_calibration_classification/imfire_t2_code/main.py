'''
Project: IMfire - Intelligent Management For Wildfires
'''
# %% Import Python Packages
import pandas as pd

# %% Import Main Functions
from FireDanger import FireDanger

# %% Calibration Example

# Required Parameters
SpecNUTS3 = 'PT111' # Region Code
NClust = 6 # Number of Clusters
ThrObt = 'mean' # Threshold Obtaining Mode
iter_max = 100 # Maximum number of iterations

# Import dataset (.csv required)
data = pd.read_csv('Datasets/%s.csv' %(SpecNUTS3), low_memory=False)

# =============================================================================
# Function for Automatic Calibration
ThrList = FireDanger.AutoCalibration(data,NClust,iter_max,ThrObt)
# =============================================================================

# %% Classification Example

# Required Parameters
SpecNUTS3 = 'PT111' # Region Code
NClust = 6 # Number of Clusters
opt = 0 # Option to save classified data in: 0 -> list; or 1 -> table

# Import dataset (.csv required)
data = pd.read_csv('Datasets/%s.csv' %(SpecNUTS3), low_memory=False)

# Import threshold list from .txt file
with open('Thresholds/%s_Thr.txt'%(SpecNUTS3)) as file:
	ThrList = [float(theta) for theta in file]

# =============================================================================
# Function for Classification
ClassData = FireDanger.Classification(data,NClust,ThrList,opt)
# =============================================================================

# %% end of 'main.py'