'''
Project: IMfire - Intelligent Management For Wildfires
'''
# %% Import Python Packages
import pandas as pd
import numpy as np
import sys
import os

# %% Define class
class FireDanger:
	
	# %% Calibration Function
	def AutoCalibration(data,NClust,iter_max,ThrObt):
		
		NUTS = data['NUTS3'][0] # Region Code
		
		# Perform function to define input variables
		X = InputSetting(data)
		
		# Perform function to initialize the centers for all clusters
		centers_ini = InitialCenter(data,NClust)
		
		# Run k-means clustering algorithm
		[idx,centers] = kmeans(X,centers_ini,NClust,iter_max)
		
		# Obtain thresholds from the clustering results
		ThrList = ObtainThresholds(X,idx,NUTS,NClust,ThrObt) 
		
		# Check for folder to save data
		if not os.path.exists('Thresholds'):
			os.makedirs('Thresholds')
		
		# Save threshold list to a .txt file
		with open('Thresholds/%s_Thr.txt'%(NUTS), "w") as savelist:
			savelist.writelines('%s\n'%(theta) for theta in ThrList)
		
		return(ThrList)
	
	# %% Classification Function
	def Classification(data,NClust,ThrList,opt):
		
		NUTS = data['NUTS3'][0] # Region Code
		
		ClassList = [] # Declare classification list
		
		# Auxiliar list to facilitate the classification of data
		ThrAux = []
		ThrAux.append(-1e10)
		ThrAux.extend(ThrList)
		ThrAux.append(1e10)
		
		# Fire danger classification based on FWI value
		for FWI_value in data['FWI']:
			for cc in range(NClust):
				if FWI_value > ThrAux[cc] and FWI_value <= ThrAux[cc+1]:
					ClassList.append(cc + 1)
					break
		
		# Check for folder to save data
		if not os.path.exists('Classified'):
			os.makedirs('Classified')
		
		if opt == 0: # Save fire danger classes as list
			ClassData = ClassList
			with open('Classified/%s_Class.txt'%(NUTS), "w") as savelist:
				savelist.writelines('%s\n'%(single) for single in ClassData)
			
		elif opt == 1: # Save fire danger classes with data provided (as table)
			ClassData = data
			ClassData['FireDangerClass'] = ClassList
			ClassData.to_csv('Classified/%s_Class.csv' %(NUTS), index=False)
		
		return(ClassData)

# %% Auxiliary Functions

# %% Function to define input variables for clustering
def InputSetting(data):
	
	x1 = np.asarray(data['FWI']) # Nominal value of Fire Weather Index
	x2 = np.asarray(data['Nbr_Fires']) # Number of occurrences of fires
	x3 = np.asarray(data['Brnd_area']) # Burnt area value
	
	X = np.array([x1,x2,x3]) # Join the input variables into one
	
	return(X)

# %% Function to define the initial centers based on the dataset.
def InitialCenter(data,NClust):
	
	# Remove duplicate data (avoid errors during k-means clustering)
	removeduplicate = \
		data.drop_duplicates(subset=['FWI','Nbr_Fires','Brnd_area'], \
					   keep='first')
	
	# Data available for choosing centers
	rmv1 = np.asarray(removeduplicate['FWI'])
	rmv2 = np.asarray(removeduplicate['Nbr_Fires'])
	rmv3 = np.asarray(removeduplicate['Brnd_area'])
	dataforcenter = np.array([rmv1,rmv2,rmv3])
	
	# Random selection of data to compose the initial centers of the clusters
	centers_ini = dataforcenter[:,np.random.choice(dataforcenter.shape[1], \
												size=NClust, replace=False)]
	
	return(centers_ini)

# %% Function to run k-means clustering algorithm
def kmeans(data,centers_ini,NClust,iter_max):
	
	# Take the dimensions of the dataset, i.e. 'p' features, 'N' samples
	(p,N) = data.shape
	
	# Initialize distance between cluster centers and sample data
	dist = np.zeros((NClust,N))
	
	# Create centers from the initial defined configuration
	centers = centers_ini
	
	# Start iteration
	for it in range(iter_max):
		
		# Call centers from the previous iteration
		centers_ant = centers
		
		# Calculate the distance between the centers and the data
		for i in range(NClust):
			for k in range(N):
				diff = (data[:,k]-centers_ant[:,i])[np.newaxis].T
				dist[i,k] = (diff.T)@(diff)
		
		# Initialize the indexes for all clusters
		idx = []
		
		for i in range(NClust):
			# Initialize index list for the i-th cluster
			index_sel = []
			
			# Select indexes based on the minimum distance
			for k in range(N):
				if dist[:,k].argmin() == i:
					index_sel.append(k)
			
			# Number of indexes selected for the i-th cluster
			Ni = len(index_sel)
			
			# Computing the new centers for each cluster
			# If no indexes are selected:
			if Ni == 0: 
				centers[:,i] = np.zeros((p))
			
			# If indexes are selected:
			else: 
				centers[:,i] = (np.sum(data[:,index_sel],axis=1))/Ni
			
			# Merge index lists
			index_sel = np.asarray(index_sel).T
			idx.append(index_sel)
		
		# Termination condition (if the centers do not vary)
		if np.sum(abs(centers-centers_ant))==0:
			break
		
	return([idx,centers])

# %% Function to obtain thresholds from the clustering results
def ObtainThresholds(X,idx,Region,NClust,ThrObt):
	
	# Initialize threshold list
	thresholds = []
	Thr_Learn = []
	
	# If 'Maximum mode' is selected:
	if ThrObt == 'max':
		for i in range(NClust-1):
			thr_value = X[0,max(idx[i])]
			thresholds.append(thr_value)
		
	# If 'Mean mode' is selected:
	elif ThrObt == 'mean':
		for i in range(NClust-1):
			thr_value = (X[0,max(idx[i])]+X[0,min(idx[i+1])])/2
			thresholds.append(thr_value)
		
	# Error message in case of wrong selection of threshold obtaining mode
	else:
		print('< Invalid Threshold Obtaining Mode. >')
		sys.exit()
	
	# Sort list of thresholds (by fire danger class)
	thresholds = sorted(thresholds, reverse=False)
	
	# Declaring keys and values to compose the threshold dataset
	keys = []; values = []
	
	# Register trial and Region
	keys.append('NUTS3'); values.append(Region)
	
	# Register the thresholds between two fire danger classes
	for i in range(NClust-1):
		keys.append('Thr_C%d-%d' %(i+1,i+2))
		values.append(thresholds[i])
	
	# Join keys and values for the thresholds dataset
	Thr_Learn.append(dict(zip(keys, values)))
	
	return(thresholds)

# %% end of 'main.py'