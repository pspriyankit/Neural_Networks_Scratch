import numpy as np

#Batches

#cpus have limited cores but GPUS have 100s or 1000s of core on which we can run them and make calculations faster

input = [[1 , 2 , 3 , 2.5] ,
         [2.0 , 5.0 , -1.0 , 2.0],
         [-1.5 , 2.7 , 3.3 , -0.8]]   ### consider inputs as features from single samples


##Layer1
weights = [[0.2 , 0.8 , -0.5 , 1] , 
           [0.5 , -0.91 , 0.26 , -0.5],
           [-0.26 , -0.27 , 0.17 , 0.87]]

biases = [2 , 3 , 0.5]

###Layer2
weights2 = [[0.1 , -0.14 , 0.5],
           [-0.5 , 0.12 , -0.33],
           [-0.44 , 0.73 , -0.13]]

biases2 = [-1 , 2 , -0.5]


output_layers1 = np.dot(input , np.array(weights).T) + biases
output_layers2 = np.dot(output_layers1 , np.array(weights2).T) + biases2


print(output_layers2)
 

"""
Consider total training points = 512
Training with
Batch size = 1 , lines moves / updates everytime it sees an input/feature point

.........

Batch size = 20 , lines moves / updates slowly it sees an input/feature point as movement depends on 20 points

.........

Batch size = 40 , lines moves / updates even slowly it sees an input/feature point as movement depends on 40 points

Batch size = 32 is most common but may vary on problem type

.........

Batch size = 512 , lines tries to map all points exactly and leads to overfitting , so showing all points at once is not suggested

"""






