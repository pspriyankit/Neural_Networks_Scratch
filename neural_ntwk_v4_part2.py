import numpy as np

np.random.seed(0)

X =     [[1 , 2 , 3 , 2.5] ,
         [2.0 , 5.0 , -1.0 , 2.0],
         [-1.5 , 2.7 , 3.3 , -0.8]]   ### consider inputs as features from 3 samples

### saving a model means saving it's weights and biases

### initialize bias with something other than zero to make sure your neurons fire generally so your network does not always propagate zeros and 
### become dead

### intialize weights with some random numbers between -1 to 1 to make sure when they multiply with your input data they values don't keep
### amplifiying after every layer

class Layer_Dense:
    def __init__(self , n_inputs , n_neurons):
        self.weights =  0.10 * np.random.randn(n_inputs , n_neurons)#### the shape of weights was num of neurons * num of inputs = 3X4 
        ### Reversing and using n_inputs , n_neurons---->Doing this removes us the need of doing transpose when are doing forward function.
        self.biases = np.zeros((1 , n_neurons)) ###passing as tuple since first parameter is the shape
        
    
    def forward(self , inputs):
        self.output = np.dot(inputs , self.weights) + self.biases


layer1 = Layer_Dense(4 , 5)
layer2 = Layer_Dense(5 , 2) ### layer 2 i/p would be size or neurons of o/p later 1

layer1.forward(X)

print(layer1.output)

layer2.forward(layer1.output)

print(layer2.output)
### what randn does is give some gaussian distribution bounded to 0 i.e. mean 0


"""
print(0.10*np.random.randn(4,3))
o/p
[[ 0.17640523  0.04001572  0.0978738 ]
 [ 0.22408932  0.1867558  -0.09772779]
 [ 0.09500884 -0.01513572 -0.01032189]
 [ 0.04105985  0.01440436  0.14542735]]
"""
