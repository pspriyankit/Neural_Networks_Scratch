import numpy as np
import nnfs
from nnfs.datasets import spiral_data

nnfs.init() ###keeping the same random seed

X,y = spiral_data(100 , 3)

class Layer_Dense:
    def __init__(self , n_inputs , n_neurons):
        self.weights =  0.10 * np.random.randn(n_inputs , n_neurons)#### the shape of weights was num of neurons * num of inputs = 3X4 
        ### Reversing and using n_inputs , n_neurons---->Doing this removes us the need of doing transpose when are doing forward function.
        self.biases = np.zeros((1 , n_neurons)) ###passing as tuple since first parameter is the shape
        
    
    def forward(self , inputs):
        self.output = np.dot(inputs , self.weights) + self.biases

class Activation_ReLU:
    def forward(self , inputs):
        self.output = np.maximum(0,inputs)

layer1 = Layer_Dense(2 , 5)

layer1.forward(X)

activation1 = Activation_ReLU()



print(layer1.output)

activation1.forward(layer1.output)

print(activation1.output)

