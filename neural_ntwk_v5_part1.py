

## sigmoid function has a vanishing gradient problem + it is complex than RELU function
## step function does not give a granular output so it is tough to understand how close we are to the target

## We will use RELU function as our activation function here


### Disadvantages of using Linear Activation Function
## 1. It cannot model complex relationships in the data , will fit only linear relationships.

import numpy as np

X =     [[1 , 2 , 3 , 2.5] ,
         [2.0 , 5.0 , -1.0 , 2.0],
         [-1.5 , 2.7 , 3.3 , -0.8]]   ##input features

inputs = [0 , 2 , -1 , 3.3 , 2.7 , 1.1 , 2.2 , -100]

###coding Relu function

"""def relu(inputs)->list :
    output = []
    for i in inputs:
        if i>0:
            output.append(i)
        elif i<=0:
            output.append(0)

    return output    

print(relu(inputs))"""


class Layer_Dense:
    def __init__(self , n_inputs , n_neurons):
        self.weights =  0.10 * np.random.randn(n_inputs , n_neurons)#### the shape of weights was num of neurons * num of inputs = 3X4 
        ### Reversing and using n_inputs , n_neurons---->Doing this removes us the need of doing transpose when are doing forward function.
        self.biases = np.zeros((1 , n_neurons)) ###passing as tuple since first parameter is the shape
        
    
    def forward(self , inputs):
        self.output = np.dot(inputs , self.weights) + self.biases

class Activation_ReLU:
    def forward(self , inputs):
        self.output.append(max(0,inputs))
    








