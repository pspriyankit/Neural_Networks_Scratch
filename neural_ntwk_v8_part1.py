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


class Activation_Softmax :
    def forward(self , inputs):
        exp_values = np.exp(inputs - np.max(inputs , axis = 1 , keepdims = True))
        probabilities = exp_values / np.sum(exp_values , axis = 1 , keepdims = True)
        self.output = probabilities

###Loss class that just calculates the mean loss and returns it on Test data

### Negative_LogLikelihood Class that calculates the training loss and returns the clipped log -ve loss 

class Loss:
    def calculate(self , output , y):
         losses = self.forward(output , y)
         data_loss = np.mean(losses)
         return data_loss
    
class Neg_LogLikelihood_Loss(Loss):
    def forward(self , y_pred , y_true):
        samples = len(y_pred)
        y_pred_clipped = np.clip(y_pred , 1e-7 , 1 - 1e-7)
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples) , y_true]
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(y_pred_clipped * y_true , axis = 1)
        neg_log_likelihoods = -np.log(correct_confidences)
        return neg_log_likelihoods

###Class to check accuracy will implement later
# class Accuracy:
#     def calculate(self , output , y):
#         max_values = np.argmax(output , axis = 1)
#         if len(y.shape) == 1:
#             accuracy = np.mean(max_values == y)
#         elif len(y.shape) == 2:
#             samples = len(y)
#             accuracy = np.mean(np.max_values)

X,y = spiral_data(samples = 100 , classes = 3)
dense1 = Layer_Dense(2 , 3)
activation1 = Activation_ReLU()

dense2 = Layer_Dense(3 , 3)
activation2 = Activation_Softmax()

dense1.forward(X)
activation1.forward(dense1.output)

dense2.forward(activation1.output)
activation2.forward(dense2.output)

print(activation2.output[:5])  ### there will be 300 samples but just printing o/p of first 5


loss =  Neg_LogLikelihood_Loss()
final_loss = loss.calculate(activation2.output , y)

print("final_loss:" , final_loss)




