import numpy as np
import math
import nnfs

nnfs.init()

layer_outputs = [[4.8 , 1.21 , 2.385] ,
                [4.8 , -1.81 , 0.2],
                [1.41 , 1.051 , 0.026]]   #### Batch of the outputs


exp_values = np.exp(layer_outputs)

norm_values = exp_values / np.sum(exp_values , axis = 1 , keepdims= True)

print(norm_values)


####To avoid the overgrowth of e^x operation since it is an exponentiation it grows exponentially really fast so we might get overflow error condition
### To fix it before doing exponentiation we substract with the max num of numpy array(u)  , v(i) = u(i) - max(u)




          
 

