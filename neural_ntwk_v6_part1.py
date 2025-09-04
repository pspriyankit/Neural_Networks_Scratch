
### exponentiating and than normalizing for implementation of the softmax function
###Raw python implmentation

"""import math

layer_outputs = [4.8 , 1.21 , 2.385]

E = math.e


exp_values = []

for output in layer_outputs:
    exp_values.append(E**output)

print(exp_values)


norm_base = sum(exp_values)

norm_values = []

for output in exp_values:
    norm_values.append(output / norm_base)

print(norm_values)

print(sum(norm_values))
"""
###numpy implementation exponentiation and than normalization which makes up the softmax function

import math
import numpy as np
import nnfs

nnfs.init()

layer_outputs = [4.8 , 1.21 , 2.385]

E = math.e


exp_values = np.exp(layer_outputs)

print(exp_values)


norm_values = exp_values / np.sum(exp_values)


print(norm_values)

print(sum(norm_values))



