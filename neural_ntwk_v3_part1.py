
input = [1 , 2 , 3 , 2.5]

weights = [[0.2 , 0.8 , -0.5 , 1] , 
           [0.5 , -0.91 , 0.26 , -0.5],
           [-0.26 , -0.27 , 0.17 , 0.87]]


bais =[2 , 3 , 0.5]

output_layers = []

for n_weights , n_baises in zip(weights , bais):
    neuron_output = 0
    for n_inputs , n_weigh in zip(input , n_weights):
        neuron_output += n_inputs * n_weigh
    
    output_layers.append(neuron_output + n_baises)

print(output_layers)



"""
Tensor is an object that can be represented as an array
"""