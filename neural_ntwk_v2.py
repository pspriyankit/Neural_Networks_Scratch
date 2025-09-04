#### Entire output layer

input = [1 , 2 , 3 , 2.5]

weights = [[0.2 , 0.8 , -0.5 , 1] , 
           [0.5 , -0.91 , 0.26 , -0.5],
           [-0.26 , -0.27 , 0.17 , 0.87]]


bais =[2 , 3 , 0.5]

neuron_output = []

for i in range(0, len(bais)):
    sum = 0
    for j in range(0 , len(input)):
        sum += input[j]*weights[i][j]

    neuron_output.append(sum + bais[i])
    
print(neuron_output)