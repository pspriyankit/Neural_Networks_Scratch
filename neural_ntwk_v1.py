#####input layer

input = [1 , 2 , 3]

weights = [0.2 , 0.8 , -0.5]

bais = 2

neuron_output = 0

for i in range(0, len(input)):
    neuron_output += input[i]*weights[i]
    

neuron_output += bais


print(neuron_output)