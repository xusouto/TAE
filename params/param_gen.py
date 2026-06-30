import itertools

'''
# Parameters as lists QAOA
param1_values = [0, 1, 2, 3, 4]                     # instance
param2_values = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]      # seed
param3_values = [1, 2, 3, 4, 5, 6]                  # depth'''

# Parameters as lists TAE
param1_values = [0]                                                                    # instance
param2_values = list(range(10)) # seed
#param3_values = list(range(5,7))                                                               # depth         
param3_values = list(range(5, 201, 5))            

# All combinations 
combinations = list(itertools.product(param1_values, param2_values, param3_values))

with open("param_tae_trotter2.txt", "w") as f:
    for combination in combinations:
        f.write(" ".join(map(str, combination)) + "\n")

print("Combinations saved to parameter_combinations.txt")