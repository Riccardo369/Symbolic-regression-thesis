import numpy as np
import time

from Model import SymbolicRegression
from LearningStrategy import GreedyStatisticalMapping
import Errors as er
import Operations as op


model = SymbolicRegression.string_to_tree("mul(X, 2, 3)")

print(model)

model = SymbolicRegression(op.mul(op.Leaf("X"), op.Leaf(2.0), op.Leaf(3.0)))

print(model)

raise ValueError("STOP")

TR_dict = {"X": np.linspace(-1, 1, 10)}

target_len = 10

print(model.get_discrete_skeleton(TR_dict))
print(model)

print(model.get_discrete_skeleton(TR_dict))
print(model.get_discrete_skeleton(TR_dict).derivate("C_0"))

print(model.get_constant_function(TR_dict)(3, 4))

print(model.get_gradient_function_on_constants(TR_dict, target_len)([4, 2]))





class Counter:
        
        def __init__(self, i):
            self.__i, self.__r = i, 0
            
        def __call__(self):
            self.__r += 1
            return self.__r > self.__i


def task(TR_inputs, TR_output, name_json):

    counter = Counter(3)

    tree = SymbolicRegression.string_to_tree("0")
    
    training_algorithm = GreedyStatisticalMapping()
    
    metric_results = tree.learn(TR_inputs,
                                TR_output,
                                training_algorithm,
                                0,
                                stop_criteria = lambda ls: counter(),
                                metric_functions = {"tree": lambda model: str(model), "timestamp": lambda model: time.time()})
    
    print("-"*100)
    print(metric_results["results"])
    print("-"*100)
    for i in metric_results["suspended paths"].keys(): print(i, metric_results["suspended paths"][i])
    print("-"*100)
    for i in metric_results["tried trees"].keys(): print(i, metric_results["tried trees"][i])
    print("-"*100)
    
    for tree in metric_results["results"]["tree"]:
        
        print(f"Tree: {tree}", f"R2:", er.R2(SymbolicRegression.string_to_tree(tree).get_root()
                                         .forward_calculation_memory_sub_tree(TR_inputs, len(TR_output)).get_memory("forward"),
              TR_output))
    
    print("-"*100)
    
    
    
#print(SymbolicRegression.string_to_tree("add(0, cos(X))").simplify_model())
#print(SymbolicRegression.string_to_tree("mul(0, cos(X))").simplify_model())
#print(SymbolicRegression.string_to_tree("add(1, cos(X))").simplify_model())
#print(SymbolicRegression.string_to_tree("mul(1, cos(X))").simplify_model())
#print(SymbolicRegression.string_to_tree("mul(sqrt(X0), sqrt(add(sqrt(X0), sqrt(X0))))").simplify_model())

#raise ValueError("STOP")

TR_inputs = {"X": np.linspace(-10, 10, 10000, dtype = np.float64)}
TR_output = np.sin(TR_inputs["X"]) + np.sin(np.exp(TR_inputs["X"]))

task(TR_inputs, TR_output, "prova1.json")

