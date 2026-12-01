import numpy as np
from scipy.optimize import minimize

import Operations as op
import Errors as er
import StatisticalHeuristics as sh
import Indicators as ind
from Model import SymbolicRegression


class GreedyStatisticalMapping:
    
    def __init__(self):
        
        self._model = None
        self._metric_results = {}
        self._metric_functions = []

        #In both dicts = skeleton: constants
        #Suspended paths: All suspended paths not already tried
        #Tried trees: All paths tried
        self._dict_extension_history = {"suspended paths": dict(), "tried trees": dict()}

    #Action where save every metrics
    def checkpoint_metrics(self):
        for key in self._metric_results:
            result = self._metric_functions[key](self._model)
            self._metric_results[key].append(result)
            print(key, result)
        
    #Operation before training phase
    def _pre_learning(self, model, metrics):
        self._model = model
        self._metric_functions = metrics
        self._metric_results = {key: [] for key in metrics.keys()}
    
    
    def __call__(self, model, TR_inputs_dict, TR_output, alpha, stop_criteria, metric_functions = {}):
        
        self._alpha = alpha
        
        self._pre_learning(model, metric_functions)
        self._body_learning(TR_inputs_dict, TR_output, stop_criteria)
        
        result = self._metric_results.copy()
        self._metric_results = {}
        
        result = {"results": result} | self._dict_extension_history
        
        return result
    
    def get_model(self):
        return self._model
        
    def get_metrics(self):
        return self._metric_results.copy()
        
    def set_metrics(self, metrics):
        self._metrics = metrics.copy()
       
    def __valid_dict_history_form(Dict):
        if(not all([type(x) == str for x in Dict.keys()])): return False
        if(not all([type(x) in [tuple, list] and 
                    len(x) == 2 and 
                    type(x[0]) == int and 
                    type(x[1]) in [int, float] for x in Dict.values()])): return False

        for key in Dict.keys():
            try: SymbolicRegression.string_to_tree(key)
            except: return False

        return True

    def get_dict_extension_history(self):
        return self._dict_extension_history.copy()
    
    def set_dict_extension_history(self, Dict):
        valid = GreedyStatisticalMapping.__valid_dict_history_form(Dict)
        if(valid): self._dict_extension_history = Dict.copy()
        return valid

    #rollback to a previous tree
    def rollback(self):
        
        dictionary = self._dict_extension_history["suspended paths"]
        
        choices = sorted(list(dictionary.keys()), key = lambda x: -x["score"])
        
        if(len(choices) == 0): return False
        
        choice = choices[0]
        self._model = SymbolicRegression.string_to_tree(choice)
        self._model.load_constant_solution(dictionary[choice]["constants"])
        self._actual_MDL = dictionary[choice]["MDL"]
        
        self._dict_extension_history["tried trees"][choice] = {"constants": dictionary[choice]["constants"]}
        del self._dict_extension_history["suspended paths"][choice]
        
        print(f"Rollback to: {self._model}")
        
        return None



    #Calculate all statistical heuristic considering only the operations that has no any problem with domain 
    def valid_heuristics_analysis(self, X, Y, X_name = None):
        coefficients = sh.all_heuristic_statisticals(X, Y, X_name)
        return [x for x in coefficients if getattr(op, x['unary operation']).check_input_domain(0, X)]    
      
    #Operation of scaling coefficient
    def __scaling_coefficients(self, coefficients, scaling_coeff):
        for c in coefficients: c["score"] *= scaling_coeff
   
    #Base analysis: statistical analysis atomic operation
    def __base_analysis(self, node, TR_inputs_dict, target_len):
        
        #Extract output
        Y = node.get_memory("backward")
        
        name = node.get_name()
        
        mask = np.isfinite(Y)
        
        Y = Y[mask]
        
        results = []
        
        #Candidate modification (constant replacing)
        results.append({"modification": "replace",
                        "leaf": np.mean(Y),
                        "score": 1 / (1 + np.std(Y))})
        
        #Candidates modifications (for each variable replacing)
        for f in TR_inputs_dict.keys():
            
            #If the node is a variable f, do not consider the modification (it would be a pointless modification; the tree will not be changed)
            if(f == name): continue
            
            results.append({"modification": "replace",
                            "leaf": f,
                            "score": np.abs(ind.pearson_correlation(TR_inputs_dict[f][mask], Y))})

        self.__scaling_coefficients(results, np.sum(mask) / target_len)
        
        return results

    #Node non linear analysis: statistical analysis atomic operation
    def __node_non_linear_analysis(self, node, X, target_len, name):
        
        #Extract node father
        father = node.get_father()
        father_non_invertible = father != None and not father.is_invertible()  
        
        #Non invertible father
        if(father_non_invertible):
            
            results = []

            Y_father = father.get_memory("backward")

            mask = np.isfinite(Y_father)

            #Calculate for all operations (all unary operations are needed)
            for uo in ["sin", "cos", "exp", "ln", "sqrt", "div"]:
                
                real_uo = getattr(op, uo)
                                                    
                #If this operation has problems alreay with domain, will create problem to tree all, so it is not a good operation
                if(not real_uo.check_input_domain(0, X)): continue
                                                    
                g = real_uo.forward_calculation([X])
                          
                #Calculate the linear correlation between g = ou(X) and pseudo inverse of g from Y (and apply the scaling, because it is a particular situation, the Y is not the node Y but the father Y)
                results.append({"variable": name,
                                "modification": "hat",
                                "unary operation": real_uo,
                                "score": np.abs(ind.pearson_correlation(g[mask], real_uo.backward_calculation([g[mask]], Y_father[mask])[0]))})
        
        #Invertible father
        else:
            
            Y = node.get_memory("backward")
            
            mask = np.isfinite(Y)
            results = self.valid_heuristics_analysis(X, Y, name)
            
            for x in results:
                x["modification"] = "hat"
                x["unary operation"] = getattr(op, x["unary operation"])
            
        self.__scaling_coefficients(results, np.sum(mask) / target_len)
        
        return results

    #Leaf non linear analysis: statistical analysis atomic operation
    def __leaf_non_linear_analysis(self, node, TR_inputs_dict, target_len):
    
        Y = node.get_memory("backward")
        
        mask = np.isfinite(Y)
        
        #Choose the best variable with absolute value chatterjee correlation
        variable_choices = [{"var": x, "score": np.abs(ind.chatterjee_correlation(TR_inputs_dict[x][mask], Y))} for x in TR_inputs_dict.keys()]
        var_choosed = sorted(variable_choices, key = lambda x: -x["score"])[0]["var"]
        
        #Apply Node non linear analysis
        return self.__node_non_linear_analysis(node, TR_inputs_dict[var_choosed], target_len, var_choosed)

    #Horizontal complete analysis: statistical analysis atomic operation
    def __horizontal_complete_analysis(self, node, TR_inputs_dict, target_len, chain_type):
        
        #Create a puppet node
        real_node = op.Leaf(0)
        
        #Set forward and backward vector values for analysis
        real_node.set_memory("forward", 0, target_len)
        real_node.set_memory("backward", chain_type.backward_calculation([node.get_memory("forward")], node.get_memory("backward"))[0], target_len)
        
        results = []
        
        #Apply leaf non linear and base analysis
        results += self.__leaf_non_linear_analysis(real_node, TR_inputs_dict, target_len)
        results += self.__base_analysis(real_node, TR_inputs_dict, target_len)
        
        #Add additional labels for each extensions calculated
        for c in results:
            c["modification"] = "horizontal extension"
            c["operation extension"] = chain_type
        
        return results




    #Heuristic analysis step, where from each node, extract every candidates extensions
    def heuristics_analysis(self, TR_inputs_dict, TR_output):
        
        target_len = len(TR_output)
        
        choices = []
  
        def all_analysis(node):

            coefficients = []

            #Add constant and linear coefficients about itself (cost 1 + var)
            coefficients += self.__base_analysis(node, TR_inputs_dict, target_len)
            
            #For unary and chain operations  (cost: oper)
            if(not isinstance(node, op.Leaf)): coefficients += self.__node_non_linear_analysis(node, node.get_memory("forward"), target_len, None)

            #For leaf node (variable and constant)  (cost: oper)     
            else: coefficients += self.__leaf_non_linear_analysis(node, TR_inputs_dict, target_len)
            
            #The chain operation (cost: oper)
            if(isinstance(node, op.ChainOperationNode)):
                
                Y = node.get_memory("backward")
                mask = np.isfinite(Y)
                
                #Choose the most important features with FOCI algorithm
                matrix_features = np.array([x.get_memory("forward")[mask] for x in node.get_childrens()]).T
                
                #Extract important childrens
                important_childrens = ind.most_important_features(matrix_features, Y[mask])
                
                #If number of important childrens variabile is at least 1
                if(len(important_childrens) >= 1):
                
                    #Divide the important childrens to not important childrens
                    childrens = []
                    other_childrens = []
                    
                    for i, c in enumerate(node.get_childrens()):
                        
                        if(i in important_childrens): childrens.append(c)
                        else: other_childrens.append(c)
   
                    #Calculate the total input of important nodes and other nodes
                    total_input = node.__class__.forward_calculation([x.get_memory("forward") for x in childrens])
                    total_other_input = node.__class__.forward_calculation([x.get_memory("forward") for x in other_childrens])
 
                    if(type(total_input) in [float, int]):
                        total_input = np.full_like((len(TR_output)), total_input)
                    
                    if(type(total_other_input) in [float, int] or total_other_input.shape == ()):
                        total_other_input = np.full_like(total_input, 0 if type(node) == op.add else 1)
                    
                    #Calculate the two backwards, considering most important nodes like one unit node, and other nodes like another unit under add chain
                    l = op.Leaf(0)
                    l.set_memory("backward", node.__class__.backward_calculation([total_input, total_other_input], Y)[0], target_len)

                    new_coefficients = self.__node_non_linear_analysis(l, total_input, target_len, None)
                    
                    #Calculate all coefficients considering only the total input of important node and backward of important node
                    for c in new_coefficients:
                        del c["variable"]
                        c["modification"] = "sub childrens"
                        c["childrens"] = important_childrens
                    
                    coefficients += new_coefficients
                    
            father = node.get_father()
            
            #Add new extension considering horizontal extension for addition and multiplication
            if(not isinstance(father, op.add)): coefficients += self.__horizontal_complete_analysis(node, TR_inputs_dict, target_len, op.add)
            if(not isinstance(father, op.mul)): coefficients += self.__horizontal_complete_analysis(node, TR_inputs_dict, target_len, op.mul)
            
            #Sort and filter the coefficients considering only the valid number and not 0 coefficients
            coefficients = sorted([x for x in coefficients if (np.isfinite(x["score"]))], key = lambda x: -x["score"])
            
            #Scale the coefficients considering ow many data is aviable in this node
            for coeff in coefficients: coeff["node"] = node
            
            return coefficients
        
        #Extract all candidates considering from nodes
        for x in self._model.get_root().get_all_subtree_nodes(): choices += all_analysis(x)

        return sorted(choices, key = lambda x: -x["score"])
  
    def __translate_subtree(self, choice):
        
        modification = choice["modification"]
        node = choice["node"]
        
        #Choose the path for create the new node to substitute
        
        if(modification == "replace"): new_node = op.Leaf(choice["leaf"])
            
        elif(modification == "hat"): 
            
            new_node = choice["unary operation"]()
            new_node.new_connection(node.copy_sub_tree() if choice["variable"] == None else op.Leaf(choice["variable"]))

        elif(modification == "horizontal extension"):
            
            #Add a simple leaf
            if("leaf" in choice.keys()): brother = op.Leaf(choice["leaf"])
            else: 
                
                brother = choice["unary operation"]()            
                brother.new_connection(op.Leaf(choice["variable"]))
                
            new_node = choice["operation extension"]()
            new_node.new_connection(brother)
            new_node.new_connection(node.copy_sub_tree())
        
        elif(modification == "sub childrens"): 
            
            new_node = choice["node"].__class__()
            
            sub_set = []
            others = []
            
            important_childrens = choice["childrens"]

            for a, c in enumerate(node.get_childrens()):
                                   
                if(a in important_childrens): sub_set.append(c)
                else: others.append(c)
                
            sub_set_child = choice["unary operation"]()
            chain_sub_set_child = choice["node"].__class__()
            
            sub_set_child.new_connection(chain_sub_set_child)
            for x in sub_set: chain_sub_set_child.new_connection(x.copy_sub_tree())
            
            new_node.new_connection(sub_set_child)
            for x in others: new_node.new_connection(x.copy_sub_tree())
        
        else: raise TypeError(f"Modification type {modification} is not allowed")
        
        return new_node
        

    #CAPIRE SE L' ESTENSIONE VA FATTA SEMPRE (SCARTANDO I PUNTI IN CUI LA BACKWARD NON C'è), O FARLA SOLO QUANDO CI SONO TUTTI I PUNTI (QUINDI LASCIARE TUTTO COSì)
    def __linear_extension(self, node, TR_inputs_dict, output, target_len):
        
        #return node
        
        node.forward_calculation_memory_sub_tree(TR_inputs_dict, target_len)
        
        real = node.get_memory("forward")

        mean_fx = np.mean(real)
        mean_y = np.mean(output)

        diff_fx = real - mean_fx
        diff_y = output - mean_y

        a = np.sum(diff_fx * diff_y) / np.sum(diff_fx**2)
        b = mean_y - a * mean_fx
        
        if(not np.isfinite(a)): a = 1
        if(not np.isfinite(b)): b = 0
        
        return op.add(op.mul(op.Leaf(a), node), op.Leaf(b))
    



    #Extension phase (tree already wet with TR set)
    def __extension_step(self, TR_inputs_dict, TR_output):
        
        target_len = len(TR_output)
        
        generator_starting_points = np.random.default_rng(seed = 42)
        
        #FORWARD - BACKWARD STEPS
        self._model.get_root().forward_calculation_memory_sub_tree(TR_inputs_dict, target_len).backward_calculation_memory_sub_tree(TR_output, target_len)
        
        #STATISTICAL SCORES STEP
        choices = self.heuristics_analysis(TR_inputs_dict, TR_output)
        
        final_choices = []
        
        forbidden_skeletons = set(self._dict_extension_history["suspended paths"].keys()).union(set(self._dict_extension_history["tried trees"].keys()))
        clusters = dict()
        
        for choice in choices:
            
            #Apply the modification with linear extension
            old_node = choice["node"]    
            new_node = self.__linear_extension(self.__translate_subtree(choice), TR_inputs_dict, old_node.get_memory("backward"), target_len)
            
            #Calculate the puppet
            self._model.replace_subtree(old_node, new_node)
            puppet = self._model.copy()
            self._model.replace_subtree(new_node, old_node)

            #Simplification -> sort the tree
            puppet.simplify_model(TR_inputs_dict, hard = True).get_root().sort_internal_nodes()
            
            #Extract the continuous solution and discrete skeleton
            continuous_solution = tuple([x.get_name() if x.is_constant() else None for x in puppet.get_leafs()])
            skeleton = puppet.get_discrete_skeleton(TR_inputs_dict)
            
            #Cluster the skeleton and continuous solution
            str_skeleton = str(skeleton)
            
            valid_indices = [i for i, x in enumerate(continuous_solution) if x is not None]
            total_consts = len(valid_indices)
            
            #Do not insert the skeleton if it is forbidden or there is no any constant to optimize
            if(str_skeleton in forbidden_skeletons): continue
            
            if(str_skeleton not in clusters.keys()):
                
                clusters[str_skeleton] = []
                
                if(total_consts == 0):
                   
                    # Genera tutti e 3 i campioni in una sola chiamata a NumPy (molto più veloce!)
                    samples = generator_starting_points.normal(loc=0.0, scale=10.0, size=(3, total_consts))

                    base_list = [None] * len(continuous_solution)
                    
                    for point in samples:
                        
                        base = base_list.copy()
                        
                        #print(puppet)
                        
                        #Optimize
                        fun = puppet.get_constant_function(TR_inputs_dict)
                        gradient = puppet.get_gradient_function_on_constants(TR_inputs_dict, target_len)
                        
                        def loss_and_grad_function(constants):
                            with np.errstate(all="ignore"):
                                y_model = fun(*constants)
                                loss = float(er.MSE(y_model, TR_output))
                                
                                if not np.isfinite(loss): return 1e15, np.zeros_like(constants, dtype=np.float64)
                                    
                                grad = -(2.0 / target_len) * (gradient(constants) @ (TR_output - y_model))
                                
                                if not np.all(np.isfinite(grad)): grad = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
                                    
                            return loss, grad
                            
                        #print(point)
                        
                        #point = minimize(fun = loss_and_grad_function, x0 = point, method = "BFGS", jac = True, options = {"maxiter": 10, "gtol": 1e-5}).x

                        #Make a final ridefinition of values constants / result
                        for idx, val in zip(valid_indices, point):
                            base[idx] = val

                        #Apply the new solution (considering the statistical score like most low possible, because we don't have the statistical score)
                        clusters[str_skeleton].append((base, -float("inf")))
                    
                    
            
            clusters[str_skeleton].append((continuous_solution, choice["score"]))
        
            
        #Calculate and choose the best continuous solution for each cluster
        for cluster in clusters.keys():
            
            #print("CLUSTER:", cluster)
            #for i in clusters[cluster]: print(i)
            
            score = -float("inf")
            
            puppet = SymbolicRegression.string_to_tree(cluster)
            
            candidates = []
            
            for constants, s in clusters[cluster]:
                
                score = max([score, s])
                
                puppet.load_constant_solution(constants)
                
                puppet.get_root().forward_calculation_memory_sub_tree(TR_inputs_dict, target_len)
                
                candidates.append((puppet.copy(), er.MSE(puppet.get_root().get_memory("forward"), TR_output)))
                
            #Prepare the final result from this cluster
            winner = sorted(candidates, key = lambda x: x[1])[0][0]
            winner.get_root().forward_calculation_memory_sub_tree(TR_inputs_dict, target_len)
            
            constants = winner.extract_constant_solution()
            
            skeleton = winner.get_discrete_skeleton(TR_inputs_dict)
            
            final_choices.append({"structure": str(skeleton), "constants": constants, "score": score, "MDL": self.__calculate_MDL(puppet, TR_output)})
            
        
        #for i in final_choices: print(i)
        
        
        #Filter choices where: actual MDL >= MDL
        final_choices = [x for x in final_choices if np.isfinite(x["MDL"]) and x["MDL"] <= self._actual_MDL]
        
        #CONTROL TO ROLLBACK
        if(final_choices == []): return self.rollback()
        
        final_choices = sorted(final_choices, key = lambda x: -x["score"])

        #Choose the next model
        choice = final_choices[0]
        self._model = SymbolicRegression.string_to_tree(choice["structure"])
        
        self._model.load_constant_solution(choice["constants"])
            
        self._actual_MDL = choice["MDL"]
        
        #SYNTAX REDUCTION STEP
        self._model.simplify_model(TR_inputs_dict, hard = True)
        
        for i in final_choices[1:]:

            try: actual_score =    self._dict_extension_history["suspended paths"][i["structure"]]["score"]
            except: actual_score = -float("inf")

            #Save the model, saving the max score between actual and new score
            self._dict_extension_history["suspended paths"][i["structure"]] = {"constants": i["constants"], "score": max([i["score"], actual_score]), "MDL": i["MDL"]}
            
        structure_choice = choice["structure"]
        del choice["structure"]
            
        self._dict_extension_history["tried trees"][structure_choice] = {"constants": choice["constants"]}
        
        try: del self._dict_extension_history["suspended paths"][choice["structure"]]
        except: pass

        return True
    
    

    #Calculate MDL score, and update the MDL history values
    def __calculate_MDL(self, model, TR_output):
        error = er.MSE(model.get_root().get_memory("forward"), TR_output)
        complexity = len(model.get_root().get_all_subtree_nodes())
        
        return error + (self._alpha * complexity)


    #Start body iterations training
    def _body_learning(self, TR_inputs_dict, TR_output, stop_criteria):
        
        len_inputs = [len(TR_inputs_dict[x]) for x in TR_inputs_dict.keys()]
        
        if(np.var(len_inputs) > 0): raise ValueError("All TR features has to have the same value numbers")

        if(len(len_inputs) == 0 and np.var(TR_output) >= 1e-15): raise ValueError("TR inputs are not exists and output is not a constant")
        elif(type(TR_output) not in [int, float] and len(TR_output) != np.mean(len_inputs)): raise ValueError("TR output has no the same points of TR input")

        #Set the constant in numpy array (so everything is in array)
        if(type(TR_output) in [int, float]): TR_output = np.array([TR_output for _ in range(np.mean(len_inputs))])
        
        self._dict_extension_history["tried trees"][str(self._model.get_discrete_skeleton(TR_inputs_dict))] = {"constants": self._model.extract_constant_solution()}
        
        target_len = len(TR_output)
        self._model.get_root().forward_calculation_memory_sub_tree(TR_inputs_dict, target_len).backward_calculation_memory_sub_tree(TR_output, target_len)
        self._actual_MDL = self.__calculate_MDL(self._model, TR_output)
        
        self.checkpoint_metrics()
        
        i = 0
        
        #The search stop if one of this requirements are true:
        #- there is no any step to choose
        #- stop_criteria require to stop
        #- the model give a perfect linear pattern with output (more stronger that chatterjee indicator)
        while((not stop_criteria(self))):
            
            #None = rollback
            #True = Go with next iteration
            #False = Stop the learning
 
            #While algorithm reach a valid tree
            #Go = None
            Go = self.__extension_step(TR_inputs_dict, TR_output)
            
            self.checkpoint_metrics()

            i += 1
            
            print(f"Iteration done {i} {'-'*100}")

            if(Go == False): break