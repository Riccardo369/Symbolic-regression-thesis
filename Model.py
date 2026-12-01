import lark
import numpy as np
import sympy as sp
import warnings


import Operations as op
import Simplifications as si



class SymbolicRegression:
    
    __compiler = lark.Lark(f"""
                        %import common.WS
                        %ignore WS

                        ?start: expr

                        ?expr: NAME "(" [expr ("," expr)*] ")"   -> function
                            | NAME                               -> var
                            | SIGNED_NUMBER                      -> number

                        NAME: /[a-zA-Z][a-zA-Z0-9_]*/

                        %import common.SIGNED_NUMBER
                    """, start="start", parser="lalr")
    
    def __init__(self, root):
        self.set_root(root)

    def get_root(self):
        return self.__root
    
    def set_root(self, root):
        if(not isinstance(root, op.OperationNode)): raise ValueError(f"Root must be a operation node, not a {type(root)}")
        self.__root = root
    
    def replace_subtree(self, tree1, tree2):

        father = tree1.get_father()

        if(not self.__root.is_node_present_in_sub_tree(tree1)): raise ValueError(f"First sub tree {tree1} must be in this tree {self}, its not")
        if(self.__root.is_node_present_in_sub_tree(tree2)): raise ValueError(f"Second sub tree {tree2} cannot be in this tree {self}, it is")
        
        if(tree2.get_father() != None): raise ValueError(f"tree 2 {tree2} must has no father, has {tree2.get_father()}")
   
        #The leaf is the root
        if(father == None):
 
            self.set_root(tree2)
                    
        else:
   
            father.free_connection(tree1)
            father.new_connection(tree2)
        
        

    def __str__(self):
        return str(self.__root)
    
    def __repr__(self):
        return str(self)
    
    def __eq__(self, model):
        if(not isinstance(model, SymbolicRegression)): return False
        return self.get_root() == model.get_root()
     
    #View all tree model   
    def view(self, f = lambda x: " ", block = True):
        self.__root.view_sub_tree(f, block)
    
    def copy(self):
        return SymbolicRegression(self.__root.copy_sub_tree())
   
    def tree_to_string(tree):
        if(not isinstance(tree, SymbolicRegression)): raise ValueError("Tree must be a SymbolicRegression type")
        return str(tree.get_root())

    def string_to_tree(string):
        
        parsed_tree = SymbolicRegression.__compiler.parse(string)

        def recursive_construction(node):
            
            first_children = node.children[0]
            
            #If it is a middle node
            if(first_children.type == "NAME" and len(node.children) > 1):
                
                result = eval(f"op.{first_children.value}()")
                childrens_result = [recursive_construction(child) for child in node.children[1:]]

                if(not result.accept_number_childrens(len(childrens_result))): raise ValueError(f"Node {first_children.value} cannot have no {len(childrens_result)}, but {result.get_max_channels()} childrens")
                
                for child in childrens_result: result.new_connection(child)
                
                return result
               
            #If is a leaf
            else: return op.Leaf(first_children.value if first_children.type == "NAME" else float(first_children.value))
            
            
        return SymbolicRegression(recursive_construction(parsed_tree))



    def get_leafs(self):
        result = []
        
        def recursion(node, leafs):
            if(issubclass(type(node), op.Leaf)): leafs.append(node)
            else: 
                for child in node.get_childrens():
                    recursion(child, leafs)
                    
        recursion(self.__root, result)
                    
        return result
    
    
    def get_discrete_skeleton(self, TR_inputs_dict):
        
        leafs = self.get_leafs()
        original_names = [x.get_name() for x in leafs]
        
        labels = set(TR_inputs_dict.keys())
        name_const = "C"
        while(name_const in labels): name_const += "_"
        
        i = 0
        
        for x in leafs:
            if x.is_constant():
                x.set_name(f"{name_const}{i}")
                i += 1
        
        result = self.copy()
        
        for x, name in zip(leafs, original_names):
            x.set_name(name)
        
        return result
        
    
    def get_gradient_function_on_constants(self, TR_inputs_dict, target_len):
        
        skeleton = self.get_discrete_skeleton(TR_inputs_dict)    
        variables = [x.get_name() for x in self.get_leafs() if not x.is_constant()]
        constants = [x.get_name() for x in skeleton.get_leafs() if x.get_name() not in variables]
        
        gradient = []
        
        for c in constants:
            
            #Derivates
            derivation = skeleton.derivate(c).simplify_model(TR_inputs_dict, hard = True)
            
            #Calculate string of derivation
            string_calculation_function = derivation.get_root().get_string_calculation_function()
            
            #Prepare string of complete derivate (considering the constants)
            variables_vector = [f"dict['{x}']" for x in variables]
            final_str = f"lambda {', '.join(constants)}: (lambda {', '.join(variables)}: {string_calculation_function})({(', ').join(variables_vector)})" 
            
            #print(f"get_gradient_function_on_constants {c}", final_str)
            
            #Ad the function                   
            gradient.append(eval(final_str, {"dict": TR_inputs_dict, "np": np}))

        #Return the gradient (considering only the constants)
        return lambda constants: np.array([np.broadcast_to(x(*constants), (target_len,)) for x in gradient])
    
    
    
    
    
    
    def get_constant_function(self, TR_inputs_dict):
            
            skeleton = self.get_discrete_skeleton(TR_inputs_dict)
            variables = [x.get_name() for x in self.get_leafs() if not x.is_constant()]
            constants = [x.get_name() for x in skeleton.get_leafs() if x.get_name() not in variables]
            
            string_calculation_function = skeleton.get_root().get_string_calculation_function()
    
            variables_vector = [f"dict['{x}']" for x in variables]
            
            final_str = f"lambda {', '.join(constants)}: (lambda {', '.join(variables)}: {string_calculation_function})({(', ').join(variables_vector)})"
            
            #print("get_constant_function", final_str)
            
            return eval(final_str, {"dict": TR_inputs_dict, "np": np})
    
    
    def derivate(self, symbol):
        
        root = self.get_root()
        
        def recursion(node):
            
            if(isinstance(node, op.Leaf)):
                name = node.get_name()
                return (name, "1", True) if name == symbol else (name, "0", False)
            
            visit_results = [recursion(c) for c in node.get_childrens()]
            
            bases =     [x[0] for x in visit_results]
            derivates = [x[1] for x in visit_results]
            presences = [x[2] for x in visit_results]
            
            base = str(node)
            presence = any(presences)
            derivate = node.get_string_derivation_function(bases, derivates, presences) if presence else "0"
            
            return (base, derivate, presence)
        
        return SymbolicRegression.string_to_tree(recursion(root)[1])
    

    def extract_constant_solution(self):
        return [x.get_name() if x.is_constant() else None for x in self.get_leafs()]
    
    def load_constant_solution(self, solution):
        for l, s in zip(self.get_leafs(), solution):
            if(s != None): l.set_name(s)


    
    #Apply syntax simplification con Sympy
    def simplify_model(self, TR_inputs_dict, hard):
        
        def clean(tree):
            
            for c in tree.get_childrens(): clean(c)
            
            #If node is not a chain
            if((not isinstance(tree, op.ChainOperationNode)) or isinstance(tree, op.Leaf)):
                
                try:
                    
                    #Try to apply a direct calculation
                    new_node = op.Leaf(tree.forward_calculation_memory_sub_tree({}, 1).get_memory('forward'))
                    self.replace_subtree(tree, new_node) 
                    
                except: pass
                return self
            
            #Flat the chain
            childrens = si.flat_chain(tree)
            
            if(childrens[0].get_name() == 0 and type(tree) == op.mul):
                self.replace_subtree(tree, op.Leaf(0))
                return 0
            
            #Apply the substitution
            if(len(childrens) == 1):
              
                self.replace_subtree(tree, childrens[0])
                return self
            
            else:
            
                new_node = type(tree)()
                for c in childrens: new_node.new_connection(c)
                self.replace_subtree(tree, new_node)
                return self
            
        
        if(hard):
                
            f = si.to_sympy(self.get_root().copy_sub_tree())
            f = sp.expand(f)
            f = sp.factor(f)
            f = sp.powsimp(f)
            f = sp.nsimplify(f)
            f.doit()
            
            try:
                f = si.from_sympy(f, TR_inputs_dict)
                if(len(f.get_all_subtree_nodes()) <= len(self.get_root().get_all_subtree_nodes())): self.replace_subtree(self.get_root(), f)
            
            except: pass
            
        
        clean(self.get_root())
        
        self.get_root().sort_internal_nodes()
                
        return self  
        


    #Learn phase   
    def learn(self, TR_inputs_dict, TR_output, learning_algorithm, alpha, stop_criteria = lambda x: False, metric_functions = {}):
        
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        
        self.set_root(op.Leaf(np.mean(TR_output)))
                
        result = learning_algorithm(self,
                                    TR_inputs_dict,
                                    TR_output,
                                    alpha,
                                    stop_criteria,
                                    metric_functions)
                            
        warnings.filterwarnings('default', category=RuntimeWarning)
        
        return result

