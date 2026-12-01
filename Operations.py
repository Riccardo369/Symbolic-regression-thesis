import numpy as np

from graphviz import Digraph
import matplotlib.pyplot as plt
from PIL import Image
import io

import NonInvertibleFunctions as nif

class OperationNode:

    _tol = 1e-40
    
    def __init__(self, max_channels, name = None, invertible = True):
        
        if(type(max_channels) not in [int] and max_channels != float("inf")): raise ValueError(f"Max channels must be a int number, cannot be {max_channels}")
        
        #Channel numbers
        self._max_channels = max_channels
        
        #Father
        self._father = None
        
        #Set parameters
        self.set_name(name)
        
        self._is_invertible = invertible
        
        self._childrens = []
        
        self._memories = dict()   
        
        self._memories["forward"] = None
        self._memories["backward"] = None
    
    #Sort all children nodes (useful for str and see if 2 tree are equals)
    def sort_internal_nodes(self):
        
        def recursion(node):
            
            for i in node._childrens: recursion(i)
            
            if(isinstance(node, Leaf)): return
            
            else: node._childrens = sorted(node._childrens, key = lambda x: str(x))
        
        recursion(self)
        
        return self

    def __eq__(self, x):
        
        #Check if this node is of this type
        if(not isinstance(x, type(self))): return False
        return str(self) == str(x)

    def __str__(self):
        if(isinstance(self, Leaf)): return self._name if type(self._name) == "str" else str(self._name)
        return f"{self.__class__.__name__}({', '.join([str(x) for x in self._childrens])})"
    
    def __repr__(self):
        return str(self)
    
    def _index_child(self, node):
        
        for i, child in enumerate(self._childrens):
            if(id(child) == id(node)): return i
            
        return None
     
    #Delete a connection
    def free_connection(self, child):
 
        if(len(self.get_childrens()) == 0): raise ValueError(f"This node has {len(self.get_childrens())}, it is not possible to remove another child")
        
        if(not issubclass(type(child), OperationNode)): raise ValueError(f"Child must be a Operation node type, not a {type(child)}")
        
        index = self._index_child(child)
        if(index == None): raise ValueError(f"Child {child} are not a child of {self}")
        
        del self._childrens[index]
        child._father = None

        return self
    
    #Create a connection
    def new_connection(self, child):

        if(self._max_channels == len(self.get_childrens())): raise ValueError(f"This node has {len(self.get_childrens())}, can have max {self._max_channels}, it is not possible to add a new child")
        
        if(not issubclass(type(child), OperationNode)): raise ValueError(f"Child must be a Operation node type, not a {type(child)}")
        
        index = self._index_child(child)
        if(index != None): raise ValueError(f"This child {child} is already like child (not form, like the real child in memory), it is not possible to add again in childrens {self._childrens}, otherwise it will create a acycle graph (not acceptable)")

        self._childrens.append(child)
        child._father = self

        return self
     
    def is_constant(self):
        return type(self._name) in [int, float] or (np.isscalar(self._name) and type(self._name) != str)
    
    def is_node_present_in_sub_tree(self, node):
        
        if(not isinstance(node, OperationNode)): raise ValueError(f"Node {node} must be an OperationNode")
        
        def recursion(n):
            return any([recursion(c) for c in n.get_childrens()] + [id(n) == id(node)])

        return recursion(self)
    
    def is_invertible(self):
        return self._is_invertible
    
    def get_max_channels(self):
        return self._max_channels
           
    def get_channels(self):
        return len(self._childrens)
    
    def accept_number_childrens(self, k):
        return k <= self._max_channels
        
    def get_name(self):
        return self._name
        
    def get_father(self):
        return self._father
    
    def get_childrens(self):
        return list(self._childrens)
    
    #GET MEMORY ZONE
    def get_memory(self, memory_name):
        if(memory_name not in self._memories.keys()): return None
        value = self._memories[memory_name]
        return value.copy() if isinstance(value, np.ndarray) else value

    #Return all node of subtree
    def get_all_subtree_nodes(self):
        
        def recursion(n):
            result = [n]
            for c in n.get_childrens(): result += recursion(c)
            return result
        
        return recursion(self)

    #SET MEMORY ZONE
    def set_memory(self, memory_name, value, target_len):
        
        if(not isinstance(value, np.ndarray) and type(value) not in [float, int] and not isinstance(value, np.generic) and value != None): raise ValueError(f"Memory must contains only a numpy tensor or a number float / int, not a {type(value)}")

        if(value is None): self._memories[memory_name] = None
        
        else:
            
            val_arr = np.asarray(value)
            if val_arr.ndim == 0: value = np.full(target_len, float(value))
            self._memories[memory_name] = value
            
        return self
    
    def set_name(self, name):        
        if(not self._check_type_name(name)): raise ValueError(f"For this node {self.__class__.__name__}, {name} like name is not acceptable")
        self._name = name
        return self

    #CALCULATION AND AUTOMATICALLY SET MEMORY ALL SUB TREE ZONE
    def forward_calculation_memory_sub_tree(self, inputs_dict, target_len):
               
        def recursion(node):
            for child in node.get_childrens(): recursion(child)
            if(type(node) == Leaf): node.set_memory("forward", inputs_dict[node.get_name()] if type(node.get_name()) == str else node.get_name(), target_len)
            else: node.set_memory("forward", node.__class__.forward_calculation([x.get_memory("forward") for x in node.get_childrens()]), target_len)
 
        with np.errstate(divide='ignore', invalid='ignore'):  
                
            recursion(self)
        
        return self

    def backward_calculation_memory_sub_tree(self, output, target_len):
        
        self.set_memory("backward", output, target_len)
        
        def recursion(node):
            
            if(not issubclass(type(node), Leaf)):
                for child, backward in zip(node.get_childrens(), node.__class__.backward_calculation([x.get_memory("forward") for x in node.get_childrens()], node.get_memory("backward"))):                
                    child.set_memory("backward", backward, target_len)
                    recursion(child)
                    
        with np.errstate(divide='ignore', invalid='ignore'):  

            recursion(self)
        
        return self 
    
    #CHECK OPERATION ZONE
    def _check_type_name(self, name):
        return True

    def check_input_domain(i, input):
        return True
    
    def check_output_domain(output):
        return True
    
    #NODE METHODS (valid only for the node, not for the all sub tree). For correct functions, the require memory must be calculated already

    def get_string_derivation_function(self, bases, derivates, presences):
        return NotImplemented

    #Get the string function of all subtree
    def get_string_calculation_function(self):

        leaf_labels = []

        def recursion(node, leaf_labels):
            if(issubclass(type(node), Leaf)): return str(node.get_name())
            result = f"({node.get_string_calculation_structure([recursion(child, leaf_labels) for child in node.get_childrens()])})"

            return result

        body = recursion(self, leaf_labels)

        return body

    #Get the operation in string form
    def get_string_calculation_structure(self, x):
        return NotImplemented

    #Calculate forward value. REQUIRE forwards from childrens
    def forward_calculation(real_inputs):
        return NotImplemented

    #Calculate backward value. REQUIRE backward from father and forward from childrens
    def backward_calculation(real_inputs, expected_output):
        return NotImplemented
    
    def connect_childrens(self, childrens):
        for c in childrens: self.new_connection(c.copy_sub_tree())
        return self

    #Copy all sub tree
    def copy_sub_tree(self):
        
        result = self.__class__(self._name) if(self.__class__.__name__ == "Leaf") else self.__class__()
        
        for child in self._childrens:
            result.new_connection(child.copy_sub_tree())

        return result
      
    #View in a plot all sub tree structure
    def view_sub_tree(self, f = lambda x: " ", block = True, name = "figure"):
    
        class CounterGraph:
            def __init__(self):
                self.i = 0

        Printer = Digraph()
        
        title_color = 'red'
        text_color = 'blue'
        node_color = 'black'
        border_color = 'yellow'
        
        Printer.graph_attr.update(bgcolor='black', margin = '0', padding = '0')
        Printer.edge_attr.update(color='white')
        Printer.node_attr.update(fontcolor=text_color)

        count = CounterGraph()

        def recursion(node, level):

            if(type(node) in [Leaf]):
                count.i += 1
                Printer.node(f"Child {count.i}", f'<\n<FONT COLOR="{title_color}">{str(node.get_name()).upper()}</FONT><BR/>\n<FONT COLOR="{text_color}">{f(node)}</FONT>>', {'shape': 'ellipse' if node.is_variable() else 'square', 'color': border_color, 'fillcolor': node_color, 'style': 'filled'})
                return f"Child {count.i}"
            
            Printer.node(str(id(node)), f'<\n<FONT COLOR="{title_color}">{node.__class__.__name__.upper()}</FONT><BR/>\n<FONT COLOR="{text_color}">{f(node)}</FONT>>', {'shape': 'octagon', 'color': border_color, 'fillcolor': node_color, 'style': 'filled'})

            for child in [x for x in node.get_childrens()]: Printer.edge(str(id(node)), recursion(child, level+1))
                
            return str(id(node))
        
        recursion(self, 1)

        img_bytes = Printer.pipe(format='png')

        # Converte i byte in un'immagine
        image = Image.open(io.BytesIO(img_bytes))

        # Mostra l'immagine con matplotlib
        plt.figure(facecolor='black')
        plt.title(name, color = "white")
        plt.imshow(image)
        plt.axis('off')
        plt.show(block = block)







class UnaryOperationNode(OperationNode):
    
    def __init__(self, is_invertible):
        super().__init__(1, invertible = is_invertible)
             
class ChainOperationNode(OperationNode):
    
    def __init__(self):
        super().__init__(float("inf"), invertible = True)
        
    def accept_number_childrens(self, k):
        return k > 0 and k < self.get_max_channels()

class Leaf(OperationNode):
    
    def __init__(self, label):
        super().__init__(0, label, invertible = True)
    
    def _check_type_name(self, name):
        return (type(name) in [str, int, float] and not isinstance(name, np.ndarray)) or np.isscalar(name)
    
    def is_variable(self):
        return type(self.get_name()) in [str]
    
    def forward_calculation(real_inputs):
        raise ValueError("It is a leaf, it is not possible to do a forward calculation, it has no children")
    
    def backward_calculation(real_inputs, expected_output):
        raise ValueError("It is a leaf, it is not possible to do a backward calculation, it has no children")



class add(ChainOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
        
    def __str__(self):
        return f"{self.__class__.__name__}({', '.join(sorted([str(x) for x in self.get_childrens()]))})"

    def forward_calculation(forward_inputs):
        result = 0.0
        for i in forward_inputs: result += i
        return result
    
    def backward_calculation(forward_inputs, expected_output):
        forward_sum = 0.0
        for i in forward_inputs: forward_sum += i
        return [expected_output - (forward_sum - i) for i in forward_inputs]

    def get_string_calculation_structure(self, x):
        return ' + '.join(x)
    
    def get_string_derivation_function(self, bases, derivates, presences):
        sub_terms = [derivate for derivate, presence in zip(derivates, presences) if presence]
        return add(*sub_terms) if len(sub_terms) > 1 else sub_terms[0]


class mul(ChainOperationNode):
    
    def __init__(self, *childrens):
        super().__init__()
        self.connect_childrens(childrens)
        
    def __str__(self):
        return f"{self.__class__.__name__}({', '.join(sorted([str(x) for x in self.get_childrens()]))})"

    def forward_calculation(forward_inputs):
        result = 1.0
        for i in forward_inputs: result *= i
        return result
    
    def backward_calculation(forward_inputs, expected_output):
        
        result = []
        
        forward_prod = 1.0
        for i in forward_inputs: forward_prod *= i
        
        for input in forward_inputs:
            
            backward_output = np.divide(expected_output * input,
                                        forward_prod,
                                        out = np.full_like(forward_prod, np.nan, dtype=float), 
                                        where = (forward_prod != 0))

            mask = ~np.isfinite(backward_output)
            backward_output[mask] = input[mask]
                
            result.append(backward_output)
        
        return result

    def get_string_calculation_structure(self, x): 
        return ' * '.join(x)
    
    def get_string_derivation_function(self, bases, derivates, presences):
        
        sub_terms = []
        
        for i, derivate, presence in zip(list(range(len(bases))), derivates, presences):
            
            if(not presence): continue
            
            bases_copy = list(bases)
            del bases_copy[i]
            
            sub_terms.append(mul(*([derivate] + bases_copy)))
        
        return add(*sub_terms) if len(sub_terms) > 1 else sub_terms[0]
    

class div(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__(True)
        self.connect_childrens(childrens)
        
    def check_input_domain(i, input):
        if(i == 0 and type(input) in [float, int]): return np.abs(input) >= OperationNode._tol
        elif(i == 0): return np.all(np.abs(input) >= OperationNode._tol)

    def forward_calculation(forward_inputs):
            
        try: return 1 / forward_inputs[0] 
        except ZeroDivisionError: np.nan
    
    def backward_calculation(forward_inputs, expected_output):
        
        input = forward_inputs[0]
        
        backward_output = np.divide(1,
                           expected_output,
                           out = np.full_like(input, np.nan, dtype=float), 
                           where = (input != 0))
             
        mask = ~np.isfinite(backward_output)
        backward_output[mask] = input[mask]
            
        return [backward_output]

    def get_string_calculation_structure(self, x):
        return f"1 / {x[0]}"
    
    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(Leaf(-1), div(mul(bases[0],   bases[0])),   derivates[0])


class sin(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__(False)
        self.connect_childrens(childrens)
    
    def __init__(self):
        super().__init__(False)
        
    def check_output_domain(output):
        if(type(output) in [float, int]): return np.abs(output) <= 1 + OperationNode._tol
        else: return np.all(np.abs(output) <= 1 + OperationNode._tol)
    
    def forward_calculation(forward_inputs):
        return np.sin(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        return [nif.pseudo_inverse_input_sin(forward_inputs[0], expected_output)]

    def get_string_calculation_structure(self, x):
        return f"np.sin({x[0]})"
    
    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(cos(bases[0]), derivates[0])
      
class cos(UnaryOperationNode):
        
    def __init__(self, *childrens):
        super().__init__(False)
        self.connect_childrens(childrens)
        
    def check_output_domain(output):
        if(type(output) in [float, int]): return np.abs(output) <= 1 + OperationNode._tol
        else: return np.all(np.abs(output) <= 1 + OperationNode._tol)
    
    def forward_calculation(forward_inputs):
        return np.cos(forward_inputs[0])

    def backward_calculation(forward_inputs, expected_output):
        return [nif.pseudo_inverse_input_cos(forward_inputs[0], expected_output)]

    def get_string_calculation_structure(self, x):
        return f"np.cos({x[0]})"
    
    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(Leaf(-1), sin(bases[0]), derivates[0])

class arcsin(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__(True)
        self.connect_childrens(childrens)

    def check_input_domain(i, input):

        input = np.abs(input)

        #Domain argument
        if(i == 0 and type(input) in [float, int]): return 0 <= input and input <= 1
        elif(i == 0): return np.all((0 <= input) & (input <= 1))
        
    def check_output_domain(output):
        output = np.abs(output)
        return np.all((0 <= output) & (output <= np.pi/2))
    
    def forward_calculation(forward_inputs):
        return np.arcsin(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        return [np.sin(expected_output)]

    def get_string_calculation_structure(self, x):
        return f"np.arcsin({x[0]})"
    
    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(div(sqrt(add(Leaf(1), mul(Leaf(-1), bases[0], bases[0])))), derivates[0])
    

class arccos(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__(True)
        self.connect_childrens(childrens)

    def check_input_domain(i, input):
        
        input = np.abs(input)

        #Domain argument
        if(i == 0 and type(input) in [float, int]): return 0 <= input and input <= 1
        elif(i == 0): return np.all((0 <= input) & (input <= 1))
        
    def check_output_domain(output):
        return np.all((0 <= output) & (output <= np.pi))
 
    def forward_calculation(forward_inputs):
        return np.arccos(forward_inputs[0])
        
    def backward_calculation(forward_inputs, expected_output):
        return [np.cos(expected_output)]
   
    def get_string_calculation_structure(self, x):
        return f"np.arccos({x[0]})"
    
    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(Leaf(-1), div(sqrt(add(Leaf(1), mul(Leaf(-1), bases[0], bases[0])))), derivates[0])

class exp(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__(True)
        self.connect_childrens(childrens)
        
    def check_output_domain(output):
        if(type(output) in [float, int]): return output > 0
        else: return np.all(output > 0)

    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.exp(forward_inputs[0])

    def backward_calculation(forward_inputs, expected_output):
        with np.errstate(over='ignore'):
            return [np.log(expected_output)]
        
    def get_string_calculation_structure(self, x):
        return f"np.exp({x[0]})"
    
    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(exp(bases[0]), derivates[0])
   
class ln(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__(True)
        self.connect_childrens(childrens)

    def check_input_domain(i, input):

        #Domain argument
        if(i == 0 and type(input) in [float, int]): return input > 0
        elif(i == 0): return np.all(input > 0)

    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.log(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        with np.errstate(over='ignore'):
            return [np.exp(expected_output)]

    def get_string_calculation_structure(self, x):
        return f"np.log({x[0]})"
    
    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(div(bases[0]), derivates[0])

class sqrt(UnaryOperationNode):
    
    def __init__(self, *childrens):
        super().__init__(True)
        self.connect_childrens(childrens)

    def check_input_domain(i, input):
        
        #Domain argument
        if(i == 0 and type(input) in [float, int]): return input >= 0
        elif(i == 0): return np.all(input >= 0)
        
    def check_output_domain(output):
        return np.all(output >= 0)
    
    def forward_calculation(forward_inputs):
        with np.errstate(over='ignore'):
            return np.sqrt(forward_inputs[0])
    
    def backward_calculation(forward_inputs, expected_output):
        with np.errstate(over='ignore'):
            return [expected_output**2]
        
    def get_string_calculation_structure(self, x):
        return f"np.sqrt({x[0]})"

    def get_string_derivation_function(self, bases, derivates, presences):
        return mul(div(mul(Leaf(2), sqrt(bases[0]))), derivates[0])

