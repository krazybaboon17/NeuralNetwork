import numpy as np
import sys
sys.setrecursionlimit(2147483647)

"""

output neuron --> activation function --> yPred --> loss

dL/dO = (1 - tanh^2(O))


"""
class Value:
    def __init__(self, data, children = ()):
        self.data = data
        self.children = children
        self.grad = 0
        self._backward = lambda: None


    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(other.data + self.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out
    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data
        out._backward = _backward
        return out
    @staticmethod
    def weighted_sum(weights, inputs, bias):
        pairs = [] ##
        data = bias.data
        son = [bias]
        for weight, x in zip(weights, inputs):
            if not isinstance(x, Value):
                x = Value(x)
            pair = (weight, x) # input <-> weight
            pairs.append(pair)
            son.extend(pair) #merge
            data = weight.data * x.data + data
        out = Value(data, son) #only 1 value and reference

        def _backward():
            bias.grad += out.grad
            for weight, x in pairs:
                weight.grad += x.data * out.grad
                x.grad += weight.data * out.grad

        out._backward = _backward
        return out

    def activation(self):
        """
        #leaky relu stuff below:
        thingy = 0.01
        if self.data > 0:
            out = Value(self.data, (self,))
        else:
            out = Value(thingy * self.data, (self,))
        
        def _backward():
            if (self.data > 0):
                self.grad += out.grad
            else:
                self.grad += thingy * out.grad
        out._backward = _backward
        return out
        """
        """
        #relu stuff below: 
        out = Value(max(0, self.data), (self,))
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out
        """
        """
        #sigmoid stuff below: 
        out = Value(1 / (1 + np.exp(-self.data)), (self,))
        def _backward():
            self.grad += (out.data * (1 - out.data)) * out.grad
        out._backward = _backward
        return out
        """
        
        
        
        
        #tanh stuff below: 

        out = Value(np.tanh(self.data), (self,))
        def _backward():
            self.grad += (1 - out.data ** 2) * out.grad
        out._backward = _backward
        return out
        
        
    def linear(self):
        out = Value((self.data), (self, ))
        def _backward():
            self.grad += out.grad
        out._backward = _backward
        return out
        
    def backward(self):
        topo = []
        visited = set()
        def buildTopo(v):
            if v not in visited:
                visited.add(v)
                for child in v.children:
                    buildTopo(child)
                topo.append(v)
        buildTopo(self)
        self.grad = 1
        for node in reversed(topo):
            node._backward()
    def __rmul__ (self, other):
        return self * Value(other)
    def __radd__ (self, other):
        return self + Value(other)


