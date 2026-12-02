import random
from autograd import Value
class Neuron:
    def __init__(self, inputs):
        self.w = []
        for i in range(inputs):
            self.w.append(Value(random.uniform(-1, 1)))
        self.b = Value(0.0)
    def __call__(self, x, finalLayer = False):
        '''
        out = self.b
        for wi, xi in zip(self.w, x):
            out += wi * xi
        '''
        out = Value.weighted_sum(self.w, x, self.b)
        if finalLayer:
            return out.linear()     # + self.b
        return out.activation()     #tanh()
    def parameters(self):
        return self.w + [self.b]    #list(self.b)
