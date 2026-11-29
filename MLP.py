from autograd import Value
from Layer import Layer
from Neuron import Neuron

class MLP:
    def __init__(self, inputs, sizes):
        sizes = [inputs] + sizes
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Layer(sizes[i], sizes[i + 1]))
    def __call__(self, x, finalLayer=False):
        lastIndex = len(self.layers) - 1
        for i in range(len(self.layers)):
            isFinal = finalLayer and i == lastIndex
            x = self.layers[i](x, isFinal)
        return x

    def parameters(self):
        returnValue = []
        for layer in self.layers:
            for parameter in layer.parameters():
                returnValue.append(parameter)
        return returnValue

        
