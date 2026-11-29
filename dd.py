from MLP import MLP
from autograd import Value
from tensorflow.keras.datasets import mnist
"""

@authors: Ling Long and wingstop ceo

@description: first nn that we make with micrograd that we dont know the rule

"""

dd = MLP(5, [32, 16, 1])

#https://finance.yahoo.com/quote/RYCEY/history/?guccounter=1

epochs = 2000
learningRate = 0.1
data = []
answers = []
for i in range(epochs):
    predY = []
    for x in data:
        predY.append(dd([Value(j) for j in x]))
    loss = Value(0.0)
    counter = 0
    for yActual, yPred in zip(answers, predY):
        counter += 1
        err = yPred + Value(-yActual)
        loss = err * err
    loss = loss * 1/counter
    for parameter in dd.parameters():
        parameter.grad = 0.0
    loss.backward()
    for parameter in dd.parameters():
        parameter.data -= learningRate * parameter.grad
    if i % 100 == 0:
        print("Epochs: " + i + " Loss: " + loss.data)
inputList = []
for i in range(4):
    x = int(input("enter next value: "))
    inputList.append(x)
print(dd([Value(i) for i in inputList])[0].data)

