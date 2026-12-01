from MLP import MLP
from autograd import Value
from keras.datasets import mnist
"""

@authors: Ling Long and wingstop ceo

@description: first nn that we make with micrograd that we dont know the rule

"""
#data collection
(xTrain, yTrain), (xTest, yTest) = mnist.load_data()

data = (xTrain.reshape(-1, 784)/255.0).tolist()
testData = (xTest.reshape(-1, 784)/255.0).tolist()

answers = []
for num in yTrain:
    row = [0] * 10
    row[num] = 1
    answers.append(row)
#Done finally (never touch the above code again. It works dont mess with it)
dd = MLP(784, [16, 10])

data = data[:100]
answers = answers[:100]


epochs = 100
learningRate = 0.3
for i in range(epochs):
    predY = []
    for x in data:
        predY.append(dd([Value(j) for j in x]))
    loss = Value(0.0)
    counter = 0
    for yActualRow, yPredRow in zip(answers, predY):
        for yActual, yPred in zip(yActualRow, yPredRow):
            counter += 1
            err = yPred + Value(-yActual)
            loss = loss + err * err
    if counter > 0:
        loss = loss * (1 / counter)
    for parameter in dd.parameters():
        parameter.grad = 0.0
    loss.backward()
    for parameter in dd.parameters():
        parameter.data -= learningRate * parameter.grad
    if i % 1 == 0:
        print(f"Epochs: {i} Loss: {loss.data}")


