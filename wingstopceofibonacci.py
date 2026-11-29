from MLP import MLP
from autograd import Value

epochs = 2000
learningRate = 0.0001

data = [
    [0, 1],
    [1, 2], 
    [2, 3],
    [3, 5], 
    [5, 8],
    [8, 13],
    [13, 21],
    [21, 34],
    [34, 55],
    [55, 89],
    [89, 144],
    [144, 233],
    [134, 372], 
    [486, 281], 
    [372, 287],
    [282, 783],
    [237, 291],
    #[233, 377],
    #[377, 610],
    #[610, 987],
]
answers = [
    1,
    3,
    5,
    8,
    13,
    21,
    34,
    55,
    89,
    144,
    233,
    377,
    506,
    486 + 281, 
    372 + 287,
    282 + 783,
    237 + 291,
]
dataCompressed = []

for value in data:
    temp = []
    for number in value:
        temp.append(number/1000)
    dataCompressed.append(temp)

answersCompressed = []
for value in answers:
    answersCompressed.append(value/1000)
fibonacci = MLP(2, [4, 1])

for i in range(epochs):
    predY = []
    for x in dataCompressed:
        predY.append(fibonacci([Value(i) for i in x])[0])
    loss = Value(0.0)
    counter = 0
    for yActual, yPred in zip(answersCompressed, predY):
        counter += 1
        err = yPred + Value(-yActual)
        loss += err * err
    loss = loss * Value(1 / counter) * 1000
    for parameter in fibonacci.parameters():
        parameter.grad = 0.0
    loss.backward()
    for parameter in fibonacci.parameters():
        parameter.data -= learningRate * parameter.grad
    if i % 100 == 0:
        print(f"Epoch {i} Loss: {loss.data}")
inputList = []
for i in range(2):
    userInput = int(input("enter next num in fibonacci: "))
    inputList.append(userInput/1000)
print(f"predicted next num in fibonacci: {fibonacci([Value(i) for i in inputList])[0].data * 1000}")