from MLP import MLP
import math
from autograd import Value
data = [
    0, 
    math.pi/6,
    math.pi/4,
    math.pi/3,
    math.pi/2,
    2*math.pi/3,
    3*math.pi/4,
    5*math.pi/6,
    math.pi,
    7*math.pi/6,
    5*math.pi/4,
    4*math.pi/3,
    3*math.pi/2,
    5*math.pi/3,
    7*math.pi/4,
    11*math.pi/6,
    2*math.pi,
    13*math.pi/6,
    9*math.pi/4,
    14*math.pi/6,
    15 * math.pi/6,
    16 * math.pi/6,
    11 * math.pi/4,
    17 * math.pi/6,
    18 * math.pi/6,
    19 * math.pi/6,
    13 * math.pi /4,
    20 * math.pi/6,
    21 * math.pi/6,
    22 * math.pi/6,
    15 * math.pi /4,
    23 * math.pi/6,
    24 * math.pi/6,
]
answers = [
    0,
    0.5,
    0.70710678118,
    0.86602540378,
    1,
    0.86602540378,
    0.70710678118,
    0.5,
    0,
    -0.5,
    -0.70710678118,
    -0.86602540378,
    -1,
    -0.86602540378,
    -0.70710678118,
    -0.5,
    0,
    0.5,
    0.70710678118,
    0.86602540378,
    1,
    0.86602540378,
    0.70710678118,
    0.5,
    0,
    -0.5,
    -0.70710678118,
    -0.86602540378,
    -1,
    -0.86602540378,
    -0.70710678118,
    -0.5,
    0
]
sin = MLP(1, [8, 8, 1])

epochs = 3000
learningRate = 0.01

for i in range(epochs):
    predY = []
    for x in data:
        predY.append(sin([Value(x)], True)[0])
    loss = Value(0.0)
    counter = 0
    for yActual, yPred in zip(answers, predY):
        counter += 1
        err = yPred + Value(-yActual)
        loss += err * err
    loss = loss * Value(1 / counter) 

    for parameter in sin.parameters():
        parameter.grad = 0.0
    loss.backward()
    for parameter in sin.parameters():
        parameter.data -= learningRate * parameter.grad
    if i % 100 == 0:
        print(f"Epoch {i} Loss: {loss.data}")
x = float(input("enter num: "))
print(f"predicted sin({x}) = {sin([Value(x)], True)[0].data}")
    