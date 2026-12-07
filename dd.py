from MLP import MLP
from autograd import Value
from keras.datasets import mnist
import gc
"""
@authors: Ling Long and wingstop ceo

@description: first nn that we make with micrograd that we dont know the rule

"""
print("starting")
#data collection
(xTrain, yTrain), (xTest, yTest) = mnist.load_data()

data = (xTrain.reshape(-1, 784)/255.0).tolist()
testData = (xTest.reshape(-1, 784)/255.0).tolist()

answers = []
for num in yTrain:
    row = [-1] * 10
    row[num] = 1
    answers.append(row)
#Done finally (never touch the above code again. It works dont mess with it)
dd = MLP(784, [16, 10])

data = data[10000:11000]
answers = answers[10000:11000]


epochs = 100
learningRate = 0.25
f = open(f"ddParams.txt", "r")
for parameter in dd.parameters():
    
    line = f.readline()
    if (line != ""):
        parameter.data = float(line)
    else:
        break
train = True
if train:
    print('entered')
    v = [0.0] * len(dd.parameters())
    
    for i in range(epochs):
        
        if i == epochs - 1:
            f = open(f"ddParams.txt", "w")
            for parameter in dd.parameters():
                f.write(f"{parameter.data}\n")
            f.close()
        predY = []
        for x in data:
            
            predY.append(dd([Value(j) for j in x], finalLayer = True))
        loss = Value(0.0)
        counter = 0
        for yActualRow, yPredRow in zip(answers, predY):
            
            for yActual, yPred in zip(yActualRow, yPredRow):
                
                counter += 1
                err = yPred + Value(-yActual)
                loss +=err * err
        if counter > 0:
            loss = loss * (1 / counter)
        for parameter in dd.parameters():
            parameter.grad = 0.0
        loss.backward()
        #sgd with momentum which basically means we add a % of the previous velocity so that we can make the balls (ayo) go faster in local minima and stuff
        #maybe we should find a way to do candidates test in 784 dimensions, that would lowk be a breakthrough
        for j, parameter in enumerate(dd.parameters()):
            v[j] = 0.9 * v[j] + parameter.grad
            parameter.data -= learningRate * v[j]
        if i % 1 == 0:
            print(f"Epochs: {i} Loss: {loss.data}")
        gc.collect()

while True: #didnt pinta say never to do while true
    try:
        image_num = int(input("put img 1-10000: "))
    except ValueError:
        print("whole num only")
        continue
    if 1 <= image_num <= len(testData):
        break
    print("put img 1-10000: ")

img_index = image_num - 1
scores = dd([Value(pixel) for pixel in testData[img_index]], finalLayer = True)

for digit, score in enumerate(scores):
    print(f"digit {digit}: {score.data:.4f}")
print(f"actually digit: {yTest[img_index]}")
flag = True
correct = 0
if flag:
    for i in range(len(testData)):
        
        scores = dd([Value(pixel) for pixel in testData[i]], finalLayer = True)
        listThing = []
        for j in range(len(scores)):
            thing = float(scores[j].data)
            listThing.append(thing)
        maximum = listThing[0]
        listIndex = 0
        for k in range(len(listThing)):
            if listThing[k] > maximum:
                maximum = listThing[k]
                listIndex = k

        if listIndex == yTest[i]:
            correct += 1
            print("correct")
        else:
            print("wrong")
    print(correct/len(xTest))


