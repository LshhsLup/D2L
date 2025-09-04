import random
import torch
from d2l import torch as d2l

DEVICE = 'cuda'
#生成数据
def synthetic_data(w, b, num_examples):
    """生成y=wx+b+噪声"""
    X = torch.normal(0, 1, (num_examples, len(w)),device=DEVICE) # shape: (num_examples, len(w))
    y = torch.matmul(X, w) + b
    y += torch.normal(0, 0.01, y.shape, device=DEVICE)
    return X, y.reshape((-1,1)) # shape： (n,1)

true_w = torch.tensor([2, -3.4],device=DEVICE)
true_b = 4.2
features, labels = synthetic_data(true_w, true_b, 1000)
print(f'features: {features[0]}', f'\nlabels: {labels[0]}')

# 随机选取一小批量样本
def data_iter(batch_size, features, labels):
    num_examples = len(features)
    indices = list(range(num_examples))
    random.shuffle(indices)
    for i in range(0, num_examples, batch_size):
        batch_indices = torch.tensor(indices[i: min(i + batch_size, num_examples)])
        yield features[batch_indices], labels[batch_indices]

batch_size = 10

# 使用随机梯度下降优化模型参数

# 初始化模型参数
w = torch.normal(0,0.01, size=(2,1),requires_grad=True, device=DEVICE)
b = torch.zeros(1, requires_grad=True, device=DEVICE)

# 定义模型
def linear_regression(X, w, b):
    """线性回归模型"""
    return torch.matmul(X, w) + b

# 定义损失函数
def squared_loss(y_hat, y):
    """"均方损失"""
    return (y_hat - y.reshape(y_hat.shape))**2 / 2

# 定义优化算法
def sgd(params, lr, batch_size):
    """小批量随机梯度下降"""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()

# 训练
lr = 0.03
num_epochs = 3
net = linear_regression
loss = squared_loss

for epoch in range(num_epochs):
    for X,y in data_iter(batch_size, features, labels):
        l = loss(net(X,w,b),y)
        l.sum().backward()
        sgd([w,b], lr, batch_size)
    with torch.no_grad():
        train_l = loss(net(features, w, b), labels)
        print(f'epoch {epoch+1}, loss {float(train_l.mean()):f}')
