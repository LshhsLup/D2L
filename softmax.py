import torch
import torchvision
from torch.utils import data
from torchvision import transforms

# 加载数据集
def load_data_from_fashion_mnist(batch_size, resize=None):
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(root="../data", train=True, transform=trans, download=True)
    mnist_test = torchvision.datasets.FashionMNIST(root="../data", train=False, transform=trans, download=True)
    return [data.DataLoader(mnist_train, batch_size, shuffle=True, num_workers=4),
            data.DataLoader(mnist_test, batch_size, shuffle=False, num_workers=4)]

batch_size = 256
train_iter, test_iter = load_data_from_fashion_mnist(batch_size)

num_inputs = 28 * 28 # 将 28 × 28 的图像展平作为特征维度
num_outputs = 10 # 有十个分类

# 初始化模型参数
W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True, device='cuda') # (d,q)
b = torch.zeros(num_outputs, requires_grad=True, device='cuda') # (q,)

# softmax操作
def softmax(X):
    X_exp = torch.exp(X) # shape:(n,d)
    partition = X_exp.sum(dim=1, keepdim=True) # shape:(n,1)
    return X_exp / partition # 广播

# 定义模型
def net(X):
    return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)
    
# 定义损失函数
def cross_entroy_loss(y_hat, y):
    return -torch.log()