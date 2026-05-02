import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

def load_and_preprocess_data():
    """
    加载MNIST数据集并进行预处理：
    1. 归一化像素值到 [0, 1]
    2. 展平为 1D 向量（784 维）
    3. 对标签进行 one-hot 编码
    
    Returns:
        (x_train, y_train), (x_test, y_test): 预处理后的训练集和测试集
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)
    
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    print(f"训练集形状: x_train={x_train.shape}, y_train={y_train.shape}")
    print(f"测试集形状: x_test={x_test.shape}, y_test={y_test.shape}")
    
    return (x_train, y_train), (x_test, y_test)

def get_sample_images(x_test, y_test, num_samples=10):
    """
    从测试集中获取一些样本图像用于可视化
    
    Args:
        x_test: 测试集数据
        y_test: 测试集标签
        num_samples: 要获取的样本数量
    
    Returns:
        样本图像和对应的标签
    """
    indices = np.random.choice(len(x_test), num_samples, replace=False)
    samples = x_test[indices]
    labels = np.argmax(y_test[indices], axis=1)
    
    return samples, labels, indices

if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    print("数据预处理完成！")
