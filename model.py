from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

def build_mlp_model(input_shape=784, num_classes=10):
    """
    构建多层感知机（MLP）模型
    
    模型结构：
    - 输入层: 784 维
    - 隐藏层1: 256 个神经元，ReLU 激活
    - 隐藏层2: 128 个神经元，ReLU 激活
    - 输出层: 10 个神经元，Softmax 激活
    
    Args:
        input_shape: 输入特征维度，默认 784
        num_classes: 分类类别数，默认 10（数字 0-9）
    
    Returns:
        model: 构建好的 Keras 模型
    """
    model = Sequential([
        Input(shape=(input_shape,)),
        Dense(256, activation='relu'),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    return model

def print_model_summary(model):
    """
    打印模型结构摘要
    
    Args:
        model: Keras 模型
    """
    model.summary()

if __name__ == "__main__":
    model = build_mlp_model()
    print_model_summary(model)
