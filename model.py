from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization

def build_mlp_model(input_shape=784, num_classes=10, dropout_rate=0.2):
    """
    构建多层感知机（MLP）模型（优化版）
    
    模型结构：
    - 输入层: 784 维
    - 隐藏层1: 256 个神经元，ReLU 激活 + BatchNormalization + Dropout
    - 隐藏层2: 128 个神经元，ReLU 激活 + BatchNormalization + Dropout
    - 输出层: 10 个神经元，Softmax 激活
    
    添加了 BatchNormalization 和 Dropout 来防止过拟合，提高模型泛化能力
    
    Args:
        input_shape: 输入特征维度，默认 784
        num_classes: 分类类别数，默认 10（数字 0-9）
        dropout_rate: Dropout 比率，默认 0.2
    
    Returns:
        model: 构建好的 Keras 模型
    """
    model = Sequential([
        Input(shape=(input_shape,)),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(dropout_rate),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(dropout_rate),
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
