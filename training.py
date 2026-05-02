import numpy as np
import os
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, History, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

from data_preprocessing import load_and_preprocess_data
from model import build_mlp_model, print_model_summary

def configure_training(model, learning_rate=0.001):
    """
    配置模型训练参数
    
    Args:
        model: Keras 模型
        learning_rate: 学习率，默认 0.001
    
    Returns:
        编译后的模型
    """
    optimizer = Adam(learning_rate=learning_rate)
    loss = CategoricalCrossentropy()
    
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=['accuracy']
    )
    
    print(f"模型配置完成：")
    print(f"  - 优化器: Adam (学习率={learning_rate})")
    print(f"  - 损失函数: 交叉熵损失")
    print(f"  - 评估指标: 准确率")
    
    return model

def train_model(model, x_train, y_train, x_test, y_test, 
                batch_size=128, epochs=30, validation_split=0.1):
    """
    训练模型（优化版）
    
    新增：
    - EarlyStopping：防止过拟合
    - ReduceLROnPlateau：学习率衰减
    - 增加训练轮数
    - 优化批次大小
    
    Args:
        model: Keras 模型
        x_train: 训练数据
        y_train: 训练标签
        x_test: 测试数据
        y_test: 测试标签
        batch_size: 批次大小，默认 128
        epochs: 训练轮数，默认 30
        validation_split: 验证集比例，默认 0.1
    
    Returns:
        history: 训练历史记录
        model: 训练后的模型
    """
    os.makedirs('models', exist_ok=True)
    
    checkpoint_callback = ModelCheckpoint(
        'models/best_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        mode='max',
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    callbacks = [checkpoint_callback, early_stopping, reduce_lr]
    
    print(f"\n开始训练模型（优化配置）：")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 最大训练轮数: {epochs}")
    print(f"  - 验证集比例: {validation_split}")
    print(f"  - EarlyStopping: 启用 (patience=5)")
    print(f"  - ReduceLROnPlateau: 启用 (factor=0.5, patience=3)")
    
    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1
    )
    
    return history, model

def calculate_accuracy(y_true, y_pred):
    """
    计算准确率（统一方法）
    
    Args:
        y_true: 真实标签（one-hot编码或类别索引）
        y_pred: 预测结果（类别索引）
    
    Returns:
        accuracy: 准确率
    """
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    return accuracy_score(y_true, y_pred)

def evaluate_model(model, x_test, y_test):
    """
    评估模型性能
    
    Args:
        model: 训练好的模型
        x_test: 测试数据
        y_test: 测试标签
    
    Returns:
        test_loss: 测试集损失
        test_accuracy: 测试集准确率
        y_pred: 预测结果（类别索引）
        cm: 混淆矩阵
    """
    print("\n评估模型性能...")
    
    test_loss, _ = model.evaluate(x_test, y_test, verbose=1)
    
    y_pred_prob = model.predict(x_test, verbose=1)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    test_accuracy = calculate_accuracy(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n测试集评估结果：")
    print(f"  - 损失: {test_loss:.4f}")
    print(f"  - 准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    return test_loss, test_accuracy, y_pred, cm

def save_training_history(history, filepath='models/training_history.npz'):
    """
    保存训练历史
    
    Args:
        history: Keras History 对象
        filepath: 保存路径
    """
    np.savez(
        filepath,
        loss=history.history['loss'],
        val_loss=history.history['val_loss'],
        accuracy=history.history['accuracy'],
        val_accuracy=history.history['val_accuracy']
    )
    print(f"训练历史已保存到: {filepath}")

def save_confusion_matrix(cm, filepath='models/confusion_matrix.npz'):
    """
    保存混淆矩阵
    
    Args:
        cm: 混淆矩阵
        filepath: 保存路径
    """
    np.savez(filepath, confusion_matrix=cm)
    print(f"混淆矩阵已保存到: {filepath}")

if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    
    model = build_mlp_model()
    print_model_summary(model)
    
    model = configure_training(model, learning_rate=0.001)
    
    history, model = train_model(
        model, x_train, y_train, x_test, y_test,
        batch_size=64, epochs=10
    )
    
    save_training_history(history)
    
    test_loss, test_accuracy, y_pred, cm = evaluate_model(model, x_test, y_test)
    
    save_confusion_matrix(cm)
    
    print("\n训练和评估完成！")
