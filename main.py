import os

os.environ['KERAS_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.keras')
os.makedirs(os.environ['KERAS_HOME'], exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import load_and_preprocess_data, get_sample_images
from model import build_mlp_model, print_model_summary
from training import configure_training, train_model, evaluate_model, save_training_history, save_confusion_matrix

def plot_training_history(history, save_path='static/training_history.png'):
    """
    绘制训练历史曲线
    
    Args:
        history: Keras History 对象或包含历史数据的字典
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if hasattr(history, 'history'):
        history_dict = history.history
    else:
        history_dict = history
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history_dict['loss'], 'b-', label='训练损失')
    axes[0].plot(history_dict['val_loss'], 'r-', label='验证损失')
    axes[0].set_title('训练和验证损失')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('损失')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history_dict['accuracy'], 'b-', label='训练准确率')
    axes[1].plot(history_dict['val_accuracy'], 'r-', label='验证准确率')
    axes[1].set_title('训练和验证准确率')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('准确率')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"训练历史图已保存到: {save_path}")

def plot_confusion_matrix(cm, save_path='static/confusion_matrix.png'):
    """
    绘制混淆矩阵
    
    Args:
        cm: 混淆矩阵
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                     xticklabels=range(10), yticklabels=range(10))
    ax.set_xlabel('预测标签')
    ax.set_ylabel('真实标签')
    ax.set_title('混淆矩阵')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵图已保存到: {save_path}")

def plot_sample_predictions(model, x_test, y_test, num_samples=10, save_path='static/sample_predictions.png'):
    """
    绘制样本预测结果
    
    Args:
        model: 训练好的模型
        x_test: 测试数据
        y_test: 测试标签
        num_samples: 样本数量
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    samples, true_labels, indices = get_sample_images(x_test, y_test, num_samples)
    
    predictions = model.predict(samples, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    probabilities = np.max(predictions, axis=1)
    
    cols = 5
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten()
    
    for i in range(num_samples):
        img = samples[i].reshape(28, 28)
        axes[i].imshow(img, cmap='gray')
        
        color = 'green' if predicted_labels[i] == true_labels[i] else 'red'
        axes[i].set_title(
            f'预测: {predicted_labels[i]}\n真实: {true_labels[i]}\n置信度: {probabilities[i]:.2f}',
            color=color,
            fontsize=9
        )
        axes[i].axis('off')
    
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"样本预测图已保存到: {save_path}")

def main():
    """
    主函数：执行完整的训练和评估流程
    """
    print("=" * 60)
    print("手写数字识别项目 - MNIST MLP")
    print("=" * 60)
    
    print("\n[步骤 1] 加载和预处理数据...")
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    
    print("\n[步骤 2] 构建模型...")
    model = build_mlp_model()
    print_model_summary(model)
    
    print("\n[步骤 3] 配置训练参数...")
    model = configure_training(model, learning_rate=0.001)
    
    print("\n[步骤 4] 训练模型...")
    history, model = train_model(
        model, x_train, y_train, x_test, y_test,
        batch_size=64, epochs=10
    )
    
    print("\n[步骤 5] 保存训练历史...")
    save_training_history(history)
    
    print("\n[步骤 6] 评估模型...")
    test_loss, test_accuracy, y_pred, cm = evaluate_model(model, x_test, y_test)
    
    print("\n[步骤 7] 保存混淆矩阵...")
    save_confusion_matrix(cm)
    
    print("\n[步骤 8] 生成可视化图表...")
    plot_training_history(history)
    plot_confusion_matrix(cm)
    plot_sample_predictions(model, x_test, y_test, num_samples=10)
    
    print("\n" + "=" * 60)
    print("训练和评估完成！")
    print(f"最终测试准确率: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("=" * 60)
    
    return model, history, test_accuracy, cm

if __name__ == "__main__":
    model, history, accuracy, cm = main()
