import os

os.environ['KERAS_HOME'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.keras')
os.makedirs(os.environ['KERAS_HOME'], exist_ok=True)

import numpy as np
from flask import Flask, render_template, jsonify, request
from tensorflow.keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

MODEL_PATH = 'models/best_model.h5'
HISTORY_PATH = 'models/training_history.npz'
CM_PATH = 'models/confusion_matrix.npz'

model = None
history_data = None
confusion_matrix_data = None
test_accuracy = None

def load_resources():
    """
    加载模型和训练数据
    """
    global model, history_data, confusion_matrix_data, test_accuracy
    
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        print(f"模型已加载: {MODEL_PATH}")
    else:
        print(f"警告: 模型文件不存在: {MODEL_PATH}")
    
    if os.path.exists(HISTORY_PATH):
        history_data = np.load(HISTORY_PATH)
        print(f"训练历史已加载: {HISTORY_PATH}")
    else:
        print(f"警告: 训练历史文件不存在: {HISTORY_PATH}")
    
    if os.path.exists(CM_PATH):
        cm_data = np.load(CM_PATH)
        confusion_matrix_data = cm_data['confusion_matrix']
        print(f"混淆矩阵已加载: {CM_PATH}")
        
        total = int(np.sum(confusion_matrix_data))
        correct = int(np.sum(np.diag(confusion_matrix_data)))
        test_accuracy = correct / total if total > 0 else 0.0
        print(f"从混淆矩阵计算的准确率: {test_accuracy*100:.2f}%")
    else:
        print(f"警告: 混淆矩阵文件不存在: {CM_PATH}")

@app.route('/')
def index():
    """
    主页
    """
    return render_template('index.html', 
                         accuracy=test_accuracy,
                         model_loaded=model is not None)

@app.route('/api/history')
def get_history():
    """
    获取训练历史数据
    """
    if history_data is None:
        return jsonify({'error': '训练历史数据未找到'}), 404
    
    history = {
        'loss': history_data['loss'].tolist(),
        'val_loss': history_data['val_loss'].tolist(),
        'accuracy': history_data['accuracy'].tolist(),
        'val_accuracy': history_data['val_accuracy'].tolist()
    }
    
    return jsonify(history)

@app.route('/api/confusion_matrix')
def get_confusion_matrix():
    """
    获取混淆矩阵数据
    """
    if confusion_matrix_data is None:
        return jsonify({'error': '混淆矩阵数据未找到'}), 404
    
    return jsonify({
        'matrix': confusion_matrix_data.tolist(),
        'labels': [str(i) for i in range(10)]
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    预测手写数字
    """
    if model is None:
        return jsonify({'error': '模型未加载'}), 500
    
    try:
        data = request.json
        image_data = data.get('image', '')
        
        if not image_data:
            return jsonify({'error': '没有图像数据'}), 400
        
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes)).convert('L')
        
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        image_array = np.array(image).astype('float32') / 255.0
        
        image_array = 1.0 - image_array
        
        image_array = image_array.reshape(1, 784)
        
        prediction = model.predict(image_array, verbose=0)
        predicted_class = int(np.argmax(prediction[0]))
        confidence = float(np.max(prediction[0]))
        probabilities = prediction[0].tolist()
        
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("加载资源...")
    load_resources()
    
    print("\n启动Flask应用...")
    print("访问地址: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
