"""
Quick Demo Runner for GRIDSAKTI AI
Simplified version for quick testing
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def quick_demo():
    """Quick 5-minute demo version"""
    print("⚡ GRIDSAKTI AI - Quick Demo")
    print("=" * 40)
    
    # Generate small dataset for quick demo
    np.random.seed(42)
    samples = 300
    time_steps = 50
    
    X = []
    y = []
    
    for i in range(samples):
        time = np.linspace(0, 5, time_steps)
        
        if i < 120:  # Healthy
            resistance = 12 + 2 * np.sin(time) + np.random.normal(0, 0.2, time_steps)
            label = 0
        elif i < 220:  # Worn
            resistance = 25 + 5 * np.sin(time * 2) + np.random.normal(0, 1, time_steps)
            label = 1
        else:  # Critical
            resistance = 40 + 10 * np.abs(np.sin(time * 3)) + np.random.normal(0, 2, time_steps)
            label = 2
        
        X.append(resistance)
        y.append(label)
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"✅ Generated {samples} samples")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    y_train = to_categorical(y_train, 3)
    y_test = to_categorical(y_test, 3)
    
    # Simple model
    model = Sequential([
        Conv1D(32, 3, activation='relu', input_shape=(time_steps, 1)),
        MaxPooling1D(2),
        LSTM(32, dropout=0.2),
        Dense(16, activation='relu'),
        Dense(3, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("🚀 Training quick model...")
    model.fit(X_train, y_train, epochs=10, batch_size=16, verbose=1, validation_split=0.2)
    
    # Test predictions
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"✅ Test Accuracy: {test_acc:.2%}")
    
    # Demo analysis
    status_map = ["Healthy", "Worn Contacts", "Critical Failure"]
    
    print("\n🔍 SAMPLE ANALYSES:")
    for i in range(3):
        sample = X_test[i].reshape(1, time_steps, 1)
        prediction = model.predict(sample, verbose=0)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)
        
        print(f"   Breaker {i+1}: {status_map[predicted_class]} ({confidence:.1%} confidence)")
    
    # Quick visualization
    plt.figure(figsize=(12, 4))
    for i in range(3):
        plt.subplot(1, 3, i+1)
        sample_data = X_test[i].reshape(time_steps)
        time_axis = np.linspace(0, 5, time_steps)
        plt.plot(time_axis, sample_data, 'b-', linewidth=2)
        
        prediction = model.predict(X_test[i].reshape(1, time_steps, 1), verbose=0)
        predicted_class = np.argmax(prediction)
        plt.title(f'Breaker {i+1}: {status_map[predicted_class]}')
        plt.ylabel('Resistance (Ω)')
        plt.xlabel('Time (s)')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n🎉 Quick demo complete!")
    return model

if __name__ == "__main__":
    quick_demo()