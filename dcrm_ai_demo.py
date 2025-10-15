"""
GRIDSAKTI AI - DCRM Waveform Analysis Demonstration
Complete AI model training and demonstration for circuit breaker health monitoring
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, LSTM, Dense, Dropout, MaxPooling1D
from tensorflow.keras.utils import to_categorical
import json
import warnings
warnings.filterwarnings('ignore')

# Generate realistic mock DCRM data
def generate_dcrm_dataset(samples=1500, time_steps=100):
    """Generate realistic DCRM waveform data for training"""
    np.random.seed(42)
    X = []
    y = []
    health_scores = []
    
    print(f"🔄 Generating {samples} DCRM waveform samples...")
    
    for i in range(samples):
        time = np.linspace(0, 10, time_steps)
        
        if i < 600:  # Healthy (40%)
            base_resistance = 12 + 3 * np.sin(time * 1.5)
            noise = np.random.normal(0, 0.3, time_steps)
            resistance = base_resistance + noise
            label = 0
            health = np.random.randint(85, 96)
            
        elif i < 1100:  # Worn (33%)
            base_resistance = 25 + 8 * np.sin(time * 2.5)
            noise = np.random.normal(0, 1.5, time_steps)
            spikes = np.random.choice([0, 5], size=time_steps, p=[0.85, 0.15])
            resistance = base_resistance + noise + spikes
            label = 1
            health = np.random.randint(45, 70)
            
        else:  # Critical (27%)
            base_resistance = 45 + 15 * np.abs(np.sin(time * 4))
            noise = np.random.normal(0, 4, time_steps)
            spikes = np.random.choice([0, 12], size=time_steps, p=[0.7, 0.3])
            resistance = base_resistance + noise + spikes
            label = 2
            health = np.random.randint(15, 40)
        
        X.append(resistance)
        y.append(label)
        health_scores.append(health)
    
    return np.array(X), np.array(y), np.array(health_scores)

# Create advanced CNN-LSTM model
def create_advanced_model():
    """Build hybrid CNN-LSTM architecture for waveform analysis"""
    model = Sequential([
        Conv1D(64, 5, activation='relu', input_shape=(100, 1), name='conv1d_1'),
        MaxPooling1D(2, name='maxpool_1'),
        Conv1D(128, 3, activation='relu', name='conv1d_2'),
        MaxPooling1D(2, name='maxpool_2'),
        LSTM(64, return_sequences=True, dropout=0.2, name='lstm_1'),
        LSTM(32, dropout=0.2, name='lstm_2'),
        Dense(64, activation='relu', name='dense_1'),
        Dropout(0.3, name='dropout_1'),
        Dense(32, activation='relu', name='dense_2'),
        Dense(3, activation='softmax', name='output')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model

def analyze_breaker_comprehensive(dcrm_waveform, model, actual_health=None):
    """Complete analysis with health scoring and recommendations"""
    waveform_processed = dcrm_waveform.reshape(1, 100, 1)
    prediction = model.predict(waveform_processed, verbose=0)
    confidence = np.max(prediction)
    predicted_class = np.argmax(prediction)
    
    # Health mappings
    status_map = ["Healthy", "Worn Contacts", "Critical Failure"]
    urgency_map = ["Low", "Medium", "High"]
    maintenance_days_map = [90, 30, 7]
    health_score_map = [85, 55, 25]
    
    # Calculate dynamic health score
    base_health = health_score_map[predicted_class]
    confidence_adjustment = (confidence - 0.8) * 20
    final_health = max(10, min(95, base_health + confidence_adjustment))
    
    # Generate recommendations
    recommendations = {
        0: ["Continue routine monitoring", "Next check in 3 months", "Maintain current schedule"],
        1: ["Schedule maintenance within 30 days", "Check contact wear", "Monitor temperature trends"],
        2: ["IMMEDIATE ACTION REQUIRED", "Replace contacts immediately", "Emergency maintenance needed"]
    }
    
    # Feature analysis
    resistance_mean = np.mean(dcrm_waveform)
    resistance_std = np.std(dcrm_waveform)
    spike_count = np.sum(dcrm_waveform > (resistance_mean + 2 * resistance_std))
    
    analysis_result = {
        "status": status_map[predicted_class],
        "confidence": float(confidence),
        "health_score": int(final_health),
        "urgency": urgency_map[predicted_class],
        "maintenance_days": maintenance_days_map[predicted_class],
        "recommendations": recommendations[predicted_class],
        "feature_analysis": {
            "mean_resistance": float(resistance_mean),
            "variability": float(resistance_std),
            "spike_count": int(spike_count)
        }
    }
    
    return analysis_result, prediction

def plot_comprehensive_analysis(X_test, y_test, health_test, model, sample_indices=[0, 1, 2]):
    """Plot side-by-side analysis of multiple breakers"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    for idx, sample_idx in enumerate(sample_indices):
        sample_waveform = X_test[sample_idx]
        actual_class = y_test[sample_idx]
        actual_health = health_test[sample_idx]
        
        # Get AI analysis
        analysis, prediction = analyze_breaker_comprehensive(sample_waveform, model, actual_health)
        
        # Plot waveform
        time = np.linspace(0, 10, 100)
        axes[0, idx].plot(time, sample_waveform, 'b-', linewidth=2, label='DCRM Waveform')
        axes[0, idx].set_title(f'Breaker {sample_idx+1}: {analysis["status"]}\nHealth: {analysis["health_score"]}%')
        axes[0, idx].set_ylabel('Resistance (Ω)')
        axes[0, idx].grid(True, alpha=0.3)
        axes[0, idx].legend()
        
        # Plot prediction confidence
        classes = ['Healthy', 'Worn', 'Critical']
        colors = ['green', 'orange', 'red']
        bars = axes[1, idx].bar(classes, prediction[0], color=colors, alpha=0.7)
        axes[1, idx].set_ylabel('Confidence Score')
        axes[1, idx].set_ylim(0, 1)
        axes[1, idx].set_title(f'AI Confidence: {analysis["confidence"]:.1%}')
        
        # Add value labels on bars
        for bar, value in zip(bars, prediction[0]):
            axes[1, idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                            f'{value:.1%}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def run_live_demo(X_test, y_test, health_test, model):
    """Complete demo function for judges"""
    print("🎯 GRIDSAKTI AI DEMONSTRATION")
    print("=" * 50)
    
    # Test on 3 different breakers
    test_samples = [0, 150, 299]  # Healthy, Worn, Critical
    
    for i, sample_idx in enumerate(test_samples):
        sample_waveform = X_test[sample_idx]
        actual_status = ["Healthy", "Worn", "Critical"][y_test[sample_idx]]
        
        print(f"\n🔍 ANALYZING BREAKER #{i+1}:")
        print(f"   Actual Status: {actual_status}")
        
        analysis, prediction = analyze_breaker_comprehensive(sample_waveform, model)
        
        print(f"   🤖 AI ANALYSIS:")
        print(f"      Status: {analysis['status']}")
        print(f"      Health Score: {analysis['health_score']}%")
        print(f"      Confidence: {analysis['confidence']:.1%}")
        print(f"      Urgency: {analysis['urgency']}")
        print(f"      Maintenance: {analysis['maintenance_days']} days")
        
        print(f"   💡 RECOMMENDATIONS:")
        for rec in analysis['recommendations']:
            print(f"      • {rec}")
        
        print(f"   📊 FEATURE ANALYSIS:")
        print(f"      Mean Resistance: {analysis['feature_analysis']['mean_resistance']:.1f}Ω")
        print(f"      Variability: {analysis['feature_analysis']['variability']:.1f}Ω")
        print(f"      Spike Count: {analysis['feature_analysis']['spike_count']}")
        print("-" * 50)

def export_demo_results(X_test, y_test, model, test_accuracy, test_precision, test_recall, X_train):
    """Create demo results for web app integration"""
    results = {
        "model_performance": {
            "accuracy": float(test_accuracy),
            "precision": float(test_precision),
            "recall": float(test_recall),
            "training_samples": X_train.shape[0],
            "test_samples": X_test.shape[0]
        },
        "sample_analyses": []
    }
    
    # Analyze multiple samples for demo
    for i in range(5):
        sample_waveform = X_test[i]
        analysis, prediction = analyze_breaker_comprehensive(sample_waveform, model)
        
        results["sample_analyses"].append({
            "sample_id": i,
            "waveform": sample_waveform.tolist(),
            "analysis": analysis,
            "prediction_confidence": prediction[0].tolist()
        })
    
    return results

def main():
    """Main execution function"""
    print("🚀 GRIDSAKTI AI - DCRM Waveform Analysis System")
    print("=" * 60)
    
    # Step 1: Generate Dataset
    print("\n1️⃣ DATASET GENERATION")
    X, y, health_scores = generate_dcrm_dataset(1500, 100)
    X_train, X_test, y_train, y_test, health_train, health_test = train_test_split(
        X, y, health_scores, test_size=0.2, random_state=42
    )
    
    # Reshape for model
    X_train_reshaped = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test_reshaped = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    y_train_categorical = to_categorical(y_train, 3)
    y_test_categorical = to_categorical(y_test, 3)
    
    print(f"✅ Dataset generated: {X_train.shape[0]} training, {X_test.shape[0]} test samples")
    
    # Step 2: Build Model
    print("\n2️⃣ MODEL ARCHITECTURE")
    print("🧠 Building advanced CNN-LSTM model...")
    model = create_advanced_model()
    print("✅ Model architecture created")
    print(f"   - Convolutional layers for feature extraction")
    print(f"   - LSTM layers for temporal analysis")
    print(f"   - Dense layers for classification")
    
    # Step 3: Train Model
    print("\n3️⃣ MODEL TRAINING")
    print("🚀 Training model (30 epochs)...")
    history = model.fit(
        X_train_reshaped, y_train_categorical,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    # Step 4: Evaluate Model
    print("\n4️⃣ MODEL EVALUATION")
    print("📊 Evaluating model performance...")
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(
        X_test_reshaped, y_test_categorical, verbose=0
    )
    
    print(f"✅ MODEL PERFORMANCE SUMMARY:")
    print(f"   Accuracy: {test_accuracy:.2%}")
    print(f"   Precision: {test_precision:.2%}")
    print(f"   Recall: {test_recall:.2%}")
    
    # Step 5: Live Demo
    print("\n5️⃣ LIVE DEMONSTRATION")
    run_live_demo(X_test, y_test, health_test, model)
    
    # Step 6: Visualization
    print("\n6️⃣ COMPREHENSIVE VISUALIZATION")
    print("📈 Generating analysis charts...")
    plot_comprehensive_analysis(X_test, y_test, health_test, model, [0, 1, 2])
    
    # Step 7: Export Results
    print("\n7️⃣ EXPORT DEMO DATA")
    demo_data = export_demo_results(X_test, y_test, model, test_accuracy, test_precision, test_recall, X_train)
    
    # Save results to JSON
    with open('demo_results.json', 'w') as f:
        json.dump(demo_data, f, indent=2)
    
    print(f"📁 Demo data exported with {len(demo_data['sample_analyses'])} sample analyses")
    print("💾 Results saved to 'demo_results.json'")
    
    print("\n🎉 AI DEMONSTRATION COMPLETE!")
    print("🏆 Ready for hackathon judges!")
    
    return model, demo_data

if __name__ == "__main__":
    # Run the complete demonstration
    model, results = main()