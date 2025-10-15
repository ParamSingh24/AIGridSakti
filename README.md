# GRIDSAKTI AI - DCRM Waveform Analysis Demo

Complete AI model training and demonstration system for circuit breaker health monitoring using DCRM (DC Resistance Measurement) waveform analysis.

## 🚀 Quick Start

### Option 1: Full Demo (Recommended for Judges)
```bash
pip install -r requirements.txt
python dcrm_ai_demo.py
```

### Option 2: Quick Demo (5 minutes)
```bash
pip install -r requirements.txt
python run_demo.py
```

## 🎯 What This Demo Shows

### 1. **Complete ML Pipeline**
- Realistic DCRM waveform data generation
- Advanced CNN-LSTM hybrid architecture
- Real-time training with progress tracking
- Comprehensive model evaluation

### 2. **AI Analysis Capabilities**
- **Health Scoring**: 0-100% health assessment
- **Status Classification**: Healthy / Worn Contacts / Critical Failure
- **Confidence Scoring**: AI prediction confidence levels
- **Maintenance Scheduling**: Automated recommendations

### 3. **Real-World Features**
- **Feature Analysis**: Resistance patterns, variability, spike detection
- **Urgency Assessment**: Low/Medium/High priority classification
- **Actionable Recommendations**: Specific maintenance instructions
- **Visual Analytics**: Side-by-side waveform comparisons

## 📊 Expected Results

### Model Performance
- **Accuracy**: 85%+ on test data
- **Precision**: 85%+ across all classes
- **Recall**: 85%+ for critical failure detection
- **Training Speed**: ~2-3 minutes on standard hardware

### Sample Output
```
🔍 ANALYZING BREAKER #1:
   Actual Status: Healthy
   🤖 AI ANALYSIS:
      Status: Healthy
      Health Score: 89%
      Confidence: 94.2%
      Urgency: Low
      Maintenance: 90 days
   💡 RECOMMENDATIONS:
      • Continue routine monitoring
      • Next check in 3 months
      • Maintain current schedule
```

## 🏗️ Architecture

### CNN-LSTM Hybrid Model
```
Conv1D(64) → MaxPool → Conv1D(128) → MaxPool → 
LSTM(64) → LSTM(32) → Dense(64) → Dense(32) → Output(3)
```

### Data Pipeline
1. **Waveform Generation**: Realistic DCRM patterns with noise
2. **Feature Extraction**: CNN layers detect local patterns
3. **Temporal Analysis**: LSTM layers capture time dependencies
4. **Classification**: Dense layers output health status

## 📈 Visualization Features

- **Waveform Plots**: Real-time resistance measurements
- **Confidence Charts**: AI prediction certainty
- **Comparison Views**: Side-by-side breaker analysis
- **Health Trends**: Historical performance tracking

## 🔧 Technical Specifications

### Input Data
- **Waveform Length**: 100 time steps
- **Sampling Rate**: 10 Hz equivalent
- **Resistance Range**: 10-60 Ω typical
- **Classes**: 3 (Healthy, Worn, Critical)

### Model Architecture
- **Input Shape**: (100, 1) - time series data
- **Parameters**: ~50K trainable parameters
- **Training Time**: 30 epochs, ~3 minutes
- **Memory Usage**: <500MB RAM

## 📁 Output Files

### Generated Files
- `demo_results.json`: Complete analysis results for web integration
- Model visualizations (matplotlib charts)
- Performance metrics and sample analyses

### JSON Structure
```json
{
  "model_performance": {
    "accuracy": 0.87,
    "precision": 0.85,
    "recall": 0.89
  },
  "sample_analyses": [
    {
      "sample_id": 0,
      "analysis": {
        "status": "Healthy",
        "health_score": 89,
        "confidence": 0.942
      }
    }
  ]
}
```

## 🎪 Demo Highlights for Judges

1. **Live Training**: Watch the model learn in real-time
2. **Instant Analysis**: Immediate health assessment of any breaker
3. **Visual Comparison**: Side-by-side analysis of different conditions
4. **Actionable Insights**: Specific maintenance recommendations
5. **Export Ready**: JSON output for web app integration

## 🔬 Technical Innovation

- **Hybrid Architecture**: Combines CNN feature extraction with LSTM temporal analysis
- **Dynamic Health Scoring**: Confidence-adjusted health percentages
- **Multi-Modal Analysis**: Waveform + statistical features
- **Real-Time Processing**: <100ms inference time per breaker

## 🏆 Hackathon Ready

This demo is designed to impress judges with:
- Complete end-to-end ML pipeline
- Real-world applicable results
- Professional visualization
- Immediate practical value
- Scalable architecture

Run the demo and watch the AI analyze circuit breaker health in real-time! 🚀