import { useState } from 'react'
import './App.css'

function App() {
  const [text, setText] = useState('')
  const [imagePath, setImagePath] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e) => {
    e.preventDefault()
    
    if (!text.trim()) {
      setError('Please enter some text to analyze')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          text: text,
          image_path: imagePath || null
        })
      })

      const data = await response.json()

      if (data.error) {
        setError(data.error)
      } else {
        setResult(data)
      }
    } catch {
      setError('Cannot connect to the Flask backend. Please start the Flask server first:\n\n1. Open a new terminal\n2. Navigate to: cd multimodal-fake-news-detection/deployment\n3. Run: python flask_app.py\n4. Then refresh this page')
    } finally {
      setLoading(false)
    }
  }

  const handleClear = () => {
    setText('')
    setImagePath('')
    setResult(null)
    setError('')
  }

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>🔍 Multimodal Fake News Detector</h1>
        <p>Detect fake news by analyzing both text and images using deep learning</p>
      </header>

      <main className="app-main">
        <form onSubmit={handleSubmit} className="predict-form">
          <div className="form-group">
            <label htmlFor="newsText">News Article Text</label>
            <textarea
              id="newsText"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Paste the news article or claim here..."
              rows="6"
              disabled={loading}
            />
          </div>

          <div className="form-group">
            <label htmlFor="imagePath">Image Path (Optional)</label>
            <input
              type="text"
              id="imagePath"
              value={imagePath}
              onChange={(e) => setImagePath(e.target.value)}
              placeholder="Enter the path to an image file (e.g., /path/to/image.jpg)"
              disabled={loading}
            />
          </div>

          <div className="form-buttons">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? 'Analyzing...' : 'Analyze News'}
            </button>
            <button type="button" className="btn btn-secondary" onClick={handleClear} disabled={loading}>
              Clear
            </button>
          </div>
        </form>

        {error && (
          <div className="error-message">
            <p>{error}</p>
          </div>
        )}

        {loading && (
          <div className="loading">
            <div className="spinner"></div>
            <p>Analyzing the news content...</p>
          </div>
        )}

        {result && !loading && (
          <div className={`result-box ${result.prediction === 'Fake' ? 'result-fake' : 'result-real'}`}>
            <h2>{result.prediction === 'Fake' ? '⚠️ FAKE' : '✅ REAL'}</h2>
            <p className="confidence">Confidence: {(result.confidence * 100).toFixed(2)}%</p>
            
            <div className="probabilities">
              <h4>Probability Distribution</h4>
              <div className="prob-item">
                <span className="prob-label">Real</span>
                <div className="progress-bar">
                  <div 
                    className="progress-fill real" 
                    style={{ width: `${result.probabilities[0] * 100}%` }}
                  ></div>
                </div>
                <span className="prob-value">{(result.probabilities[0] * 100).toFixed(2)}%</span>
              </div>
              <div className="prob-item">
                <span className="prob-label">Fake</span>
                <div className="progress-bar">
                  <div 
                    className="progress-fill fake" 
                    style={{ width: `${result.probabilities[1] * 100}%` }}
                  ></div>
                </div>
                <span className="prob-value">{(result.probabilities[1] * 100).toFixed(2)}%</span>
              </div>
            </div>
          </div>
        )}

        <div className="info-cards">
          <div className="card">
            <h3>📝 Text Analysis</h3>
            <p>Uses BERT/RoBERTa for semantic text understanding</p>
          </div>
          <div className="card">
            <h3>🖼️ Image Analysis</h3>
            <p>Uses ResNet-50/ViT for visual feature extraction</p>
          </div>
          <div className="card">
            <h3>🔗 Multimodal Fusion</h3>
            <p>Combines text and image features for accurate detection</p>
          </div>
        </div>
      </main>

      <footer className="app-footer">
        <p>Powered by Deep Learning • Multimodal Fake News Detection</p>
      </footer>
    </div>
  )
}

export default App
