# 🛡️ SENTINEL - AI-Powered Fake News Detector

SENTINEL is a high-fidelity, hybrid misinformation detection engine designed to distinguish between verified journalism and fabricated narratives. It combines state-of-the-art **Passive-Aggressive Machine Learning** with **Real-time Web Intelligence** and **Logical Entity Verification**.

![Sentinel Banner](https://images.unsplash.com/photo-1585829365234-781fcddec458?auto=format&fit=crop&q=80&w=1200&h=400)

## 🚀 Key Features

- **Hybrid Detection Engine**: Fuses ML confidence scores with real-time Google search indices.
- **Sentinel Sentinel (Anti-Debunking)**: Intelligently scans search results for fact-checking signals to avoid false positives.
- **Trust Index™**: A statistically calibrated probability score that indicates the likelihood of a news piece being real.
- **Activity Log**: Maintains a locally cached history of the last 5 analyses for session consistency.
- **Premium UI/UX**: Built with Vercel/Stripe aesthetics, featuring custom SVG gauges and smooth CSS transitions.

## 🛠️ Technology Stack

- **Frontend**: [Streamlit](https://streamlit.io/) with Custom CSS/HTML Injection.
- **Machine Learning**: [Scikit-learn](https://scikit-learn.org/) (Passive-Aggressive Classifier, TF-IDF Vectorization).
- **Web Scraping**: BeautifulSoup4 & Requests.
- **Entity Knowledge**: Wikipedia API integration.

## 📦 Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/swapnilmaurya10-crypto/FakeNewsDetector.git
   cd FakeNewsDetector
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Required Data**:
   Ensure `Fake.csv` and `True.csv` (Standard ISOT Research Dataset) are in the root directory.

## 🏃 Usage

Launch the SENTINEL dashboard using:
```bash
streamlit run app.py
```

## 🔒 Security & Access

The SENTINEL terminal is restricted. Default access:
- **Identity**: `admin`
- **Passcode**: `1234`

---

Developed with ❤️ by [Swapnil](https://github.com/swapnilmaurya10-crypto)
