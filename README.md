# 🦷 Futuristic Dental AI Software

[![CI](https://github.com/harshith1432/Futuristic-Dental-AI-Software/actions/workflows/ci.yml/badge.svg)](https://github.com/harshith1432/Futuristic-Dental-AI-Software/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/python-3.12-blue.svg)

Welcome to the **Futuristic Dental AI Software**, a smart web application designed to empower individuals with instant, AI-driven dental health analysis. By simply uploading a photo of your teeth or a dental X-ray, this platform utilizes advanced Computer Vision and Deep Learning (PyTorch CNN) to detect cavities, gauge severity, and provide actionable dental care plans.

---

## 🌟 Key Features

*   🔐 **Secure User Authentication**: Robust login and registration system with role-based access control (Users vs. Admins).
*   🧠 **Deep Learning Cavity Detection**: 
    *   Powered by a custom PyTorch **ResNet18 CNN**, trained on the extensive Kaggle *"Dental Radiography Segmentation"* dataset.
    *   Utilizes a Hybrid approach combining **K-Means Clustering** (for robust region proposal on color photos) and **CNN Classifications** (to validate candidate regions).
*   📊 **Comprehensive Health Reports**: Instantly generates reports detailing:
    *   Condition (e.g., Healthy, Early Enamel Decay, Severe Decay)
    *   Confidence Score
    *   Severity & Risk Levels
    *   Detailed AI Explanation
    *   Immediate Actions & Personalized Daily Care Plan
*   📈 **Personal Dashboard**: Users can track their historical scans and health progress over time.
*   🛡️ **Admin Panel**: Dedicated dashboard for administrators to oversee platform usage, users, and all processed scans.

---

## 🛠️ Technology Stack

**Frontend:**
*   HTML5, CSS3, Vanilla JavaScript
*   Jinja2 Templating Engine 

**Backend:**
*   **Framework**: Python Flask
*   **Database**: SQLite/PostgreSQL (via Flask-SQLAlchemy)
*   **AI / Machine Learning**: 
    *   `torch` & `torchvision` (PyTorch for Neural Networks)
    *   `opencv-python` (cv2 for Image Processing and K-Means anomaly contouring)
    *   `kagglehub` (for dataset retrieval)

---

## 🚀 Getting Started

Follow these instructions to set up the project locally.

### 1. Prerequisites
Ensure you have Python 3.8+ installed. You will also need `git` to clone the repository.

### 2. Clone the Repository
```bash
git clone https://github.com/harshith1432/Futuristic-Dental-AI-Software.git
cd "Futuristic-Dental-AI-Software"
```

### 3. Install Dependencies
It is recommended to use a virtual environment.
```bash
# Optional but recommended: create and activate a virtual environment
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 4. Setup Environment Variables
Create a `.env` file in the root directory (this file is excluded from version control for security) and configure your secret keys and database URLs:
```env
SECRET_KEY=your_super_secret_key_here
# Leave empty to default to SQLite, or add your postgres URL
DATABASE_URL=sqlite:///dental.db 
```

### 5. Running the Application
Start the Flask development server:
```bash
python backend/app.py
```
The application will launch and be accessible at `http://127.0.0.1:5000/`.

---

## ⚙️ AI Model Training (Optional)

The repository includes scripts to natively train the deep learning model from scratch using the Kaggle dataset.

1.  **Download Dataset**: 
    ```bash
    python download_dataset.py
    ```
2.  **Train the CNN**: 
    This script loads the `ImageFolder` patches, compiles the dataset into PyTorch `DataLoaders`, and fine-tunes a ResNet18 model to output predictions for `Cavity`, `Fillings`, `Impacted Tooth`, `Implant`, and `Normal`.
    ```bash
    python train_classifier.py
    ```
    Once complete, the weights are saved to `backend/cavity_classifier.pth` and are automatically picked up by the `ai_model.py` inference pipeline!

---

## 🔐 Admin Access
To access the Admin Panel, register an account with the exact username `"admin"`. The system will automatically upgrade this account to the administrator role, granting access to the `/admin` dashboard routes.

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 📝 License
This project is open-source and available under the MIT License.
