# Road Safety with Interpretable Machine Learning 🚗💨

### **Predicting Accident Severity on the UK Road Safety Dataset**

[![Project Link](https://img.shields.io/badge/GitHub-View_Project-blue?style=for-the-badge&logo=github)](https://github.com/vivaangoyal29/Road-Safety-ML)
[![Dataset](https://img.shields.io/badge/Google_Drive-Dataset_Link-orange?style=for-the-badge&logo=googledrive)](https://drive.google.com/drive/folders/13LKhSW2CN5A7nOeYbSIGO6CdqYVNoMvn?usp=sharing)

## 📌 Project Overview
This project addresses a critical public safety concern by analyzing UK Road Safety data to classify accident severity (High, Medium, Low) and generate geographic risk scores[cite: 2]. The primary challenge was the extreme class imbalance, which I addressed using advanced **Informed Undersampling** and **Percentile-Based Filtering** techniques[cite: 2, 3].

## 📊 Dataset Information
*   **Source**: UK Road Safety Data (Great Britain Department for Transport)[cite: 2].
*   **Size**: ~700,000+ rows with 49 attributes[cite: 2, 3].
*   **Imbalance Details**: 
    *   **Low Severity**: 429,926 cases[cite: 2].
    *   **Medium Severity**: 119,424 cases[cite: 2].
    *   **High Severity**: 11,921 cases (Minority Class)[cite: 2].
*   **Access the Data**: [Download UK Accident Dataset (Google Drive)](https://drive.google.com/drive/folders/13LKhSW2CN5A7nOeYbSIGO6CdqYVNoMvn?usp=sharing)

> **Note on Data Management**: Due to the dataset size exceeding 100MB, this project utilizes **Git Large File Storage (LFS)** to manage versioning.

## 🛠️ Technical Implementation

### **Data Preprocessing**
*   Standardized features including weather conditions, road types, and lighting[cite: 2].
*   Engineered temporal features from raw date/time data (Month, Day of Week)[cite: 2, 3].
*   Applied `StandardScaler` to normalize numerical attributes like speed limits and vehicle counts[cite: 3].

### **Addressing Class Imbalance**
We utilized **Informed Undersampling** to retain "hard" samples that are closer to the minority class while removing "easy" majority samples[cite: 2].
1.  **Binary Filter Model**: Trained a LightGBM model to predict the probability of a sample belonging to a minority class[cite: 3].
2.  **Percentile Filtering**: Removed the "easiest" 75% of low-severity samples to create a more balanced training environment[cite: 2, 3].



## 📈 Results and Analysis
We evaluated multiple architectures, including Random Forest, Decision Trees, and Logistic Regression[cite: 2].

| Model | High Class Recall | Overall Balance |
| :--- | :--- | :--- |
| **Logistic Regression (Best)** | **60.92%** | High Minority Sensitivity[cite: 3] |
| **Random Forest** | 41.17% | Best Class Trade-off[cite: 3] |
| **Decision Tree** | 29.58% | Moderate Balance[cite: 3] |

**Conclusion**: The Logistic Regression model on iteratively filtered data was chosen as the final model for its high sensitivity in identifying critical "High" severity accidents[cite: 3].

## 🌍 Practical Application: Risk Scoring
The model powers a geographic risk-scoring function that identifies road segments with the highest average predicted risk[cite: 2]. This actionable intelligence helps in traffic safety and emergency response planning[cite: 2].

## 🚀 How to Run
1.  **Clone the Repo**:
    
```bash
    git clone [https://github.com/vivaangoyal29/Road-Safety-ML.git](https://github.com/vivaangoyal29/Road-Safety-ML.git)
    cd Road-Safety-ML
    ```
2.  **Setup Environment**:
    ```bash
    pip install pandas numpy scikit-learn lightgbm matplotlib
    ```
3.  **Run the Notebook**: Open `Road Safety.ipynb` to view the full pipeline[cite: 3].

## 👨‍💻 Contributors
*   **Vivaan Goyal** (vivaan.24bcs10163@sst.scaler.com)[cite: 2]
*   **Harshada** (Team Lead)[cite: 2]
*   Sakshi, Kunal, Tushar[cite: 2]
