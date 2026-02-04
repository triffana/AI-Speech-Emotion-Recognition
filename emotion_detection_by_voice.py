import librosa
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import os
import soundfile as sf

# Extract features from an audio file
def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path)
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled

# Load dataset and extract features
def load_data(data_path):
    features = []
    labels = []

    for file in os.listdir(data_path):
        if file.endswith('.wav'):
            emotion = file.split("-")[2]  # Adjust based on filename format
            file_path = os.path.join(data_path, file)
            feature = extract_features(file_path)
            features.append(feature)
            labels.append(emotion)
    
    return np.array(features), np.array(labels)

# Path to your dataset (e.g., RAVDESS, TESS, etc.)
data_path = r"C:\Users\arjun\OneDrive\Desktop\intern 6\WhatsApp Audio "

# Load data
X, y = load_data(data_path)

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train model
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=encoder.classes_))
