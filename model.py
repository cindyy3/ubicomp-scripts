import os
import numpy as np
import librosa
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

base_dir = "/Users/cindyyang/SonarAudioData"
classes = ['left', 'middle', 'right']
X = [] # features
y = [] # labels

N_FFT_FEATURES = 1025

sr = None
hop_length = 1024
n_fft = 2048    

for i, label in enumerate(classes):
    class_dir = os.path.join(base_dir, label)
    for filename in os.listdir(class_dir):
        file_path = os.path.join(class_dir, filename)
        
        y_audio, current_sr = librosa.load(file_path, sr=None)
        
        if sr is None:
            sr = current_sr

        stft = np.abs(librosa.stft(y_audio)) 
        
        fft_mean = np.mean(stft, axis=1)
        
        if len(fft_mean) >= N_FFT_FEATURES:
            fft_features = fft_mean[:N_FFT_FEATURES]
            
        X.append(fft_features)
        y.append(label)

X = np.array(X)
y = np.array(y)

n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

fold_accuracies = []
fold_feature_importances = []

for fold, (train_index, test_index) in enumerate(skf.split(X, y)):
    print(f"\nFold {fold+1}/{n_splits}")
    
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    fold_accuracies.append(accuracy)
    print(f"Fold Accuracy: {accuracy * 100:.2f}%")

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    print("Confusion Matrix:\n", cm)
    
    fold_feature_importances.append(model.feature_importances_)

average_accuracy = np.mean(fold_accuracies)
std_accuracy = np.std(fold_accuracies)
print("\n" + "="*30)
print(f"Average Model Accuracy: {average_accuracy * 100:.2f}% (Std Dev: {std_accuracy * 100:.2f}%)")

average_feature_importances = np.mean(fold_feature_importances, axis=0)
print("Average Feature Importances:", average_feature_importances)

n_fft = 2048 

if sr is not None:
    frequencies = np.linspace(0, sr / 2, num=int(n_fft / 2) + 1)
    
    bin_frequencies = frequencies[:N_FFT_FEATURES]
    
    freq_labels = [f'{f:.0f} Hz' for f in bin_frequencies]

plt.figure(figsize=(12, 6))
plt.bar(x=np.arange(N_FFT_FEATURES), height=average_feature_importances) 
plt.xticks(ticks=np.arange(N_FFT_FEATURES), labels=freq_labels, rotation=45, ha='right')

plt.xlabel("Frequency (Hz)")
plt.ylabel("Average Importance")
plt.show()
