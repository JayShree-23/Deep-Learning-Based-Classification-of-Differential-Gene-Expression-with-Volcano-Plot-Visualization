import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Step 1: Load the raw data
raw_data = pd.read_csv('Geo2R.csv')

# Step 2: Preprocess the data
# Step 2.1: Drop any rows with missing values in key columns
raw_data = raw_data.dropna(subset=['log2FoldChange', 'pvalue', 'stat', 'Symbol'])

# Step 2.2: Create labels based on fold change (upregulated=1, downregulated=0)
raw_data['Label'] = np.where(raw_data['log2FoldChange'] > 1, 1, 0)  # Upregulated
raw_data['Label'] = np.where(raw_data['log2FoldChange'] < -1, 0, raw_data['Label'])  # Downregulated

# Step 2.3: One-Hot Encoding of 'Symbol'
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_symbols = encoder.fit_transform(raw_data[['Symbol']])
encoded_symbols_df = pd.DataFrame(encoded_symbols, columns=encoder.get_feature_names_out(['Symbol']))

# Step 2.4: Combine numerical and encoded data
X_numerical = raw_data[['log2FoldChange', 'pvalue', 'stat']]
X = pd.concat([X_numerical, encoded_symbols_df], axis=1)
y = raw_data['Label']

# Step 3: Split the data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Standard scaling
scaler = StandardScaler()
X_train[['log2FoldChange', 'pvalue', 'stat']] = scaler.fit_transform(X_train[['log2FoldChange', 'pvalue', 'stat']])
X_test[['log2FoldChange', 'pvalue', 'stat']] = scaler.transform(X_test[['log2FoldChange', 'pvalue', 'stat']])

# Step 5: Build the neural network model
model = Sequential()
model.add(Dense(128, input_dim=X_train.shape[1], activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(1, activation='sigmoid'))

# Step 6: Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Step 7: Early stopping to avoid overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Step 8: Fit the model
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, callbacks=[early_stopping], verbose=0)

# Step 9: Predict on the test set
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int)

# Step 10: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

# Step 11: Generate Volcano Plot
plt.figure(figsize=(10, 6))
sns.scatterplot(data=raw_data, x='log2FoldChange', y=-np.log10(raw_data['pvalue']),
                 hue='Label', palette={1: 'red', 0: 'blue'}, alpha=0.6)

plt.axhline(y=-np.log10(0.05), color='green', linestyle='--')  # Significance threshold
plt.axvline(x=1, color='orange', linestyle='--')  # Threshold for upregulated
plt.axvline(x=-1, color='orange', linestyle='--')  # Threshold for downregulated

plt.title('Volcano Plot of Gene Expression')
plt.xlabel('Log2 Fold Change')
plt.ylabel('-Log10 P-value')
plt.legend(title='Gene Regulation', labels=['Downregulated', 'Upregulated'])
plt.show()
