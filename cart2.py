import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# -------------------------------------------------------------------
# Load Satellite Image
# -------------------------------------------------------------------
tif_path = "mumbai_2023_Q2.tif"  # replace with your GeoTIFF
with rasterio.open(tif_path) as src:
    img = src.read()  # shape = (bands, rows, cols)
    rows, cols = src.height, src.width
    nodata = src.nodata

# -------------------------------------------------------------------
# Prepare Data
# -------------------------------------------------------------------
bands, r, c = img.shape
data = img.reshape(bands, -1).T  # shape: (n_pixels, n_bands)

# Remove NoData
mask = np.any(data == nodata, axis=1) if nodata else np.any(np.isnan(data), axis=1)
valid_data = data[~mask]

# Define Labels (UHI vs Non-UHI)
lst = valid_data[:, 0]   # assume Band 1 = LST
threshold = np.percentile(lst, 60)  # top 40% hottest pixels = UHI
 # simple threshold
labels = (lst > threshold).astype(int)  # 1 = UHI, 0 = Non-UHI

# -------------------------------------------------------------------
# Train/Test Split
# -------------------------------------------------------------------
X = valid_data[:, 1:]  # features = remaining bands
y = labels
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------------------------------------------------------
# Train CART Classifier
# -------------------------------------------------------------------
cart = DecisionTreeClassifier(max_depth=10, random_state=42)
cart.fit(X_train, y_train)

# -------------------------------------------------------------------
# Evaluate Performance
# -------------------------------------------------------------------
y_pred = cart.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["Non-UHI", "UHI"])

print("Confusion Matrix (CART):\n", cm)
print("\nAccuracy (CART):", acc)
print("\nClassification Report (CART):\n", report)

# -------------------------------------------------------------------
# Predict for All Pixels
# -------------------------------------------------------------------
predicted_labels = cart.predict(valid_data[:, 1:])

# Rebuild into raster grid
pred_map = np.full((r * c), np.nan)
pred_map[~mask] = predicted_labels
pred_map = pred_map.reshape((rows, cols))

# -------------------------------------------------------------------
# Plot UHI Map
# -------------------------------------------------------------------
plt.figure(figsize=(8, 10))

custom_cmap = ListedColormap(['black', 'white'])

plt.imshow(pred_map, cmap=custom_cmap, interpolation="nearest")

cbar = plt.colorbar(ticks=[0, 1])
cbar.set_ticklabels(['0: Non-UHI (Black)', '1: UHI (White)'])
plt.title("Predicted UHI Map (CART Classifier)")
plt.axis("off")
plt.show()
