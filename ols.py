import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import  confusion_matrix, accuracy_score, classification_report

# -------------------------------------------------------------------
# Load Satellite Image
# -------------------------------------------------------------------
tif_path = "mumbai_2023_Q2.tif"  # replace with your GeoTIFF
with rasterio.open(tif_path) as src:
    img = src.read()  # (bands, rows, cols)
    rows, cols = src.height, src.width
    nodata = src.nodata

bands, r, c = img.shape
print(f"✅ Image loaded: {bands} bands, {rows}x{cols} pixels")
print(f"📌 NoData value: {nodata}")

# -------------------------------------------------------------------
# Prepare Data
# -------------------------------------------------------------------
data = img.reshape(bands, -1).T  # (n_pixels, n_bands)

# Remove NoData & NaN
valid_mask = ~np.any(np.isnan(data), axis=1)
if nodata is not None:
    valid_mask &= ~np.any(data == nodata, axis=1)

valid_data = data[valid_mask]
print(f"Remaining valid pixels: {valid_data.shape[0]}")

# -------------------------------------------------------------------
# LST band & Labels
# -------------------------------------------------------------------
LST_BAND_INDEX = 0  # Adjust if needed
lst = valid_data[:, LST_BAND_INDEX]

threshold = np.percentile(lst, 60)  # top 40% hottest pixels = UHI
labels = (lst > threshold).astype(int)  # 1=UHI, 0=Non-UHI

# Features = all other bands
X = np.delete(valid_data, LST_BAND_INDEX, axis=1)
y = labels

# -------------------------------------------------------------------
# Train/Test Split
# -------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------------------------------------------------------
# Train OLS (Linear Regression)
# -------------------------------------------------------------------
ols = LinearRegression()
ols.fit(X_train, y_train)

# -------------------------------------------------------------------
# Evaluate Regression
# -------------------------------------------------------------------
y_pred_reg = ols.predict(X_test)

# -------------------------------------------------------------------
# Evaluate Classification (binary UHI)
# -------------------------------------------------------------------
y_pred_class = (y_pred_reg > 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred_class)
acc = accuracy_score(y_test, y_pred_class)
report = classification_report(y_test, y_pred_class, target_names=["Non-UHI", "UHI"])

print("\n--- OLS Classification Metrics ---")
print("Confusion Matrix:\n", cm)
print(f"\nAccuracy: {acc:.3f}")
print("\nClassification Report:\n", report)

# -------------------------------------------------------------------
# Predict for all valid pixels
# -------------------------------------------------------------------
full_pred_reg = ols.predict(X)
full_pred_class = (full_pred_reg > 0.5).astype(int)

# Rebuild into raster grid
pred_map = np.full((r * c), np.nan)
pred_map[valid_mask] = full_pred_class
pred_map = pred_map.reshape((rows, cols))

# -------------------------------------------------------------------
# Plot / Save UHI Map
plt.figure(figsize=(8, 10))
custom_cmap = ListedColormap(['blue', 'red'])

plt.imshow(pred_map, cmap=custom_cmap, interpolation="nearest")

cbar = plt.colorbar(ticks=[0, 1])
cbar.set_ticklabels(['0: Non-UHI (Blue)', '1: UHI (Red)'])
plt.title("Predicted UHI Map (OLS)")
plt.axis("off")
plt.show() 