import rasterio
import numpy as np
import matplotlib.pyplot as plt

# --- 1. File Path and Constants ---
tif_path = "delhinew_uhi.tif"
output_path = "delhi_indices_final.tif"

# --- Constants for Landsat Collection 2 from GEE ---
# For Surface Reflectance (SR) bands
SR_SCALE = 0.0000275
SR_OFFSET = -0.2
# For Surface Temperature (ST) band
ST_SCALE = 0.00341802
ST_OFFSET = 149.0

# --- 2. Open the GeoTIFF and Read the Correct Bands ---
with rasterio.open(tif_path) as dataset:
    # --- ROBUSTNESS CHECK ---
    # Check if the file has the required number of bands
    if dataset.count < 4:
        print(f"Error: Input file '{tif_path}' has only {dataset.count} bands.")
        print("Please export a new GeoTIFF with Red, NIR, SWIR, and LST bands.")
        exit() # Stop the script if bands are missing

    print(f"File loaded. Reading bands...")
    
    # ASSUMPTION: The new GeoTIFF has bands in the following order:
    # Band 1 = Red (SR_B4)
    # Band 2 = NIR (SR_B5)
    # Band 3 = SWIR (SR_B6)
    # Band 4 = Surface Temp (ST_B10)
    red_dn = dataset.read(1).astype('float32')
    nir_dn = dataset.read(2).astype('float32')
    swir_dn = dataset.read(3).astype('float32')
    st_dn = dataset.read(4).astype('float32')
    
    profile = dataset.profile
    
# --- 3. Apply Scaling Factors ---
print("Applying scaling factors to convert data to scientific units...")
# Apply scaling to get surface reflectance (unitless, 0-1)
red = red_dn * SR_SCALE + SR_OFFSET
nir = nir_dn * SR_SCALE + SR_OFFSET
swir = swir_dn * SR_SCALE + SR_OFFSET

# Apply scaling to get LST in Kelvin
lst_kelvin = st_dn * ST_SCALE + ST_OFFSET

# Handle no-data: In GEE exports, the raw DN for no-data is often 0.
# After scaling, this becomes the offset value.
nodata_mask = (st_dn == 0)

# --- 4. Calculate Indices and Final LST ---
print("Calculating NDVI, NDBI, and LST in Celsius...")
# Suppress warnings for division by zero, which we handle with 'where'
with np.errstate(divide='ignore', invalid='ignore'):
    # Calculate NDVI and NDBI from the scaled reflectance values
    ndvi = np.divide(nir - red, nir + red, where=(nir + red) != 0)
    ndbi = np.divide(swir - nir, swir + nir, where=(swir + nir) != 0)

# Convert LST from Kelvin to Celsius
lst_celsius = lst_kelvin - 273.15

# Apply the no-data mask to all final products
nodata_value = -9999
ndvi[nodata_mask] = nodata_value
ndbi[nodata_mask] = nodata_value
lst_celsius[nodata_mask] = nodata_value

# --- 5. Save the Results to a New GeoTIFF ---
print(f"Saving final, corrected indices to {output_path}...")
profile.update(count=3, dtype='float32', nodata=nodata_value)

with rasterio.open(output_path, 'w', **profile) as dst:
    dst.write(ndvi, 1)
    dst.set_band_description(1, 'NDVI')
    dst.write(ndbi, 2)
    dst.set_band_description(2, 'NDBI')
    dst.write(lst_celsius, 3)
    dst.set_band_description(3, 'LST_Celsius')

print("\nStep 1 is now successfully complete!")
print(f"A new file '{output_path}' was created with correct values.")

# --- 6. Visualize to Confirm ---
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
# Use a mask to avoid plotting the nodata value in the visualization
plt.imshow(np.ma.masked_equal(ndvi, nodata_value), cmap='RdYlGn', vmin=-1, vmax=1)
plt.title('NDVI')
plt.colorbar(label='NDVI Value')

plt.subplot(1, 3, 2)
plt.imshow(np.ma.masked_equal(ndbi, nodata_value), cmap='coolwarm', vmin=-1, vmax=1)
plt.title('NDBI')
plt.colorbar(label='NDBI Value')

plt.subplot(1, 3, 3)
plt.imshow(np.ma.masked_equal(lst_celsius, nodata_value), cmap='hot')
plt.title('Final LST (°C)')
plt.colorbar(label='Temperature (°C)')

plt.tight_layout()
plt.show()