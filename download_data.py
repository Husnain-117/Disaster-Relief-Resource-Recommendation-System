"""
Download dataset from Google Drive
"""
import gdown
import os

# Google Drive file ID from the link
file_id = "1JBct-5r-Z7IvVs7zza8wVnBXYOdF6CwP"
url = f"https://drive.google.com/uc?id={file_id}"

# Output path
output_path = "data/raw/disaster_data.csv"

# Create directory if not exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Download the file
print(f"📥 Downloading dataset from Google Drive...")
print(f"URL: {url}")
print(f"Saving to: {output_path}")

gdown.download(url, output_path, quiet=False)

print(f"✅ Download complete! File saved at: {output_path}")
