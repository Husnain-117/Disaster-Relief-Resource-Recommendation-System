"""
Download dataset from Google Drive using requests
"""
import requests
import os

# Direct download link (converted from the sharing link)
file_id = "1JBct-5r-Z7IvVs7zza8wVnBXYOdF6CwP"
download_url = f"https://drive.google.com/uc?export=download&id={file_id}"

# Output path
output_path = "data/raw/disaster_data.csv"

# Create directory if not exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

print(f"📥 Downloading dataset from Google Drive...")
print(f"File ID: {file_id}")
print(f"Saving to: {output_path}")
print("⏳ Please wait...\n")

try:
    # Create a session
    session = requests.Session()
    
    # First request
    response = session.get(download_url, stream=True)
    
    # Check if we need to handle the confirmation token for large files
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            params = {'id': file_id, 'export': 'download', 'confirm': value}
            response = session.get("https://drive.google.com/uc", params=params, stream=True)
    
    # Save the file
    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    
    file_size = os.path.getsize(output_path)
    print(f"✅ Download complete!")
    print(f"📁 File size: {file_size / 1024:.2f} KB ({file_size:,} bytes)")
    print(f"📂 Location: {os.path.abspath(output_path)}")
    
except Exception as e:
    print(f"❌ Error downloading file: {e}")
    print("\n💡 Alternative: Please manually download the file from:")
    print("   https://drive.google.com/file/d/1JBct-5r-Z7IvVs7zza8wVnBXYOdF6CwP/view?usp=sharing")
    print(f"   And save it to: {os.path.abspath(output_path)}")
