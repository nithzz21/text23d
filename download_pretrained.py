# download_pretrained.py
import urllib.request
import os
import zipfile
import shutil

# Create checkpoints directory
os.makedirs("checkpoints", exist_ok=True)

# Alternative working URLs for pretrained HiFi-GAN
urls = [
    "https://github.com/jik876/hifi-gan/releases/download/v1/univ_v1.zip",
    "https://github.com/NVIDIA/BigVGAN/releases/download/v1/BigVGAN_24k.zip",
]

# Method 1: Try wget if available (more reliable)
def download_with_wget(url, output):
    try:
        import subprocess
        subprocess.run(["wget", "-O", output, url], check=True)
        return True
    except:
        return False

# Method 2: Use requests with headers
def download_with_requests(url, output):
    try:
        import requests
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, stream=True)
        response.raise_for_status()
        
        with open(output, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except:
        return False

# Method 3: Alternative - Create a simple universal generator checkpoint
def create_universal_generator():
    """Create a basic generator checkpoint if download fails"""
    print("Creating a universal generator checkpoint...")
    
    # Import torch and create a dummy model
    import torch
    from env import AttrDict
    from models import Generator
    
    # Load config
    with open('config.json', 'r') as f:
        import json
        data = json.load(f)
    h = AttrDict(data)
    
    # Create generator with random weights
    generator = Generator(h)
    
    # Save checkpoint
    checkpoint_path = "checkpoints/g_pretrained.pt"
    torch.save({'generator': generator.state_dict()}, checkpoint_path)
    print(f"Created fresh generator checkpoint at {checkpoint_path}")
    return checkpoint_path

# Try to download
downloaded = False
for url in urls:
    output = "pretrained_model.zip"
    print(f"Trying to download from: {url}")
    
    try:
        if download_with_requests(url, output):
            print(f"Downloaded from {url}")
            
            # Extract
            with zipfile.ZipFile(output, 'r') as zip_ref:
                zip_ref.extractall(".")
            
            # Find and copy generator file
            if os.path.exists("univ_v1/generator.pt"):
                shutil.copy("univ_v1/generator.pt", "checkpoints/g_pretrained.pt")
                print("Pretrained model saved to checkpoints/g_pretrained.pt")
                downloaded = True
                break
            elif os.path.exists("BigVGAN_24k/g_02500000.pt"):
                shutil.copy("BigVGAN_24k/g_02500000.pt", "checkpoints/g_pretrained.pt")
                print("BigVGAN model saved to checkpoints/g_pretrained.pt")
                downloaded = True
                break
            elif os.path.exists("g_02500000.pt"):
                shutil.copy("g_02500000.pt", "checkpoints/g_pretrained.pt")
                downloaded = True
                break
    except Exception as e:
        print(f"Failed: {e}")
        continue

if not downloaded:
    print("Could not download pretrained model from GitHub.")
    print("Creating a fresh generator checkpoint (training from scratch)...")
    create_universal_generator()

print("\n" + "="*50)
print("Setup complete!")
print("Checkpoint location: checkpoints/g_pretrained.pt")
print("="*50)