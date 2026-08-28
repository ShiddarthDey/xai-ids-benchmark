import os
import urllib.request

def download_file(url, dest_path):
    if os.path.exists(dest_path):
        print(f"Already present, skipping: {dest_path}")
        return
    print(f"Downloading {url} to {dest_path}...")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    for attempt in range(1, 4):
        try:
            urllib.request.urlretrieve(url, dest_path)
            print("Download complete.")
            return
        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
            if attempt == 3:
                raise

def main():
    base_url = "https://raw.githubusercontent.com/HoaNP/NSL-KDD-DataSet/master/"
    train_file = "KDDTrain+.txt"
    test_file = "KDDTest+.txt"
    
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_dir, "data")
    
    download_file(base_url + train_file, os.path.join(data_dir, train_file))
    download_file(base_url + test_file, os.path.join(data_dir, test_file))
    print("NSL-KDD dataset downloaded successfully!")

if __name__ == "__main__":
    main()
