#Penarik data ke drive agar jika runtime terputus tetap aman
import os
import glob
from google.colab import drive
from roboflow import Roboflow

# 1. Sambungkan ke Google Drive
drive.mount('/content/drive')

# Buat folder khusus untuk proyek ini di Drive
DRIVE_DIR = "/content/drive/MyDrive/Proyek_YOLO_Sawit"
os.makedirs(DRIVE_DIR, exist_ok=True)
%cd {DRIVE_DIR}

# 2. Instalasi Darknet di Google Drive (Hanya dieksekusi jika belum ada)
if not os.path.exists("darknet"):
    print("\n[INFO] Kloning dan kompilasi Darknet di Google Drive...")
    !git clone https://github.com/AlexeyAB/darknet.git
    %cd darknet
    !sed -i 's/OPENCV=0/OPENCV=1/' Makefile
    !sed -i 's/GPU=0/GPU=1/' Makefile
    !sed -i 's/CUDNN=0/CUDNN=1/' Makefile
    !sed -i 's/CUDNN_HALF=0/CUDNN_HALF=1/' Makefile
    !make
    !wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.conv.29
    %cd {DRIVE_DIR}
else:
    print("\n[INFO] Folder Darknet sudah aman di Google Drive.")

# 3. Unduh Dataset Asli via Roboflow API (Tanpa dummy data)
dataset_loc = os.path.join(DRIVE_DIR, "palm-ripeness-detection")
if not os.path.exists(dataset_loc):
    print("\n[INFO] Mengunduh dataset dari sumber asli ke Drive...")
    rf = Roboflow(api_key="WAHOJCgm0nSzWefZBk6Y")
    project = rf.workspace("tugas-akhir-pybma").project("palm-ripeness-detection")
    
    # Otomatis deteksi versi terbaru
    versi_terbaru = max([v.version for v in project.versions()])
    version = project.version(versi_terbaru)
    dataset = version.download("darknet")
    
    # Ubah nama folder hasil unduhan agar lebih rapi
    os.rename(dataset.location, dataset_loc)
else:
    print("\n[INFO] Dataset asli sudah aman di Google Drive.")

# 4. Lacak File Kelas & Lakukan Konfigurasi Otomatis
print("\n[INFO] Memindai dan merakit file konfigurasi...")
kemungkinan_nama_file = ["obj.names", "classes.txt", "_darknet.labels"]
obj_names_path = None

for root_dir, dirs, files in os.walk(dataset_loc):
    for nama_file in files:
        if nama_file in kemungkinan_nama_file:
            obj_names_path = os.path.join(root_dir, nama_file)
            break
    if obj_names_path:
        break

if obj_names_path is None:
    print("[ERROR] File daftar kelas gagal ditemukan di Drive.")
else:
    with open(obj_names_path, "r") as file:
        daftar_kelas = [line.strip() for line in file.readlines() if line.strip()]
    
    num_classes = len(daftar_kelas)
    num_filters = (num_classes + 5) * 3
    print(f" -> Ditemukan {num_classes} kelas: {daftar_kelas}")

    # Modifikasi file yolov4-tiny.cfg
    template_cfg = os.path.join(DRIVE_DIR, "darknet/cfg/yolov4-tiny.cfg")
    custom_cfg = os.path.join(DRIVE_DIR, "darknet/cfg/yolov4-tiny-custom.cfg")

    with open(template_cfg, 'r') as file:
        baris_cfg = file.read().split('\n')

    for i in range(len(baris_cfg)):
        if baris_cfg[i].startswith('batch='): baris_cfg[i] = "batch=64"
        elif baris_cfg[i].startswith('subdivisions='): baris_cfg[i] = "subdivisions=16"
            
        max_batches = max(6000, num_classes * 2000)
        if baris_cfg[i].startswith('max_batches='): baris_cfg[i] = f"max_batches={max_batches}"
        elif baris_cfg[i].startswith('steps='): baris_cfg[i] = f"steps={int(max_batches*0.8)},{int(max_batches*0.9)}"

        if baris_cfg[i].strip() == '[yolo]':
            for j in range(i, i+20):
                if baris_cfg[j].startswith('classes='):
                    baris_cfg[j] = f"classes={num_classes}"
                    break
            for j in range(i-1, i-20, -1):
                if baris_cfg[j].startswith('filters='):
                    baris_cfg[j] = f"filters={num_filters}"
                    break

    with open(custom_cfg, 'w') as file:
        file.write('\n'.join(baris_cfg))

    # Merakit jalur file dataset untuk Darknet (train.txt, valid.txt, obj.data)
    train_dir = os.path.join(dataset_loc, "train")
    valid_dir = os.path.join(dataset_loc, "valid")
    train_txt_path = os.path.join(dataset_loc, "train.txt")
    valid_txt_path = os.path.join(dataset_loc, "valid.txt")
    obj_data_path = os.path.join(dataset_loc, "obj.data")
    backup_dir = os.path.join(DRIVE_DIR, "darknet/backup") # Pastikan backup disimpan ke Drive

    if os.path.exists(train_dir):
        gambar_train = glob.glob(f"{train_dir}/*.jpg") + glob.glob(f"{train_dir}/*.png")
        with open(train_txt_path, "w") as f: f.write('\n'.join(gambar_train))
    
    if os.path.exists(valid_dir):
        gambar_valid = glob.glob(f"{valid_dir}/*.jpg") + glob.glob(f"{valid_dir}/*.png")
        with open(valid_txt_path, "w") as f: f.write('\n'.join(gambar_valid))

    with open(obj_data_path, "w") as f:
        f.write(f"classes = {num_classes}\n")
        f.write(f"train = {train_txt_path}\n")
        f.write(f"valid = {valid_txt_path}\n")
        f.write(f"names = {obj_names_path}\n")
        f.write(f"backup = {backup_dir}/\n") 

    print("\n[SUKSES] Seluruh file ekosistem model, dataset, dan konfigurasi sudah di-deploy secara permanen ke Google Drive!")
