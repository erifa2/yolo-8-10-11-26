import os
import time
import pandas as pd
from ultralytics import YOLO
import matplotlib.pyplot as plt

def run_yolo_comparison():
    # Model versions to compare
    model_versions = {
        "YOLOv8": "yolov8n.pt",
        "YOLOv10": "yolov10n.pt",
        "YOLOv11": "yolo11n.pt",
        "YOLOv26": "yolo26n.pt"
    }
    
    results_list = []
    
    # Create results directory
    if not os.path.exists("comparison_results"):
        os.makedirs("comparison_results")

    # Dataset: Use coco128 (simple but has 128 images, enough for 20 images inference)
    dataset = "coco128.yaml"
    
    print("\n" + "="*50)
    print("STARTING YOLO VERSION COMPARISON (20 IMAGES)")
    print("="*50)

    for name, model_path in model_versions.items():
        print(f"\n>>> Processing {name} ({model_path})...")
        
        # Load Model
        model = YOLO(model_path)
        
        # 1. Training (Briefly for demonstration)
        # Using coco128, training for 1 epoch is still fast
        print(f"[{name}] Training for 1 epoch on coco128...")
        start_train = time.time()
        train_results = model.train(data=dataset, epochs=1, imgsz=640, verbose=False)
        train_time = time.time() - start_train
        
        # 2. Validation (mAP)
        print(f"[{name}] Running validation...")
        val_metrics = model.val(data=dataset, verbose=False)
        mAP50 = val_metrics.results_dict['metrics/mAP50(B)']
        mAP50_95 = val_metrics.results_dict['metrics/mAP50-95(B)']
        
        # 3. Inference on 20 UNIQUE images
        # We'll take the first 20 images from the coco128 validation set (which is the same as train for coco128)
        # We'll use a local folder of images from the dataset
        # coco128 downloads to datasets/coco128/images/train
        data_info = model.trainer.data if hasattr(model, 'trainer') and model.trainer else {}
        # Path to images: coco128 usually downloads to a sibling 'datasets' folder or current dir
        # Based on current environment, it seems to be in '../yolo code/datasets/coco128/images/train2017'
        img_dir = os.path.abspath(os.path.join(os.getcwd(), "..", "yolo code", "datasets", "coco128", "images", "train2017"))
        
        if not os.path.exists(img_dir):
            # Fallback if the path above is wrong
            img_dir = os.path.abspath(os.path.join(os.getcwd(), "datasets", "coco128", "images", "train2017"))

        print(f"[{name}] Running inference on 20 unique images from {img_dir}...")
        
        if os.path.exists(img_dir):
            all_images = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            inference_set = all_images[:20] if len(all_images) >= 20 else all_images
        else:
            print(f"Warning: {img_dir} not found. Using sample URL.")
            inference_set = ["https://ultralytics.com/images/bus.jpg"] * 20

        start_inf = time.time()
        # Run inference on the 20 images
        model.predict(source=inference_set, save=True, project="comparison_results", name=name, exist_ok=True, verbose=False)
        inf_time = (time.time() - start_inf) / len(inference_set) # Average per image
        
        # Collect results
        results_list.append({
            "Model": name,
            "Train Time (s)": round(train_time, 2),
            "Inference Time (ms)": round(inf_time * 1000, 2),
            "mAP50": round(mAP50, 4),
            "mAP50-95": round(mAP50_95, 4),
            "Params (M)": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
        })

    # Save Results to CSV
    df = pd.DataFrame(results_list)
    df.to_csv("comparison_results/yolo_metrics.csv", index=False)
    
    print("\n" + "="*50)
    print("COMPARISON SUMMARY")
    print("="*50)
    print(df.to_string(index=False))
    
    # Generate Comparison Plot
    plt.figure(figsize=(10, 6))
    plt.bar(df["Model"], df["mAP50"], color=['blue', 'green', 'orange', 'red'])
    plt.title("Comparison of mAP50 across YOLO Versions")
    plt.ylabel("mAP50")
    plt.savefig("comparison_results/map_comparison.png")
    
    print(f"\nResults saved in 'comparison_results/' directory.")

if __name__ == "__main__":
    run_yolo_comparison()
