from preprocess_video import (
    PreprocessConfig,
    preprocess_video,
    save_first_frame_preview,
    zip_output_dir,
)

sample_path = r"C:\Preprocess\input_videos\bagong_taon.mp4"
out_dir = "outputs/video_yolo"


preview = save_first_frame_preview(sample_path, "first_frame.png")
print("First frame preview saved:", preview)


cfg = PreprocessConfig(
    input_video=sample_path,
    out_dir=out_dir,
    use_yolo=True,               
    yolo_model="yolov8n.pt",     
    yolo_conf=0.5,
    normalize_lighting=False,    # set True if you want CLAHE lighting normalization
    max_frames=200,              # limit frames for testing
    export_png=False,            
    export_video=True,          
    video_name="processed.mp4",  
)

meta = preprocess_video(cfg)
print("Metadata saved:")
print(meta)

zip_output_dir(out_dir, out_dir + ".zip")
print(f"Zipped results to {out_dir}.zip")
