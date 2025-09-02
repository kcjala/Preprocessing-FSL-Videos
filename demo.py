from preprocess_video import PreprocessConfig, preprocess_video, save_first_frame_preview, zip_output_dir

sample_path = r"C:\Preprocess code\input_videos\sunday.mp4"
out_dir = "outputs/video_001"

# for 
preview = save_first_frame_preview(sample_path, "first_frame.png")
print("First frame preview saved:", preview)

cfg = PreprocessConfig(
    input_video=sample_path,
    out_dir=out_dir,
    crop_box=(400, 200, 220, 160),  # <-- adjust based on preview.png
    template_image=None,
    normalize_lighting=False,
    max_frames=None,  # process full video
    export_png=False  # for frames when needed
)

meta = preprocess_video(cfg)
print("Metadata:", meta)

zip_output_dir(out_dir, out_dir + ".zip")
