import subprocess
import imageio_ffmpeg

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

input_file = r"outputs\traffic_tracking_annotated.mp4"
output_file = r"outputs\traffic_tracking_web.mp4"

subprocess.run([
    ffmpeg,
    "-y",
    "-i", input_file,
    "-c:v", "libx264",
    "-preset", "veryfast",
    "-crf", "23",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-an",
    output_file
], check=True)

print("Video conversion completed successfully.")
print("Output:", output_file)