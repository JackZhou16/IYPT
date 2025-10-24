import cv2
import numpy as np
from moviepy.editor import VideoFileClip

video_path = '/Users/jack/Downloads/Untitled.mp4'
clip = VideoFileClip(video_path)

# 获取音频帧率
audio_fps = 44100  # 通常可用 44100
audio = clip.audio

# 修复：用 list 包裹 iter_chunks
chunks = list(audio.iter_chunks(fps=audio_fps, quantize=True, nbytes=2, chunksize=4096))
audio_array = np.vstack(chunks)
y = audio_array.mean(axis=1)  # 单通道

# 后续用 librosa 分析碰撞声即可
import librosa
sr = audio_fps
frame_length = 2048
hop_length = 512
energy = np.array([
    sum(abs(y[i:i+frame_length]**2))
    for i in range(0, len(y), hop_length)
])
threshold = np.mean(energy) + 2 * np.std(energy)
collision_indices = np.where(energy > threshold)[0]
collision_times = collision_indices * hop_length / sr

# 视频帧率
cap = cv2.VideoCapture(video_path)
video_fps = cap.get(cv2.CAP_PROP_FPS)
collision_frames = [int(t * video_fps) for t in collision_times]
print("球碰撞发生时的帧号:", collision_frames)