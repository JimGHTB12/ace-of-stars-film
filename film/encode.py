"""Master: raw RGB frames + wav -> film.mp4 (1920x1080, 24fps, H.264 High, AAC)."""
import subprocess, sys, os, glob
frames_dir, wav, out = sys.argv[1], sys.argv[2], sys.argv[3]
files = sorted(glob.glob(os.path.join(frames_dir, '*.rgb')))
print(len(files), 'frames')
cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', '24', '-i', '-',
       '-i', wav, '-map', '0:v:0', '-map', '1:a:0',
       '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-tune', 'animation', '-pix_fmt', 'yuv420p', '-profile:v', 'high',
       '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
       '-c:a', 'aac', '-b:a', '320k', '-ar', '48000', '-shortest', '-movflags', '+faststart', out]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for f in files:
    with open(f, 'rb') as fh:
        p.stdin.write(fh.read())
p.stdin.close(); p.wait()
print('exit', p.returncode)
