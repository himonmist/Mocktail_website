#!/usr/bin/env python3
"""Pour proof check: 192x108 greyscale mean-absolute-difference between frames.

usage: check_pour.py p1.mp4 p2.mp4 ...      (checks each clip and each seam)
       check_pour.py --seams pour.mp4 SEG0,SEG1,...  (checks a joined file at the cuts)
"""
import sys, subprocess
import numpy as np

def frames(path):
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', path, '-vf', 'scale=192:108,format=gray',
                          '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 108, 192).astype(np.float32)

def mad(a, b): return float(np.abs(a - b).mean())

def check_clip(name, f, allow_spike=False):
    d = np.array([mad(f[i], f[i + 1]) for i in range(len(f) - 1)])
    wall = np.array([np.abs(f[i][:, :58] - f[0][:, :58]).mean() for i in range(len(f))])
    last5 = d[-5:]
    ok = (d.max() <= 2.5 or allow_spike) and wall.max() < 15 and last5.max() < 0.35
    print(f'{name}: frames={len(f)} max_step={d.max():.3f} (frame {d.argmax()}) wall_drift={wall.max():.3f} '
          f'last5_max={last5.max():.4f} -> {"PASS" if ok else "FAIL"}')
    return ok

if __name__ == '__main__':
    if sys.argv[1] == '--seams':
        f = frames(sys.argv[2])
        seg = [float(x) for x in sys.argv[3].split(',')]
        allok = True
        for s in seg[1:-1]:
            i = int(round(s * 24))
            v = mad(f[i - 1], f[i])
            allok &= v < 1.2
            print(f'seam at {s:.4f}s (frame {i}): {v:.4f} {"PASS" if v < 1.2 else "FAIL"}')
        sys.exit(0 if allok else 1)
    clips = sys.argv[1:]
    prev = None; allok = True
    for k, p in enumerate(clips, 1):
        f = frames(p)
        allok &= check_clip(p.split('/')[-1], f, allow_spike=(k == 7))
        if prev is not None:
            v = mad(prev[-1], f[0])
            print(f'  seam p{k-1} last -> p{k} first: {v:.4f} {"PASS" if v < 1.2 else "FAIL"}')
            allok &= v < 1.2
        prev = f
    sys.exit(0 if allok else 1)
