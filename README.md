# OMBRA — Compose your sunset

A one-page mocktail atelier. The visitor builds a layered drink one pour at a time: ice, raspberry syrup, mango purée, blood orange, tonic, a butterfly-pea float, then mint and an orange wheel. All seven pours are one locked-off shot, so the glass never jumps.

Open `index.html` through any static server, for example `python3 -m http.server`, then visit http://localhost:8000.

The header links (The bar, Menu, Visit, Journal) and the BAG pill open a side panel; on phones the MENU button opens it as a bottom sheet. Placed orders collect in the bag.

## Files

- `index.html`: the whole site, with inline CSS and vanilla JS.
- `media/pour.mp4`: the seven pours joined into one clip (1080p, 24 fps, a keyframe every 12 frames). `SEG = [0,5,10,15,20,25,30,35]`.
- `media/first.jpg`: frame 0, the empty glass. Shown while the video loads.
- `tools/render_pours.py`: builds the scene and renders `p1.mp4`…`p7.mp4`. Each clip after the first starts on the previous clip's last frame, the way an extend chain would.
- `tools/check_pour.py`: the pour proof check (192×108 greyscale frame differences, wall drift, still ending, seams).
- `tools/check_site.js`: Playwright click-through at 1440×900 and 1920×1080, plus real phone emulation (iPhone 13, Pixel 7). It also checks that the phone layout isn't zoomed out, and that the header panels and the bag work.

## Rebuild the media

```
python3 tools/render_pours.py /tmp/pours
python3 tools/check_pour.py /tmp/pours/p{1..7}.mp4
# join (drops the repeated first frame of pours 2–7), as in the build notes:
ffmpeg -i p1.mp4 … -i p7.mp4 -filter_complex "…concat=n=7…" -c:v libx264 -preset veryslow -crf 25 -g 12 -keyint_min 12 -an -movflags +faststart media/pour.mp4
python3 tools/check_pour.py --seams media/pour.mp4 0,5,10,15,20,25,30,35
```

## Photo credits

Both source photos come from Unsplash, under the Unsplash License (free for commercial use):

- Empty glass on white: https://unsplash.com/photos/f14ea7bb0dfb (`tools/src/glass.jpg`)
- Palm-frond shadows on a wall: https://unsplash.com/photos/a36cb3ab0699 (`tools/src/palm.jpg`)

The renderer keys the glass out of its photo, sets it on a peach plaster wall that carries the palm shadows, and draws the coaster, ice, liquids, bubbles and garnish itself.
