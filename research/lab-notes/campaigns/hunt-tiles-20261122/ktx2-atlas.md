# KTX2 for one atlas (hunt tiles plan, step 3)

**Measured 2026-11-22 on gsv (encode) and studio (Chrome on Metal, decode and GPU).** Input: the flat world's picture atlas: `world-monet-v1-leaf16-flat` faces, 5,888 × 5,760 px, 11.7 MB WebP. Encoder: basisu 2.50 with mipmaps. Files: `gsv:/data2/hunt-lab/cluster/work/tiles/ktx/`. Side-by-side crop: `gsv:/data2/hunt-lab/cluster/shots/tiles/ktx-compare-crop.png`.

| variant | file | PSNR vs source | encode (gsv, 1 thread) | GPU memory with mips |
| --- | ---: | ---: | ---: | ---: |
| WebP (today), decoded to RGBA | 11.7 MB | (source) | | about 180 MB |
| ETC1S q 128 | 6.2 MB | 23.2 dB | 24 s | about 23 MB (ETC2 RGB, 0.5 B/px) |
| **ETC1S q 255** | **8.6 MB** | **25.4 dB** | | **about 23 MB** |
| UASTC | 42 MB | 36.9 dB | 60 s | about 45 MB (ASTC/BC7, 1 B/px) |
| UASTC + RDO 4 | 39 MB | 32.8 dB | | about 45 MB |

How the GPU numbers were obtained:

- **ETC1S:** on studio `KTX2Loader` transcodes it to ETC2 RGB (GL format 37492, half a byte per pixel).
- **WebP:** the GPU figure is computed from its size: width × height × 4 B × 4/3 for the mips.
- **In the page:** the page's `tilesStats.gpuBytes` reported tile textures at 36.7 MB after all mid pages of the web tier were in. That covers the 7,360 × 7,200 mid atlas plus the far atlas.

Transcode time in the page on studio: median 25 ms per mid page (8 pages of about 1.7 MB each).

## Decision

- **ETC1S q 255 for everything that is downloaded** (web and mobile tiers, and near strips everywhere). It is 26% smaller than today's WebP and about 8× smaller on the GPU. The cost is visible blockiness at 1:1 on fine detail, as in the crop. At the sizes the pictures are drawn in flight (32 to 64 px cells) the difference is hard to see.
- **UASTC for the desktop bundle's mid atlas.** It is local, so file size matters less than quality (+11.5 dB).

Not measured: decode time and GPU memory on a phone. The mobile tier uses the same ETC1S files. On Android the loader should pick ETC2 or ASTC, and on iOS ASTC (from the loader's format table, not measured).
