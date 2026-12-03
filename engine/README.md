# aibox-engine

Perception engine of the ATIN AI Box — Orange Pi 5 (RK3588) build. It only "sees": decode (ffmpeg + MPP + RGA),
model scheduling on the NPU (RKNN, 3 cores), ByteTrack per (camera, class), crop/lowfps model hooks, and snapshots. Polygons,
rules and events belong to the runner (`docs/ARCHITECTURE.md` §1, §6). It is a child process of the runner and
talks JSON Lines over stdin/stdout (§5).

```
src/main.cpp            flags, stdin command loop, stdout writer (mutex), watchdog + stat threads
src/camera.{hpp,cpp}    ffmpeg RTSP copy -> NUT pipe -> decode (vdec.cpp; fallback: 2nd ffmpeg *_rkmpp + CPU RGB),
                        fps cap, frame pool, per-camera job FIFO (--queue-depth, drop oldest), restart/backoff
                        watchdog, camstate
src/vdec.cpp            in-process decode: libavcodec *_rkmpp -> DRM PRIME NV12 (dma-buf) -> RGA3 NV12->RGB24 +
                        scale straight into the frame pool (no CPU pass over the pixels). Needs the Rockchip
                        libavcodec-dev + librga-dev (CMake AIBOX_LIBAV); --no-inproc-decode = old pipeline
src/scheduler.{hpp,cpp} model registry, gather thread per detector (dynamic batching over B1/B2/B4/B8 graphs; past
                        --batch-wait-ms it keeps filling while the NPU is busy, up to --batch-wait-max-ms),
                        one NPU thread, post workers (decode -> ByteTrack -> "boxes"), crop/lowfps hooks
src/npu.{hpp,cpp}       RKNN wrapper (per graph one context per NPU core, outputs in the NOE dequant convention so
                        the pi6 decoders are unchanged); fake NPU with -DAIBOX_FAKE_NPU=ON
src/models/yolo_det.*   decoder for output format yolo11_normboxes_int8, N classes, per-camera class filter
src/models/face.*       face_det (yolov8_face_p1) + embedding (ArcFace): loaders, input LUT quantisation, decode,
                        quality, 5-point alignment
src/crop.{hpp,cpp}      crop pipeline: per-model queues, batching on the NPU thread (frames first), face -> embedding
src/cpu_model.{hpp,cpp} runtime cpu crop models: ONNX Runtime CPU session + one worker thread + bounded queue
                        (CMake finds libonnxruntime in /usr/share/cix/lib/onnxruntime; without it: "cpu runtime unavailable")
src/attr_gate.hpp       vehicle_attr once per car track (best box of a window, one retry, end-of-track fallback)
src/image.{hpp,cpp}     RGB resize / region copy / similarity warp, image files (libjpeg + EXIF, else ffmpeg PPM)
src/models/stub.*       ocr_ctc / classify / crop-stage yolo_det placeholders (file check only, never emit attr)
src/models/model.*      model command parsing (manifest entry, §2)
src/snapshot.*          snap command -> JPEG (libjpeg, or vendored stb_image_write)
src/bytetrack.hpp       ByteTrack, 1:1 port of ultralytics (unchanged from zone-guard)
third_party/            nlohmann/json 3.11.3, stb_image_write 1.16, ONNX Runtime 1.22.0 C/C++ API headers,
                        rknn/rknn_api.h (RKNN runtime 2.3.2)
tests/                  protocol_test.py, stress_test.py, face_test.cpp (unit), build_fake.sh;
                        on the box: rknn_attrs.cpp (tensor attributes), rknn_det_check.cpp (one frame through NpuNet),
                        plate_kpt_check.cpp (vehicle crops through plate_kpt -> warp -> plate_ocr + NPU core-ms),
                        plate_kpt_ab.sh (plate_det vs plate_kpt on one stream, same engine)
```

## Build

On the RK3588 box (`/usr/lib/librknnrt.so` 2.3.2; Ubuntu-Rockchip image with the rockchip multimedia PPA):

```bash
sudo apt install -y libjpeg-dev libavcodec-dev libavformat-dev libavutil-dev librga-dev pkg-config
cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build engine/build
# -> engine/build/aibox-engine
```

On x86 / WSL (fake NPU, software decode):

```bash
cmake -S engine -B engine/build-fake -DAIBOX_FAKE_NPU=ON && cmake --build engine/build-fake
# or without CMake:
bash engine/tests/build_fake.sh            # -> engine/build-fake/aibox-engine
python3 engine/tests/protocol_test.py      # protocol + behaviour test (needs ffmpeg with libx264/libx265)
python3 engine/tests/protocol_test.py --rtsp rtsp://127.0.0.1:58554/restream/c1   # + a live RTSP H.264 source
python3 engine/tests/stress_test.py        # 12 uncapped cameras, model reloads; --npu-ms 5 saturates the fake NPU
```

The fake NPU checks that model files exist, then returns the real `[B, 4+N, A]` int8 layout with three objects
moving on smooth deterministic paths (object k has class k % N; object 1 disappears 0.5 s every 5 s so "held" boxes
show up). `AIBOX_FAKE_NPU_MS_PER_FRAME` (default 0.3) sets its simulated inference time. Fake face_det: one face at
the top centre of every non-black crop (ArcFace-proportioned keypoints, u8 in / s8 out like the real graphs);
fake embedding: a fixed random projection of the quantised input (s16, or s8 for files named `*int8*`).
`build-fake/face_test` unit-checks alignment, quality, the input LUTs and the face decode.

## Running

```bash
MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 aibox-engine [flags]   # env as in zone-guard (stable RSS)
```

| Flag | Default | Meaning |
|---|---|---|
| `--snap WxH` | 1280x720 | bound of the decoded frame (= snapshot size, aspect kept, never upscaled) |
| `--post-threads N` | 4 | post workers (a camera always uses the same one: frame order) |
| `--conf F` | 0.10 | detector threshold fed to ByteTrack (min with the camera `conf`) |
| `--nms F` | 0.45 | class-aware NMS IoU |
| `--batch-wait-ms F` | 8 | wait to fill the largest batch graph |
| `--ema F` | 0.85 | bbox smoothing for output (1 = raw) |
| `--queue-depth N` | 2 | frames queued per camera before the oldest untaken one is dropped |
| `--hold-frames N` | 8 | keep a missed track at its Kalman prediction (`held:true`) up to this many frames: only a track already output live, and for at most as many frames as it was |
| `--min-hits N` | 3 | output a track only after it has existed N frames |
| `--track-merge LIST` | car,motorbike,bus,truck,bicycle | classes of one detector tracked by one tracker (`none` = one tracker per class), see `boxes` below |
| `--track-merge-iou F` | 0.6 | merged classes: detections of different classes overlapping this much are one object |
| `--dump-dets DIR` | off | append every detector's raw boxes per frame to `DIR/<cam>.jsonl` (input of `tests/track_replay.cpp`) |
| `--track-high/-low/-new/-match` | 0.3 / 0.1 / 0.5 / 0.8 | ByteTrack thresholds |
| `--track-buffer N` | 30 | frames a lost track survives |
| `--crop-interval S` | 0.25 | crop-stage models run at most once per track per S seconds (camera `crop_interval_s` overrides) |
| `--crop-batch-wait-ms F` | 30 | run a partial crop batch once its oldest crop waited this long |
| `--crop-queue N` | 64 | crops queued per crop model; beyond, the oldest is dropped (`crop_dropped`) |
| `--crop-npu-share F` | 0.3 | NPU share crop batches may always use (more while detectors leave the NPU idle) |
| `--crop-min-person-px N` | 48 | no face crop for person boxes lower than N decoded-frame pixels |
| `--face-conf F` / `--face-min-px N` | 0.5 / 20 | face score threshold / minimum face width (pixels) |
| `--stall S` / `--startup-grace S` | 4 / 15 | restart a camera with no frame for S s (first frame: grace; keep >= 8 s for RTSP: connect + first keyframe) |
| `--stat-interval S` | 10 | `stat` period |
| `--snap-dir DIR` | /dev/shm/aibox | snapshot directory (created) |
| `--jpeg-quality N` | 85 | snapshot JPEG quality |
| `--sw-decode` | off | software decoders `-c:v h264/hevc` instead of `*_v4l2m2m` (x86 tests) |

Exit: `{"cmd":"quit"}`, stdin EOF (runner gone), SIGINT/SIGTERM — all ffmpeg children are killed. An RKNN error
during inference exits with code 2 (the runner restarts the engine), as zone_engine did.

## Protocol (summary of ARCHITECTURE.md §5)

stdin, one JSON object per line:

```json
{"cmd":"model","id":"person_det","type":"yolo_det","stage":"frame","files":{"2":"/var/lib/aibox/models/a_b2.cix","8":"..."},"input":{"width":640,"height":384},"classes":["person"],"output":{"format":"yolo11_normboxes_int8"}}
{"cmd":"camera","id":"3","url":"rtsp://127.0.0.1:8554/cam_3","codec":"h264","width":1920,"height":1080,"fps":10,"models":["person_det"],"crop_models":["face_det","face_emb"],"lowfps_models":["fire_smoke"],"classes":{"person_det":["person"]},"conf":0.25}
{"cmd":"del","id":"3"}
{"cmd":"snap","id":"3","req":"ev-123"}
{"cmd":"embed","req":"emp-7-1","path":"/var/lib/aibox/storage/faces/7_1.jpg","model":"face_emb"}
{"cmd":"quit"}
```

- `model`: fields of a manifest entry (§2) with absolute `files` paths; also `fps` (lowfps), `crop_of`, `after`.
  Re-sending an identical, loaded model is a no-op; a changed one is loaded and swapped in (frames in flight finish
  on the old graphs); a failed one is retried on every re-send. Every `model` command is answered with `models`.
- `camera`: re-sending updates in place (models, classes, conf) and restarts decoding only if `url`, `codec`
  (`h264|hevc|h265`), `width`, `height` or **`fps`** changed (`fps` is part of the ffmpeg command). Defaults:
  `fps` 10 (0 = every frame), `conf` 0.25. `codec`, `width`, `height` may be omitted (runner's ffprobe failed):
  the engine then runs `ffprobe` itself (background thread, 10 s timeout, retried with the restart backoff and
  `camstate up:false` on failure) before the first decode; a missing codec defaults to `h264` if the probe
  cannot tell. `boxes.w/h` are the probed size.
- `embed`: embed an image file (employee face photos: JPEG via libjpeg with EXIF orientation, PNG/WebP/... via an
  ffmpeg child; downscaled to <= 1280 px) with an embedding model (`model` omitted = first loaded `embedding`
  model): largest face of the letterboxed image (face_det = the model's `after`, else the first face_det), aligned,
  embedded. Answered asynchronously by the crop thread. Errors: `no embedding model`, `unknown model`,
  `not an embedding model`, `model not loaded: ...`, `file not found: ...`, `no face detector`, `no_face`, image
  decode errors.
- `camera` also takes `crop_interval_s` (per-camera override of `--crop-interval`). `models`, `crop_models`, `lowfps_models` are merged; each model is
  scheduled by its own declared `stage`. Missing `classes` entry for a model = all its classes.
- `camera` also takes `plate_interval_s` (per-camera override of `--plate-interval`, >= 0.05).
- `{"cmd":"skip_crop","id":cam,"cls":"car","tracks":[ids]}`: no crop-stage model (face det / embedding, plate
  det / read, vehicle attributes) runs on these tracks of that class until they end; the list replaces the previous
  one of that class. `{"cmd":"crop_only","id":cam,"cls":"car","tracks":[ids] | null}`: while a list is set, crop
  models run only on these tracks (e.g. vehicles inside the plate rule's zone); `null` = every track (the default
  before anything is sent). Both apply to the next processed frame; `skip_crop` wins over `crop_only`; a track not
  in a `crop_only` list (e.g. new) gets no crop until the core lists it (one frame later). Both are kept per engine
  camera object, so a camera whose decode changed (url / codec / size / fps) starts with no lists: resend.
- Plates (`plate_det` or `plate_kpt` -> `plate_ocr`), per vehicle track: the first crop at once, then at most one per
  `plate_interval_s`; after `--plate-max-tries` crops or `--plate-max-reads` texts the track slows down to one crop
  per `--plate-backoff` s (safety net when the core never excludes a vehicle). Vehicle crop = the track's detection
  box of that frame + 5 % each side, none below `--plate-min-vehicle-px` on either side. Plate crop queues are
  ordered first crop of a vehicle > repeat without a text > vehicle already read, and a full queue drops the least
  urgent (stat `crop.plate_det.dropped_first` = first crops dropped).
- `plate_kpt` (pi5, RK3588) is a drop-in plate locator for the same chain: the pi5 ALPR's yolo11n-pose 320
  (`output.format` `yolo11_pose_kpt4`, 9 NCHW outputs = per stride 8/16/32 box 64 ch (unused), conf 1 ch, kpt 12 ch
  = 4 corners TL TR BR BL x (x, y, vis)). Same gate / queue / `crop_only` / `skip_crop` / `plate_interval_s` as
  `plate_det`; `plate_ocr` chains on it by id (`after`), so the pi5 manifest keeps the id `plate_det` with
  `type: plate_kpt`. Decode as `PlateReader::locate_kpt`: the best conf cell whose centre lies in the vehicle crop's
  x 0.15-0.85 / y 0.35-1.0 (>= 2 % off the border), conf >= `--plate-kpt-conf` 0.5, corners = (raw * 2 + grid) x
  stride, vis = sigmoid; the decoded plate centre must be in that ROI and the corners off the crop border
  (`--no-plate-kpt-roi`: neither check). Box = the corners' bounding box (>= 16 x 8 px). All 4 corners visible
  (>= `--plate-kpt-vis` 0.5): the quad is perspective-warped straight (bilinear, border replicate) to (longest
  top/bottom side) x (longest left/right side), at most 1024 x 384, and that image is what `plate_ocr` reads; else
  the box is cut as with `plate_det`. RK3588: 5.6 vs 10.3 core-ms per crop (2 contexts per core).
- Models may be declared before or after the cameras that use them. The runner declares every model of the
  config up front: each loaded detector keeps its graphs in NPU memory even if no camera uses it.

stdout:

```json
{"t":"boxes","cam":"3","ts":1760000000123,"w":1920,"h":1080,"objs":[{"x":0.1,"y":0.2,"w":0.05,"h":0.2,"cls":"person","conf":0.82,"track":17,"held":false}]}
{"t":"attr","cam":"3","track":17,"cls":"person","kind":"face_emb","ts":1760000000123,"model":"face_emb","det_model":"face_det","conf":0.91,"q":0.83,"box":{"x":0.41,"y":0.12,"w":0.03,"h":0.05},"vec":[0.0123,"...512 floats"]}
{"t":"attr","cam":"3","track":17,"cls":"person","kind":"face_det","ts":1760000000123,"model":"face_det","conf":0.91,"q":0.83,"box":{"x":0.41,"y":0.12,"w":0.03,"h":0.05}}
{"t":"embed","req":"emp-7-1","ok":true,"vec":[0.0123,"...512 floats"],"model":"face_emb","conf":0.88,"q":0.9,"box":{"x":0.3,"y":0.1,"w":0.3,"h":0.4}}
{"t":"embed","req":"emp-7-2","ok":false,"error":"no_face"}
{"t":"snap","req":"ev-123","cam":"3","path":"/dev/shm/aibox/ev-123.jpg","ok":true,"ts":1760000000100,"w":1280,"h":720}
{"t":"camstate","cam":"3","up":true,"restarts":0}
{"t":"models","loaded":["person_det"],"failed":{"vehicle_det":"file not found: /var/lib/aibox/models/x.cix"}}
{"t":"stat","decoded_fps":320.1,"processed_fps":318.0,"npu_busy":0.86,"frames_per_call":5.2,"e2e_p50_ms":37,"e2e_p95_ms":58,"cpu":0.57,"mem_avail_mb":1200,"cams":32,"up":32,"queue_dropped":0,"hook_runs":{"plate_ocr":120},"crop_runs_s":12.5,"crop_dropped":0,"crop_npu_busy":0.21,"crop":{"face_det":{"calls":300,"items":740,"out":220,"dropped":0,"queue":0},"face_emb":{"calls":160,"items":217,"out":217,"dropped":0,"queue":0}},"per_cam":{"3":{"proc":10,"dec":10}}}
{"t":"log","level":"warn","msg":"..."}
```

- `boxes`: one per processed frame (also empty), in frame order per camera. `ts` = wall-clock ms when the frame
  left the decoder; `w`/`h` = source size; coordinates normalised to the frame. `track` is unique per box (all
  cameras, models, classes; not reused after a restart). One ByteTrack per (camera, model, class), except that the
  `--track-merge` classes of a model (vehicles) share one: a vehicle the detector calls car on one frame and
  motorbike on the next (or both at once) keeps one track. `cls` never changes during a track: the class with the
  highest summed detection score when the track is first output. `held:true` = Kalman prediction of a briefly
  missed track (only of a track already output live, at most `--hold-frames` and at most as many frames as it was
  output live).
  A track is output once it reached the camera `conf` (then it stays until lost: display hysteresis; `conf` is
  its current score). Objects of lowfps models appear only on the frames where that model ran (~`fps` per second).
- `attr`: crop-model results; always carry `t`, `cam`, `track`, `cls` (the track's reported class)
  and `kind` (default: the model type). `face_emb`: L2-normalised `vec`, face `box` (normalised to the frame),
  `conf` (face score), `q` (quality 0..1), `ts` (the frame's `boxes.ts`), `model`, `det_model`, `jpg` (base64 JPEG of
  the head / person crop the face was found in, at most 480 px: the core's event image of the face that decided -
  the snapshot is taken up to ~2 s later). `plate`: `text`, `conf` (= `plate_conf` x `char_conf`), `good` (valid
  VN layout), `two_line`, `area` (plate px), `box` (plate, normalised), `ts` (the frame the vehicle crop was cut
  from), `model`, `det_model`; since P1 also `try` (1 = the track's first crop), `reads` (texts of the track so far,
  this one included), `vbox` (vehicle detection box of that frame, normalised) and `jpg` (base64 JPEG of the plate
  as read, +15 % / +30 % margin, original pixels; off with `--no-plate-jpg`); after `plate_kpt` with a warped
  plate also `quad` (the 4 corners TL TR BR BL as `[x, y]`, normalised; `box` = their bounding box, `plate_conf`
  = the keypoint conf). A plate locator without `plate_ocr` after it emits kind `plate_det` (`conf`, `box`,
  `quad`). `face_det` (the
  camera has a face detector but no embedding model after it): the same without `vec`. Placeholders never emit attrs.
- `embed`: answer to `embed`, `{"req","ok":true,"vec":[...],"model","conf","q","box"}` (box normalised to the
  image) or `{"req","ok":false,"error"}`.
- `camstate`: on up, on each outage (also when a camera never comes up within `--startup-grace`), and on `del`.
- `snap`: the latest decoded frame, written atomically (tmp + rename) to `<snap-dir>/<req>.jpg`; `req` characters
  outside `[A-Za-z0-9._-]` become `_` (the reply carries the real `path`). `ok:false` + `error` if the camera is
  unknown or has no frame yet.
- `stat`: rates over the last interval; `npu_busy` and `cpu` are fractions 0..1. Extra fields: `cams`, `up`,
  `queue_dropped` (cumulative), `hook_runs` (placeholder model hook calls, to check the crop/lowfps cadence),
  `crop_runs_s` (crops queued / s), `crop_dropped` (cumulative), `crop_npu_busy` (part of `npu_busy`), `crop` (per
  crop NPU model, cumulative since load: `calls`, `items`, `out` = faces found / vectors, `dropped`, `queue`).
- `log`: `info|warn|error`; everything is also written to stderr (`debug` only there).

## Pipeline and scheduling

```
ffmpeg | ffmpeg (VPU) -> reader thread: frame pool (lazy, reused), letterbox once per distinct model input size
  -> Job {frame, config snapshot, needs = frame-stage detectors + lowfps detectors that are due}
  -> camera FIFO (--queue-depth; when full the oldest job no model has started is dropped)
gather thread per detector: drains cameras round-robin into a staging batch (waits --batch-wait-ms for B max)
  -> ready queue -> single NPU thread (all models, FIFO; picks the smallest graph >= batch)
  -> post worker of the camera: dequant + class-aware NMS for that model
  -> when every model of the job is done: per model the tracking stage (track_stage.hpp: one ByteTrack per class,
     one shared by the --track-merge classes), min-hits, hold, One-Euro smoothing -> boxes,
     crop hooks (tracks of crop_of classes, <= 1 per track per --crop-interval, then "after" models chained),
     lowfps placeholder hooks (at the model fps)
face_det: head + upper-body region of shown, live person tracks (top 55 %, +5 % above, 15 % wider; box height
  >= --crop-min-person-px) copied from the frame -> per-model queue shared by all cameras (--crop-queue, drop oldest)
  -> crop thread: batch when B max are queued or the oldest waited --crop-batch-wait-ms (graph picked by measured
  items/ms), letterbox 320 + input LUT -> NPU thread, only when no detector batch is ready and the crop NPU share
  (~1 s) < max(--crop-npu-share, 0.9 - detector share) -> decode (score >= --face-conf, NMS 0.4, >= --face-min-px),
  best face, quality, 5-point similarity alignment to the ArcFace template -> embedding queue (same batching)
  -> dequant + L2 -> attr face_emb
```

Debug: `AIBOX_DUMP_FACES=<dir>` writes the first 500 aligned faces as JPEG (`<cam>_<track>_<n>_q<q*100>.jpg`).

The ffmpeg command, the select-based fps cap (now per camera from `fps`), the 2x box-filter fast path of the
letterbox, the restart/backoff watchdog and the NOE call sequence are taken from the production `zone_engine`.
Differences in the decode command: the RTSP socket timeout option is chosen from the installed ffmpeg (detected
once at startup: `-stimeout` for ffmpeg < 5, where `-timeout` means listen mode; `-timeout` for >= 5, as on the
pi6); non-RTSP urls (local files, tests) are read with `-re -stream_loop -1`; `--sw-decode` uses `-c:v h264|hevc`
and `-vsync passthrough`. The burst guard after ffmpeg's fps cap is a token bucket (rate `fps`, burst 3) instead of
zone_engine's 0.7/fps minimum gap, so jittery RTSP arrivals are not dropped.

## Verified on the pi5 (2026-10-19)

The RKNN build runs on the Orange Pi 5. Every production model loads, and in-process MPP decode + RGA works on H.264
and HEVC. The same harnesses as on the pi6 gave:
- plates: 75 % on the traffic clip;
- fire/smoke: fire 136/139 seconds agree with FP32;
- ArcFace: cosine 1.0000 vs FP32 on aligned faces;
- face_det: keypoints within 0.75 px median.

See `models/build-rknn/README.md` and `docs/PI5_PORT.md`.
