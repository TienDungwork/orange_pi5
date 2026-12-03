# pi6 — Điều khiển VPU trực tiếp qua V4L2 (bỏ libavcodec của CIX)

Ngày đo: 2026-11-14, box pi6 (CIX P1, VPU Linlon "mvx", driver `amvx` 1.0.0+2503.orangepi, kernel 6.6.89-cix),
camera 1080p H.264 15 fps, AI `vehicle_det` 15 fps trên mọi camera.

## Vì sao

Engine trước đây giải mã và mã hoá (luồng "Có box") qua `h264_v4l2m2m` của libavcodec bản CIX. Lớp đó:

- ép 12 bộ đệm ảnh + 8 bộ đệm bitstream cho mỗi decoder, 6 + 5 cho mỗi encoder (≈ 85 MB / 45 MB mỗi phiên);
- đưa ảnh cho encoder bằng con trỏ user (engine phải giữ vòng 8 ảnh để không bị ghi đè);
- chỉ trả ảnh giải mã khi gói kế tiếp được đẩy vào (trễ 1 khung trở lên).

Kết quả: 20 camera vừa AI vừa stream 1080p chỉ giữ được giải mã ~10 fps (phải hạ stream xuống 5 fps), 32 camera
stream thì hết RAM.

## Đã làm

`engine/src/mvx.{hpp,cpp}`: lớp V4L2 riêng (`mvx::Decoder`, `mvx::Encoder`), không phụ thuộc engine.

- Mọi hàng đợi dùng MMAP, số bộ đệm = mức tối thiểu của driver: decoder 4 + 1 ảnh, 2 bitstream; encoder 3 ảnh,
  2 bitstream. NV12 của driver là 2 mặt phẳng (Y, UV) kể cả với fourcc `NV12`.
- Không chặn: bên gọi `poll()` trên fd của phiên.
- Decoder gắn cờ `V4L2_BUF_FLAG_KEYFRAME` cho mỗi access unit: với NALU format "start codes" driver chỉ báo
  hết-khung cho firmware khi có cờ này (`mvx_v4l2_buffer.c`). Ảnh ra sau ~10 ms thay vì chờ gói kế tiếp (~67 ms).
- Mức ưu tiên phiên (`V4L2_CID_MVE_VIDEO_PRIORITY`): decoder của AI = 1, encoder OSD = 3.
- `engine/src/vdec.cpp`: dùng `mvx::Decoder` khi giải mã NV12 đúng kích thước luồng (H.264/HEVC); libavformat vẫn
  tách gói NUT. Tham số SPS/PPS lấy từ extradata (Annex B / avcC / hvcC) chèn trước khung đầu và mỗi keyframe.
  Hỏng thì tự quay về libavcodec (`direct_ok_`).
- `engine/src/osd.cpp`: vẽ box thẳng vào bộ đệm vào của encoder (bỏ vòng 8 ảnh), gói ra được đẩy lên RTSP ngay khi
  VPU xong (luồng ngủ trên eventfd + fd encoder). Hết bộ đệm trống = VPU đang chậm → bỏ khung đó (tốc độ stream tự
  theo VPU). Bộ thu nhỏ ảnh viết lại bằng số nguyên (1080p → 720p: 12.4 → 4.9 ms/khung).
- Tắt bằng `--no-vpu-direct` (quay lại libavcodec).
- `engine/tools/mvxbench.cpp`: đo N decoder + M encoder trong một tiến trình (xem phần đầu file).

## Kết quả trong engine (cùng box, cùng camera)

| Cấu hình | Trước (libavcodec) | Sau (V4L2 trực tiếp) |
|---|---|---|
| 20 cam, AI + stream 1080p | giải mã ~10 fps khi stream ≥ 10 fps; phải đặt stream 5 fps để giữ 14.8 | giải mã 14.8–14.9 fps, stream 12.5 fps |
| 16 cam, AI + stream 1080p | — | giải mã 14.7–15.0 fps, stream 13.2 fps (RAM trống 3.1 GB, NPU 46 %) |
| 20 cam, AI + stream 720p | (RAM tụt dần) | giải mã 14.6–15.0 fps, stream 13.8 fps |
| 32 cam, AI + stream 540p | OOM | giải mã 13.6–13.7 fps, stream 12.6 fps |
| RAM trống, 20 cam stream 1080p | 1.41 GB (stream 5 fps) | 2.88 GB |
| RAM trống, 32 cam stream 540p | — | 2.08 GB |
| Độ trễ giải mã (1 phiên) | ≥ 67 ms | ~10 ms |

## Giới hạn thật của VPU (đo bằng mvxbench)

VPU có 4 nhân nhưng driver cho **mỗi job dùng cả 4 nhân, các job chạy tuần tự** (`hw_ncores=4`, mặt nạ nhân của mọi
phiên giống nhau). 4 LSID chỉ là 4 phiên được ánh xạ sẵn; nhiều phiên hơn thì luân phiên.

| Việc (1080p H.264) | Thông lượng chạy hết cỡ | ≈ thời gian VPU / khung |
|---|---|---|
| Giải mã | ~950 fps | 1.05 ms |
| Mã hoá 1080p | ~510 fps | 1.97 ms |
| Mã hoá 720p | ~975 fps | 1.03 ms |

- Khi chạy theo nhịp camera (mỗi phiên 1 khung / lượt), mỗi lượt kích hoạt phiên tốn thêm ~0.85 ms (firmware:
  job → idle → idle → switch-out, `mvx_handle_idle`). Tổng ngân sách ≈ 1000 ms VPU mỗi giây.
  20 cam × (giải mã + mã hoá 1080p) × 15 fps ≈ 91 % chưa kể chi phí lượt → sát trần; 720p thì vừa.
- Bộ lập lịch của driver gần như xoay vòng: ưu tiên 1–3 chỉ lệch nhẹ (có "lão hoá" ưu tiên). Ưu tiên 0 (preemption)
  cho decoder giữ đúng 15 fps, trễ 14 ms, nhưng encoder gần như đói ở 20 cam.
- Hệ quả lạ: hạ fps stream thì giải mã cũng tụt theo (≈ fps stream + 1.5): 32 cam stream 10 fps → giải mã 11.7 fps.
  Vì vậy để stream ở 15 fps và để VPU tự bỏ khung, đừng hạ `AIBOX_OSD_FPS` khi nhiều camera.
- 16 cam 1080p vào + ra là đúng trần VPU: mvxbench (decoder và encoder chạy theo đồng hồ riêng, cùng mức ưu tiên)
  đạt 15 / 15 fps nhưng ảnh giải mã trễ ~134 ms; ưu tiên 1 / 3 cho 15 / 12.2–13.0, trễ ~55 ms. Trong engine (encoder
  chỉ có khung sau khi decoder + AI xong) cùng mức ưu tiên lại tụt còn 11.1 / 11.1 fps, nên mặc định vẫn là 1 / 3
  (`--vpu-dec-prio`, `--vpu-enc-prio`).
- Gộp nhiều khung mỗi lượt cho encoder (job_frames 2–3) làm stream đủ 15 fps nhưng giải mã tụt còn 6–9 fps: không dùng.
- CPU governor (performance) không đổi kết quả: chi phí nằm trong firmware VPU.
- `hw_ncores` = 2 / 1: giải mã 512 / 279 fps, mã hoá 293 / 150 fps → chia nhân gần tuyến tính.

## AI 20 fps + stream 10 fps: bao nhiêu camera

Camera thử chỉ phát 15 fps nên phần 20 fps đo bằng mvxbench (giải mã 1080p theo nhịp 20 fps, mã hoá 10 fps, ưu tiên
1 / 3); engine thật đã chạy 16 cam AI 15 fps + stream 1080p 10 fps: giải mã 14.8, stream 10.0 fps, không rớt khung.

| Stream ra (10 fps) | Số cam giữ đủ 20 fps giải mã | Thêm 1–2 cam |
|---|---|---|
| 1080p | 14 | 15 cam: 19.0 fps; 16 cam: 16 fps |
| 720p | 20 (19.6–19.8 fps) | 21 cam: 18 fps |
| 540p | 22 | 24 cam: 18.3 fps |

Khi quá tải, encoder vẫn giữ 10 fps còn decoder tụt (ngược với mong muốn). NPU với `vehicle_det`: ~0.19 % mỗi
khung/giây → 20 cam × 20 fps ≈ 77 %, 22 cam ≈ 84 %; chức năng nặng hơn (biển số, khuôn mặt) thì NPU chạm trần trước.

## Thử vá driver: mỗi phiên 1–2 nhân (2026-11-17) — không có lợi, bỏ

Vá `driver/if/mvx_session.c` của `cixtech/cix_opensource__vpu_driver` (nhánh `cix_p1_k6.6_master`, 523663b): tham
số module `session_ncores` (0 = như gốc) giới hạn số nhân mỗi job; firmware vẫn ánh xạ đủ 4 nhân, không cấm nhân nào.
Build trên box bằng `gcc-12`, chỉ `insmod` lúc chạy, không cài (khởi động lại là về module gốc). Đo bằng mvxbench,
1080p H.264, tần số VPU khoá 1.2 GHz:

| session_ncores | 1 decoder | 4 decoder | 8 decoder | 1 encoder | 4 encoder | 20 dec + 20 enc @15 (ưu tiên 1/3) |
|---|---|---|---|---|---|---|
| 0 (gốc, 4 nhân / job) | 580 fps | **760** | 750 | 477 | **512** | **14.7 / 12.4 fps** |
| 2 | 586 | 548 | 545 | 299 | 304 | 10.5 / 9.2 |
| 1 | 296 | 299 | 299 | 152 | 154 | 5.5 / 4.9 |

- Các nhân có chạy song song thật: với 1 nhân / job và 4 phiên, thanh ghi `CORELSID` = `3210` 97 % thời gian (4 nhân,
  4 phiên khác nhau). Nhưng **tổng thông lượng không tăng**: 4 phiên × 1 nhân = đúng bằng 1 phiên × 1 nhân. Phần cứng
  / firmware có tài nguyên chung bị tuần tự hoá, nên thông lượng chỉ phụ thuộc số nhân của *mỗi job*. Mặc định
  4 nhân / job của CIX đã là tốt nhất; trần ~760 fps giải mã / ~510 fps mã hoá 1080p là trần phần cứng.
- DFS của driver làm số đo 1 nhân còn tệ hơn: tải được tính = macroblock × fps *thực đo*, tra bảng lập cho 4 nhân /
  job → job 1 nhân chậm → tải thấp → hạ tần số (150–600 MHz) → càng chậm. Khoá `min_freq` thì hết, nhưng không cứu
  được kết quả trên. Với cấu hình gốc VPU tự lên 1.2 GHz khi tải nặng, khoá tần số không đổi gì.
- Driver không gỡ sạch miền nguồn `perf` khi `rmmod` (`genpd:0:CIXH3010:00` bị trùng): **mỗi lần khởi động chỉ nạp
  lại module được một lần**, lần thứ hai probe lỗi -14 và mất VPU tới khi khởi động lại.
- Phát hiện kèm: số thứ tự `/dev/videoN` của VPU đổi giữa các lần khởi động (driver camera ISP `armcb` có lúc lấy
  `video0`). `mvx.cpp` nay tìm nút theo tên `mvxdec` / `mvxenc` trong `/sys/class/video4linux` (trước đây cố định
  `/dev/video0` / `video1` → engine rơi về libavcodec, ~2.7 fps / cam).

## Hướng tăng thêm (còn lại)

Chia nhân đã thử (trên): không có lợi. Còn lại chỉ là giảm việc cho VPU: stream ra 720p / 540p, hoặc chỉ mã hoá
camera đang có người xem.
