# CoastPulse smartphone app (P5: embedded on a smartphone)

YOLO11s-seg (the submitted P3 model, `models/rombatakaya_yolo11s_seg.onnx`, FP32, 640 × 640) runs **on the phone**
with ONNX Runtime Web 1.31.1: on the GPU through WebGPU when the browser supports it, otherwise on all CPU cores through
WebAssembly. The laptop only delivers the files once. After the page has loaded, the phone can go to airplane mode.

## Start (laptop)

```
cd C:\Users\User\Desktop\greenathon\CoastPulse
python deploy\smartphone\serve.py
```
The terminal prints the address (`https://<laptop-ip>:8443/`) and opens a QR code (`qr_phone_link.png`).
Laptop and phone must be on the **same Wi-Fi** (or connect the laptop to the phone's hotspot).
If Windows asks about the firewall, allow Python on **private networks**.

## Open (phone, Chrome recommended)

1. Scan the QR code or type the address.
2. Warning "Your connection is not private": **Advanced → Proceed to 172.16.x.x (unsafe)**. This is expected: the
   certificate is self-signed, and HTTPS is required for the camera.
3. Wait for **Ready · WebGPU (GPU)** or **Ready · WASM CPU ×N** (about 40 MB to download the first time).
4. Turn on **airplane mode** to show that inference is local.

## Tabs

| Tab | Use |
|---|---|
| Analyse | Drone test images (thumbnails), or *Take / choose photo*: masks, classes, latency, Coastal-EcoAgent summary |
| Live camera | Rear camera, centre 640 × 640 crop, segmentation frame by frame, FPS shown |
| Benchmark | Jury measurement: N runs at 640 × 640 → latency p50 / p95, FPS, end-to-end; **Sustained / thermal** runs for X minutes and reports the slowdown (throttling); **Save results (JSON)** |
| Device | Confidence threshold, backend choice (Auto / WebGPU / WASM; applying it reloads the page), device and model details |

## Jury measurement (15 min)

1. Phone charged to about 80 %, other apps closed, screen brightness fixed, airplane mode on.
2. USB power meter between the charger and the phone. Note the idle power first (app open, nothing running).
3. Benchmark: 100 runs, warm-up 10, then press **Run benchmark** and read the power during the run.
4. **Sustained / thermal** for 3 to 5 minutes. Battery temperature: Android *Settings → Battery* or an app such as
   AIDA64 / CPU-Z. Note it before and after.
5. Energy per image = (power during run − idle power) × p50 latency. FPS/W = FPS ÷ power.
6. **Save results (JSON)** and copy the values into the report (section 5).

## Troubleshooting

* *Camera unavailable*: open the **https://** address, not http.
* *Error: no available backend*: Device tab → Backend **WebAssembly** → Apply.
* Phone cannot reach the laptop: same Wi-Fi? Some university networks isolate devices; use the phone's hotspot instead.
* Slow first inference: kernels compile during loading; the app warms up before showing *Ready*.
