# Anti-Spoof Model

## antispoof.onnx

**Model:** Silent-Face-Anti-Spoofing — MiniFASNetV2 (scale 2.7, input 80×80)  
**Source:** https://github.com/minivision-ai/Silent-Face-Anti-Spoofing  
**License:** Apache 2.0  
**Size:** ~1.7 MB

### Provenance

Downloaded `2.7_80x80_MiniFASNetV2.pth` from the official minivision-ai repo and converted to ONNX using PyTorch 2.11 TorchScript exporter (opset 11).

### Input / Output

| | Detail |
|---|---|
| Input name | `input` |
| Input shape | `(1, 3, 80, 80)` — BGR→RGB, /255, NCHW float32 |
| Output name | `output` |
| Output shape | `(1, 3)` — raw logits, 3 classes |
| Class 0 | Print spoof (printed photo) |
| Class 1 | Real face |
| Class 2 | Screen spoof (replay from phone/monitor) |

### Decision Rule

Decision uses **argmax across all 3 classes** (`is_real = argmax == 1`),
not a threshold on softmax[1] alone.

A **confidence-margin guard** overrides a spoof verdict when the
margin between the top two classes is < 0.10 AND class-1 score > 0.25.
This reduces false rejects since we use only the single 2.7× model
(not the paired 4.0× + 2.7× ensemble from the official repo).

### Preprocessing

1. Detect face with Haar cascade, expand bbox by 2.7×
2. Crop, resize to 80×80
3. BGR → RGB, divide by 255, transpose to NCHW

# Face Parsing Model (enrollment occlusion check)

## face_parsing_resnet18.onnx

**Model:** BiSeNet, ResNet-18 backbone, trained on CelebAMask-HQ (19 classes)  
**Source:** https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx  
**License:** MIT  
**Size:** 53,205,364 bytes  
**SHA-256:** `0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f`  
**Downloaded:** 2026-11-21, used unchanged.

Input `input` `(N, 3, 512, 512)`: square crop of 1.6x the SCRFD face box, BGR→RGB,
/255, ImageNet mean/std, NCHW float32. Output `output` `(N, 19, 512, 512)` logits;
argmax per pixel. Used by `app/services/face_occlusion.py` (classes: 6 glasses,
10 nose, 11 mouth, 12/13 lips); rule and measurements in `enroll_v2.py`.
