# Model notice

`crack_vits16_int8b16.onnx` is the crack-photo classifier of Dalkılıç: Earthquake Emergency Response Robots
(capstone project AIN 4991/4992, Bahçeşehir University).

**Built with DINOv3.** The model is a fine-tuned derivative of Meta's DINOv3 ViT-S/16 (timm
`vit_small_patch16_dinov3.lvd1689m`). It is distributed under the **DINOv3 License**, and anyone who receives a copy
receives it under the same terms. A copy of the License is in `LICENSE-DINOv3.md` next to this file; the official text
is at https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md. Among other things, the License forbids
military and warfare uses, nuclear applications, espionage, and the development or use of guns or illegal weapons
(section 1.b.v).

During training the model also learnt from the answers of a teacher model, NVIDIA C-RADIOv4. C-RADIOv4 is licensed
by NVIDIA Corporation under the NVIDIA Open Model License:
https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf.
This file holds no RADIO weights.

## The file

| | |
|---|---|
| source | `models/clean_cv_v1_dinov3_vits_distilled_final/model.safetensors` (SHA-256 `42fb40f77c59af994270c5b85c5bb2c96adda1c95adab049002ebd61b607b174`) |
| made by | `tools/export_onnx.py` (ONNX opset 17, then int8 weights in blocks of 16) |
| input `pixels` | float32, shape (N, 3, 224, 224), RGB, values in [0, 1]; the ImageNet mean/std normalisation is inside the model |
| output `element` | probabilities for Wall, Beam, Slab, Column (softmax) |
| output `damage` | probabilities for Low, Medium, High (softmax) |
| weights | MatMul weights int8 with one float16 scale per 16 input weights; patch embedding and heads float16; all maths in float32 |
| preparation before the model | squash the whole photo to 384 × 384 (PIL BICUBIC), bilinear antialiased resize to 224 × 224, divide by 255 |
| SHA-256 | `fe765f0da8ce380e108b952ff852be1c6559c48dd901142596f7bf8fd071929d` |

Scores (five-fold grouped cross-validation of the same recipe, real test photos): element macro F1 72.9 ± 2.1,
damage-level macro F1 60.0 ± 2.1. The model was picked by its mean validation score over all rounds, which partly sees
test labels; the strict reading for the small models is 72.2 ± 2.9 / 59.7 ± 1.8. On the 604 reserve photos its
accuracy is 69.5% (element) and 63.1% (damage), against 75.0% and 57.5% for the same network trained on real photos
only. The damage level describes visible cracking in a photo; it is not a safety verdict.
