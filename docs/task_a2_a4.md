# A2 và A4 — An Thành

Code cho hai task ưu tiên 1 trong `Thi_nghiem_can_chay_them (1).docx`.
Không có bước train token; B3 và C2 nằm ngoài phạm vi này.
Chạy mọi lệnh từ thư mục gốc repo, dùng môi trường đã cài `requirements.txt`.

## Kiểm tra nhanh, không cần dữ liệu hay GPU

```powershell
python -m src.feature_robustness a2 --smoke --output results/a2_a4_smoke
python -m src.feature_robustness a4 --smoke --output results/a2_a4_smoke
python -m pytest tests/test_feature_robustness.py -q
```

Smoke dùng 2 ảnh tensor 4×4, backbone nhỏ trên CPU và 3 iteration mỗi restart;
PGD nhiều restart được giới hạn còn 2 restart. Smoke kiểm tra cả đường backward
có checkpointing, chuyển token, tính metric, ghi log, tổng hợp và vẽ hình.
Tên setting được giữ để kiểm tra đường xuất file, còn ngân sách thực tế được ghi
trong `metadata.json`. Kết quả luôn có `official: false`, hình có nhãn DEBUG/SMOKE.
Không tải pretrained weights, không train A1, không chạy E1 thật.

Thư mục kết quả có sẵn sẽ được từ chối để tránh ghi đè. Dùng một `--output` mới
khi kiểm tra lại. Có thể tái tạo bảng/hình bằng lệnh `report` bên dưới.

## Đầu vào từ A1

`--a1-output` là thư mục chứa:

```text
results/a1_stream/
  a1/<model>/seed0/kappa10/rtokens.pt
  a1/<model>/seed0/kappa10/metadata.json
  a1/<model>/seed1/kappa10/...
  a1/<model>/seed2/kappa10/...
  manifests/train_dinov2_seed0.json
  manifests/train_deit3_seed0.json
  manifests/...
```

Code kiểm tra seed, κ=10, backbone, recipe `paper`, ngân sách train A1,
manifest train và SHA256 của token. Token legacy hoặc A1 debug/thiếu ngân sách
không được dùng để đánh giá. A1 sampling uniform/buffer được giữ nguyên trong
provenance; không tự coi buffer sampling là uniform.

Chọn một trong hai nguồn E1 đã có:

- `--imagenet <root>`: `<root>/val/<wnid>/ILSVRC2012_val_########.JPEG` và
  `--a1-output/manifests/e1.json` đã được tạo bằng A1 local. Code kiểm tra lại
  manifest, nhãn, thứ tự và toàn bộ 10.000 ID đầu. Không cần đọc ảnh train.
- `--assets <cache>`: cache A3 có `imagenet_val/index.json` và
  `imagenet_val/images/`. Tái sử dụng hàm xác minh index A3. Chọn đúng ID 1..10000;
  nếu A1 có E1 manifest thì đối chiếu cả ID/nhãn. Phù hợp với A1 streaming vốn
  chưa tạo E1 manifest. Cache này phải được chuẩn bị trước; lệnh A2/A4 không tải
  dữ liệu tự động.

Feature preprocessing dùng resize bilinear 224×224 giống A1/ablation, không dùng
classification crop A3. Attack nhận pixel float [0,1]; ImageNet normalization nằm
trong model. Pool mean patch loại CLS, register và robust tokens.

## A2: Table 4, Figure 3

```powershell
python -m src.feature_robustness a2 --a1-output results/a1_stream --assets data/downstream --output results/a2_a4 --device cuda
```

Hoặc dùng ImageNet local với A1 local:

```powershell
python -m src.feature_robustness a2 --a1-output results/a1_local --imagenet E:/datasets/imagenet --output results/a2_a4_local --device cuda
```

Mặc định chạy 11 backbone, seed 0/1/2, ε=8/255, PGD 30 bước,
α=1/255 và 1 random restart, không early-stop. Chọn subset backbone bằng
`--models dinov2_vitb14 deit3_base_patch16_224`.

| Cột | Model bị tấn công | Model đánh giá |
|---|---|---|
| Undefended | Không RT | Không RT |
| T1 | Không RT | RT seed s |
| T2 | RT seed (s+1) mod 3 | RT seed s |
| T3 | RT seed s | RT seed s |

Cặp T2 giống `src.downstream.__main__.surrogate_seed`: 0→1, 1→2, 2→0.
Nếu chỉ chạy `--seeds 0`, T2 vẫn nạp token seed 1. Undefended và T1 dùng chung
một perturbation; mỗi perturbation trên token cũng được dùng chung cho T2/T3
khi phù hợp, giảm việc tính lặp.

Mọi CosSim đánh giá đều so với feature **clean không RT** của cùng ảnh.
Loss attack là `1 - cosine(feature_attacker(x_adv), feature_attacker(x_clean))`,
theo quy ước self-reference của `src.attacks.features.feature_pgd` hiện có.
T2/T3 tính clean reference của attacker với đúng token đang bị tấn công.
Code kiểm tra gradient token hữu hạn, khác 0 ở đầu mỗi restart; input gradient
và loss phải hữu hạn trong toàn bộ attack.

PGD/APGD giữ điểm có loss lớn nhất **cho từng ảnh**, trên toàn bộ iteration và
restart, kể cả điểm clean. T1/T2 chọn theo loss của attacker, không dùng token
victim để lựa perturbation. Common random starts giữa các ngân sách PGD giúp
30×1 là prefix của 100×1, và 100×1 là restart đầu của 100×5 khi batch size giữ nguyên.

DINOv2-G (cả bản reg) và DeiT-III-H tự dùng batch size 1, bf16 autocast và
gradient checkpointing. Tất cả seed chỉ dùng **một backbone instance**;
token được chuyển từ CPU khi cần. GPU cần hỗ trợ bf16. Backbone khác mặc định
batch size 8/fp32; có thể đổi `--batch-size` và `--precision`.

Kiểm tra nhanh với token thật (cần dữ liệu/trọng số thật; chưa chạy trong lần bàn giao):

```powershell
python -m src.feature_robustness a2 --a1-output results/a1_stream --assets data/downstream --models dinov2_vitb14 --seeds 0 --limit 2 --attack-steps 2 --output results/a2_debug --device cuda
```

`--limit`, override attack budget hoặc thiếu seed/scenario sẽ làm kết quả
`official: false`. Code không sửa token/manifest/log A1.

## A4: Table 6, Figure 7

```powershell
python -m src.feature_robustness a4 --a1-output results/a1_stream --assets data/downstream --output results/a2_a4 --device cuda
```

Chỉ chạy DINOv2-B; mặc định đủ Undefended/T1/T2/T3 và 3 seed trên E1.

| Setting | Thuật toán | Steps × restarts | ε |
|---|---|---|---|
| pgd30x1 | PGD, α=1/255 | 30×1 | 8/255 |
| pgd100x1 | PGD, α=1/255 | 100×1 | 8/255 |
| pgd100x5 | PGD, α=1/255 | 100×5 | 8/255 |
| apgd100x1 | APGD feature-loss | 100×1 | 8/255 |
| apgd100x1_eps1 | APGD feature-loss, sanity | 100×1 | **1.0** |

Sanity ε=1 nghĩa là toàn miền pixel [0,1], không phải 1/255.
APGD được cài trực tiếp cho cosine feature-loss: initial step 2ε, momentum 0.75,
oscillation threshold 0.75, giảm step size từng ảnh và rollback về điểm tốt nhất.
Checkpoint window ban đầu 22% số bước, giảm mỗi lần 3%, tối thiểu 6% (làm tròn
xuống, tối thiểu 1 bước). Luôn chạy đủ iteration, không dùng CE hoặc nhãn lớp;
không cần gọi AutoAttack classification. Metadata ghi đầy đủ thuật toán/ngân sách.

## Kết quả và chuyển cho A6

```text
<output>/
  a2/<model>/metadata.json
  a2/<model>/summary.json
  a2/<model>/pgd30x1/per_image.csv
  a2/<model>/pgd30x1/iterations.csv
  a2/table4.csv, table4.json, table4.md
  a2/figure3.png, figure3.pdf
  a4/dinov2_vitb14/<setting>/per_image.csv
  a4/dinov2_vitb14/<setting>/iterations.csv
  a4/dinov2_vitb14/metadata.json, summary.json
  a4/table6.csv, table6.json, table6.md
  a4/figure7.png, figure7.pdf
```

`per_image.csv` là bảng wide: `image_id,undefended,t1_seed0,...,t3_seed2`.
Mỗi dòng là một ảnh E1 đúng thứ tự ID gốc. Bảng tổng hợp lấy mean metric từng
seed rồi tính mean và sample s.d. (`ddof=1`) giữa các seed; không dùng độ lệch
chuẩn giữa ảnh. Undefended chỉ có một run nên s.d. để trống/`n/a`.

`iterations.csv` ghi batch, số ảnh trong batch, attacker/seed, restart, iteration,
loss hiện tại, best loss, step size và token gradient check. Mỗi restart có dòng
iteration 0 (khởi tạo) và đủ `steps` dòng cập nhật. Log loss là mean trong batch;
per-image metric cuối vẫn lưu riêng. Figure 7 vẽ best feature-loss của token
attackers, weighted theo số ảnh/batch, ghép các restart trên trục iteration.
Figure 3 là biểu đồ CosSim Undefended/T1/T2/T3, error bar là seed s.d.

Tạo lại bảng/hình, không chạy attack:

```powershell
python -m src.feature_robustness report --task a2 --output results/a2_a4
python -m src.feature_robustness report --task a4 --output results/a2_a4
```

CSV tương thích trực tiếp với A6 hiện có:

```powershell
python -m src.analysis.statistics cossim --csv results/a2_a4/a2/dinov2_vitb14/pgd30x1/per_image.csv --baseline undefended --output results/a6
```

Chỉ dùng full E1 và đủ 3 seed từ A1 hợp lệ cho số liệu cuối. Smoke xác nhận đường
chạy và kiểm tra số học trên CPU; chưa xác minh pretrained backbone thật, chất
lượng robustness, tốc độ/VRAM hay đường bf16 trên GPU.
