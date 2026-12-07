# Demo

Open `demo.html` directly. It embeds two real unannotated TerraSAR-X examples from Figure 10(c,d) of the supplied article. Image bytes are extracted from the publication's embedded images and saved without resizing or AI generation. They are qualitative illustrations, not raw benchmark scenes or synthetic examples. The input and model-result panels show the same image; model boxes/counts are absent until actual outputs are supplied.

To inspect your own inference:

```bash
python gpu.py predict --checkpoint artifacts/gpu/best.pt --image /data/scene.tif --output artifacts/prediction
```

Load `artifacts/prediction/input.png` and then `detections.json` into the viewer. JSON image dimensions must match; boxes are continuous original-image xyxy with integer class IDs and scores in [0,1]. The confidence slider changes visible boxes/counts. The viewer draws loaded predictions, performs no neural inference, and does not compute AP from publication examples. It can export a comparison PNG.

On the target machine an optional exercise is:

```bash
python demo.py --device cuda:0 --epochs 5 --output artifacts/demo
```

It generates eight procedural training scenes (21-28), two validation scenes (801-802) and two held-out test scenes (901-902), trains a compact-backbone SCFNet with all proposed feature modules and bounded SCC, selects a validation checkpoint, and exports actual detections for held-out scene 901 to `SCFNet_Demo.html`. Shapes and speckle are deliberately procedural; they are not real SAR imaging simulations or benchmark evidence. That script was not executed during release preparation. It requires a new empty output directory and has no bundled prediction or score.

Article imagery has separate IEEE rights; see [source attribution](assets/real_imagery/README.md). The MIT code license does not cover publication image rights or the original satellite data.
