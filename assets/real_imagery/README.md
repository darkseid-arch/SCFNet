# Real SAR image examples

These two small real TerraSAR-X panels are extracted from Figure 10(c,d) of the user-supplied article:

Zhen Wang, Nan Xu, Jianxin Guo, Chuanlei Zhang and Buhong Wang (2022), *SCFNet: Semantic Condition Constraint Guided Feature Aware Network for Aircraft Detection in SAR Images*, IEEE Transactions on Geoscience and Remote Sensing 60, 5239420. [DOI](https://doi.org/10.1109/TGRS.2022.3224599).

The original publication's IEEE rights apply separately from the MIT source code. The supplied PDF states personal use is permitted and republication/redistribution requires IEEE permission. These images are not relicensed as MIT or Creative Commons; no redistribution permission is asserted here. Original satellite/dataset rights remain separate.

Panels are unannotated and contain no newly computed model detections. Their reduced publication resolution is unsuitable for reconstructing benchmark ground truth. The viewer embeds the same PNG bytes, so it works offline. No resized, generated, denoised or synthetic replacement is used.

Source record:

```json
{
  "paper_doi": "10.1109/TGRS.2022.3224599",
  "authors": "Zhen Wang, Nan Xu, Jianxin Guo, Chuanlei Zhang, Buhong Wang",
  "year": 2022,
  "source": "User-supplied IEEE TGRS publication PDF, Figure 10(c,d), PDF page 10. Embedded Im13.png and Im14.png, 224x224 RGB.",
  "processing": "Decoded embedded figure images and saved RGB PNG without resizing or AI generation. No detection boxes or inferred labels were added.",
  "rights": "IEEE publication material. Personal use permitted by the supplied PDF notice; republication/redistribution requires IEEE permission. Not covered by the code MIT license; no permission grant asserted.",
  "purpose": "Qualitative real-image viewer examples, not original benchmark images, training samples or ground truth.",
  "samples": [
    {
      "id": "terrasarx-c",
      "caption": "Real TerraSAR-X imagery, Figure 10(c), supplied publication. No newly computed detection or reconstructed ground truth.",
      "figure": 10,
      "panel": "c",
      "pdf_page": 10,
      "width": 224,
      "height": 224,
      "image": "assets/real_imagery/terrasarx_c.png",
      "sha256": "307312d576d6e44048789327163edb75a10ef5c222cf654e54ccc2039cb1b12d",
      "metrics_allowed": false,
      "ground_truth_available": false
    },
    {
      "id": "terrasarx-d",
      "caption": "Real TerraSAR-X imagery, Figure 10(d), supplied publication. No newly computed detection or reconstructed ground truth.",
      "figure": 10,
      "panel": "d",
      "pdf_page": 10,
      "width": 224,
      "height": 224,
      "image": "assets/real_imagery/terrasarx_d.png",
      "sha256": "13f5bf02b1d69787936f5218e7b0378bcee83ab6679006a004131393b33d29aa",
      "metrics_allowed": false,
      "ground_truth_available": false
    }
  ]
}
```
