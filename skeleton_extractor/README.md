# MSCalliGen handwriting skeleton extractor

The extractor takes a grayscale glyph and predicts its pen centerline. This directory contains the training and data preparation code, the selected [checkpoint](best.pt), and examples with centerlines recorded by an electronic pen.

## Extract a centerline

Run the following commands from the repository root. The example works on CPU. For training on Linux, first install a CUDA build of PyTorch compatible with your NVIDIA driver.

```bash
cd skeleton_extractor
python -m pip install -r requirements.txt
python predict.py examples/sample-input.png predicted.png
```

The CLI composites transparency on white, preserves the glyph's aspect ratio on a 256 × 256 canvas, and writes black centerline pixels on white. It uses the threshold stored in the checkpoint, 0.65. To try a new glyph, replace the input path with a dark-on-light image.

| Input glyph | Recorded centerline | Extractor prediction |
| --- | --- | --- |
| ![Ink rendering of 证](examples/sample-input.png) | ![Recorded pen trajectory for 证](examples/sample-gt.png) | ![Predicted centerline for 证](examples/sample-extractor.png) |

## Train on the released pairs

Download the [dataset archive](https://github.com/MinyangLi/CalliGen/releases/download/extractor-handwriting-v2/extractor_handwriting_v2.tar.gz) into this directory. The same bytes are available from the [Hugging Face mirror](https://huggingface.co/datasets/wkrfugs/calligen-extractor-handwriting-v2/resolve/300399e38039dc41930a6537d453b352fc01c1aa/extractor_handwriting_v2.tar.gz).

```bash
curl -fL --retry 3 -O https://github.com/MinyangLi/CalliGen/releases/download/extractor-handwriting-v2/extractor_handwriting_v2.tar.gz
sha256sum -c SHA256SUMS
tar -xzf extractor_handwriting_v2.tar.gz
python train_handwriting_extractor_v2.py --self-test
python train_handwriting_extractor_v2.py \
  --root extractor_handwriting_v2 --run runs/handwriting_v2 --batch 64 --workers 10
```

The self-test checks the loss gradient and the evaluation tolerance on CPU. Full training requires a CUDA GPU with BF16 support. The trainer first fits 128 samples as a smoke test, then runs two three-epoch pilots comparing weighted MAE and BCE + Dice. It selects the loss on validation, trains a fresh model for 12 epochs, and evaluates the selected checkpoint on the held-out test set. Run outputs include `selection.json`, `formal/history.json`, `formal/best.pt`, and `metrics.json`. Reusing the run directory resumes from the last saved epoch.

The released model is a four-level U-Net with 32, 64, 128 and 256 channels and 1,926,433 parameters. It uses AdamW, batch size 64, and a Gaussian target with σ = 1.25 pixels. The selected loss was weighted MAE. For each image the loss gives equal weight to two mean absolute errors, one over pixels whose target is at least 0.10 and one over the remaining pixels. Validation selected epoch 10 and threshold 0.65.

## What is in the dataset?

The 107,934 input images are brush renderings of 13,689 recorded CASIA-OLHWDB 1.1 trajectories. The archive contains 14,289 path records including 600 geometric variants. Each appearance of a given path shares its centerline and heatmap. Slant, local deformation and layout variation transform the rendering and the trajectory together. The renderer also varies ink coverage, nib shape and stroke width along the path.

| Split | Image–centerline pairs |
| --- | ---: |
| Train | 97,800 |
| Validation | 2,898 |
| Test | 7,236 |

Writer IDs and character identities are disjoint across splits. The three handwriting groups describe pen-down counts and geometry relative to a reference stroke sequence. These grouping rules are documented in the [dataset manifest](manifest.json).

| Archive path | Contents |
| --- | --- |
| `paths.jsonl` | Recorded or geometrically transformed trajectories, with stroke coordinates and split membership |
| `extractor/pairs.jsonl` | One row per input with its relative image, centerline and heatmap paths |
| `extractor/images/{train,val,test}/` | 256 × 256 grayscale inputs |
| `extractor/centerlines/{train,val,test}/` | Binary trajectory rasters, black line on white |
| `extractor/heatmaps/{train,val,test}/` | Gaussian training targets, 255 on the centerline and 0 on the background |

See [paired appearances](examples/appearance-pairs.png) and [width and geometric augmentations](examples/augmentations.png).

## Rebuild the pairs from trajectories

For source preparation, place `Pot1.1Train.zip` and `Pot1.1Test.zip` under `data/raw/casia_olhwdb_1_1/`, and `graphics.txt` under `data/raw/make_me_a_hanzi/`. CASIA provides the handwriting under its academic-use terms. The selector uses the Make Me a Hanzi medians to group trajectories. The supervision comes from the recorded pen coordinates. [CASIA database](https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html) · [CASIA terms](https://www.nlpr.ia.ac.cn/databases/handwriting/Application_form.html) · [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)

Use a fresh build directory on one filesystem so the augmentation step can hard-link the base images.

```bash
mkdir -p build
python handwriting_paths_v1.py --data-root data --output build/paths.jsonl
python handwriting_renderer_v1.py --paths build/paths.jsonl --destination build/base
python handwriting_renderer_v1.py --paths build/paths.jsonl --destination build/preview --preview
python handwriting_verify_v1.py build/base data/raw/casia_olhwdb_1_1 build/preview
python handwriting_augment_v2.py --base build/base --destination build/extractor_handwriting_v2 \
  --preview-bundle build/augmentation-preview.tar.gz
```

## Test results

The original run achieved macro F1@1px of 0.9557 on the 7,236 held-out renderings. The trainer counts matches in a 3 × 3 neighborhood for the one-pixel tolerance, accumulates counts within each handwriting group, then averages the three group F1 scores. [Full test results by group](test_results.json) · [Test glyphs, ground truth and predictions](examples/test-comparison.png)

The [five-example comparison with scikit-image](examples/skimage-comparison.png) shows selected cases where the learned extractor better follows the recorded path. The [individual images and comparison notes](examples/skimage-comparison.zip) document selection and use Euclidean pixel distance for those example scores.
