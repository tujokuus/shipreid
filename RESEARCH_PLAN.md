# Can a radar image identify the same ship?

## Research question

How accurately can a model retrieve the same vessel from a cropped synthetic aperture radar (SAR) image? I compare two search settings. The first uses a SAR-only gallery. The second uses a mixed gallery of optical and radar images, where the only available match may come from a different sensor.

## Data and evaluation design

I use HOSS ship identifiers as ground truth. During development, I divide the 361 official training ships into five folds, keeping every image of a ship in the same fold. Each model sees identical validation queries and galleries. I refit the final ResNet recipes on the applicable training data and evaluate them separately on the 176 official test ships.

## Models and features

I fine-tune the same pretrained ResNet-18 encoder on either optical and SAR images or SAR images alone. The model uses a separate first convolution for each sensor. I add the sensor-adjusted width and height of the original crop and its aspect ratio to the visual features. These measurements describe the image crop. Frozen DINOv3-Small features provide a reference without fine-tuning.

## Reporting and interpretation

For each search direction, I report mean average precision (mAP), first-match accuracy (Rank-1), eligible and total query counts, and gallery size. I exclude the query image itself. I derive the SAR-only and mixed-gallery protocols from the official HOSS split. In the mixed gallery, I group queries by whether the correct ship appears in optical images only, radar images only or both. I illustrate a success and a failure using the same three columns: query, first prediction and highest-ranked correct match.

I interpret results in light of the small official SAR test group, the number of available matches, and differences in training identities and optimizer updates. I report development and official test results separately.

[Completed study and example images](notebooks/ship_retrieval_showcase.ipynb) · [One-page summary](RESEARCH_SUMMARY.txt)
