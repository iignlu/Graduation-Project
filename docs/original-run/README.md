# Original training run (withdrawn)

> [!CAUTION]
> **These are not validation results. Do not quote them.** The model had trained on the images it
> was scored on, so they say nothing about new images. They are kept only as a record of the run
> that produced the shipped checkpoint.

**What went wrong.** The original notebook created an 80/20 split and then ignored it:

```python
train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])
train_loader = DataLoader(full_dataset, ...)   # should have been train_dataset
```

The logs confirm it. Each epoch trained on 114 batches × 32 = 3,648 of the 3,662 images, where an
80% split gives 91 batches. All but at most 14 of the "validation" images were also training images.
The epoch was also chosen using those same scores.

**Recorded output** for the shipped checkpoint (epoch 19), withdrawn: 98.27% training accuracy, and
98.44% on 704 images (693 correct) that were mislabelled as validation data. All 25 epochs are in
[`history.csv`](history.csv).

**Source:** cell outputs of `notebook/diabetic_retinopathy_using_swin.ipynb` as of commit `815ea12`.
The current notebook replaces it.
