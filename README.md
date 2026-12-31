# Dogs vs Cats

A convolutional neural network that looks at a photo and says if it shows a dog or a cat.

I built the network (a CNN) in PyTorch and trained it from scratch, without using a pretrained model.

## Try it online

I used this model to build a full stack web app: you upload a photo and it tells you if it shows a dog, a cat or something else.

- **[Open the app](https://is-it-dog-or-cat.streamlit.app/)** (if it's asleep, click the button and wait a little)
- **[See its code](https://github.com/DimosTheocharis/Is-it-Dog-or-Cat)**

The web page is made with Streamlit. The server is made with FastAPI and runs on Google Cloud Run, inside a Docker container.

## Best model

| | |
|---|---|
| Accuracy on the test set (1,250 images, not used in training) | **97.9%** |
| Accuracy on [my own collection](#my-own-photo-collection) (52 photos from real life) | **90.4%** |
| Network | 10 convolutional and 2 linear layers, with batch normalization and dropout |
| Parameters | 4.56 million (18 MB) |
| Training images | 22,498 |
| Training | 50 epochs, 13.3 minutes on a GPU |
| Settings | AdamW, one-cycle learning rate (up to 0.01), weight decay 0.01, batch size 128, random flips and crops |

![Accuracy per epoch](best_model/accuracy.png)

What I noticed:

- **It learns fast:** validation accuracy passed 90% in epoch 4. The rest of the training slowly raised it to 97.9%.
- **It becomes stable:** validation accuracy jumps up and down in the first epochs, and settles as the learning rate drops.
- **It overfits a little:** at the end, train accuracy is 99.9% and validation accuracy is 97.9%.
- **New photos are harder:** it got 47 of my 52 photos right. In some of its mistakes it was almost 100% sure, so its confidence can't always be trusted.

The model, its settings and its logs are in [`best_model/`](best_model). To train it again, see [How to run](#how-to-run).

## My own photo collection

A good score on the dataset is not enough. I wanted to know if the model works on photos from real life, so I collected 52 photos of cats and dogs myself:

- **Stray animals:** most of the photos show strays that I met and photographed.
- **Asking strangers:** I stopped people in the street, told them about my project and asked if I could take a photo of their pet.
- **My online audience:** I made a Google Form and invited the people who watch my Instagram and TikTok videos to send photos of their pets.

The model never saw these photos during training. They are used only for the final test.

I also made [a video about an earlier, similar project](https://youtu.be/DnOi7mVkQNo).

## How it works

1. **Data:** the [Microsoft Cats vs Dogs dataset](https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset) (25,000 images) is downloaded automatically the first time you train.
2. **Split:** the images are split into train, validation and test sets. The split is always the same for the same seed.
3. **Training:** each image is cropped to a square and resized to 128x128. Random flips and crops help the model generalize.
4. **Saving:** every experiment gets its own folder with the model, settings, logs and accuracy plot, so it can be repeated.

I started with a simple CNN and then added batch normalization, dropout and more filters. Each version is a separate file in `architectures/`.

## Project structure

```
architectures/        the 4 versions of the network
components/           dataset loading and splitting, logger
configs/              experiment settings (yaml files)
notebooks/            training and experimentation notebooks
best_model/           the best model, with its settings, logs and plot
data/production/      my own photo collection
config.py             all the available settings and their default values
download_dataset.py   downloads the dataset
train.py              trains a model
test_model.py         tests a saved model on a folder of images
utils.py              augmentation, accuracy plot, experiment folders
```

## How to run

You need **Python 3.11 or newer** (I used 3.14). Install the requirements:

```
pip install -r requirements.txt
```

Test the best model on my photo collection:

```
python test_model.py --model best_model/model.pt --data_dir data/production
```

To test it on your own photos, change `--data_dir` to a folder that contains a `Cat` and a `Dog` folder.

Train a small model, to check that everything works. The first time, this also downloads the dataset (about 800 MB):

```
python train.py --config configs/local_small.yaml
```

Train the best model (a GPU is recommended):

```
python train.py --config configs/big_experiment_config.yaml
```

Any setting can be changed from the command line, for example `--epochs 10`.
