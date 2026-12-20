# Banana AutoDrive — Models

Welcome to our model collection! 🚗

We have prepared three trained models for you to explore.

Each model has a different story.

**The main question: What makes an AI driver better?**

Is it the CNN? The amount of data? Or the quality of the data?

Let's find out!

## 1. Meet Our Models

### Model v0 — The Beginner

**Folder:** `banana_bc_v0`

- Architecture: MyModel (experimental CNN)
- Training data: 44,301 frames
- Epochs: 3
- Best validation loss: 0.1079

This is our first model.

We collected data using **one car, one driver, and one track**.

The model learned how to drive around the track.

But what happens when another car appears?

It may not know what to do because it has not seen that situation during training.

### Model v0.5 — A Different CNN

**Folder:** `banana_bc_v0.5`

- Architecture: BananaCNN
- Training data: 27,177 frames
- Epochs: 20
- Best validation loss: 0.0901

We tried a different CNN architecture.

The data also came from **one car, one driver, and one track**.

This model helps us discuss an important problem: **Overfitting**.

What is overfitting?

Imagine you remember all the answers to a practice test.

But when the real test has different questions, you struggle!

The same thing can happen to AI.

A model may perform well on training data but poorly on new data.

**Things to explore:**

- Does a different CNN always work better?
- What happens when training loss goes down but validation loss goes up?
- Can the model handle a new driving situation?

Check the training plots to look for signs of overfitting.

### Model v99 — The Experienced Driver

**Folder:** `banana_bc_v99`

- Architecture: BananaCNN
- Training data: 183,537 frames
- Epochs: 30
- Best validation loss: 0.0445

This model has much more driving experience!

We collected data with:

- **4 different drivers**
- **More than 80 driving sessions**
- **Multiple cars on the same track**

The model has seen more driving situations.

In our tests, it could sometimes avoid other cars!

Why?

Because the training data included situations with other cars on the track.

However, this does not mean the model can always avoid obstacles.

**Key idea: More useful driving examples can help AI learn more situations.**

### Model v1 — Your Own AI Driver!

**Folder:** `banana_bc_v1`

Now it's your turn!

During the workshop, you will:

1. Drive the car.
2. Collect your own data.
3. Train your CNN.
4. Save your trained model.
5. Let your AI drive the car!

After training, place your model files inside `models/banana_bc_v1/`.

Your folder should look like this:

```text
models/banana_bc_v1/
├── model.pt
├── metadata.json
├── metrics.json
└── plots/
```

The `banana_bc_v1` folder is currently just a placeholder. **It does not contain a trained model yet.**

## 2. Compare the Models

| Model Name | Model Architecture | Training data | Main idea |
|---|---|---:|---|
| v0 | MyModel | 44,301 frames | Basic driving |
| v0.5 | BananaCNN |  27,177 frames | Different CNN; study overfitting |
| v99 | BananaCNN | 183,537 frames | More drivers and traffic |
| v1 | Your CNN | Your data | Train your own model! |

The models use different datasets and training settings.

So, their validation losses cannot be used as a direct, fair comparison.

## 3. Good Data vs Bad Data

**Is more data always better?**

Not always!

Imagine your car goes off the track.

If you turn back to the track, that's a useful example for AI.

It can learn how to recover.

But if you keep driving in the wrong direction, the AI may learn that mistake too.

Remember:

- **Good data:** Shows the correct driving action.
- **Useful difficult data:** Shows how to fix a mistake.
- **Poor data:** Has wrong or unreliable actions.

We need both good examples and different driving situations.

## 4. Run a Trained Model

For example, to run Model v99:

```powershell
uv run python -m workflows.autonomous_driving --model models/banana_bc_v99
```

Or try Model v0:

```powershell
uv run python -m workflows.autonomous_driving --model models/banana_bc_v0
```

After training your own model, run:

```powershell
uv run python -m workflows.autonomous_driving --model models/banana_bc_v1
```

For Windows, keep each command on one line.

## 5. Important: Model Compatibility

A trained model includes:

| File | What it does |
|---|---|
| `model.pt` | Stores the learned model weights |
| `metadata.json` | Stores the CNN name and settings |
| `metrics.json` | Stores the training results |
| `plots/` | Stores graphs and evaluation results |

Your computer must have the same CNN architecture as the one used during training.

Otherwise, the model may fail to load.

Make sure the local code and Colab training code use the same model definition.

---

## Final Question

Which is more important?

**A bigger CNN, or better training data?**

Try the models, compare their driving behaviour, and find out!

**For what? Just for fun! 🚗**