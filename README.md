# Smart Parking Occupancy Counter

Reports which of 54 marked bays are occupied, from one fixed camera, and plots occupancy over the day. Each bay is judged on edge density, gradient energy and colour spread after the frame's brightness is normalised on the asphalt.

![demo](demo.gif)

## Result

91.4% accuracy on 3132 bay readings from three unseen days · edge density alone: 94.7% · always guessing occupied: 75.1%

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/smart-parking
cd smart-parking
pip install -r requirements.txt
python main.py eval
python main.py select
python main.py define my_frame.jpg
```

## Files

| File | Purpose |
|---|---|
| `parking.py` | cues, logistic model, temporal smoother |
| `main.py` | training, evaluation, bay drawing tool, video |
| `bays.json` | bay boxes |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

116 real photos from camera 8 of [CNRPark+EXT](http://cnrpark.it) (Amato et al. 2017), hand-labelled, in sun, cloud and rain. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- The simplest cue won on unseen days: the three-cue model fitted better in training but lost 3.3 points to a single threshold.
- Rain at dusk is the weak spot (82.0% against 98.5% under cloud).
- Photos are 30 minutes apart, so temporal smoothing is only used in video mode, which has not been tested on a real clip.

<!-- reflection -->

## What I learned

One threshold on edge density beat my trained model on new days, even though the model looked better in training. That is the clearest example of overfitting I have seen in my own work.
<!-- /reflection -->

## Built with

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
