# Three ID switches, explained

All three are from MOT17-13, the moving-camera test sequence (filmed from a bus).
The base tracker has 174 switches there; with camera motion correction it has 92.
`scripts/id_switches.py` finds every switch by TrackEval's rule and draws these pictures.
Nothing in the tracker was changed after looking at them.

Orange: the first ID. Blue: the new, wrong ID. Thin yellow: where the tracker
guesses a missing person is.

## 1. The camera moved (base tracker, frames 490 to 502)

![Switch 1](id_switches/1_camera_moved.jpg)

- **What happened:** ID 272 became 274. The bus was turning, so the picture slid about
  45 pixels per frame. For 8 frames there was no strong detection (score 0.7 or more).
- **What the tracker got wrong:** `BoxKalman.predict` only knows the person's own speed in
  the picture. Its guess fell behind the slide. When a strong box came back at frame 499,
  it overlapped the guess by 0.00, and `match` needs at least 0.2.
  Step 4 of `Tracker.update` then started a new ID.
- **With the improvement:** fixed. The guess moves with the camera, and the person has
  ID 220 before and after.

## 2. Another person took the ID (with correction, frames 264 to 285)

![Switch 2](id_switches/2_id_taken_by_another_person.jpg)

- **What happened:** the far person (ID 8) was hidden by the pole and by a nearer person.
  At frame 270 the nearer person was detected in almost the same place and was given ID 8.
  The far person came back at frame 282 and got ID 168.
- **What the tracker got wrong:** `match` compares only position. The nearer person's box
  overlapped the guess for ID 8 by 0.27, just over the 0.2 limit. Their own ID, 29, had no
  overlap with them: they had not been detected for over a second and its guess was elsewhere.
- **What could help:** comparing appearance as well as position. The cost is a second
  model to run for every box.

## 3. A bad guess at the edge of the picture (with correction, frames 574 to 590)

![Switch 3](id_switches/3_bad_guess_at_the_edge.jpg)

- **What happened:** ID 228 became 229. The person had just come in from the right edge,
  then had no strong detection for 12 frames.
- **What the tracker got wrong:** the first boxes were cut off by the edge and grew as the
  person came into view. The Kalman filter took that as real growth and movement to the right
  (width growing about 90 pixels per second). While the person was missing, the guess kept
  growing and drifting. At frame 587 it overlapped the new box by 0.00.
- **What could help:** not learning size or speed from boxes that touch the edge. Using weak
  detections alone would probably not fix it: most of the missing frames had none, and by the
  time a fairly good one appeared (score 0.65, frame 586) the overlap was only 0.02.

Frames are cropped from the MOT17 preview video (motchallenge.net, CC BY-NC-SA 3.0).
